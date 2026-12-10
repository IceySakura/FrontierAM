#!/usr/bin/env python3
"""Budgeted, diagonally preconditioned fully corrective Fujishige–Wolfe."""

from __future__ import annotations

import base64
import json
import sys
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    global_fraction: float = 0.60
    global_reserve: float = 1.0
    core: float = 0.45
    reserve: float = 1.45
    metric: float = 0.631
    zoom_metric: float = 0.45
    floor: float = 0.15
    width: str = "max"
    block: float = 0.13
    block_rank: str = "model"
    pairs: float = 0.1
    quality: float = 0.0
    history: float = 0.186
    retry: float = 0.0
    lift_blend: float = 1.0


DEFAULT = Config()
# Fixed on the public split before running the private anchor.
STOP_NUM, STOP_DEN = 523, 25


class Oracle:
    """Value ledger for distinct bitmasks; no repeat is ever sent to the oracle."""

    def __init__(self, n, budget, evaluate):
        self.n = n
        self.budget = budget
        self.evaluate = evaluate
        self.full = (1 << n) - 1
        self.bytes = (n + 7) // 8
        self.bits = tuple(1 << i for i in range(n))
        # The program task supplies these exact endpoint values.
        self.cache = {0: 0.0, self.full: 0.0}
        self.used = 0
        self.best_mask = 0
        self.best_value = 0.0

    @property
    def left(self):
        return self.budget - self.used

    def missing(self, masks):
        return list(dict.fromkeys(m for m in masks if m not in self.cache))

    def buy(self, masks, cap=None):
        cap = self.left if cap is None else min(self.left, max(0, cap))
        fresh = self.missing(masks)[:cap]
        if not fresh:
            return
        data = b"".join(m.to_bytes(self.bytes, "little") for m in fresh)
        self.used += len(fresh)
        values = np.asarray(self.evaluate(data, len(fresh)), dtype=float)
        if values.shape != (len(fresh),) or not np.isfinite(values).all():
            raise ValueError("invalid oracle response")
        for mask, value in zip(fresh, values, strict=True):
            self.cache[mask] = float(value)
            if value < self.best_value:
                self.best_mask, self.best_value = mask, float(value)

    def prefixes(self, order, start=0):
        p = [start]
        for i in order:
            start |= self.bits[i]
            p.append(start)
        return p


def pivots(order, direction, prefixes):
    """Order the threshold sweep near zero and at large gaps when truncated."""
    xs = direction[order]
    zero = int(np.searchsorted(xs, 0.0))
    k = len(order)
    if k <= 1:
        return []
    largest = np.argsort(-np.maximum(0, np.diff(xs)), kind="stable") + 1
    close = sorted(range(1, k), key=lambda j: abs(j - zero))
    priority = [zero, *(j for pair in zip(close, largest) for j in pair)]
    return [prefixes[j] for j in priority if 0 < j < k]


def price(o, ids, order, direction, lower=0, cap=None, minor=False):
    """Edmonds' greedy linear minimization on a restriction/contraction minor."""
    p = o.prefixes(ids[order], lower)
    cap = o.left if cap is None else cap
    if len(o.missing(p)) > cap:
        ends = [p[0], p[-1]] if minor else []
        o.buy([*ends, *pivots(order, direction, p)], cap)
        return None
    o.buy(p, cap)
    q = np.empty(len(ids))
    q[order] = np.diff([o.cache[m] for m in p])
    return q


def affine_weights(vertices):
    """Find the affine minimizer without forming or inverting a Gram matrix."""
    if len(vertices) == 1:
        return np.ones(1)
    d = (vertices[1:] - vertices[0]).T
    z = np.linalg.lstsq(d, -vertices[0], rcond=1e-12)[0]
    return np.r_[1.0 - z.sum(), z]


def correct(vertices, weights):
    """Fully correct with Wolfe minor cycles and full-history KKT re-entry."""
    weights = weights.copy()
    active = np.flatnonzero(weights > 0)
    norm_scale = max(float(np.max(np.einsum("ij,ij->i", vertices, vertices))), 1e-300)
    for _ in range(8 * len(vertices) + 32):
        x = weights @ vertices
        dots = vertices @ x
        j = int(np.argmin(dots))
        if float(x @ x) - dots[j] <= 1e-13 * norm_scale or j in active:
            return x, weights
        active = np.r_[active, j]
        for _ in range(len(active) + 1):
            alpha = affine_weights(vertices[active])
            if alpha.min() >= -1e-13:
                weights.fill(0)
                weights[active] = np.maximum(alpha, 0)
                weights /= weights.sum()
                active = np.flatnonzero(weights > 1e-13)
                break
            lam = weights[active]
            negatives = alpha < -1e-13
            ratios = np.flatnonzero(negatives)
            fraction = lam[negatives] / (lam[negatives] - alpha[negatives])
            hit = ratios[int(np.argmin(fraction))]
            new = lam + fraction.min() * (alpha - lam)
            new[hit] = 0
            keep = new > 1e-13
            weights.fill(0)
            active = active[keep]
            weights[active] = new[keep] / new[keep].sum()
    return weights @ vertices, weights


def diagonal(a, exponent, floor, mode):
    w = np.max(np.abs(a), axis=0)
    if mode == "span" and len(a) > 1:
        w = np.ptp(a, axis=0)
    elif mode == "rms":
        w = np.sqrt(np.mean(a**2, axis=0))
    med = np.median(w[w > 0]) if np.any(w > 0) else 1.0
    return (np.maximum(w, med * floor) / med) ** (-exponent)


def screened_round(o, y, feasible, cfg):
    """Only price threshold/neighbor sets that can beat the current witness."""
    tol = 2e-12 * max(1e-300, float(np.max(np.abs(feasible))) * o.n)
    for _ in range(o.budget // max(1, o.n) + 2):
        s = o.best_mask
        inside = np.array([bool(s & b) for b in o.bits])
        delta = np.where(inside, -y, y)
        rank = np.argsort(delta, kind="stable")
        base = feasible[:, inside].sum(axis=1)
        shifts = feasible * np.where(inside, -1.0, 1.0)
        down, up = rank[inside[rank]], rank[~inside[rank]]
        if cfg.block and o.left > 8:
            block_queries = []
            for choices in (down, up, rank):
                q = base[:, None] + np.cumsum(shifts[:, choices], axis=1)
                estimate = np.max(q, axis=0)
                allowed = np.flatnonzero(estimate < o.best_value + tol)
                if not allowed.size:
                    continue
                p = o.prefixes(choices)
                count = min(max(2, round(cfg.block * o.n / 3)), max(2, o.left // 12))
                if cfg.block_rank == "model":
                    ix = np.argsort(estimate[allowed], kind="stable")
                    chosen = allowed[ix[:count]]
                else:
                    chosen = allowed[np.unique(np.linspace(0, allowed.size - 1, count).astype(int))]
                block_queries.extend(s ^ p[k + 1] for k in chosen)
            o.buy(block_queries)
        cur = o.best_mask
        sel = np.array([bool(cur & b) for b in o.bits])
        value = feasible[:, sel].sum(axis=1)
        for i in rank:
            if not o.left:
                return
            change = -feasible[:, i] if cur & o.bits[i] else feasible[:, i]
            if (value + change).max() < o.best_value + tol:
                o.buy([cur ^ o.bits[i]])
                if o.best_mask != cur:
                    cur = o.best_mask
                    value += change
        if o.best_mask != s:
            continue
        scores = (base[:, None] + shifts).max(axis=0)
        if cfg.retry and o.left:
            approx = np.array([o.cache.get(s ^ b, scores[i]) for i, b in enumerate(o.bits)])
            rank2 = np.lexsort((delta, approx))
            retry_budget = min(o.left, max(2, round(o.n * cfg.retry)))
            more = []
            for block in (rank2[inside[rank2]], rank2[~inside[rank2]]):
                estimates = (base[:, None] + np.cumsum(shifts[:, block], axis=1)).max(axis=0)
                masks = o.prefixes(block)
                allowed = [s ^ masks[k + 1] for k, v in enumerate(estimates)
                           if v < o.best_value + tol and (s ^ masks[k + 1]) not in o.cache]
                jj = np.unique(np.linspace(0, len(allowed) - 1, min(len(allowed), retry_budget // 2)).astype(int))
                more.extend(allowed[j] for j in jj)
            o.buy(more, retry_budget)
            if o.best_mask != s:
                continue
        if cfg.pairs and o.left:
            # At a one-flip stationary point any improving pair is on one
            # side. Diminishing returns rules out a mixed add/remove.
            candidates = []
            for block in (down, up):
                found = sorted(block, key=lambda i: (o.cache.get(s ^ o.bits[i], scores[i]), delta[i]))
                found = np.array(found[:max(2, round(cfg.pairs * o.n))], dtype=int)
                ii, jj = np.triu_indices(len(found), 1)
                i, j = found[ii], found[jj]
                bounds = (base[:, None] + shifts[:, i] + shifts[:, j]).max(axis=0)
                candidates.extend((float(v), s ^ o.bits[a] ^ o.bits[b])
                                  for v, a, b in zip(bounds, i, j, strict=True)
                                  if v < o.best_value + tol)
            candidates.sort()
            o.buy([m for _, m in candidates], max(1, o.left // 2))
            if o.best_mask != s:
                continue
        return


def zoom(o, y, cfg, feasible, global_scale):
    """Budget-limited second solve on the weak-sign band of the first solve."""
    n = o.n
    fixed = y < 0
    width = max(1, min(n, round(n * cfg.core)))
    neg, pos = np.flatnonzero(fixed), np.flatnonzero(~fixed)
    nk = round(width * len(neg) / n)
    neg = neg[np.argsort(-y[neg], kind="stable")]
    pos = pos[np.argsort(y[pos], kind="stable")]
    ids = np.sort(np.r_[neg[:nk], pos[:width - nk]])
    fixed[ids] = False
    lower = sum(o.bits[i] for i in np.flatnonzero(fixed))
    reserve = round(cfg.reserve * n)
    order = np.argsort(y[ids], kind="stable")
    q = price(o, ids, order, y[ids], lower, max(0, o.left - reserve), minor=True)
    if q is None:
        screened_round(o, y, feasible, cfg)
        return
    scale = max(float(np.max(np.abs(q))), 1e-300)
    pool, weights = [q / scale], np.ones(1)
    score = y[ids]
    for _ in range(4 * (o.budget // max(1, width) + 2)):
        a = np.asarray(pool)
        rt = diagonal(a, 0.5 * cfg.zoom_metric, 0.15, "max") if cfg.zoom_metric else 1.0
        z, weights = correct(a * rt, weights)
        score = z * rt
        order = np.argsort(score, kind="stable")
        q = price(o, ids, order, score, lower, max(0, o.left - reserve), minor=True)
        if q is None or np.min(np.max(np.abs(a - q / scale), axis=1)) <= 1e-12:
            break
        pool.append(q / scale)
        weights = np.r_[weights, 0.0]
    lifted = score * (scale * (1 / global_scale))
    y[ids] = lifted if cfg.lift_blend == 1 else cfg.lift_blend * lifted + (1 - cfg.lift_blend) * y[ids]
    screened_round(o, y, feasible, cfg)


def solve(o, cfg=DEFAULT):
    n = o.n
    if n <= 1 or o.left == 0:
        return
    ids = np.arange(n)
    order = np.random.default_rng(101 + n * 17).permutation(n)
    first = price(o, ids, order, np.zeros(n))
    if first is None:
        return
    scale = max(float(np.abs(first).sum()), 1e-300)
    atoms, weights = [first / scale], np.ones(1)
    cap = int(cfg.global_fraction * (o.budget - n * cfg.global_reserve))
    max_major = 4 * (o.budget // n + 2)
    previous = None
    for it in range(max_major):
        a = np.asarray(atoms)
        rt = np.sqrt(diagonal(a, cfg.metric, cfg.floor, cfg.width))
        z, weights = correct(a * rt, weights)
        y = z * rt
        run_local = o.used >= cap or o.used + n - 2 > cap
        if run_local and cfg.quality:
            bnd = np.minimum(z / rt, 0).sum()
            enough = o.best_value / scale <= cfg.quality * min(-1e-14, bnd)
            if not enough and o.used + n <= cap + n:
                run_local = False
        if run_local or it == max_major - 1:
            if cfg.history and previous is not None:
                norm_y = max(np.median(np.abs(y)), 1e-30)
                y = ((1 - cfg.history) * y
                     + cfg.history * previous * (norm_y / max(np.median(np.abs(previous)), 1e-30)))
            zoom(o, y, cfg, a * scale, scale)
            return
        previous = y
        order = np.argsort(y, kind="stable")
        was = o.used
        q = price(o, ids, order, y)
        if q is None or o.left == 0:
            return
        q /= scale
        if np.min(np.max(np.abs(a - q), axis=1)) <= 1e-12 and o.used == was:
            return
        atoms.append(q)
        weights = np.r_[weights, 0.0]


def wire_evaluate(data, count):
    print(json.dumps({"op": "eval_bits", "count": count,
                      "bits_b64": base64.b64encode(data).decode("ascii")}), flush=True)
    response = json.loads(sys.stdin.readline())
    if response["op"] != "values":
        raise ValueError("expected values response")
    return response["values"]


def main():
    msg = json.loads(sys.stdin.readline())
    if msg["op"] != "init":
        raise ValueError("expected init")
    n = msg["n"]
    target = min(msg["t_max"], STOP_NUM * n // STOP_DEN)
    oracle = Oracle(n, target, wire_evaluate)
    solve(oracle)
    subset = [i for i, b in enumerate(oracle.bits) if b & oracle.best_mask]
    print(json.dumps({"op": "done", "subset": subset}), flush=True)


if __name__ == "__main__":
    main()
