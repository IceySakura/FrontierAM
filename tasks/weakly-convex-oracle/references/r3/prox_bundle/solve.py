#!/usr/bin/env python3
"""Redistributed proximal bundle (Hare and Sagastizábal, SIAM J. Optim., 2010)."""
from __future__ import annotations

import base64
from collections.abc import Callable
import json
import sys

import numpy as np


INITIAL_WEIGHT = 1.2
MIN_WEIGHT, MAX_WEIGHT = 0.001, 20.0
SERIOUS_RATIO, GOOD_RATIO = 0.15, 0.75
SERIOUS_SHRINK, NULL_GROW = 0.8, 2.0
NULL_THRESHOLD = 0.5


def simplex_qp(a: np.ndarray, b: np.ndarray, u: float, support: np.ndarray,
               weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve min ||A.T @ w||²/(2u) - b·w on the simplex.

    Alternate exact restricted solves and KKT pricing. The incoming face is
    already simplex-feasible, including when a new cut or metric is added.
    """
    tol = 2e-14
    j = support
    w = weights
    best = None
    for _ in range(8 * len(b) + 32):
        if len(j) > 1:
            # Eliminate w[0]. Work with the differences themselves (not their
            # Gram matrix) so numerical rank is not lost by squaring it.
            dif = a[j[1:]] - a[j[0]]
            vec, sig, _ = np.linalg.svd(dif, full_matrices=len(j) - 1 > a.shape[1])
            rank = np.count_nonzero(sig > max(1e-14, 2e-13 * sig[0]))
            rhs = u * (b[j[1:]] - b[j[0]]) - dif @ a[j[0]]
            proj = vec.T @ rhs
            unbounded = rank < len(proj) and np.linalg.norm(proj[rank:]) > u * tol
            if unbounded:
                # The linear part decreases along a direction of zero
                # curvature. Move on the current face until a weight hits 0.
                z = vec[:, rank:] @ proj[rank:]
                z /= np.linalg.norm(z)
                direction = np.r_[-z.sum(), z]
            else:
                z = vec[:, :rank] @ (proj[:rank] / sig[:rank] ** 2)
                direction = np.r_[1.0 - z.sum(), z] - w
            decreasing = np.flatnonzero(direction < -1e-15)
            if len(decreasing):
                limits = -w[decreasing] / direction[decreasing]
                k = int(np.argmin(limits))
                if unbounded or limits[k] < 1.0:
                    drop = decreasing[k]
                    keep = np.arange(len(j)) != drop
                    w = np.maximum(0.0, w + limits[k] * direction)[keep]
                    w /= w.sum()
                    j = j[keep]
                    continue
            w = np.maximum(0.0, w + direction)
            w /= w.sum()
        else:
            w = np.ones(1)

        step = -(w @ a[j]) / u
        cuts = b + a @ step
        entrant = int(np.argmax(cuts))
        value = float(cuts[entrant])
        gap = value - float(w @ cuts[j])
        if best is None or gap < best[0]:
            best = gap, j, w
        if gap <= tol * (1.0 + abs(value)):
            return step, j, w
        if entrant in j:
            break
        j = np.r_[j, entrant]
        w = np.r_[w, 0.0]

    # Degenerate faces can cycle at floating-point precision. Recover with
    # pairwise exact line searches over the full simplex, using the best face.
    _, j, w = best
    full = np.zeros(len(b))
    full[j] = w
    agg = full @ a
    for _ in range(4000):
        cuts = b - a @ agg / u
        hi = int(np.argmax(cuts))
        if cuts[hi] - full @ cuts <= tol * (1.0 + abs(cuts[hi])):
            break
        active = np.flatnonzero(full > 0.0)
        lo = active[np.argmin(cuts[active])]
        dr = a[hi] - a[lo]
        denom = dr @ dr
        alpha = min(full[lo], u * (cuts[hi] - cuts[lo]) / denom) if denom else full[lo]
        if alpha <= 0.0:
            break
        full[hi] += alpha
        full[lo] -= alpha
        agg += alpha * dr
    j = np.flatnonzero(full > 0.0)
    w = full[j] / full[j].sum()
    return -(w @ a[j]) / u, j, w


def minimize(ask: Callable[[np.ndarray], tuple[float, np.ndarray]], d: int,
             budget: int, rho: float, lip: float, delta: float) -> np.ndarray:
    centre = np.zeros(d)
    if budget <= 0 or lip <= 0:
        return centre

    # Work in units where the oracle bounds for weak convexity and gradient
    # norm are 1. The value offset avoids subtracting two large model values.
    x_unit = lip / rho
    f_unit = lip * x_unit
    gap_scale = delta / f_unit
    f0, g0 = ask(centre)
    px = np.empty((budget, d))
    ff = np.empty(budget)
    gg = np.empty_like(px)
    px[0], ff[0], gg[0] = centre, 0.0, g0 / lip
    f_c = best_f = 0.0
    best_x = centre
    weight = INITIAL_WEIGHT
    support, multipliers = np.array([0]), np.ones(1)
    for used in range(1, budget):
        # Rebuild the tangents to f(y) + ||y - centre||² / 2 at every
        # oracle point. Re-centering changes both the slopes and the offsets.
        shift = px[:used] - centre
        g = gg[:used]
        radius2 = np.einsum('ij,ij->i', shift, shift)
        a = g + shift
        b = np.minimum(ff[:used] - f_c - np.einsum('ij,ij->i', g, shift) - 0.5 * radius2, 0.0)
        step, support, multipliers = simplex_qp(a, b, weight, support, multipliers)

        # The aggregate is a valid minorant of the convexified objective,
        # independently of QP accuracy. Its minimum after adding the
        # remaining Moreau quadratic bounds the true proximal gap.
        error = -float(multipliers @ b[support])
        step2 = float(step @ step)
        if error + 0.5 * weight**2 * step2 <= 2e-14 * (1.0 + abs(f_c)):
            return centre * x_unit

        # At a KKT point this is -max_i(b_i + a_i·step) + ||step||²/2.
        # The aggregate form avoids cancellation at very short steps.
        prediction = error + (weight + 0.5) * step2
        trial = centre + step
        f_new, g_new = ask(x_unit * trial)
        f_new = (f_new - f0) / f_unit
        px[used], ff[used], gg[used] = trial, f_new, g_new / lip
        actual = f_c - f_new
        if f_new < best_f:
            best_x, best_f = trial, f_new
        if actual >= SERIOUS_RATIO * prediction:
            centre, f_c = trial, f_new
            if actual >= GOOD_RATIO * prediction:
                weight = max(MIN_WEIGHT, weight * SERIOUS_SHRINK)
        elif -actual > NULL_THRESHOLD * max(gap_scale, prediction):
            weight = min(MAX_WEIGHT, weight * NULL_GROW)
        # On an ordinary null step, only the model changes. Every oracle
        # observation is retained, and the QP reuses the previous active face.
    return best_x * x_unit


def emit(op: str, x: np.ndarray) -> None:
    data = base64.b64encode(np.asarray(x, dtype='<f8').tobytes()).decode('ascii')
    print(json.dumps({'op': op, 'x_b64': data}), flush=True)


def main() -> None:
    init = json.loads(sys.stdin.readline())
    d, t = int(init['d']), int(init['T'])
    rho, lip, delta = (float(init[k]) for k in ('rho', 'G', 'Delta'))

    def ask(x: np.ndarray) -> tuple[float, np.ndarray]:
        emit('query', x)
        reply = json.loads(sys.stdin.readline())
        if reply.get('op') != 'oracle':
            raise ValueError('expected an oracle reply')
        g = np.frombuffer(base64.b64decode(reply['g_b64']), dtype='<f8')
        return float(reply['f']), g

    emit('result', minimize(ask, d, t, rho, lip, delta))


if __name__ == '__main__':
    main()
