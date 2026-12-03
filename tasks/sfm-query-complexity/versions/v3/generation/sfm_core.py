"""Core black-box Submodular Function Minimization (SFM) oracle, 6 non-shortcuttable families,
offline exact certification, and scoring utilities for sfm-query-complexity v1.

CRITICAL ENVIRONMENT RULE:
  - NO top-level SciPy import! `scipy.sparse` / `scipy.sparse.csgraph.maximum_flow` are imported
    lazily inside offline certification only, so `SFMOracle`, `smoothed_log_error`, `aggregate`,
    and `score_100` import cleanly in both `nexus/.venv` (NumPy only) and `.venv-ops`.
  - Single-threaded BLAS is enforced before NumPy import for bit-exact reproducibility.

All 6 families mathematically guarantee:
  - Strict submodularity: f(A u B) + f(A n B) <= f(A) + f(B) (verified on random pairs, viol <= 1e-8)
  - Exact critical balance: f(empty) == 0 and f(V) == 0
  - Zero trivially eliminable variables: f({i}) > 0 AND f(V) - f(V \\ {i}) < 0 for ALL i in 0..n-1
  - Hidden random ground-set permutation pi on {0, ..., n-1}
  - Strictly interior global minimizer |S*|/n in [0.15, 0.85] with certified exact optimum f* < 0
    (exact max-flow primal-dual certificate or Edmonds base-polyhedron dual gap <= 1e-6 * |f*|)
"""
from __future__ import annotations

import base64
import hashlib
import math
import os
from collections import defaultdict
from typing import Callable

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

TAU = 1e-3
ERROR_CAP = 1.0

FAMILIES = (
    'graph_cut',
    'hypergraph_cut',
    'coverage_fl',
    'logdet_dpp',
    'smooth_concave',
    'cgjs_layered',
)

REGIMES = ('tight', 'moderate')


def budget_for(n: int, regime: str) -> int:
    """Strictly subquadratic value-oracle query budgets."""
    if regime == 'tight':
        return int(6 * n)
    if regime == 'moderate':
        return int(12 * n)
    raise ValueError(f'unknown regime {regime!r}')


# ---------------------------------------------------------------------------
# Compact wire-protocol mask encoding / decoding helpers
# ---------------------------------------------------------------------------

def pack_masks_b64(masks: np.ndarray) -> str:
    """Pack a 1D (n,) or 2D (B, n) boolean array into LSB-first bitmask bytes (ceil(n/8) bytes per set)."""
    arr = np.asarray(masks, dtype=np.bool_)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f'expected 1D or 2D mask array, got shape {arr.shape}')
    packed = np.packbits(arr, axis=-1, bitorder='little')
    return base64.b64encode(np.ascontiguousarray(packed, dtype=np.uint8).tobytes()).decode('ascii')


def unpack_masks_b64(bits_b64: str, count: int, n: int) -> np.ndarray:
    """Decode `count` LSB-first bitmasks of length `n` into a (count, n) bool array."""
    if count < 0 or n <= 0:
        raise ValueError(f'invalid count={count}, n={n}')
    if count == 0:
        return np.zeros((0, n), dtype=np.bool_)
    nbytes = (n + 7) // 8
    raw = base64.b64decode(bits_b64.encode('ascii'))
    expected = count * nbytes
    if len(raw) != expected:
        raise ValueError(f'bits_b64 byte length {len(raw)} != count*ceil(n/8) = {expected}')
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(count, nbytes)
    return np.unpackbits(packed, axis=-1, bitorder='little')[:, :n].astype(np.bool_, copy=True)


def sets_to_masks(sets: list[list[int]], n: int) -> np.ndarray:
    """Validate and convert a list of index lists (distinct ints in 0..n-1) to a (B, n) bool array."""
    if not isinstance(sets, list):
        raise ValueError('sets must be a list of lists of integers')
    masks = np.zeros((len(sets), n), dtype=np.bool_)
    for row_idx, s in enumerate(sets):
        if not isinstance(s, list):
            raise ValueError(f'sets[{row_idx}] must be a list')
        seen = masks[row_idx]
        for elem in s:
            if isinstance(elem, bool) or not isinstance(elem, int):
                raise ValueError(f'non-integer element {elem!r} in sets[{row_idx}]')
            if elem < 0 or elem >= n:
                raise ValueError(f'element {elem} out of range [0, {n - 1}] in sets[{row_idx}]')
            if seen[elem]:
                raise ValueError(f'duplicate element {elem} in sets[{row_idx}]')
            seen[elem] = True
    return masks


def subset_to_mask(subset: list[int], n: int) -> np.ndarray:
    return sets_to_masks([subset], n)[0]


# ---------------------------------------------------------------------------
# Critical-balance modular calibration & helpers
# ---------------------------------------------------------------------------

def _make_blocks(n: int, k_blocks: int) -> list[np.ndarray]:
    base_sz = n // k_blocks
    rem = n % k_blocks
    sizes = [base_sz + (1 if k < rem else 0) for k in range(k_blocks)]
    starts = np.cumsum([0] + sizes)
    return [np.arange(starts[k], starts[k + 1]) for k in range(k_blocks)]


def _dirichlet_blocks(
    n: int,
    k_blocks: int,
    min_sz: int,
    alpha: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Partition {0..n-1} into k_blocks contiguous blocks of heterogeneous Dirichlet sizes >= min_sz."""
    if k_blocks * min_sz > n:
        raise ValueError(f'cannot partition n={n} into {k_blocks} blocks of size >= {min_sz}')
    rem = n - k_blocks * min_sz
    if rem == 0:
        sizes = np.full(k_blocks, min_sz, dtype=np.int64)
    else:
        probs = rng.dirichlet(np.full(k_blocks, alpha, dtype=np.float64))
        raw = probs * rem
        extra = np.floor(raw).astype(np.int64)
        leftover = int(rem - extra.sum())
        if leftover > 0:
            order = np.argsort(-(raw - extra))
            extra[order[:leftover]] += 1
        sizes = min_sz + extra
    starts = np.cumsum(np.concatenate([[0], sizes]))
    return [np.arange(starts[k], starts[k + 1]) for k in range(k_blocks)]


def _haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(g)
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s


def calibrate_critical_modular(
    add_marg: np.ndarray,
    rem_marg: np.ndarray,
    f0_all: float,
    raw_theta: np.ndarray,
    lo: float = 0.08,
    hi: float = 0.92,
    round_decimals: int | None = None,
) -> np.ndarray:
    """Calibrate modular weights a_i = -(rem_i + theta_i * (add_i - rem_i)) so:
      - f(empty) = 0, f(V) = f0_all + sum(a) = 0 (exact),
      - f({i}) = add_i + a_i > 0 and f(V) - f(V\\{i}) = rem_i + a_i < 0 for ALL i (elim_count == 0).
    """
    w = np.maximum(add_marg - rem_marg, 1e-9)
    target = float(f0_all - np.sum(rem_marg))
    min_pos = float(lo * np.sum(w))
    max_pos = float(hi * np.sum(w))
    if not (min_pos < target < max_pos):
        lo = min(lo, max(0.02, 0.5 * target / float(np.sum(w))))
        hi = max(hi, min(0.98, 0.5 * (1.0 + target / float(np.sum(w)))))

    s_lo, s_hi = -3.0, 3.0
    for _ in range(80):
        s_mid = 0.5 * (s_lo + s_hi)
        th = np.clip(raw_theta + s_mid, lo, hi)
        if float(np.dot(th, w)) < target:
            s_lo = s_mid
        else:
            s_hi = s_mid
    th = np.clip(raw_theta + 0.5 * (s_lo + s_hi), lo, hi)
    a = -(rem_marg + th * w)

    if round_decimals is not None:
        scale = 10 ** round_decimals
        a_int = np.rint(a * scale).astype(np.int64)
        f0_all_int = int(round(f0_all * scale))
        res_int = f0_all_int + int(np.sum(a_int))
        if res_int != 0:
            # Spread 1-tick adjustments across coordinates with largest safety margins
            a_tmp = a_int.astype(np.float64) / scale
            margins = np.minimum(add_marg + a_tmp, -(rem_marg + a_tmp))
            order = np.argsort(-margins)
            step = -1 if res_int > 0 else 1
            rem_ticks = abs(res_int)
            idx_ptr = 0
            n = len(a_int)
            while rem_ticks > 0:
                c = int(order[idx_ptr % n])
                a_int[c] += step
                rem_ticks -= 1
                idx_ptr += 1
        a = a_int.astype(np.float64) / scale
    else:
        res = float(f0_all + np.sum(a))
        if abs(res) > 0.0:
            margins = np.minimum(add_marg + a, -(rem_marg + a))
            best_i = int(np.argmax(margins))
            a[best_i] -= res
    return a


# ---------------------------------------------------------------------------
# Pure-NumPy deterministic SFMOracle (builds & evaluates all 6 families)
# ---------------------------------------------------------------------------

class SFMOracle:
    """Deterministic, hidden-permuted, critically balanced submodular function oracle (pure NumPy)."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.family = str(spec['family'])
        self.n = int(spec['n'])
        self.seed = int(spec['seed'])
        n = self.n
        rng = np.random.default_rng(self.seed)
        hasher = hashlib.sha256()
        hasher.update(f'{self.family}:{n}:'.encode('ascii'))

        if self.family == 'graph_cut':
            k_req = int(spec.get('n_blocks', 16))
            span = float(spec.get('scale_span', 25.0))
            frust = float(spec.get('frust_frac', 0.32))
            bridge_mult = float(spec.get('bridge_mult', 1.0))

            # Heterogeneous block count K in [n/8, n/6] (even for polarity balance) with Dirichlet sizes >= 4
            div = {12: 7.4, 14: 6.7, 16: 6.0}.get(k_req, 6.7)
            K = 2 * max(10, int(round(n / div)) // 2)
            K = min(K, 2 * ((n // 5) // 2))
            blocks = _dirichlet_blocks(n, K, min_sz=4, alpha=1.8, rng=rng)
            blk_order = rng.permutation(K)
            blocks = [blocks[int(i)] for i in blk_order]
            scales = np.repeat(np.geomspace(10.0, 10.0 / span, K // 2), 2)

            node_scale = np.empty(n, dtype=np.float64)
            node_block = np.empty(n, dtype=np.int32)
            for k, blk in enumerate(blocks):
                node_scale[blk] = scales[k]
                node_block[blk] = k

            bg_scale = 240.0 / float(n)
            W = rng.uniform(0.008, 0.024, size=(n, n)) * bg_scale
            W = 0.5 * (W + W.T)
            np.fill_diagonal(W, 0.0)

            # Sparse geometric + Erdos-Renyi intra-block graphs (density ~0.35-0.55) with heavy-tailed weights
            sigma_w = 0.85
            for k, blk in enumerate(blocks):
                m = len(blk)
                sk = scales[k]
                z = np.sort(rng.uniform(0.0, 1.0, size=m))
                dist = np.abs(z[:, None] - z[None, :])
                geom_mask = dist <= 0.34
                for idx in range(m - 1):
                    geom_mask[idx, idx + 1] = True
                    geom_mask[idx + 1, idx] = True
                er_mask = rng.random((m, m)) < 0.16
                er_mask = np.triu(er_mask, 1)
                er_mask = er_mask | er_mask.T
                adj = geom_mask | er_mask
                np.fill_diagonal(adj, False)

                raw_w = np.clip(rng.lognormal(0.0, sigma_w, size=(m, m)), 0.20, 5.2)
                raw_w = 0.5 * (raw_w + raw_w.T)
                prox = np.exp(-1.5 * dist)
                norm_sz = math.sqrt(7.0 / float(m))
                sub = np.where(adj, raw_w * prox * sk * 1.40 * norm_sz, 0.0)
                np.fill_diagonal(sub, 0.0)
                W[np.ix_(blk, blk)] += sub

            # Random sparse long-range inter-block bridges with heavy-tailed lognormal weights
            bm_eff = math.sqrt(bridge_mult)
            for k in range(K):
                b1 = blocks[k]
                others = [j for j in range(K) if j != k]
                scale_dist = np.abs(np.log(scales[others] / scales[k]))
                probs = np.exp(-0.75 * scale_dist) + 0.18
                probs /= probs.sum()
                partners = rng.choice(others, size=min(5, len(others)), replace=False, p=probs)
                for kp in partners:
                    b2 = blocks[int(kp)]
                    sc_pair = math.sqrt(scales[k] * scales[int(kp)]) * bm_eff * 0.20
                    mask = rng.random((len(b1), len(b2))) < 0.15
                    if not np.any(mask):
                        mask[int(rng.integers(0, len(b1))), int(rng.integers(0, len(b2)))] = True
                    lw = np.clip(rng.lognormal(0.0, sigma_w, size=(len(b1), len(b2))), 0.20, 5.2)
                    link = np.where(mask, lw * sc_pair, 0.0)
                    W[np.ix_(b1, b2)] += link
                    W[np.ix_(b2, b1)] += link.T

            # Global sparse heavy-tailed long-range edges across distinct blocks
            n_long = int(round(2.0 * n))
            for _ in range(n_long):
                u = int(rng.integers(0, n))
                v = int(rng.integers(0, n))
                if node_block[u] == node_block[v]:
                    continue
                sc_uv = math.sqrt(node_scale[u] * node_scale[v]) * bm_eff * 0.16
                w_uv = float(np.clip(rng.lognormal(0.0, sigma_w), 0.22, 5.2)) * sc_uv
                W[u, v] += w_uv
                W[v, u] += w_uv

            W = np.round(W, 4)
            deg = W.sum(axis=1)

            # Correlated-subblock modular frustration along latent z so the min-cut slices through blocks
            raw_theta = np.empty(n, dtype=np.float64)
            for k, blk in enumerate(blocks):
                m = len(blk)
                n_fr = max(1, min(m - 1, int(round(frust * m))))
                n_contig = max(1, int(round(0.85 * n_fr)))
                start_c = 0 if rng.random() < 0.5 else (m - n_contig)
                fr_idx = list(range(start_c, start_c + n_contig))
                rem_need = n_fr - n_contig
                if rem_need > 0:
                    avail = [idx for idx in range(m) if idx not in fr_idx]
                    fr_idx.extend(rng.choice(avail, size=min(rem_need, len(avail)), replace=False).tolist())
                fr = np.array(fr_idx, dtype=np.int64)
                if k % 2 == 0:
                    th = rng.uniform(0.675, 0.815, size=m)
                    th[fr] = rng.uniform(0.185, 0.325, size=len(fr))
                else:
                    th = rng.uniform(0.185, 0.325, size=m)
                    th[fr] = rng.uniform(0.675, 0.815, size=len(fr))
                raw_theta[blk] = th

            a = calibrate_critical_modular(deg, -deg, 0.0, raw_theta, lo=0.08, hi=0.92, round_decimals=4)
            perm = rng.permutation(n)
            self.W = np.ascontiguousarray(W[np.ix_(perm, perm)], dtype=np.float64)
            self.deg = self.W.sum(axis=1)
            self.a = np.ascontiguousarray(a[perm], dtype=np.float64)
            self._cap_scale = 10_000.0
            hasher.update(self.W.tobytes())
            hasher.update(self.a.tobytes())

        elif self.family == 'hypergraph_cut':
            k_req = int(spec.get('n_blocks', 16))
            K = 2 * (min(k_req, max(8, n // 10)) // 2)
            span = float(spec.get('scale_span', 25.0))
            frust = float(spec.get('frust_frac', 0.32))
            max_edge = int(spec.get('max_edge', 9))

            blocks = _make_blocks(n, K)
            scales = np.repeat(np.geomspace(10.0, 10.0 / span, K // 2), 2)
            hyperedges: list[np.ndarray] = []
            weights: list[float] = []

            for k in range(K):
                blk = blocks[k]
                hi_sz = min(max_edge, len(blk)) + 1
                for _ in range(int(2.8 * len(blk))):
                    sz = int(rng.integers(4, max(5, hi_sz)))
                    hyperedges.append(rng.choice(blk, size=sz, replace=False))
                    weights.append(round(float(rng.uniform(0.8, 1.6) * scales[k]), 3))

            for k in range(0, K - 1, 2):
                b1, b2 = blocks[k], blocks[k + 1]
                sc = math.sqrt(scales[k] * scales[k + 1])
                for _ in range(int(0.9 * len(b1))):
                    k1 = int(rng.integers(2, min(5, len(b1) + 1)))
                    k2 = int(rng.integers(2, min(5, len(b2) + 1)))
                    e = np.concatenate([rng.choice(b1, size=k1, replace=False),
                                        rng.choice(b2, size=k2, replace=False)])
                    hyperedges.append(e)
                    weights.append(round(float(rng.uniform(0.25, 0.65) * sc), 3))

            for _ in range(int(0.85 * n)):
                sz = int(rng.integers(5, max_edge + 2))
                hyperedges.append(rng.choice(n, size=sz, replace=False))
                weights.append(round(float(rng.uniform(0.15, 0.40)), 3))

            m = len(hyperedges)
            H_mat = np.zeros((m, n), dtype=np.float64)
            w_arr = np.asarray(weights, dtype=np.float64)
            e_sizes = np.empty(m, dtype=np.int32)
            for idx, e in enumerate(hyperedges):
                H_mat[idx, e] = 1.0
                e_sizes[idx] = len(e)
            hdeg = w_arr @ H_mat

            raw_theta = np.empty(n, dtype=np.float64)
            for k in range(K):
                blk = blocks[k]
                sz = len(blk)
                n_fr = max(2, int(round(frust * sz)))
                if k % 2 == 0:
                    th = rng.uniform(0.58, 0.72, size=sz)
                    fr = rng.choice(sz, size=n_fr, replace=False)
                    th[fr] = rng.uniform(0.24, 0.38, size=n_fr)
                else:
                    th = rng.uniform(0.26, 0.40, size=sz)
                    fr = rng.choice(sz, size=n_fr, replace=False)
                    th[fr] = rng.uniform(0.62, 0.78, size=n_fr)
                raw_theta[blk] = th

            a = calibrate_critical_modular(hdeg, -hdeg, 0.0, raw_theta, lo=0.10, hi=0.90, round_decimals=3)
            perm = rng.permutation(n)
            self.H_mat = np.ascontiguousarray(H_mat[:, perm], dtype=np.float64)
            self.w_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
            self.e_sizes = np.ascontiguousarray(e_sizes, dtype=np.int32)
            self.a = np.ascontiguousarray(a[perm], dtype=np.float64)
            self._cap_scale = 1_000.0
            hasher.update(self.H_mat.tobytes())
            hasher.update(self.w_arr.tobytes())
            hasher.update(self.a.tobytes())

        elif self.family == 'coverage_fl':
            k_req = int(spec.get('n_blocks', 16))
            K = 2 * (min(k_req, max(8, n // 10)) // 2)
            span = float(spec.get('scale_span', 25.0))
            cross_mult = float(spec.get('cross_mult', 1.0))
            decoy_shift = float(spec.get('decoy_shift', 0.08))

            blocks = _make_blocks(n, K)
            scales = np.repeat(np.geomspace(10.0, 10.0 / span, K // 2), 2)
            clients: list[np.ndarray] = []
            alphas: list[float] = []

            for k in range(K):
                blk = blocks[k]
                sc = scales[k]
                if k % 2 == 0:
                    hi_sz = min(10, len(blk) + 1)
                    for _ in range(int(1.7 * len(blk))):
                        sz = int(rng.integers(5, max(6, hi_sz)))
                        clients.append(rng.choice(blk, size=sz, replace=False))
                        alphas.append(round(float(rng.uniform(0.8, 1.5) * sc), 3))
                else:
                    for _ in range(int(3.2 * len(blk))):
                        sz = int(rng.integers(2, min(4, len(blk) + 1)))
                        clients.append(rng.choice(blk, size=sz, replace=False))
                        alphas.append(round(float(rng.uniform(0.85, 1.55) * sc), 3))

            for _ in range(int(round(0.9 * cross_mult * n))):
                sz = int(rng.integers(4, 9))
                clients.append(rng.choice(n, size=sz, replace=False))
                alphas.append(round(float(rng.uniform(0.20, 0.65)), 3))

            m = len(clients)
            C_mat = np.zeros((m, n), dtype=np.float64)
            alpha_arr = np.asarray(alphas, dtype=np.float64)
            for j, c in enumerate(clients):
                C_mat[j, c] = 1.0
            for i in range(n):
                while C_mat[:, i].sum() < 2:
                    C_mat[int(rng.integers(0, m)), i] = 1.0
            single_cost = alpha_arr @ C_mat
            f0_all = float(np.sum(alpha_arr))
            rem_marg = np.zeros(n, dtype=np.float64)

            raw_theta = np.empty(n, dtype=np.float64)
            for k in range(K):
                blk = blocks[k]
                if k % 2 == 0:
                    raw_theta[blk] = rng.uniform(0.24, 0.34, size=len(blk))
                else:
                    raw_theta[blk] = rng.uniform(0.24 + decoy_shift, 0.36 + decoy_shift, size=len(blk))

            a = calibrate_critical_modular(single_cost, rem_marg, f0_all, raw_theta, lo=0.06, hi=0.92, round_decimals=3)
            perm = rng.permutation(n)
            self.C_mat = np.ascontiguousarray(C_mat[:, perm], dtype=np.float64)
            self.alpha_arr = np.ascontiguousarray(alpha_arr, dtype=np.float64)
            self.a = np.ascontiguousarray(a[perm], dtype=np.float64)
            self._cap_scale = 1_000.0
            hasher.update(self.C_mat.tobytes())
            hasher.update(self.alpha_arr.tobytes())
            hasher.update(self.a.tobytes())

        elif self.family == 'logdet_dpp':
            K = 2 * (int(spec.get('n_blocks', 12)) // 2)
            r_tot = int(spec.get('r_tot', 72))
            span = float(spec.get('scale_span', 11.1))
            c0 = float(spec.get('c0', 1.25))
            frust = float(spec.get('frust_frac', 0.25))

            blocks = _make_blocks(n, K)
            n_even = K // 2
            n_odd = K // 2
            r_even = 2
            r_odd = max(5, min(9, (r_tot - n_even * r_even - 4) // max(1, n_odd)))
            assert n_even * r_even + n_odd * r_odd <= r_tot, f'r_tot={r_tot} too small for K={K}'

            Q = _haar_orthogonal(r_tot, rng)
            X = np.zeros((n, r_tot), dtype=np.float64)
            scales = np.repeat(np.geomspace(20.0, 20.0 / span, K // 2), 2)
            col_ptr = 0
            for k in range(K):
                blk = blocks[k]
                m = len(blk)
                sc = scales[k]
                if k % 2 == 0:
                    coeff = rng.standard_normal((m, r_even))
                    coeff /= np.linalg.norm(coeff, axis=1, keepdims=True)
                    noise = rng.standard_normal((m, r_tot))
                    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
                    X[blk] = sc * (coeff @ Q[col_ptr:col_ptr + r_even]) + (0.16 * sc) * noise
                    col_ptr += r_even
                else:
                    coeff = rng.standard_normal((m, r_odd))
                    coeff /= np.linalg.norm(coeff, axis=1, keepdims=True)
                    noise = rng.standard_normal((m, r_tot))
                    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
                    X[blk] = (0.72 * sc) * (coeff @ Q[col_ptr:col_ptr + r_odd]) + (0.55 * sc) * noise
                    col_ptr += r_odd

            r_glob = r_tot - col_ptr
            if r_glob > 0:
                G_glob = rng.standard_normal((n, r_glob)) / math.sqrt(r_glob)
                X += 0.45 * (G_glob @ Q[col_ptr:])

            log_c0 = math.log(c0)
            eye_r = np.eye(r_tot, dtype=np.float64)
            X_scaled = X / math.sqrt(c0)
            full_M = eye_r + X_scaled.T @ X_scaled
            L_full = np.linalg.cholesky(full_M)
            ld_full = 2.0 * float(np.sum(np.log(np.diag(L_full))))
            f0_all = float(n * log_c0 + ld_full)

            row_norm2 = np.sum(X * X, axis=1)
            add_marg = np.log(c0 + row_norm2)
            M_inv_Xt = np.linalg.solve(full_M, X_scaled.T)
            quad = np.sum(X_scaled.T * M_inv_Xt, axis=0)
            rem_marg = log_c0 - np.log(np.maximum(1.0 - quad, 1e-12))

            raw_theta = np.empty(n, dtype=np.float64)
            for k in range(K):
                blk = blocks[k]
                m = len(blk)
                n_fr = max(2, int(round(frust * m)))
                if k % 2 == 0:
                    th = rng.uniform(0.46, 0.58, size=m)
                    fr = rng.choice(m, size=n_fr, replace=False)
                    th[fr] = rng.uniform(0.24, 0.34, size=n_fr)
                else:
                    th = rng.uniform(0.28, 0.40, size=m)
                    fr = rng.choice(m, size=n_fr, replace=False)
                    th[fr] = rng.uniform(0.56, 0.70, size=n_fr)
                raw_theta[blk] = th

            a = calibrate_critical_modular(add_marg, rem_marg, f0_all, raw_theta, lo=0.08, hi=0.92)
            perm = rng.permutation(n)
            self.r_tot = r_tot
            self.c0 = c0
            self.log_c0 = log_c0
            self.eye_r = eye_r
            self.X_scaled = np.ascontiguousarray(X_scaled[perm], dtype=np.float64)
            self.a = np.ascontiguousarray(a[perm], dtype=np.float64)
            hasher.update(self.X_scaled.tobytes())
            hasher.update(self.a.tobytes())
            hasher.update(np.array([c0], dtype='<f8').tobytes())

        elif self.family == 'smooth_concave':
            k_req = int(spec.get('n_blocks', 16))
            K = 2 * (min(k_req, max(8, n // 10)) // 2)
            span = float(spec.get('scale_span', 25.0))
            gam_sharp = float(spec.get('gamma_sharp', 0.18))
            frust = float(spec.get('frust_frac', 0.25))

            blocks = _make_blocks(n, K)
            scales = np.repeat(np.geomspace(14.0, 14.0 / span, K // 2), 2)
            rows, betas, gammas = [], [], []
            for k in range(K):
                blk = blocks[k]
                sc = scales[k]
                for _ in range(3):
                    w = rng.uniform(0.004, 0.018, size=n)
                    w[blk] += rng.uniform(1.5, 3.2, size=len(blk))
                    rows.append(w)
                    if k % 2 == 0:
                        betas.append(float(rng.uniform(1.0, 1.8) * sc))
                        gammas.append(float(rng.uniform(max(0.10, gam_sharp - 0.04), gam_sharp + 0.04)))
                    else:
                        betas.append(float(rng.uniform(0.45, 0.85) * sc))
                        gammas.append(float(rng.uniform(0.75, 0.86)))

            for j in range(K):
                b1, b2 = blocks[j], blocks[(j + 1) % K]
                w = rng.uniform(0.004, 0.015, size=n)
                w[b1] += rng.uniform(0.4, 0.9, size=len(b1))
                w[b2] += rng.uniform(0.4, 0.9, size=len(b2))
                rows.append(w)
                betas.append(float(0.32 * math.sqrt(scales[j] * scales[(j + 1) % K])))
                gammas.append(float(rng.uniform(0.28, 0.44)))

            W_grp = np.vstack(rows)
            beta_arr = np.asarray(betas, dtype=np.float64)
            gam_arr = np.asarray(gammas, dtype=np.float64)
            tot_w = W_grp.sum(axis=1)
            f0_all = float(np.sum(beta_arr * (np.power(1.0 + tot_w, gam_arr) - 1.0)))

            add_marg = np.zeros(n, dtype=np.float64)
            rem_marg = np.zeros(n, dtype=np.float64)
            for i in range(n):
                wi = W_grp[:, i]
                add_marg[i] = float(np.sum(beta_arr * (np.power(1.0 + wi, gam_arr) - 1.0)))
                rem_marg[i] = float(np.sum(
                    beta_arr * (np.power(1.0 + tot_w, gam_arr) - np.power(1.0 + tot_w - wi, gam_arr))
                ))

            raw_theta = np.empty(n, dtype=np.float64)
            for k in range(K):
                blk = blocks[k]
                m = len(blk)
                n_fr = max(2, int(round(frust * m)))
                if k % 2 == 0:
                    th = rng.uniform(0.46, 0.60, size=m)
                    fr = rng.choice(m, size=n_fr, replace=False)
                    th[fr] = rng.uniform(0.24, 0.34, size=n_fr)
                else:
                    th = rng.uniform(0.28, 0.42, size=m)
                    fr = rng.choice(m, size=n_fr, replace=False)
                    th[fr] = rng.uniform(0.56, 0.72, size=n_fr)
                raw_theta[blk] = th

            a = calibrate_critical_modular(add_marg, rem_marg, f0_all, raw_theta, lo=0.08, hi=0.92)
            perm = rng.permutation(n)
            self.W_grp = np.ascontiguousarray(W_grp[:, perm], dtype=np.float64)
            self.beta_arr = np.ascontiguousarray(beta_arr, dtype=np.float64)
            self.gam_arr = np.ascontiguousarray(gam_arr, dtype=np.float64)
            self.a = np.ascontiguousarray(a[perm], dtype=np.float64)
            hasher.update(self.W_grp.tobytes())
            hasher.update(self.beta_arr.tobytes())
            hasher.update(self.gam_arr.tobytes())
            hasher.update(self.a.tobytes())

        elif self.family == 'cgjs_layered':
            l_req = int(spec.get('n_layers', 12))
            span = float(spec.get('scale_span', 22.0))
            gate_mult = float(spec.get('gate_mult', 1.0))
            frust = float(spec.get('frust_frac', 0.30))

            # More layers with heterogeneous Dirichlet sizes and geometric scale decay
            div = {10: 11.5, 12: 10.2, 14: 9.2}.get(l_req, 10.2)
            L = max(14, min(n // 6, int(round(n / div))))
            layers = _dirichlet_blocks(n, L, min_sz=6, alpha=2.0, rng=rng)
            scales = np.geomspace(10.0, 10.0 / span, L)

            targets, non_targets = [], []
            node_scale = np.empty(n, dtype=np.float64)
            for l in range(L):
                lay = layers[l]
                node_scale[lay] = scales[l]
                frac_l = float(rng.uniform(0.42, 0.58))
                k_t = max(2, min(len(lay) - 2, int(round(frac_l * len(lay)))))
                perm_l = rng.permutation(lay)
                targets.append(np.sort(perm_l[:k_t]))
                non_targets.append(np.sort(perm_l[k_t:]))

            # Independent cohesion partition across 3 broad scale bands, decoupled from target membership
            band_edges = np.linspace(0, L, 4, dtype=int)
            coh_groups = []
            coh_band_slices = []
            for b in range(3):
                g_start = len(coh_groups)
                band_nodes = np.concatenate(layers[band_edges[b]:band_edges[b + 1]])
                nb = len(band_nodes)
                gb = max(4, min(nb // 4, int(round(nb / 7.5))))
                shuf = rng.permutation(band_nodes)
                for g in _dirichlet_blocks(nb, gb, min_sz=4, alpha=1.8, rng=rng):
                    coh_groups.append(np.sort(shuf[g]))
                coh_band_slices.append((g_start, len(coh_groups)))
            G = len(coh_groups)
            node_coh = np.empty(n, dtype=np.int32)
            for g_idx, grp in enumerate(coh_groups):
                node_coh[grp] = g_idx

            sigma_w = 0.65
            gm_eff = math.sqrt(gate_mult)
            W_terms, gammas_t, betas_t = [], [], []
            D_dir = np.zeros((n, n), dtype=np.float64)

            # 1. Layer-local overlapping concave saturation terms (sharp on partial targets + weak decoy on non-targets)
            for l in range(L):
                sc_l = scales[l]
                tl, ntl = targets[l], non_targets[l]
                for _ in range(2):
                    w_r = np.zeros(n, dtype=np.float64)
                    k_sub = max(2, int(round(rng.uniform(0.65, 0.92) * len(tl))))
                    sub_t = rng.choice(tl, size=k_sub, replace=False)
                    w_r[sub_t] = np.clip(rng.lognormal(0.5, 0.45, size=len(sub_t)), 0.8, 4.2)
                    n_dist = min(len(ntl), int(rng.integers(1, max(2, min(3, len(ntl) + 1)))))
                    dist_nt = rng.choice(ntl, size=n_dist, replace=False)
                    w_r[dist_nt] = np.clip(rng.lognormal(-0.5, 0.35, size=n_dist), 0.15, 1.0)
                    W_terms.append(w_r)
                    gammas_t.append(float(rng.uniform(0.14, 0.22)))
                    betas_t.append(float(22.0 * sc_l * rng.uniform(0.8, 1.25)))

                w_nr = np.zeros(n, dtype=np.float64)
                w_nr[ntl] = np.clip(rng.lognormal(0.3, 0.4, size=len(ntl)), 0.5, 3.0)
                n_ov = min(len(tl), max(1, len(tl) // 4))
                ov_t = rng.choice(tl, size=n_ov, replace=False)
                w_nr[ov_t] = np.clip(rng.lognormal(-0.6, 0.35, size=n_ov), 0.15, 0.9)
                W_terms.append(w_nr)
                gammas_t.append(float(rng.uniform(0.75, 0.86)))
                betas_t.append(float(5.5 * sc_l * rng.uniform(0.8, 1.25)))

            # 2. Decoupled cohesion groups: sparse asymmetric directed cohesion + sharp concave saturation
            for grp in coh_groups:
                mg = len(grp)
                g_scales = node_scale[grp]
                adj = rng.random((mg, mg)) < 0.42
                np.fill_diagonal(adj, False)
                for idx in range(mg):
                    adj[idx, (idx + 1) % mg] = True
                lw = np.clip(rng.lognormal(0.0, sigma_w, size=(mg, mg)), 0.32, 3.0)
                sc_mat = np.sqrt(g_scales[:, None] * g_scales[None, :])
                norm_g = 6.0 / max(4.0, float(mg))
                sub_d = np.where(adj, lw * sc_mat * 0.36 * norm_g, 0.0)
                np.fill_diagonal(sub_d, 0.0)
                D_dir[np.ix_(grp, grp)] += sub_d

                w_c = np.zeros(n, dtype=np.float64)
                mean_sc = float(np.exp(np.mean(np.log(g_scales))))
                w_c[grp] = np.clip(rng.lognormal(0.4, 0.45, size=mg), 0.6, 3.8) * (g_scales / mean_sc) ** 0.5
                W_terms.append(w_c)
                gammas_t.append(float(rng.uniform(0.18, 0.30)))
                betas_t.append(float(11.0 * mean_sc * rng.uniform(0.8, 1.25)))

            # 3. Randomized sparse heavy-tailed asymmetric inter-layer directed gates (with mild reverse feedback)
            for l in range(L - 1):
                tl, ntl = targets[l], non_targets[l]
                t_next, nt_next = targets[l + 1], non_targets[l + 1]
                sc_next = scales[l + 1]

                for u in t_next:
                    deg_g = min(len(tl), int(rng.integers(2, 5)))
                    preds = rng.choice(tl, size=deg_g, replace=False)
                    lw = np.clip(rng.lognormal(0.0, sigma_w, size=deg_g), 0.32, 3.0)
                    D_dir[u, preds] += lw * sc_next * gm_eff * 1.50 * (3.0 / deg_g)
                    lw_b = np.clip(rng.lognormal(0.0, sigma_w, size=deg_g), 0.32, 3.0)
                    D_dir[preds, u] += lw_b * sc_next * gm_eff * 0.55 * (3.0 / deg_g)

                    if l >= 1 and rng.random() < 0.55:
                        tl_prev = targets[l - 1]
                        deg_s = min(len(tl_prev), int(rng.integers(1, 3)))
                        spreds = rng.choice(tl_prev, size=deg_s, replace=False)
                        lw_s = np.clip(rng.lognormal(0.0, sigma_w, size=deg_s), 0.32, 2.8)
                        D_dir[u, spreds] += lw_s * sc_next * gm_eff * 0.50 * (2.0 / deg_s)

                    if rng.random() < 0.35:
                        v_d = int(rng.choice(ntl))
                        lw_d = float(np.clip(rng.lognormal(0.0, sigma_w), 0.32, 2.6))
                        D_dir[u, v_d] += lw_d * sc_next * gm_eff * 0.14

                for v in ntl:
                    deg_g = min(len(nt_next), int(rng.integers(2, 5)))
                    succs = rng.choice(nt_next, size=deg_g, replace=False)
                    lw = np.clip(rng.lognormal(0.0, sigma_w, size=deg_g), 0.32, 3.0)
                    D_dir[v, succs] += lw * sc_next * gm_eff * 1.50 * (3.0 / deg_g)
                    lw_b = np.clip(rng.lognormal(0.0, sigma_w, size=deg_g), 0.32, 3.0)
                    D_dir[succs, v] += lw_b * sc_next * gm_eff * 0.55 * (3.0 / deg_g)

                    if l + 2 < L and rng.random() < 0.55:
                        nt_skip = non_targets[l + 2]
                        deg_s = min(len(nt_skip), int(rng.integers(1, 3)))
                        ssuccs = rng.choice(nt_skip, size=deg_s, replace=False)
                        lw_s = np.clip(rng.lognormal(0.0, sigma_w, size=deg_s), 0.32, 2.8)
                        D_dir[v, ssuccs] += lw_s * scales[l + 2] * gm_eff * 0.50 * (2.0 / deg_s)

                    if rng.random() < 0.35:
                        u_d = int(rng.choice(t_next))
                        lw_d = float(np.clip(rng.lognormal(0.0, sigma_w), 0.32, 2.6))
                        D_dir[v, u_d] += lw_d * sc_next * gm_eff * 0.14

                w_gc = np.zeros(n, dtype=np.float64)
                k1 = max(1, min(len(tl), int(round(0.65 * len(tl)))))
                k2 = max(1, min(len(t_next), int(round(0.65 * len(t_next)))))
                p1 = rng.choice(tl, size=k1, replace=False)
                p2 = rng.choice(t_next, size=k2, replace=False)
                w_gc[p1] = np.clip(rng.lognormal(0.45, 0.4, size=k1), 0.7, 3.8)
                w_gc[p2] = np.clip(rng.lognormal(0.45, 0.4, size=k2), 0.7, 3.8)
                W_terms.append(w_gc)
                gammas_t.append(float(rng.uniform(0.14, 0.22)))
                betas_t.append(float(11.0 * sc_next * gm_eff))

            bg = rng.uniform(0.008, 0.024, size=(n, n)) * (240.0 / float(n))
            np.fill_diagonal(bg, 0.0)
            D_dir += bg

            W_mat = np.vstack(W_terms)
            gam_arr = np.asarray(gammas_t, dtype=np.float64)
            bet_arr = np.asarray(betas_t, dtype=np.float64)
            out_deg = D_dir.sum(axis=1)
            in_deg = D_dir.sum(axis=0)
            tot_w = W_mat.sum(axis=1)
            f0_all = float(np.sum(bet_arr * (np.power(1.0 + tot_w, gam_arr) - 1.0)))

            add_marg = np.zeros(n, dtype=np.float64)
            rem_marg = np.zeros(n, dtype=np.float64)
            for i in range(n):
                wi = W_mat[:, i]
                add_marg[i] = out_deg[i] + float(np.sum(bet_arr * (np.power(1.0 + wi, gam_arr) - 1.0)))
                rem_marg[i] = -in_deg[i] + float(np.sum(
                    bet_arr * (np.power(1.0 + tot_w, gam_arr) - np.power(1.0 + tot_w - wi, gam_arr))
                ))

            coh_bias = rng.uniform(-0.10, 0.10, size=G)
            for g_start, g_end in coh_band_slices:
                coh_bias[g_start:g_end] -= float(np.mean(coh_bias[g_start:g_end]))
            raw_theta = np.empty(n, dtype=np.float64)
            for l in range(L):
                tl, ntl = targets[l], non_targets[l]
                n_fr_t = max(1, min(len(tl) - 1, int(round(frust * len(tl)))))
                th_t = rng.uniform(0.64, 0.78, size=len(tl)) + coh_bias[node_coh[tl]]
                fr_scores_t = -coh_bias[node_coh[tl]] + rng.normal(0.0, 0.05, size=len(tl))
                fr_t = np.argsort(-fr_scores_t)[:n_fr_t]
                th_t[fr_t] = rng.uniform(0.20, 0.32, size=n_fr_t)
                raw_theta[tl] = np.clip(th_t, 0.08, 0.92)

                n_fr_nt = max(1, min(len(ntl) - 1, int(round(frust * len(ntl)))))
                th_nt = rng.uniform(0.20, 0.34, size=len(ntl)) + coh_bias[node_coh[ntl]]
                fr_scores_nt = coh_bias[node_coh[ntl]] + rng.normal(0.0, 0.05, size=len(ntl))
                fr_nt = np.argsort(-fr_scores_nt)[:n_fr_nt]
                th_nt[fr_nt] = rng.uniform(0.60, 0.74, size=n_fr_nt)
                raw_theta[ntl] = np.clip(th_nt, 0.08, 0.92)

            a = calibrate_critical_modular(add_marg, rem_marg, f0_all, raw_theta, lo=0.08, hi=0.92)
            perm = rng.permutation(n)
            self.W_mat = np.ascontiguousarray(W_mat[:, perm], dtype=np.float64)
            self.bet_arr = np.ascontiguousarray(bet_arr, dtype=np.float64)
            self.gam_arr = np.ascontiguousarray(gam_arr, dtype=np.float64)
            self.D_dir = np.ascontiguousarray(D_dir[np.ix_(perm, perm)], dtype=np.float64)
            self.D_sym = np.ascontiguousarray(self.D_dir + self.D_dir.T, dtype=np.float64)
            self.out_deg = self.D_dir.sum(axis=1)
            self.a = np.ascontiguousarray(a[perm], dtype=np.float64)
            hasher.update(self.W_mat.tobytes())
            hasher.update(self.bet_arr.tobytes())
            hasher.update(self.gam_arr.tobytes())
            hasher.update(self.D_dir.tobytes())
            hasher.update(self.a.tobytes())

        else:
            raise ValueError(f'unknown family {self.family!r}')

        self.instance_sha256 = hasher.hexdigest()

    def eval_mask(self, mask: np.ndarray) -> float:
        m = np.asarray(mask, dtype=np.bool_)
        if m.shape != (self.n,):
            raise ValueError(f'expected mask shape ({self.n},), got {m.shape}')
        if self.family == 'graph_cut':
            mf = m.astype(np.float64)
            return float((self.deg + self.a) @ mf - mf @ (self.W @ mf))
        if self.family == 'hypergraph_cut':
            mf = m.astype(np.float64)
            counts = self.H_mat @ mf
            cut = (counts > 0.5) & (counts < self.e_sizes - 0.5)
            return float(self.w_arr[cut].sum() + self.a @ mf)
        if self.family == 'coverage_fl':
            mf = m.astype(np.float64)
            covered = (self.C_mat @ mf) > 0.5
            return float(self.alpha_arr[covered].sum() + self.a @ mf)
        if self.family == 'logdet_dpp':
            idx = np.flatnonzero(m)
            k_cnt = len(idx)
            if k_cnt == 0:
                return 0.0
            Xs = self.X_scaled[idx]
            L = np.linalg.cholesky(self.eye_r + Xs.T @ Xs)
            ld = 2.0 * float(np.sum(np.log(np.diag(L))))
            return float(k_cnt * self.log_c0 + ld + self.a[idx].sum())
        if self.family == 'smooth_concave':
            mf = m.astype(np.float64)
            ws = self.W_grp @ mf
            return float(np.sum(self.beta_arr * (np.power(1.0 + ws, self.gam_arr) - 1.0)) + self.a @ mf)
        if self.family == 'cgjs_layered':
            mf = m.astype(np.float64)
            ws = self.W_mat @ mf
            conc = float(np.sum(self.bet_arr * (np.power(1.0 + ws, self.gam_arr) - 1.0)))
            dcut = float(self.out_deg @ mf - mf @ (self.D_dir @ mf))
            return conc + dcut + float(self.a @ mf)
        raise ValueError(self.family)

    def eval_batch(self, masks: np.ndarray) -> np.ndarray:
        """Fast batched evaluation on a (B, n) boolean array."""
        M = np.asarray(masks, dtype=np.bool_)
        if M.ndim == 1:
            return np.array([self.eval_mask(M)], dtype=np.float64)
        B = M.shape[0]
        if B == 0:
            return np.zeros(0, dtype=np.float64)
        if B == 1:
            return np.array([self.eval_mask(M[0])], dtype=np.float64)
        if self.family == 'graph_cut':
            Mf = M.astype(np.float64)
            WM = Mf @ self.W
            return Mf @ (self.deg + self.a) - np.einsum('bi,bi->b', Mf, WM)
        if self.family == 'hypergraph_cut':
            Mf = M.astype(np.float64)
            counts = Mf @ self.H_mat.T
            cut = (counts > 0.5) & (counts < self.e_sizes[None, :] - 0.5)
            return cut @ self.w_arr + Mf @ self.a
        if self.family == 'coverage_fl':
            Mf = M.astype(np.float64)
            covered = (Mf @ self.C_mat.T) > 0.5
            return covered @ self.alpha_arr + Mf @ self.a
        if self.family == 'logdet_dpp':
            out = np.empty(B, dtype=np.float64)
            eye_r = self.eye_r
            X_sc = self.X_scaled
            log_c0 = self.log_c0
            a = self.a
            for b in range(B):
                idx = np.flatnonzero(M[b])
                k_cnt = len(idx)
                if k_cnt == 0:
                    out[b] = 0.0
                else:
                    Xs = X_sc[idx]
                    L = np.linalg.cholesky(eye_r + Xs.T @ Xs)
                    out[b] = k_cnt * log_c0 + 2.0 * float(np.sum(np.log(np.diag(L)))) + float(a[idx].sum())
            return out
        if self.family == 'smooth_concave':
            Mf = M.astype(np.float64)
            ws = Mf @ self.W_grp.T
            return np.sum(self.beta_arr[None, :] * (np.power(1.0 + ws, self.gam_arr[None, :]) - 1.0), axis=1) + Mf @ self.a
        if self.family == 'cgjs_layered':
            Mf = M.astype(np.float64)
            ws = Mf @ self.W_mat.T
            conc = np.sum(self.bet_arr[None, :] * (np.power(1.0 + ws, self.gam_arr[None, :]) - 1.0), axis=1)
            DM = Mf @ self.D_dir
            dcut = Mf @ self.out_deg - np.einsum('bi,bi->b', Mf, DM)
            return conc + dcut + Mf @ self.a
        raise ValueError(self.family)


# ---------------------------------------------------------------------------
# Offline exact optimum certification (deferred SciPy max-flow + QR MNP)
# ---------------------------------------------------------------------------

def _exact_st_mincut(
    cap_scale: float,
    n_nodes: int,
    s: int,
    t: int,
    edges_u: list[int],
    edges_v: list[int],
    edges_w: list[float],
) -> tuple[float, np.ndarray]:
    # Deferred SciPy import: never loaded unless offline certification runs!
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    w_int = np.rint(np.asarray(edges_w, dtype=np.float64) * cap_scale).astype(np.int64)
    pos = w_int > 0
    u = np.asarray(edges_u, dtype=np.int32)[pos]
    v = np.asarray(edges_v, dtype=np.int32)[pos]
    w_int = w_int[pos]
    mat = csr_matrix((w_int, (u, v)), shape=(n_nodes, n_nodes), dtype=np.int64)
    res = maximum_flow(mat, s, t)
    residual = (mat - res.flow).tocsr()
    visited = np.zeros(n_nodes, dtype=np.bool_)
    visited[s] = True
    queue = [s]
    head = 0
    indptr, indices, data = residual.indptr, residual.indices, residual.data
    while head < len(queue):
        cur = queue[head]
        head += 1
        for p in range(indptr[cur], indptr[cur + 1]):
            if data[p] > 0:
                nxt = int(indices[p])
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
    return float(res.flow_value) / cap_scale, visited


def _wolfe_min_norm_affine(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = S.shape[1]
    if m == 1:
        return S[:, 0].copy(), np.array([1.0], dtype=np.float64)
    Q, R = np.linalg.qr(S, mode='reduced')
    ones = np.ones(m, dtype=np.float64)
    diag = np.abs(np.diag(R))
    if diag.min() > 1e-12 * max(1.0, float(diag.max())):
        z = np.linalg.solve(R.T, ones)
        sol = np.linalg.solve(R, z)
    else:
        _, sv, Vt = np.linalg.svd(S, full_matrices=False)
        thresh = 1e-12 * max(1.0, float(sv[0]))
        inv_sv2 = np.where(sv > thresh, 1.0 / (sv * sv), 0.0)
        sol = Vt.T @ (inv_sv2 * (Vt @ ones))
    denom = float(ones @ sol)
    alpha = np.full(m, 1.0 / m) if abs(denom) < 1e-15 else (sol / denom)
    return S @ alpha, alpha


def _fujishige_wolfe_mnp_certify(
    oracle: SFMOracle,
    fast_greedy_fn: Callable[[np.ndarray], tuple[np.ndarray, float, np.ndarray]],
    max_iters: int = 3000,
    tol: float = 1e-8,
    seed: int = 0,
) -> tuple[float, np.ndarray, float, int]:
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = float(oracle.eval_mask(np.zeros(n, dtype=np.bool_)))
    f_all = float(oracle.eval_mask(np.ones(n, dtype=np.bool_)))
    best_val = min(f_empty, f_all)
    best_mask = np.zeros(n, dtype=np.bool_) if f_empty <= f_all else np.ones(n, dtype=np.bool_)

    b0, pv, pm = fast_greedy_fn(rng.permutation(n))
    if pv < best_val:
        best_val, best_mask = pv, pm.copy()

    S = b0[:, None].copy()
    w = np.array([1.0], dtype=np.float64)
    x = b0.copy()
    best_dual = f_empty + float(np.sum(np.minimum(x, 0.0)))
    gap = best_val - best_dual

    for it in range(1, max_iters + 1):
        if gap <= tol * max(1.0, abs(best_val)):
            break

        order = np.argsort(x, kind='mergesort')
        q, pv, pm = fast_greedy_fn(order)
        if pv < best_val:
            best_val, best_mask = pv, pm.copy()

        for cand_mask in (x < 0.0, x <= 1e-12):
            nv = float(oracle.eval_mask(cand_mask))
            if nv < best_val:
                best_val, best_mask = nv, cand_mask.copy()

        xx = float(x @ x)
        xq = float(x @ q)
        if xx - xq <= 1e-13 * max(1.0, xx):
            dual = f_empty + float(np.sum(np.minimum(x, 0.0)))
            best_dual = max(best_dual, dual)
            gap = best_val - best_dual
            break

        S = np.column_stack([S, q])
        w = np.append(w, 0.0)
        for _minor in range(max(30, 2 * S.shape[1])):
            y, alpha = _wolfe_min_norm_affine(S)
            if np.all(alpha > 1e-13):
                x = y
                w = alpha / np.sum(alpha)
                break
            neg = alpha <= 1e-13
            denom = w[neg] - alpha[neg]
            valid = denom > 1e-15
            if not np.any(valid):
                w = np.maximum(alpha, 0.0)
                w /= max(1e-15, float(np.sum(w)))
                x = S @ w
                break
            theta = max(0.0, min(1.0, float(np.min(w[neg][valid] / denom[valid]))))
            w = w + theta * (alpha - w)
            keep = w > 1e-13
            if not np.any(keep):
                keep[int(np.argmax(w))] = True
            S = S[:, keep]
            w = w[keep]
            w /= float(np.sum(w))
            x = S @ w

        dual = f_empty + float(np.sum(np.minimum(x, 0.0)))
        if dual > best_dual:
            best_dual = dual
        gap = best_val - best_dual

    # Re-evaluate primal optimum directly via exact oracle
    best_val = float(oracle.eval_mask(best_mask))
    gap = max(0.0, best_val - best_dual)
    return best_val, best_mask, gap, it


def check_instance_health(oracle: SFMOracle, n_submod_tests: int = 120) -> dict:
    """Verify f(empty)==0, f(V)==0, elim_count==0, and random-pair submodularity viol <= 1e-8."""
    n = oracle.n
    rng = np.random.default_rng(oracle.seed + 99991)
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    f_empty = float(oracle.eval_mask(z))
    f_all = float(oracle.eval_mask(o))

    # Batched singletons and co-singletons
    sing = np.eye(n, dtype=np.bool_)
    cosing = ~sing
    g_add = oracle.eval_batch(sing) - f_empty
    g_rem = f_all - oracle.eval_batch(cosing)
    elim_count = int(np.sum((g_add <= 1e-10) | (g_rem >= -1e-10)))
    min_add = float(np.min(g_add))
    max_rem = float(np.max(g_rem))

    ps = rng.uniform(0.1, 0.9, size=n_submod_tests)
    A = rng.random((n_submod_tests, n)) < ps[:, None]
    B = rng.random((n_submod_tests, n)) < ps[:, None]
    viols = oracle.eval_batch(A | B) + oracle.eval_batch(A & B) - oracle.eval_batch(A) - oracle.eval_batch(B)
    max_viol = float(max(0.0, np.max(viols)))

    return {
        'f_empty': f_empty,
        'f_all': f_all,
        'elim_count': elim_count,
        'min_add_marg': min_add,
        'max_rem_marg': max_rem,
        'max_submod_viol': max_viol,
    }


def certify_instance(oracle: SFMOracle) -> dict:
    """Compute and dual-certify exact global optimum f* and health metrics for any SFMOracle."""
    n = oracle.n
    health = check_instance_health(oracle)
    assert abs(health['f_empty']) <= 1e-11, f'nonzero f(empty)={health["f_empty"]}'
    assert abs(health['f_all']) <= 1e-9, f'nonzero f(V)={health["f_all"]}'
    assert health['elim_count'] == 0, (
        f'elim_count={health["elim_count"]}/{n} (min_add={health["min_add_marg"]:.3e}, max_rem={health["max_rem_marg"]:.3e})'
    )
    assert health['max_submod_viol'] <= 1e-8, f'submodularity violation {health["max_submod_viol"]:.3e}'

    if oracle.family == 'graph_cut':
        s_node, t_node = n, n + 1
        eu, ev, ew = [], [], []
        iu, iv = np.nonzero(oracle.W > 0)
        eu.extend(iu.tolist()); ev.extend(iv.tolist()); ew.extend(oracle.W[iu, iv].tolist())
        const_shift = 0.0
        for i in range(n):
            ai = float(oracle.a[i])
            if ai < 0.0:
                eu.append(s_node); ev.append(i); ew.append(-ai)
                const_shift += ai
            elif ai > 0.0:
                eu.append(i); ev.append(t_node); ew.append(ai)
        flow_val, side = _exact_st_mincut(oracle._cap_scale, n + 2, s_node, t_node, eu, ev, ew)
        s_star = side[:n].copy()
        f_star = float(oracle.eval_mask(s_star))
        dual_val = flow_val + const_shift
        dual_gap = max(0.0, abs(f_star - dual_val))
        mnp_iters = 0

    elif oracle.family == 'hypergraph_cut':
        m = oracle.H_mat.shape[0]
        s_node, t_node = n + 2 * m, n + 2 * m + 1
        big_m = float(oracle.w_arr.sum() + np.abs(oracle.a).sum() + 100.0)
        eu, ev, ew = [], [], []
        for idx in range(m):
            ue, ve = n + idx, n + m + idx
            eu.append(ue); ev.append(ve); ew.append(float(oracle.w_arr[idx]))
            members = np.flatnonzero(oracle.H_mat[idx] > 0.5)
            for x in members.tolist():
                eu.append(x); ev.append(ue); ew.append(big_m)
                eu.append(ve); ev.append(x); ew.append(big_m)
        const_shift = 0.0
        for i in range(n):
            ai = float(oracle.a[i])
            if ai < 0.0:
                eu.append(s_node); ev.append(i); ew.append(-ai)
                const_shift += ai
            elif ai > 0.0:
                eu.append(i); ev.append(t_node); ew.append(ai)
        flow_val, side = _exact_st_mincut(oracle._cap_scale, n + 2 * m + 2, s_node, t_node, eu, ev, ew)
        s_star = side[:n].copy()
        f_star = float(oracle.eval_mask(s_star))
        dual_val = flow_val + const_shift
        dual_gap = max(0.0, abs(f_star - dual_val))
        mnp_iters = 0

    elif oracle.family == 'coverage_fl':
        m = oracle.C_mat.shape[0]
        s_node, t_node = n + m, n + m + 1
        big_m = float(oracle.alpha_arr.sum() + np.abs(oracle.a).sum() + 100.0)
        eu, ev, ew = [], [], []
        const_shift = 0.0
        for i in range(n):
            ai = float(oracle.a[i])
            assert ai < 0.0, f'coverage_fl expected a[i] < 0, got {ai}'
            eu.append(s_node); ev.append(i); ew.append(-ai)
            const_shift += ai
        js, is_ = np.nonzero(oracle.C_mat > 0.5)
        for j, i in zip(js.tolist(), is_.tolist()):
            eu.append(i); ev.append(n + j); ew.append(big_m)
        for j in range(m):
            eu.append(n + j); ev.append(t_node); ew.append(float(oracle.alpha_arr[j]))
        flow_val, side = _exact_st_mincut(oracle._cap_scale, n + m + 2, s_node, t_node, eu, ev, ew)
        s_star = side[:n].copy()
        f_star = float(oracle.eval_mask(s_star))
        dual_val = flow_val + const_shift
        dual_gap = max(0.0, abs(f_star - dual_val))
        mnp_iters = 0

    elif oracle.family == 'logdet_dpp':
        r_tot = oracle.r_tot
        X_pub = oracle.X_scaled
        a_pub = oracle.a
        log_c0 = oracle.log_c0

        def fast_logdet_greedy(order: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
            A = np.eye(r_tot, dtype=np.float64)
            b = np.empty(n, dtype=np.float64)
            mask = np.zeros(n, dtype=np.bool_)
            cur = 0.0
            best_v = 0.0
            best_m = mask.copy()
            for step, idx in enumerate(order):
                v = X_pub[idx]
                u = A @ v
                d = 1.0 + float(np.dot(v, u))
                marg = log_c0 + math.log(max(d, 1e-15)) + float(a_pub[idx])
                A -= np.outer(u, u) / d
                if (step & 63) == 63:
                    A = 0.5 * (A + A.T)
                b[idx] = marg
                cur += marg
                mask[idx] = True
                if cur < best_v:
                    best_v = cur
                    best_m = mask.copy()
            return b, best_v, best_m

        f_star, s_star, dual_gap, mnp_iters = _fujishige_wolfe_mnp_certify(
            oracle, fast_logdet_greedy, max_iters=3000, tol=1e-8, seed=oracle.seed + 17
        )

    elif oracle.family == 'smooth_concave':
        W_pub = oracle.W_grp
        beta_arr = oracle.beta_arr
        gam_arr = oracle.gam_arr
        a_pub = oracle.a

        def fast_concave_greedy(order: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
            ws = np.zeros(W_pub.shape[0], dtype=np.float64)
            b = np.empty(n, dtype=np.float64)
            mask = np.zeros(n, dtype=np.bool_)
            prev = 0.0
            best_v = 0.0
            best_m = mask.copy()
            a_sum = 0.0
            for idx in order:
                ws += W_pub[:, idx]
                a_sum += float(a_pub[idx])
                cur = float(np.sum(beta_arr * (np.power(1.0 + ws, gam_arr) - 1.0)) + a_sum)
                b[idx] = cur - prev
                prev = cur
                mask[idx] = True
                if cur < best_v:
                    best_v = cur
                    best_m = mask.copy()
            return b, best_v, best_m

        f_star, s_star, dual_gap, mnp_iters = _fujishige_wolfe_mnp_certify(
            oracle, fast_concave_greedy, max_iters=3000, tol=1e-8, seed=oracle.seed + 29
        )

    elif oracle.family == 'cgjs_layered':
        W_pub = oracle.W_mat
        bet_arr = oracle.bet_arr
        gam_arr = oracle.gam_arr
        D_sym = oracle.D_sym
        out_pub = oracle.out_deg
        a_pub = oracle.a

        def fast_cgjs_greedy(order: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
            ws = np.zeros(W_pub.shape[0], dtype=np.float64)
            b = np.empty(n, dtype=np.float64)
            mask = np.zeros(n, dtype=np.bool_)
            prev = 0.0
            best_v = 0.0
            best_m = mask.copy()
            dcut = 0.0
            a_sum = 0.0
            in_s_sum = np.zeros(n, dtype=np.float64)
            for idx in order:
                ws += W_pub[:, idx]
                dcut += float(out_pub[idx] - in_s_sum[idx])
                in_s_sum += D_sym[:, idx]
                a_sum += float(a_pub[idx])
                cur = float(np.sum(bet_arr * (np.power(1.0 + ws, gam_arr) - 1.0)) + dcut + a_sum)
                b[idx] = cur - prev
                prev = cur
                mask[idx] = True
                if cur < best_v:
                    best_v = cur
                    best_m = mask.copy()
            return b, best_v, best_m

        f_star, s_star, dual_gap, mnp_iters = _fujishige_wolfe_mnp_certify(
            oracle, fast_cgjs_greedy, max_iters=5000, tol=1e-8, seed=oracle.seed + 41
        )
    else:
        raise ValueError(oracle.family)

    frac = float(s_star.mean())
    assert f_star < -0.5, f'{oracle.family} seed={oracle.seed}: degenerate f_star={f_star}'
    assert dual_gap <= 1e-6 * abs(f_star), (
        f'{oracle.family} seed={oracle.seed}: dual_gap={dual_gap:.3e} > 1e-6*|f*| ({1e-6*abs(f_star):.3e}), it={mnp_iters}'
    )
    assert 0.15 <= frac <= 0.85, f'{oracle.family} seed={oracle.seed}: extreme |S*|/n={frac:.3f}'

    return {
        'f_star': float(f_star),
        'opt_frac': round(frac, 4),
        'opt_size': int(np.sum(s_star)),
        'dual_gap': float(dual_gap),
        'rel_dual_gap': float(dual_gap / abs(f_star)),
        'mnp_iters': int(mnp_iters),
        **health,
    }


# ---------------------------------------------------------------------------
# Scoring functions (zero SciPy dependency; cleanly importable in nexus/.venv)
# ---------------------------------------------------------------------------

def smoothed_log_error(f_hat: float, f_star: float, tau: float = TAU, f_base: float = 0.0) -> float:
    """Smoothed-log normalized suboptimality error in [0, 1] (0 at exact f*, 1 at f_base or failure)."""
    if not (math.isfinite(f_hat) and math.isfinite(f_star) and math.isfinite(f_base)):
        return ERROR_CAP
    denom = f_base - f_star
    if denom <= 1e-12:
        return ERROR_CAP
    g = max(0.0, (f_hat - f_star) / denom)
    g_c = min(g, 1.0)
    return math.log10(1.0 + g_c / tau) / math.log10(1.0 + 1.0 / tau)


def aggregate(rows: list[dict]) -> dict:
    """Equal-weight mean over families of equal-weight mean over regimes of per-instance smoothed_log_error."""
    by_fam_reg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get('ok'):
            raw_v = r.get('smoothed_log_error', r.get('error', ERROR_CAP))
            val = float(raw_v) if math.isfinite(float(raw_v)) else ERROR_CAP
        else:
            val = ERROR_CAP
        by_fam_reg[r['family']][r['regime']].append(val)
    families = {}
    for fam in sorted(by_fam_reg):
        regs = {reg: float(np.mean(vals)) for reg, vals in sorted(by_fam_reg[fam].items())}
        families[fam] = {
            'mean_smoothed_log_error': float(np.mean(list(regs.values()))),
            'regimes': regs,
        }
    overall = float(np.mean([v['mean_smoothed_log_error'] for v in families.values()])) if families else ERROR_CAP
    return {'raw_error': overall, 'families': families}


def score_100(raw: float, weak: float, strong: float) -> float:
    """FrontierAM 0-100 mapping: weak U -> 0, strong W -> 50, exact f* (0) -> 100."""
    if not (math.isfinite(raw) and math.isfinite(weak) and math.isfinite(strong)) or not (0.0 < strong < weak):
        return 0.0
    if raw >= weak:
        return 0.0
    if raw >= strong:
        return 50.0 * (weak - raw) / (weak - strong)
    return max(0.0, min(100.0, 100.0 - 50.0 * raw / strong))
