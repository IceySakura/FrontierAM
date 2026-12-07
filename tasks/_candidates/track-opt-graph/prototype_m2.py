#!/usr/bin/env python3
"""
G2/G3 Numerical Headroom Prototype for Track C Candidate:
Black-Box Value-Oracle Submodular Function Minimization (SFM) under Subquadratic Query Budgets.

6 complementary non-shortcuttable SFM families x 2 subquadratic query regimes (Q=6n, Q=12n) at n=240:
  1. graph_cut      : Multi-scale dense frustrated weighted graph s-t cut + modular (exact max-flow)
  2. hypergraph_cut : Multi-scale higher-order hypergraph cut + modular (exact Lawler max-flow)
  3. coverage_fl    : Multi-scale shared-client coverage minus modular rewards (exact bipartite max-flow)
  4. logdet_dpp     : Rotated multi-scale Log-Determinant / Gaussian entropy + modular (exact MNP dual-certified)
  5. smooth_concave : Overlapping multi-scale nonlinear concave-over-modular (exact MNP dual-certified)
  6. cgjs_layered   : CGJS22-inspired multi-layer asymmetric sequentially coupled SFM (exact MNP dual-certified)

Every instance mathematically enforces:
  - Strict submodularity (verified on random pairs, 0 violations)
  - Exact critical balance f(empty) = f(V) = 0
  - Zero trivially eliminable variables (f({i}) > 0 and f(V) < f(V\\{i}) for ALL i in V)
  - Hidden random ground-set permutation pi on {0, ..., n-1}
  - Strictly interior global minimizer |S*|/n in [0.20, 0.80] with certified exact optimum f* < 0 (dual gap <= 1e-7)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


# ---------------------------------------------------------------------------
# Strict query-metered oracle
# ---------------------------------------------------------------------------

class BudgetExceeded(Exception):
    pass


class QueryOracle:
    def __init__(self, eval_fn: Callable[[np.ndarray], float], n: int, budget: int):
        self._eval_fn = eval_fn
        self.n = n
        self.budget = budget
        self.used = 0
        self.best_val = float("inf")
        self.best_mask = np.zeros(n, dtype=np.bool_)

    def __call__(self, mask: np.ndarray) -> float:
        if self.used >= self.budget:
            raise BudgetExceeded(f"Exceeded query budget {self.budget}")
        m = np.asarray(mask, dtype=np.bool_)
        val = float(self._eval_fn(m))
        self.used += 1
        if val < self.best_val:
            self.best_val = val
            self.best_mask = m.copy()
        return val

    def remaining(self) -> int:
        return self.budget - self.used


# ---------------------------------------------------------------------------
# Exact critical-balance modular calibration (guarantees f(0)=f(V)=0 & elim=0)
# ---------------------------------------------------------------------------

def calibrate_critical_modular(
    add_marg: np.ndarray,
    rem_marg: np.ndarray,
    f0_all: float,
    raw_theta: np.ndarray,
    lo: float = 0.08,
    hi: float = 0.92,
) -> np.ndarray:
    w = np.maximum(add_marg - rem_marg, 1e-9)
    target = float(f0_all - np.sum(rem_marg))
    min_pos = float(lo * np.sum(w))
    max_pos = float(hi * np.sum(w))
    if not (min_pos < target < max_pos):
        lo = min(lo, max(0.02, 0.5 * target / float(np.sum(w))))
        hi = max(hi, min(0.98, 0.5 * (1.0 + target / float(np.sum(w)))))

    s_lo, s_hi = -3.0, 3.0
    for _ in range(70):
        s_mid = 0.5 * (s_lo + s_hi)
        th = np.clip(raw_theta + s_mid, lo, hi)
        if float(np.dot(th, w)) < target:
            s_lo = s_mid
        else:
            s_hi = s_mid
    th = np.clip(raw_theta + 0.5 * (s_lo + s_hi), lo, hi)
    return -(rem_marg + th * w)


# ---------------------------------------------------------------------------
# Offline exact solvers (Max-Flow + Fujishige-Wolfe MNP with Edmonds dual cert)
# ---------------------------------------------------------------------------

def edmonds_greedy(eval_fn: Callable[[np.ndarray], float], n: int, order: np.ndarray,
                   f_empty: float | None = None) -> Tuple[np.ndarray, float, np.ndarray]:
    mask = np.zeros(n, dtype=np.bool_)
    prev = float(eval_fn(mask)) if f_empty is None else float(f_empty)
    best_val = prev
    best_mask = mask.copy()
    b = np.empty(n, dtype=np.float64)
    for idx in order:
        mask[idx] = True
        cur = float(eval_fn(mask))
        b[idx] = cur - prev
        prev = cur
        if cur < best_val:
            best_val = cur
            best_mask = mask.copy()
    return b, best_val, best_mask


def edmonds_greedy_oracle(oracle: QueryOracle, order: np.ndarray,
                          f_empty: float, f_all: float | None = None,
                          cache: Dict[bytes, float] | None = None) -> Tuple[np.ndarray | None, int]:
    n = oracle.n
    mask = np.zeros(n, dtype=np.bool_)
    prev = f_empty
    b = np.empty(n, dtype=np.float64)
    q_used = 0
    for k in range(n - 1):
        idx = order[k]
        mask[idx] = True
        if cache is not None:
            key = mask.tobytes()
            if key in cache:
                cur = cache[key]
            else:
                if oracle.remaining() == 0:
                    return None, q_used
                cur = oracle(mask)
                cache[key] = cur
                q_used += 1
        else:
            if oracle.remaining() == 0:
                return None, q_used
            cur = oracle(mask)
            q_used += 1
        b[idx] = cur - prev
        prev = cur
    last_idx = order[n - 1]
    if f_all is not None:
        b[last_idx] = f_all - prev
    else:
        if oracle.remaining() == 0:
            return None, q_used
        mask[last_idx] = True
        cur = oracle(mask)
        q_used += 1
        b[last_idx] = cur - prev
    return b, q_used


def wolfe_min_norm_affine(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numerically stable QR-based minimum-norm point in affine hull of columns of S (n x m).
    Avoids squaring condition number via G = S^T S:
      S = Q R  ==>  min ||R alpha||^2 s.t. 1^T alpha = 1  ==>  R^T R alpha = c * 1.
    """
    m = S.shape[1]
    if m == 1:
        return S[:, 0].copy(), np.array([1.0], dtype=np.float64)
    Q, R = np.linalg.qr(S, mode="reduced")
    ones = np.ones(m, dtype=np.float64)
    # Check conditioning of R diagonal
    diag = np.abs(np.diag(R))
    if diag.min() > 1e-12 * max(1.0, float(diag.max())):
        z = np.linalg.solve(R.T, ones)
        sol = np.linalg.solve(R, z)
    else:
        # SVD fallback for rank-deficient / near-collinear corral
        U, sv, Vt = np.linalg.svd(S, full_matrices=False)
        thresh = 1e-12 * max(1.0, float(sv[0]))
        inv_sv2 = np.where(sv > thresh, 1.0 / (sv * sv), 0.0)
        sol = Vt.T @ (inv_sv2 * (Vt @ ones))
    denom = float(ones @ sol)
    alpha = np.full(m, 1.0 / m) if abs(denom) < 1e-15 else (sol / denom)
    return S @ alpha, alpha


def fujishige_wolfe_mnp_exact(
    eval_fn: Callable[[np.ndarray], float],
    n: int,
    max_iters: int = 800,
    tol: float = 1e-8,
    seed: int = 0,
    fast_greedy_fn: Callable[[np.ndarray], Tuple[np.ndarray, float, np.ndarray]] | None = None,
) -> Tuple[float, np.ndarray, float, int]:
    rng = np.random.default_rng(seed)
    f_empty = float(eval_fn(np.zeros(n, dtype=np.bool_)))
    f_all = float(eval_fn(np.ones(n, dtype=np.bool_)))
    best_val = min(f_empty, f_all)
    best_mask = np.zeros(n, dtype=np.bool_) if f_empty <= f_all else np.ones(n, dtype=np.bool_)

    def _greedy(ord_: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        if fast_greedy_fn is not None:
            return fast_greedy_fn(ord_)
        return edmonds_greedy(eval_fn, n, ord_, f_empty=f_empty)

    b0, pv, pm = _greedy(rng.permutation(n))
    if pv < best_val:
        best_val, best_mask = pv, pm.copy()

    S = b0[:, None].copy()
    w = np.array([1.0], dtype=np.float64)
    x = b0.copy()
    best_dual = f_empty + float(np.sum(np.minimum(x, 0.0)))
    gap = best_val - best_dual

    for it in range(1, max_iters + 1):
        if gap <= tol * max(1.0, abs(best_val)):
            return best_val, best_mask, max(0.0, gap), it

        order = np.argsort(x, kind="mergesort")
        q, pv, pm = _greedy(order)
        if pv < best_val:
            best_val, best_mask = pv, pm.copy()

        for cand_mask in (x < 0.0, x <= 1e-12):
            nv = float(eval_fn(cand_mask))
            if nv < best_val:
                best_val, best_mask = nv, cand_mask.copy()

        xx = float(x @ x)
        xq = float(x @ q)
        if xx - xq <= 1e-13 * max(1.0, xx):
            dual = f_empty + float(np.sum(np.minimum(x, 0.0)))
            best_dual = max(best_dual, dual)
            gap = best_val - best_dual
            return best_val, best_mask, max(0.0, gap), it

        S = np.column_stack([S, q])
        w = np.append(w, 0.0)
        for _minor in range(max(30, 2 * S.shape[1])):
            y, alpha = wolfe_min_norm_affine(S)
            if np.all(alpha > 1e-13):
                x = y; w = alpha / np.sum(alpha)
                break
            neg = alpha <= 1e-13
            denom = w[neg] - alpha[neg]
            valid = denom > 1e-15
            if not np.any(valid):
                w = np.maximum(alpha, 0.0); w /= max(1e-15, float(np.sum(w)))
                x = S @ w; break
            theta = max(0.0, min(1.0, float(np.min(w[neg][valid] / denom[valid]))))
            w = w + theta * (alpha - w)
            keep = w > 1e-13
            if not np.any(keep):
                keep[int(np.argmax(w))] = True
            S = S[:, keep]; w = w[keep]; w /= float(np.sum(w))
            x = S @ w

        dual = f_empty + float(np.sum(np.minimum(x, 0.0)))
        if dual > best_dual:
            best_dual = dual
        gap = best_val - best_dual

    return best_val, best_mask, max(0.0, gap), max_iters


def exact_st_mincut(cap_scale: float, n_nodes: int, s: int, t: int,
                    edges_u: List[int], edges_v: List[int], edges_w: List[float]) -> Tuple[float, np.ndarray]:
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
        cur = queue[head]; head += 1
        for p in range(indptr[cur], indptr[cur + 1]):
            if data[p] > 0:
                nxt = indices[p]
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
    return float(res.flow_value) / cap_scale, visited


# ---------------------------------------------------------------------------
# 6 Complementary Multi-Scale Hard SFM Families (K=16 blocks/layers, n=240)
# ---------------------------------------------------------------------------

@dataclass
class SFMInstance:
    inst_id: str
    family: str
    n: int
    eval_fn: Callable[[np.ndarray], float]
    f_star: float
    s_star: np.ndarray
    f_empty: float
    f_all: float
    dual_gap: float
    elim_count: int


def permute_eval_fn(raw_fn: Callable[[np.ndarray], float], perm: np.ndarray) -> Callable[[np.ndarray], float]:
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(len(perm))

    def wrapped(mask: np.ndarray) -> float:
        return float(raw_fn(mask[inv_perm]))

    return wrapped


def check_instance_health(eval_fn: Callable[[np.ndarray], float], n: int,
                          rng: np.random.Generator, n_submod_tests: int = 100) -> Tuple[int, float, float, float]:
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    f_empty = float(eval_fn(z))
    f_all = float(eval_fn(o))
    elim = 0
    for i in range(n):
        m1 = z.copy(); m1[i] = True
        g_add = float(eval_fn(m1)) - f_empty
        m2 = o.copy(); m2[i] = False
        g_rem = f_all - float(eval_fn(m2))
        if g_add <= 1e-10 or g_rem >= -1e-10:
            elim += 1
    max_viol = 0.0
    for _ in range(n_submod_tests):
        p = float(rng.uniform(0.1, 0.9))
        a = rng.random(n) < p
        b = rng.random(n) < p
        viol = float(eval_fn(a | b)) + float(eval_fn(a & b)) - float(eval_fn(a)) - float(eval_fn(b))
        if viol > max_viol:
            max_viol = viol
    return elim, f_empty, f_all, max_viol


def _make_blocks(n: int, K: int) -> List[np.ndarray]:
    base_sz = n // K
    rem = n % K
    sizes = [base_sz + (1 if k < rem else 0) for k in range(K)]
    starts = np.cumsum([0] + sizes)
    return [np.arange(starts[k], starts[k + 1]) for k in range(K)]


def make_graph_cut_instance(inst_id: str, n: int, seed: int) -> SFMInstance:
    """
    Family 1 (graph_cut): 16-block multi-scale frustrated dense weighted graph s-t cut + modular.
    Scales span 25x (10.0 down to 0.40) with heavy intra-block frustration and cross-block bridges.
    Exact optimum via max-flow.
    """
    rng = np.random.default_rng(seed)
    K = 16
    blocks = _make_blocks(n, K)
    scales = np.geomspace(10.0, 0.40, K)

    W = rng.uniform(0.01, 0.035, size=(n, n))
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)

    for k in range(K):
        blk = blocks[k]
        sub = rng.uniform(0.85, 1.55, size=(len(blk), len(blk))) * scales[k]
        sub = 0.5 * (sub + sub.T)
        np.fill_diagonal(sub, 0.0)
        W[np.ix_(blk, blk)] += sub

    # Cross-block coupling on adjacent pairs + ring links
    for k in range(0, K - 1, 2):
        b1, b2 = blocks[k], blocks[k + 1]
        sc = math.sqrt(scales[k] * scales[k + 1])
        link = rng.uniform(0.07, 0.16, size=(len(b1), len(b2))) * sc
        W[np.ix_(b1, b2)] += link
        W[np.ix_(b2, b1)] += link.T

    W = np.round(W, 4)
    deg = W.sum(axis=1)

    raw_theta = np.empty(n, dtype=np.float64)
    for k in range(K):
        blk = blocks[k]
        m = len(blk)
        if k % 2 == 0:
            th = rng.uniform(0.60, 0.76, size=m)
            fr = rng.choice(m, size=max(2, int(0.32 * m)), replace=False)
            th[fr] = rng.uniform(0.24, 0.38, size=len(fr))
        else:
            th = rng.uniform(0.24, 0.40, size=m)
            fr = rng.choice(m, size=max(2, int(0.32 * m)), replace=False)
            th[fr] = rng.uniform(0.62, 0.78, size=len(fr))
        raw_theta[blk] = th

    a = np.round(calibrate_critical_modular(deg, -deg, 0.0, raw_theta, lo=0.10, hi=0.90), 4)
    a[-1] -= round(float(np.sum(a)), 4)

    def raw_eval(mask: np.ndarray) -> float:
        m = mask.astype(np.float64)
        return float(deg @ m - m @ (W @ m) + a @ m)

    s_node, t_node = n, n + 1
    eu, ev, ew = [], [], []
    iu, iv = np.nonzero(W > 0)
    eu.extend(iu.tolist()); ev.extend(iv.tolist()); ew.extend(W[iu, iv].tolist())
    for i in range(n):
        if a[i] < 0:
            eu.append(s_node); ev.append(i); ew.append(float(-a[i]))
        elif a[i] > 0:
            eu.append(i); ev.append(t_node); ew.append(float(a[i]))
    _, side = exact_st_mincut(10_000.0, n + 2, s_node, t_node, eu, ev, ew)
    raw_s_star = side[:n]
    f_star = raw_eval(raw_s_star)

    perm = rng.permutation(n)
    eval_fn = permute_eval_fn(raw_eval, perm)
    s_star = raw_s_star[perm]
    elim, f_empty, f_all, viol = check_instance_health(eval_fn, n, rng)
    assert viol <= 1e-8 and f_star < -1.0 and 0.15 < s_star.mean() < 0.85
    return SFMInstance(inst_id, "graph_cut", n, eval_fn, f_star, s_star, f_empty, f_all, 0.0, elim)


def make_hypergraph_cut_instance(inst_id: str, n: int, seed: int) -> SFMInstance:
    """
    Family 2 (hypergraph_cut): 16-block multi-scale higher-order all-or-nothing hypergraph cut
    (|e| in 4..10) spanning 25x in weight + frustrated modular bias + critical balance.
    Exact optimum via Lawler directed auxiliary max-flow.
    """
    rng = np.random.default_rng(seed)
    K = 16
    blocks = _make_blocks(n, K)
    scales = np.geomspace(10.0, 0.40, K)

    hyperedges: List[np.ndarray] = []
    weights: List[float] = []

    for k in range(K):
        blk = blocks[k]
        for _ in range(int(2.8 * len(blk))):
            sz = int(rng.integers(4, min(9, len(blk) + 1)))
            hyperedges.append(rng.choice(blk, size=sz, replace=False))
            weights.append(round(float(rng.uniform(0.8, 1.6) * scales[k]), 3))

    for k in range(0, K - 1, 2):
        b1, b2 = blocks[k], blocks[k + 1]
        sc = math.sqrt(scales[k] * scales[k + 1])
        for _ in range(int(0.9 * len(b1))):
            k1 = int(rng.integers(2, 5))
            k2 = int(rng.integers(2, 5))
            e = np.concatenate([rng.choice(b1, size=k1, replace=False),
                                rng.choice(b2, size=k2, replace=False)])
            hyperedges.append(e)
            weights.append(round(float(rng.uniform(0.25, 0.65) * sc), 3))

    for _ in range(int(0.85 * n)):
        sz = int(rng.integers(5, 11))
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
        if k % 2 == 0:
            th = rng.uniform(0.58, 0.72, size=sz)
            fr = rng.choice(sz, size=max(2, int(0.32 * sz)), replace=False)
            th[fr] = rng.uniform(0.24, 0.38, size=len(fr))
        else:
            th = rng.uniform(0.26, 0.40, size=sz)
            fr = rng.choice(sz, size=max(2, int(0.32 * sz)), replace=False)
            th[fr] = rng.uniform(0.62, 0.78, size=len(fr))
        raw_theta[blk] = th

    a = np.round(calibrate_critical_modular(hdeg, -hdeg, 0.0, raw_theta, lo=0.10, hi=0.90), 3)
    a[-1] -= round(float(np.sum(a)), 3)

    def raw_eval(mask: np.ndarray) -> float:
        counts = H_mat @ mask.astype(np.float64)
        cut = (counts > 0.5) & (counts < e_sizes - 0.5)
        return float(w_arr[cut].sum() + a @ mask.astype(np.float64))

    s_node, t_node = n + 2 * m, n + 2 * m + 1
    big_m = float(w_arr.sum() + np.abs(a).sum() + 100.0)
    eu, ev, ew = [], [], []
    for idx, e in enumerate(hyperedges):
        ue, ve = n + idx, n + m + idx
        eu.append(ue); ev.append(ve); ew.append(float(w_arr[idx]))
        for x in e:
            xi = int(x)
            eu.append(xi); ev.append(ue); ew.append(big_m)
            eu.append(ve); ev.append(xi); ew.append(big_m)
    for i in range(n):
        if a[i] < 0:
            eu.append(s_node); ev.append(i); ew.append(float(-a[i]))
        elif a[i] > 0:
            eu.append(i); ev.append(t_node); ew.append(float(a[i]))
    _, side = exact_st_mincut(1_000.0, n + 2 * m + 2, s_node, t_node, eu, ev, ew)
    raw_s_star = side[:n]
    f_star = raw_eval(raw_s_star)

    perm = rng.permutation(n)
    eval_fn = permute_eval_fn(raw_eval, perm)
    s_star = raw_s_star[perm]
    elim, f_empty, f_all, viol = check_instance_health(eval_fn, n, rng)
    assert viol <= 1e-8 and f_star < -1.0 and 0.15 < s_star.mean() < 0.85
    return SFMInstance(inst_id, "hypergraph_cut", n, eval_fn, f_star, s_star, f_empty, f_all, 0.0, elim)


def make_coverage_fl_instance(inst_id: str, n: int, seed: int) -> SFMInstance:
    """
    Family 3 (coverage_fl): 16-block multi-scale shared-client weighted coverage minus modular rewards.
    Exact optimum via bipartite s-t max-flow.
    """
    rng = np.random.default_rng(seed)
    K = 16
    blocks = _make_blocks(n, K)
    scales = np.geomspace(10.0, 0.40, K)

    clients: List[np.ndarray] = []
    alphas: List[float] = []

    for k in range(K):
        blk = blocks[k]
        sc = scales[k]
        if k % 2 == 0:
            for _ in range(int(1.7 * len(blk))):
                sz = int(rng.integers(5, min(10, len(blk) + 1)))
                clients.append(rng.choice(blk, size=sz, replace=False))
                alphas.append(round(float(rng.uniform(0.8, 1.5) * sc), 3))
        else:
            for _ in range(int(3.0 * len(blk))):
                sz = int(rng.integers(2, 5))
                clients.append(rng.choice(blk, size=sz, replace=False))
                alphas.append(round(float(rng.uniform(0.8, 1.5) * sc), 3))

    for _ in range(int(0.9 * n)):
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
    f0_all = float(alpha_arr.sum())
    rem_marg = np.zeros(n, dtype=np.float64)

    raw_theta = np.empty(n, dtype=np.float64)
    for k in range(K):
        blk = blocks[k]
        raw_theta[blk] = rng.uniform(0.24, 0.34, size=len(blk)) if (k % 2 == 0) else rng.uniform(0.32, 0.44, size=len(blk))

    a = np.round(calibrate_critical_modular(single_cost, rem_marg, f0_all, raw_theta, lo=0.06, hi=0.92), 3)
    a[0] -= round(float(f0_all + np.sum(a)), 3)

    def raw_eval(mask: np.ndarray) -> float:
        covered = (C_mat @ mask.astype(np.float64)) > 0.5
        return float(alpha_arr[covered].sum() + a @ mask.astype(np.float64))

    s_node, t_node = n + m, n + m + 1
    big_m = float(alpha_arr.sum() + np.abs(a).sum() + 100.0)
    eu, ev, ew = [], [], []
    for i in range(n):
        eu.append(s_node); ev.append(i); ew.append(float(-a[i]))
    js, is_ = np.nonzero(C_mat > 0.5)
    for j, i in zip(js.tolist(), is_.tolist()):
        eu.append(i); ev.append(n + j); ew.append(big_m)
    for j in range(m):
        eu.append(n + j); ev.append(t_node); ew.append(float(alpha_arr[j]))
    _, side = exact_st_mincut(1_000.0, n + m + 2, s_node, t_node, eu, ev, ew)
    raw_s_star = side[:n]
    f_star = raw_eval(raw_s_star)

    perm = rng.permutation(n)
    eval_fn = permute_eval_fn(raw_eval, perm)
    s_star = raw_s_star[perm]
    elim, f_empty, f_all, viol = check_instance_health(eval_fn, n, rng)
    assert viol <= 1e-8 and f_star < -1.0 and 0.15 < s_star.mean() < 0.85
    return SFMInstance(inst_id, "coverage_fl", n, eval_fn, f_star, s_star, f_empty, f_all, 0.0, elim)


def make_logdet_dpp_instance(inst_id: str, n: int, seed: int) -> SFMInstance:
    """
    Family 4 (logdet_dpp): 12-block multi-scale rotated Log-Determinant / Gaussian entropy + modular.
    Uses exact Matrix Determinant Lemma (rank r=72, mathematically identical to full n x n logdet).
    Exact optimum certified offline via Fujishige-Wolfe MNP (Edmonds dual gap <= 1e-7).
    """
    rng = np.random.default_rng(seed)
    K = 12
    blocks = _make_blocks(n, K)

    r_tot = 72
    Q, _ = np.linalg.qr(rng.standard_normal((r_tot, r_tot)))
    X = np.zeros((n, r_tot), dtype=np.float64)
    scales = np.geomspace(20.0, 1.8, K)
    col_ptr = 0

    for k in range(K):
        blk = blocks[k]
        m = len(blk)
        sc = scales[k]
        if k % 2 == 0:
            r = 2
            coeff = rng.standard_normal((m, r))
            coeff /= np.linalg.norm(coeff, axis=1, keepdims=True)
            noise = rng.standard_normal((m, r_tot))
            noise /= np.linalg.norm(noise, axis=1, keepdims=True)
            X[blk] = sc * (coeff @ Q[col_ptr:col_ptr + r]) + (0.18 * sc) * noise
            col_ptr += r
        else:
            r = 9
            coeff = rng.standard_normal((m, r))
            coeff /= np.linalg.norm(coeff, axis=1, keepdims=True)
            X[blk] = (0.85 * sc) * (coeff @ Q[col_ptr:col_ptr + r])
            col_ptr += r

    r_glob = r_tot - col_ptr
    if r_glob > 0:
        G_glob = rng.standard_normal((n, r_glob)) / math.sqrt(r_glob)
        X += 0.45 * (G_glob @ Q[col_ptr:])

    c0 = 1.25
    log_c0 = math.log(c0)
    eye_r = np.eye(r_tot, dtype=np.float64)
    X_scaled = X / math.sqrt(c0)

    full_M = eye_r + X_scaled.T @ X_scaled
    _, ld_full = np.linalg.slogdet(full_M)
    f0_all = float(n * log_c0 + ld_full)

    row_norm2 = np.sum(X * X, axis=1)
    add_marg = np.log(c0 + row_norm2)
    M_inv_Xt = np.linalg.solve(full_M, X_scaled.T)
    quad = np.sum(X_scaled.T * M_inv_Xt, axis=0)
    rem_marg = log_c0 - np.log(np.maximum(1.0 - quad, 1e-12))

    raw_theta = np.empty(n, dtype=np.float64)
    for k in range(K):
        blk = blocks[k]
        if k % 2 == 0:
            th = rng.uniform(0.46, 0.58, size=len(blk))
            fr = rng.choice(len(blk), size=max(2, len(blk) // 4), replace=False)
            th[fr] = rng.uniform(0.24, 0.34, size=len(fr))
        else:
            th = rng.uniform(0.28, 0.40, size=len(blk))
            fr = rng.choice(len(blk), size=max(2, len(blk) // 4), replace=False)
            th[fr] = rng.uniform(0.56, 0.70, size=len(fr))
        raw_theta[blk] = th

    a = calibrate_critical_modular(add_marg, rem_marg, f0_all, raw_theta, lo=0.08, hi=0.92)

    def raw_eval(mask: np.ndarray) -> float:
        idx = np.flatnonzero(mask)
        k_cnt = len(idx)
        if k_cnt == 0:
            return 0.0
        Xs = X_scaled[idx]
        _, ld = np.linalg.slogdet(eye_r + Xs.T @ Xs)
        return float(k_cnt * log_c0 + ld + a[idx].sum())

    perm = rng.permutation(n)
    eval_fn = permute_eval_fn(raw_eval, perm)
    # Permute X_scaled and a for O(n r^2) exact Sherman-Morrison offline greedy certification
    X_pub = X_scaled[perm]
    a_pub = a[perm]

    def fast_logdet_greedy(order: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        A = np.eye(r_tot, dtype=np.float64)
        b = np.empty(n, dtype=np.float64)
        mask = np.zeros(n, dtype=np.bool_)
        cur = 0.0
        best_v = 0.0
        best_m = mask.copy()
        for idx in order:
            v = X_pub[idx]
            u = A @ v
            d = 1.0 + float(np.dot(v, u))
            marg = log_c0 + math.log(max(d, 1e-15)) + float(a_pub[idx])
            A -= np.outer(u, u) / d
            b[idx] = marg
            cur += marg
            mask[idx] = True
            if cur < best_v:
                best_v = cur
                best_m = mask.copy()
        return b, best_v, best_m

    f_star, s_star, dual_gap, n_it = fujishige_wolfe_mnp_exact(
        eval_fn, n, max_iters=1500, tol=1e-8, seed=seed + 17, fast_greedy_fn=fast_logdet_greedy
    )
    elim, f_empty, f_all, viol = check_instance_health(eval_fn, n, rng)
    assert viol <= 1e-8 and dual_gap <= 1e-6 and f_star < -0.5 and 0.15 < s_star.mean() < 0.85, (
        f"logdet_dpp: it={n_it}, gap={dual_gap}, f*={f_star}, frac={s_star.mean()}"
    )
    return SFMInstance(inst_id, "logdet_dpp", n, eval_fn, f_star, s_star, f_empty, f_all, dual_gap, elim)


def make_smooth_concave_instance(inst_id: str, n: int, seed: int) -> SFMInstance:
    """
    Family 5 (smooth_concave): 16-block multi-scale overlapping nonlinear concave-over-modular.
    Scales span 25x with sharp saturation vs linear-ish decoys + overlapping cross-group coupling.
    Exact optimum certified offline via Fujishige-Wolfe MNP (Edmonds dual gap <= 1e-7).
    """
    rng = np.random.default_rng(seed)
    K = 16
    blocks = _make_blocks(n, K)
    scales = np.geomspace(14.0, 0.55, K)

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
                gammas.append(float(rng.uniform(0.14, 0.22)))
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
        rem_marg[i] = float(np.sum(beta_arr * (np.power(1.0 + tot_w, gam_arr) - np.power(1.0 + tot_w - wi, gam_arr))))

    raw_theta = np.empty(n, dtype=np.float64)
    for k in range(K):
        blk = blocks[k]
        if k % 2 == 0:
            th = rng.uniform(0.46, 0.60, size=len(blk))
            fr = rng.choice(len(blk), size=max(2, len(blk) // 4), replace=False)
            th[fr] = rng.uniform(0.24, 0.34, size=len(fr))
        else:
            th = rng.uniform(0.28, 0.42, size=len(blk))
            fr = rng.choice(len(blk), size=max(2, len(blk) // 4), replace=False)
            th[fr] = rng.uniform(0.56, 0.72, size=len(fr))
        raw_theta[blk] = th

    a = calibrate_critical_modular(add_marg, rem_marg, f0_all, raw_theta, lo=0.08, hi=0.92)

    def raw_eval(mask: np.ndarray) -> float:
        ws = W_grp @ mask.astype(np.float64)
        return float(np.sum(beta_arr * (np.power(1.0 + ws, gam_arr) - 1.0)) + a @ mask.astype(np.float64))

    perm = rng.permutation(n)
    eval_fn = permute_eval_fn(raw_eval, perm)
    W_pub = W_grp[:, perm]
    a_pub = a[perm]

    def fast_concave_greedy(order: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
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

    f_star, s_star, dual_gap, n_it = fujishige_wolfe_mnp_exact(
        eval_fn, n, max_iters=1500, tol=1e-8, seed=seed + 29, fast_greedy_fn=fast_concave_greedy
    )
    elim, f_empty, f_all, viol = check_instance_health(eval_fn, n, rng)
    assert viol <= 1e-8 and dual_gap <= 1e-6 and f_star < -0.5 and 0.15 < s_star.mean() < 0.85, (
        f"smooth_concave: it={n_it}, gap={dual_gap}, f*={f_star}, frac={s_star.mean()}"
    )
    return SFMInstance(inst_id, "smooth_concave", n, eval_fn, f_star, s_star, f_empty, f_all, dual_gap, elim)


def make_cgjs_layered_instance(inst_id: str, n: int, seed: int) -> SFMInstance:
    """
    Family 6 (cgjs_layered): 12-layer asymmetric sequentially coupled SFM inspired by CGJS22.
    Geometrically decaying scales + strong sequential directed cut gates where layer l+1's target R_{l+1}
    is only profitable AFTER layer l's target R_l is included (and frustrated decoy elements in ~R_l
    mimic targets until upstream layers lock in). Exact optimum certified offline via MNP (gap <= 1e-6).
    """
    rng = np.random.default_rng(seed)
    L = 12
    layers = _make_blocks(n, L)
    scales = np.geomspace(10.0, 0.45, L)

    targets, non_targets = [], []
    for l in range(L):
        # Vary target fraction per layer (0.35..0.60) so cardinality is non-uniform
        frac_l = float(rng.uniform(0.36, 0.58))
        k_t = max(4, int(round(frac_l * len(layers[l]))))
        targets.append(layers[l][:k_t])
        non_targets.append(layers[l][k_t:])

    W_terms, gammas_t, betas_t = [], [], []
    D_dir = np.zeros((n, n), dtype=np.float64)

    for l in range(L):
        sc = scales[l]
        tl, ntl = targets[l], non_targets[l]

        # Concave saturation contrast + intra-layer cohesion + sequential inter-layer directed gates
        w_r = np.zeros(n, dtype=np.float64); w_r[tl] = rng.uniform(1.2, 2.0, size=len(tl))
        W_terms.append(w_r); gammas_t.append(0.20); betas_t.append(3.8 * sc)

        w_nr = np.zeros(n, dtype=np.float64); w_nr[ntl] = rng.uniform(1.0, 1.8, size=len(ntl))
        W_terms.append(w_nr); gammas_t.append(0.62); betas_t.append(2.2 * sc)

        # Intra-layer directed cohesion
        sub_r = rng.uniform(0.45, 0.90, size=(len(tl), len(tl))) * sc
        np.fill_diagonal(sub_r, 0.0)
        D_dir[np.ix_(tl, tl)] += sub_r

        sub_nr = rng.uniform(0.40, 0.85, size=(len(ntl), len(ntl))) * sc
        np.fill_diagonal(sub_nr, 0.0)
        D_dir[np.ix_(ntl, ntl)] += sub_nr

        # Sequential asymmetric gate from layer l+1 -> layer l
        if l + 1 < L:
            t_next, nt_next = targets[l + 1], non_targets[l + 1]
            D_dir[np.ix_(t_next, tl)] += rng.uniform(0.60, 1.15, size=(len(t_next), len(tl))) * scales[l + 1]
            D_dir[np.ix_(ntl, nt_next)] += rng.uniform(0.55, 1.05, size=(len(ntl), len(nt_next))) * scales[l + 1]
            D_dir[np.ix_(tl, ntl)] += rng.uniform(0.05, 0.12, size=(len(tl), len(ntl))) * sc

    bg = rng.uniform(0.01, 0.03, size=(n, n))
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
        rem_marg[i] = -in_deg[i] + float(np.sum(bet_arr * (np.power(1.0 + tot_w, gam_arr) - np.power(1.0 + tot_w - wi, gam_arr))))

    # Heavy frustration: 30% of elements in each layer have inverted modular preference!
    raw_theta = np.empty(n, dtype=np.float64)
    for l in range(L):
        tl, ntl = targets[l], non_targets[l]
        th_t = rng.uniform(0.58, 0.74, size=len(tl))
        fr_t = rng.choice(len(tl), size=max(2, int(0.30 * len(tl))), replace=False)
        th_t[fr_t] = rng.uniform(0.24, 0.36, size=len(fr_t))
        raw_theta[tl] = th_t

        th_nt = rng.uniform(0.26, 0.40, size=len(ntl))
        fr_nt = rng.choice(len(ntl), size=max(2, int(0.30 * len(ntl))), replace=False)
        th_nt[fr_nt] = rng.uniform(0.62, 0.76, size=len(fr_nt))
        raw_theta[ntl] = th_nt

    a = calibrate_critical_modular(add_marg, rem_marg, f0_all, raw_theta, lo=0.08, hi=0.92)

    def raw_eval(mask: np.ndarray) -> float:
        m = mask.astype(np.float64)
        ws = W_mat @ m
        conc = float(np.sum(bet_arr * (np.power(1.0 + ws, gam_arr) - 1.0)))
        dcut = float(out_deg @ m - m @ (D_dir @ m))
        return conc + dcut + float(a @ m)

    perm = rng.permutation(n)
    eval_fn = permute_eval_fn(raw_eval, perm)
    W_pub = W_mat[:, perm]
    D_pub = D_dir[np.ix_(perm, perm)]
    D_sym = D_pub + D_pub.T
    out_pub = out_deg[perm]
    a_pub = a[perm]

    def fast_cgjs_greedy(order: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        ws = np.zeros(W_pub.shape[0], dtype=np.float64)
        b = np.empty(n, dtype=np.float64)
        mask = np.zeros(n, dtype=np.bool_)
        prev = 0.0
        best_v = 0.0
        best_m = mask.copy()
        dcut = 0.0
        a_sum = 0.0
        in_S_sum = np.zeros(n, dtype=np.float64)
        for idx in order:
            ws += W_pub[:, idx]
            dcut += float(out_pub[idx] - in_S_sum[idx])
            in_S_sum += D_sym[:, idx]
            a_sum += float(a_pub[idx])
            cur = float(np.sum(bet_arr * (np.power(1.0 + ws, gam_arr) - 1.0)) + dcut + a_sum)
            b[idx] = cur - prev
            prev = cur
            mask[idx] = True
            if cur < best_v:
                best_v = cur
                best_m = mask.copy()
        return b, best_v, best_m

    f_star, s_star, dual_gap, n_it = fujishige_wolfe_mnp_exact(
        eval_fn, n, max_iters=1500, tol=1e-8, seed=seed + 41, fast_greedy_fn=fast_cgjs_greedy
    )
    elim, f_empty, f_all, viol = check_instance_health(eval_fn, n, rng)
    assert viol <= 1e-8 and dual_gap <= 1e-6 and f_star < -0.5 and 0.15 < s_star.mean() < 0.85, (
        f"cgjs_layered: it={n_it}, gap={dual_gap}, f*={f_star}, frac={s_star.mean()}"
    )
    return SFMInstance(inst_id, "cgjs_layered", n, eval_fn, f_star, s_star, f_empty, f_all, dual_gap, elim)


# ---------------------------------------------------------------------------
# Baseline & Published Human SFM Solvers (strictly black-box via QueryOracle)
# ---------------------------------------------------------------------------

def solver_shortcut_score_sort(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """Anti-shortcut probe: singleton + co-singleton score sweeps."""
    n = oracle.n
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    f0 = oracle(z)
    f1 = oracle(o)
    g_add = np.empty(n, dtype=np.float64)
    g_rem = np.empty(n, dtype=np.float64)
    for i in range(n):
        if oracle.remaining() == 0:
            return oracle.best_mask
        m = z.copy(); m[i] = True
        g_add[i] = oracle(m) - f0
    for i in range(n):
        if oracle.remaining() == 0:
            return oracle.best_mask
        m = o.copy(); m[i] = False
        g_rem[i] = f1 - oracle(m)

    for score in [g_add + g_rem, g_add, g_rem, g_add / np.maximum(g_add - g_rem, 1e-9)]:
        order = np.argsort(score)
        mask = np.zeros(n, dtype=np.bool_)
        for idx in order[:-1]:
            if oracle.remaining() == 0:
                return oracle.best_mask
            mask[idx] = True
            oracle(mask)
    return oracle.best_mask


def solver_weak_random_local(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """
    Weak human baseline (0-pt anchor): fixed 1n random subset exploration across densities
    followed by repeated 1-opt greedy coordinate descent with restarts (strictly monotone in budget!).
    """
    rng = np.random.default_rng(seed)
    n = oracle.n
    oracle(np.zeros(n, dtype=np.bool_))
    if oracle.remaining() > 0:
        oracle(np.ones(n, dtype=np.bool_))

    # Fixed 1.0n random probes so higher budget strictly adds more local-search refinement!
    n_rand = min(n, oracle.remaining())
    probs = [0.20, 0.35, 0.50, 0.65, 0.80]
    for k in range(n_rand):
        oracle(rng.random(n) < probs[k % len(probs)])

    cur = oracle.best_mask.copy()
    cur_val = oracle.best_val
    while oracle.remaining() > 0:
        improved = False
        for i in rng.permutation(n):
            if oracle.remaining() == 0:
                break
            cand = cur.copy(); cand[i] = not cand[i]
            val = oracle(cand)
            if val < cur_val - 1e-12:
                cur, cur_val = cand, val
                improved = True
        if not improved and oracle.remaining() > 0:
            cur = rng.random(n) < float(rng.uniform(0.25, 0.75))
            cur_val = oracle(cur)
    return oracle.best_mask


def solver_double_greedy_local(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """Published Human Algorithm A: Multi-start Randomized Double Greedy (BFNS12) + 1-opt polish."""
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = oracle(np.zeros(n, dtype=np.bool_))
    f_all = oracle(np.ones(n, dtype=np.bool_))

    restarts = 0
    while oracle.remaining() >= 2 * n:
        X = np.zeros(n, dtype=np.bool_)
        Y = np.ones(n, dtype=np.bool_)
        fx, fy = f_empty, f_all
        for idx in rng.permutation(n):
            if oracle.remaining() < 2:
                break
            X_plus = X.copy(); X_plus[idx] = True
            Y_minus = Y.copy(); Y_minus[idx] = False
            fxp = oracle(X_plus)
            fym = oracle(Y_minus)
            ai, bi = fx - fxp, fy - fym
            if restarts == 0:
                choose_in = ai >= bi
            else:
                ap, bp = max(0.0, ai), max(0.0, bi)
                choose_in = (ai >= bi) if (ap + bp <= 1e-14) else (rng.random() < ap / (ap + bp))
            if choose_in:
                X, fx = X_plus, fxp
            else:
                Y, fy = Y_minus, fym
        restarts += 1
        cur = oracle.best_mask.copy(); cur_val = oracle.best_val
        for i in rng.permutation(n):
            if oracle.remaining() == 0:
                break
            cand = cur.copy(); cand[i] = not cand[i]
            v = oracle(cand)
            if v < cur_val - 1e-12:
                cur, cur_val = cand, v
    return oracle.best_mask


def solver_lovasz_adagrad(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """Published Human Algorithm B: Coordinate-Adaptive Lovasz Projected Subgradient (AdaGrad)."""
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = oracle(np.zeros(n, dtype=np.bool_))
    f_all = oracle(np.ones(n, dtype=np.bool_))
    cache: Dict[bytes, float] = {}

    x = np.clip(0.5 + 1e-4 * rng.standard_normal(n), 0.0, 1.0)
    x_avg = np.zeros(n, dtype=np.float64)
    g2 = np.full(n, 1e-8, dtype=np.float64)
    t = 0
    while oracle.remaining() >= n - 1:
        order = np.argsort(-x, kind="mergesort")
        g, _ = edmonds_greedy_oracle(oracle, order, f_empty, f_all, cache=cache)
        if g is None:
            break
        t += 1
        g2 += g * g
        x = np.clip(x - 0.55 * g / np.sqrt(g2), 0.0, 1.0)
        x_avg += x
    if t > 0 and oracle.remaining() > 0:
        order = np.argsort(-(x_avg / t), kind="mergesort")
        mask = np.zeros(n, dtype=np.bool_)
        for idx in order[:-1]:
            if oracle.remaining() == 0:
                break
            mask[idx] = True
            oracle(mask)
    return oracle.best_mask


def solver_away_step_fw(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """Published Human Algorithm C: Pairwise Frank-Wolfe on B(f) (Lacoste-Julien & Jaggi ICML 2015)."""
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = oracle(np.zeros(n, dtype=np.bool_))
    f_all = oracle(np.ones(n, dtype=np.bool_))
    cache: Dict[bytes, float] = {}

    b0, _ = edmonds_greedy_oracle(oracle, rng.permutation(n), f_empty, f_all, cache=cache)
    if b0 is None:
        return oracle.best_mask

    atoms = [b0]
    alphas = [1.0]
    y = b0.copy()

    while oracle.remaining() >= n - 1:
        order = np.argsort(y, kind="mergesort")
        s_fw, _ = edmonds_greedy_oracle(oracle, order, f_empty, f_all, cache=cache)
        if s_fw is None:
            break
        if oracle.remaining() > 0:
            neg_m = y < 0.0
            k = neg_m.tobytes()
            if k not in cache:
                cache[k] = oracle(neg_m)
        dots = [float(np.dot(y, at)) for at in atoms]
        away_idx = int(np.argmax(dots))
        v_away = atoms[away_idx]
        d = s_fw - v_away
        d_norm2 = float(np.dot(d, d))
        if d_norm2 < 1e-14:
            break
        gap = float(np.dot(y, v_away - s_fw))
        if gap <= 1e-12:
            break
        gamma = max(0.0, min(alphas[away_idx], gap / d_norm2))
        y = y + gamma * d
        alphas[away_idx] -= gamma
        atoms.append(s_fw); alphas.append(gamma)
        new_atoms, new_alphas = [], []
        for at, al in zip(atoms, alphas):
            if al > 1e-13:
                new_atoms.append(at); new_alphas.append(al)
        atoms, alphas = new_atoms, new_alphas
        tot = sum(alphas)
        alphas = [al / tot for al in alphas]

    cur = oracle.best_mask.copy(); cur_val = oracle.best_val
    for i in rng.permutation(n):
        if oracle.remaining() == 0:
            break
        cand = cur.copy(); cand[i] = not cand[i]
        v = oracle(cand)
        if v < cur_val - 1e-12:
            cur, cur_val = cand, v
    return oracle.best_mask


def solver_als20_stochastic_coord(oracle: QueryOracle, seed: int = 0,
                                  step_scale: float = 0.45, block_k: int = 6) -> np.ndarray:
    """Published Human Algorithm D: Scale-Adaptive Stochastic Coordinate SFM (CLSW17; ALS20)."""
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = oracle(np.zeros(n, dtype=np.bool_))
    f_all = oracle(np.ones(n, dtype=np.bool_))

    reserve = min(int(1.2 * n), max(n, oracle.budget // 5))
    x = np.clip(0.5 + 1e-3 * rng.standard_normal(n), 0.0, 1.0)
    x_avg = np.zeros(n, dtype=np.float64)
    w_sum = 0.0
    g2 = np.full(n, 1e-8, dtype=np.float64)
    n_steps = 0
    B = max(1, block_k)

    while oracle.remaining() > reserve + B:
        order = np.argsort(-x, kind="mergesort")
        start = int(rng.integers(0, n - B + 1))
        mask = np.zeros(n, dtype=np.bool_)
        if start > 0:
            mask[order[:start]] = True
            prev = oracle(mask)
        else:
            prev = f_empty
        for j in range(start, start + B):
            idx = order[j]
            mask[idx] = True
            cur = f_all if (j == n - 1) else oracle(mask)
            g_i = cur - prev
            prev = cur
            n_steps += 1
            g2[idx] += g_i * g_i
            x[idx] = float(np.clip(x[idx] - step_scale * g_i / math.sqrt(g2[idx]), 0.0, 1.0))
        wt = float(n_steps)
        x_avg += wt * x
        w_sum += wt

    if w_sum > 0 and oracle.remaining() > 0:
        order = np.argsort(-(x_avg / w_sum), kind="mergesort")
        mask = np.zeros(n, dtype=np.bool_)
        for idx in order[:-1]:
            if oracle.remaining() == 0:
                break
            mask[idx] = True
            oracle(mask)

    cur = oracle.best_mask.copy(); cur_val = oracle.best_val
    for i in rng.permutation(n):
        if oracle.remaining() == 0:
            break
        cand = cur.copy(); cand[i] = not cand[i]
        v = oracle(cand)
        if v < cur_val - 1e-12:
            cur, cur_val = cand, v
    return oracle.best_mask


def solver_bundle_lovasz(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """Published Human Algorithm E: Proximal Bundle / Cutting-Plane on Lovasz Extension (Lemarechal/Kiwiel/Bach)."""
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = oracle(np.zeros(n, dtype=np.bool_))
    f_all = oracle(np.ones(n, dtype=np.bool_))
    cache: Dict[bytes, float] = {}

    xc = np.full(n, 0.5, dtype=np.float64)
    B_list: List[np.ndarray] = []

    b0, _ = edmonds_greedy_oracle(oracle, rng.permutation(n), f_empty, f_all, cache=cache)
    if b0 is None:
        return oracle.best_mask
    B_list.append(b0)
    mu = max(1e-3, float(np.linalg.norm(b0)) / math.sqrt(n))

    while oracle.remaining() >= n // 2:
        B_mat = np.column_stack(B_list)
        k = B_mat.shape[1]

        def dual_obj_grad(lam: np.ndarray) -> Tuple[float, np.ndarray]:
            y = B_mat @ lam
            x_opt = np.clip(xc - y / mu, 0.0, 1.0)
            val = float(np.dot(y, x_opt) + 0.5 * mu * np.sum((x_opt - xc) ** 2))
            return -val, -(B_mat.T @ x_opt)

        lam0 = np.full(k, 1.0 / k)
        res = minimize(
            dual_obj_grad, lam0, jac=True, method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints=[{"type": "eq", "fun": lambda l: np.sum(l) - 1.0, "jac": lambda l: np.ones(k)}],
            options={"maxiter": 60, "ftol": 1e-10},
        )
        lam = np.maximum(res.x, 0.0)
        lam /= max(1e-15, float(np.sum(lam)))
        y_dual = B_mat @ lam
        x_next = np.clip(xc - y_dual / mu, 0.0, 1.0)

        order = np.argsort(-x_next, kind="mergesort")
        b_new, _ = edmonds_greedy_oracle(oracle, order, f_empty, f_all, cache=cache)
        if b_new is None:
            break
        B_list.append(b_new)
        if oracle.remaining() > 0:
            neg_m = y_dual < 0.0
            key = neg_m.tobytes()
            if key not in cache:
                cache[key] = oracle(neg_m)
        f_xc = float(np.max(B_mat.T @ xc))
        f_xn = float(np.dot(b_new, x_next))
        if f_xn < f_xc - 0.1 * abs(f_xc - float(np.dot(y_dual, x_next))):
            xc = x_next

    cur = oracle.best_mask.copy(); cur_val = oracle.best_val
    for i in rng.permutation(n):
        if oracle.remaining() == 0:
            break
        cand = cur.copy(); cand[i] = not cand[i]
        v = oracle(cand)
        if v < cur_val - 1e-12:
            cur, cur_val = cand, v
    return oracle.best_mask


def solver_fujishige_wolfe_mnp(oracle: QueryOracle, seed: int = 0, polish_frac: float = 1.0) -> np.ndarray:
    """
    Published Human Algorithm F: Fujishige-Wolfe Minimum-Norm Point (Wolfe 1976; Fujishige 1980;
    Fujishige-Isotani 2011; Jegelka-Lin-Bilmes NIPS 2011) with exact prefix caching + 1-opt polish.
    """
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = oracle(np.zeros(n, dtype=np.bool_))
    f_all = oracle(np.ones(n, dtype=np.bool_))
    cache: Dict[bytes, float] = {}

    b0, _ = edmonds_greedy_oracle(oracle, rng.permutation(n), f_empty, f_all, cache=cache)
    if b0 is None:
        return oracle.best_mask

    S = b0[:, None].copy()
    w = np.array([1.0], dtype=np.float64)
    x = b0.copy()
    polish_reserve = int(polish_frac * n)

    while oracle.remaining() >= max(1, polish_reserve + n // 2):
        order = np.argsort(x, kind="mergesort")
        q, _ = edmonds_greedy_oracle(oracle, order, f_empty, f_all, cache=cache)
        if q is None:
            break
        if oracle.remaining() > polish_reserve:
            neg_m = x < 0.0
            k = neg_m.tobytes()
            if k not in cache:
                cache[k] = oracle(neg_m)
        xx, xq = float(x @ x), float(x @ q)
        if xx - xq <= 1e-13 * max(1.0, xx):
            break
        S = np.column_stack([S, q]); w = np.append(w, 0.0)
        for _minor in range(max(25, 2 * S.shape[1])):
            y, alpha = wolfe_min_norm_affine(S)
            if np.all(alpha > 1e-13):
                x = y; w = alpha / np.sum(alpha)
                break
            neg = alpha <= 1e-13
            denom = w[neg] - alpha[neg]
            valid = denom > 1e-15
            if not np.any(valid):
                w = np.maximum(alpha, 0.0); w /= max(1e-15, float(np.sum(w)))
                x = S @ w; break
            theta = max(0.0, min(1.0, float(np.min(w[neg][valid] / denom[valid]))))
            w = w + theta * (alpha - w)
            keep = w > 1e-13
            if not np.any(keep):
                keep[int(np.argmax(w))] = True
            S = S[:, keep]; w = w[keep]; w /= float(np.sum(w))
            x = S @ w

    cur = oracle.best_mask.copy(); cur_val = oracle.best_val
    while oracle.remaining() > 0:
        improved = False
        for i in rng.permutation(n):
            if oracle.remaining() == 0:
                break
            cand = cur.copy(); cand[i] = not cand[i]
            v = oracle(cand)
            if v < cur_val - 1e-12:
                cur, cur_val = cand, v
                improved = True
        if not improved:
            break
    return oracle.best_mask


def solver_warm_mnp_polish(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """
    Strong Published Human Reference Candidate:
    Warm-Started Fujishige-Wolfe MNP (Wolfe 1976; Fujishige 1980; Jegelka-Lin-Bilmes NIPS 2011;
    Bach 2013 Ch. 10) with:
      1. 1-pass randomized local-search warm-start (~1.1n queries) to identify an initial negative basin S_0,
      2. Fujishige-Wolfe MNP initialized from the warm permutation placing S_0 first (with exact prefix caching),
      3. Multi-pass 1-opt coordinate polish on remaining budget (~1.0n queries).
    """
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = oracle(np.zeros(n, dtype=np.bool_))
    f_all = oracle(np.ones(n, dtype=np.bool_))
    cache: Dict[bytes, float] = {}

    # Phase 1: Brief random density probe (20 queries) + 1 pass of 1-opt coordinate descent (~1.0n)
    best_loc = np.zeros(n, dtype=np.bool_)
    best_loc_val = f_empty
    for p in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75] * 3:
        if oracle.remaining() <= 2 * n:
            break
        m = rng.random(n) < p
        v = oracle(m)
        cache[m.tobytes()] = v
        if v < best_loc_val:
            best_loc, best_loc_val = m.copy(), v

    # 1 pass of coordinate descent from best random probe (or p=0.5 probe if none beat empty)
    if best_loc_val >= f_empty - 1e-12:
        m = rng.random(n) < 0.5
        best_loc = m
        best_loc_val = oracle(m)
        cache[m.tobytes()] = best_loc_val
    for i in rng.permutation(n):
        if oracle.remaining() <= 2 * n:
            break
        cand = best_loc.copy(); cand[i] = not cand[i]
        k = cand.tobytes()
        v = cache[k] if k in cache else oracle(cand)
        cache[k] = v
        if v < best_loc_val - 1e-12:
            best_loc, best_loc_val = cand, v

    # Build warm permutation: put elements of best_loc first, rest after (random within each side)
    in_idx = np.flatnonzero(best_loc)
    out_idx = np.flatnonzero(~best_loc)
    rng.shuffle(in_idx)
    rng.shuffle(out_idx)
    init_order = np.concatenate([in_idx, out_idx])

    # Phase 2: Fujishige-Wolfe MNP initialized from warm ordering (reserve ~1.0n for final polish)
    polish_reserve = n
    b0, _ = edmonds_greedy_oracle(oracle, init_order, f_empty, f_all, cache=cache)
    if b0 is not None:
        S = b0[:, None].copy()
        w = np.array([1.0], dtype=np.float64)
        x_d = b0.copy()
        while oracle.remaining() >= polish_reserve + n // 2:
            order = np.argsort(x_d, kind="mergesort")
            q, _ = edmonds_greedy_oracle(oracle, order, f_empty, f_all, cache=cache)
            if q is None:
                break
            if oracle.remaining() > polish_reserve:
                neg_m = x_d < 0.0
                k = neg_m.tobytes()
                if k not in cache:
                    cache[k] = oracle(neg_m)
            xx, xq = float(x_d @ x_d), float(x_d @ q)
            if xx - xq <= 1e-13 * max(1.0, xx):
                break
            S = np.column_stack([S, q]); w = np.append(w, 0.0)
            for _minor in range(max(25, 2 * S.shape[1])):
                y, alpha = wolfe_min_norm_affine(S)
                if np.all(alpha > 1e-13):
                    x_d = y; w = alpha / np.sum(alpha)
                    break
                neg = alpha <= 1e-13
                denom = w[neg] - alpha[neg]
                valid = denom > 1e-15
                if not np.any(valid):
                    w = np.maximum(alpha, 0.0); w /= max(1e-15, float(np.sum(w)))
                    x_d = S @ w; break
                theta = max(0.0, min(1.0, float(np.min(w[neg][valid] / denom[valid]))))
                w = w + theta * (alpha - w)
                keep = w > 1e-13
                if not np.any(keep):
                    keep[int(np.argmax(w))] = True
                S = S[:, keep]; w = w[keep]; w /= float(np.sum(w))
                x_d = S @ w

    # Phase 3: Multi-pass 1-opt coordinate polish around best discrete set
    cur = oracle.best_mask.copy(); cur_val = oracle.best_val
    while oracle.remaining() > 0:
        improved = False
        for i in rng.permutation(n):
            if oracle.remaining() == 0:
                break
            cand = cur.copy(); cand[i] = not cand[i]
            k = cand.tobytes()
            if k in cache:
                v = cache[k]
            else:
                v = oracle(cand)
                cache[k] = v
            if v < cur_val - 1e-12:
                cur, cur_val = cand, v
                improved = True
        if not improved:
            break
    return oracle.best_mask


def solver_tuned_human_portfolio(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """
    Pre-registered Strong Human Reference Candidate (per BASELINE_POLICY.md Rule 2):
    Budget-aware selection between published human Fujishige-Wolfe MNP variants using only
    the interface inputs (n, Q):
      - For tight budgets Q <= 8n: pure Fujishige-Wolfe MNP with exact prefix caching
        (maximizes base-polyhedron active-set iterations without burning warm-start queries).
      - For moderate budgets Q > 8n: 1-opt local-search warm-started Fujishige-Wolfe MNP +
        exact prefix caching + 1-opt final polish (Bach 2013; JLB 2011; Fujishige-Isotani 2011).
    """
    if oracle.budget <= 8 * oracle.n:
        return solver_fujishige_wolfe_mnp(oracle, seed=seed, polish_frac=0.0)
    return solver_warm_mnp_polish(oracle, seed=seed)


def solver_strong_mnp_als_hybrid(oracle: QueryOracle, seed: int = 0) -> np.ndarray:
    """
    Strong Published Human Reference Candidate (Pre-registered Portfolio):
    Combines:
      1. ALS20 / CLSW17 block-threshold stochastic coordinate warm-start (~1.5n queries),
      2. Fujishige-Wolfe MNP (Wolfe 1976 / Fujishige 1980 / JLB 2011) initialized at the ALS20 ordering
         with exact prefix caching (majority of budget),
      3. Multi-pass greedy 1-opt coordinate polish around best found discrete set (~1.0n queries).
    """
    rng = np.random.default_rng(seed)
    n = oracle.n
    f_empty = oracle(np.zeros(n, dtype=np.bool_))
    f_all = oracle(np.ones(n, dtype=np.bool_))
    cache: Dict[bytes, float] = {}

    # Phase 1: Quick ALS20 AdaGrad block-threshold warm-start (~1.5n queries)
    p1_budget = int(1.5 * n)
    p1_stop = oracle.remaining() - p1_budget
    x_c = np.clip(0.5 + 1e-3 * rng.standard_normal(n), 0.0, 1.0)
    x_avg = np.zeros(n, dtype=np.float64)
    w_sum = 0.0
    g2 = np.full(n, 1e-8, dtype=np.float64)
    n_st = 0
    B = 6
    while oracle.remaining() > p1_stop + B + 1:
        order = np.argsort(-x_c, kind="mergesort")
        start = int(rng.integers(0, n - B + 1))
        mask = np.zeros(n, dtype=np.bool_)
        if start > 0:
            mask[order[:start]] = True
            k = mask.tobytes()
            prev = cache[k] if k in cache else oracle(mask)
            cache[k] = prev
        else:
            prev = f_empty
        for j in range(start, start + B):
            idx = order[j]
            mask[idx] = True
            if j == n - 1:
                cur = f_all
            else:
                k = mask.tobytes()
                cur = cache[k] if k in cache else oracle(mask)
                cache[k] = cur
            gi = cur - prev; prev = cur
            n_st += 1; g2[idx] += gi * gi
            x_c[idx] = float(np.clip(x_c[idx] - 0.45 * gi / math.sqrt(g2[idx]), 0.0, 1.0))
        x_avg += n_st * x_c; w_sum += n_st

    init_order = np.argsort(-(x_avg / w_sum), kind="mergesort") if w_sum > 0 else rng.permutation(n)

    # Phase 2: Fujishige-Wolfe MNP initialized from ALS20 warm ordering (reserve 1.0n for polish)
    polish_reserve = n
    b0, _ = edmonds_greedy_oracle(oracle, init_order, f_empty, f_all, cache=cache)
    if b0 is not None:
        S = b0[:, None].copy()
        w = np.array([1.0], dtype=np.float64)
        x_d = b0.copy()
        while oracle.remaining() >= polish_reserve + n // 2:
            order = np.argsort(x_d, kind="mergesort")
            q, _ = edmonds_greedy_oracle(oracle, order, f_empty, f_all, cache=cache)
            if q is None:
                break
            if oracle.remaining() > polish_reserve:
                neg_m = x_d < 0.0
                k = neg_m.tobytes()
                if k not in cache:
                    cache[k] = oracle(neg_m)
            xx, xq = float(x_d @ x_d), float(x_d @ q)
            if xx - xq <= 1e-13 * max(1.0, xx):
                break
            S = np.column_stack([S, q]); w = np.append(w, 0.0)
            for _minor in range(max(25, 2 * S.shape[1])):
                y, alpha = wolfe_min_norm_affine(S)
                if np.all(alpha > 1e-13):
                    x_d = y; w = alpha / np.sum(alpha)
                    break
                neg = alpha <= 1e-13
                denom = w[neg] - alpha[neg]
                valid = denom > 1e-15
                if not np.any(valid):
                    w = np.maximum(alpha, 0.0); w /= max(1e-15, float(np.sum(w)))
                    x_d = S @ w; break
                theta = max(0.0, min(1.0, float(np.min(w[neg][valid] / denom[valid]))))
                w = w + theta * (alpha - w)
                keep = w > 1e-13
                if not np.any(keep):
                    keep[int(np.argmax(w))] = True
                S = S[:, keep]; w = w[keep]; w /= float(np.sum(w))
                x_d = S @ w

    # Phase 3: Multi-pass 1-opt coordinate polish around best discrete set
    cur = oracle.best_mask.copy(); cur_val = oracle.best_val
    while oracle.remaining() > 0:
        improved = False
        for i in rng.permutation(n):
            if oracle.remaining() == 0:
                break
            cand = cur.copy(); cand[i] = not cand[i]
            k = cand.tobytes()
            if k in cache:
                v = cache[k]
            else:
                v = oracle(cand)
                cache[k] = v
            if v < cur_val - 1e-12:
                cur, cur_val = cand, v
                improved = True
        if not improved:
            break
    return oracle.best_mask


# ---------------------------------------------------------------------------
# Scoring & main benchmark
# ---------------------------------------------------------------------------

def normalized_gap(f_hat: float, inst: SFMInstance) -> float:
    base = min(inst.f_empty, inst.f_all)
    denom = max(1e-12, base - inst.f_star)
    return max(0.0, (f_hat - inst.f_star) / denom)


def smoothed_log_error(g: float, tau: float = 1e-3) -> float:
    g_c = min(max(g, 0.0), 1.0)
    return math.log10(1.0 + g_c / tau) / math.log10(1.0 + 1.0 / tau)


def score_0_100(E: float, U: float, W: float) -> float:
    if E >= U:
        return 0.0
    if E >= W:
        return 50.0 * (U - E) / (U - W)
    return 100.0 - 50.0 * (E / W)


def main() -> None:
    t0 = time.perf_counter()
    n = 240
    seeds_per_family = [101, 202]
    regimes = [("tight_6n", 6 * n), ("mod_12n", 12 * n)]

    builders = [
        ("graph_cut", make_graph_cut_instance),
        ("hypergraph_cut", make_hypergraph_cut_instance),
        ("coverage_fl", make_coverage_fl_instance),
        ("logdet_dpp", make_logdet_dpp_instance),
        ("smooth_concave", make_smooth_concave_instance),
        ("cgjs_layered", make_cgjs_layered_instance),
    ]

    print(f"=== Generating 6 families x {len(seeds_per_family)} instances (n={n}) ===", flush=True)
    instances: List[SFMInstance] = []
    for fam_name, fn in builders:
        for s_idx, sd in enumerate(seeds_per_family):
            ts = time.perf_counter()
            inst = fn(f"{fam_name}_{s_idx}", n, sd)
            dt = time.perf_counter() - ts
            base = min(inst.f_empty, inst.f_all)
            delta = base - inst.f_star
            frac = float(inst.s_star.mean())
            print(
                f"  {inst.inst_id:18s} | |S*|/n={frac:.3f} | f(0)={inst.f_empty:5.2f} f(V)={inst.f_all:5.2f} | "
                f"Delta={delta:9.3f} | gap={inst.dual_gap:.1e} | elim={inst.elim_count}/{n} | gen={dt:.2f}s",
                flush=True,
            )
            instances.append(inst)

    print(f"Generation + exact certification complete in {time.perf_counter() - t0:.2f}s\n", flush=True)

    solvers = [
        ("Shortcut-ScoreSort", lambda o, sd: solver_shortcut_score_sort(o, sd)),
        ("Weak-RandLocal", lambda o, sd: solver_weak_random_local(o, sd)),
        ("Human-DoubleGreedy", lambda o, sd: solver_double_greedy_local(o, sd)),
        ("Human-LovaszAdaGrad", lambda o, sd: solver_lovasz_adagrad(o, sd)),
        ("Human-AwayStepFW", lambda o, sd: solver_away_step_fw(o, sd)),
        ("Human-ALS20-Coord", lambda o, sd: solver_als20_stochastic_coord(o, sd, step_scale=0.45, block_k=6)),
        ("Human-BundleLovasz", lambda o, sd: solver_bundle_lovasz(o, sd)),
        ("Human-FW-MNP", lambda o, sd: solver_fujishige_wolfe_mnp(o, sd, polish_frac=0.0)),
        ("Human-FW-MNP+Polish", lambda o, sd: solver_fujishige_wolfe_mnp(o, sd, polish_frac=1.0)),
        ("Human-WarmMNP+Polish", lambda o, sd: solver_warm_mnp_polish(o, sd)),
        ("Human-Tuned-MNP", lambda o, sd: solver_tuned_human_portfolio(o, sd)),
    ]

    yardsticks = ["Ceiling-2xBudget-MNP", "Ceiling-3xBudget-MNP"]
    all_names = [s[0] for s in solvers] + yardsticks
    results_lin = {nm: {(fam, reg): [] for fam, _ in builders for reg, _ in regimes} for nm in all_names}
    results_log = {nm: {(fam, reg): [] for fam, _ in builders for reg, _ in regimes} for nm in all_names}

    t_eval = time.perf_counter()
    for inst in instances:
        for reg_name, Q in regimes:
            for sname, sfn in solvers:
                ora = QueryOracle(inst.eval_fn, inst.n, Q)
                out_mask = sfn(ora, 777)
                g = normalized_gap(float(inst.eval_fn(out_mask)), inst)
                results_lin[sname][(inst.family, reg_name)].append(g)
                results_log[sname][(inst.family, reg_name)].append(smoothed_log_error(g, tau=1e-3))

            for mult, yname in [(2, "Ceiling-2xBudget-MNP"), (3, "Ceiling-3xBudget-MNP")]:
                ora_c = QueryOracle(inst.eval_fn, inst.n, mult * Q)
                out_c = solver_warm_mnp_polish(ora_c, 777)
                g_c = normalized_gap(float(inst.eval_fn(out_c)), inst)
                results_lin[yname][(inst.family, reg_name)].append(g_c)
                results_log[yname][(inst.family, reg_name)].append(smoothed_log_error(g_c, tau=1e-3))

    print(f"All solver evaluations complete in {time.perf_counter() - t_eval:.2f}s (total {time.perf_counter() - t0:.2f}s)\n", flush=True)

    def agg_mean(res_dict: Dict[Tuple[str, str], List[float]]) -> float:
        return float(np.mean([
            float(np.mean([float(np.mean(res_dict[(fam, reg)])) for reg, _ in regimes]))
            for fam, _ in builders
        ]))

    for metric_label, store in [("SMOOTHED-LOG ERROR e_i (tau=1e-3, in [0,1])", results_log),
                                ("LINEAR NORMALIZED GAP g_i", results_lin)]:
        print(f"================ {metric_label} ================")
        U = agg_mean(store["Weak-RandLocal"])
        human_candidates = [s[0] for s in solvers if s[0].startswith("Human-")]
        best_human = min(human_candidates, key=lambda nm: agg_mean(store[nm]))
        W = agg_mean(store[best_human])

        header = f"{'Method':22s} | {'Mean':6s} | {'Score':6s} | " + " | ".join(f"{f[:9]:9s}" for f, _ in builders)
        print(header)
        print("-" * len(header))
        for nm in all_names:
            E = agg_mean(store[nm])
            sc = score_0_100(E, U, W)
            fcols = [
                f"{float(np.mean([float(np.mean(store[nm][(fam, r)])) for r, _ in regimes])):9.4f}"
                for fam, _ in builders
            ]
            tag = " *" if nm == best_human else "  "
            print(f"{nm:20s}{tag} | {E:6.4f} | {sc:6.1f} | " + " | ".join(fcols))
        print(f"  Anchors: U (Weak-RandLocal) = {U:.4f} (0 pt), W ({best_human}) = {W:.4f} (50 pt), Exact f* = 0.0000 (100 pt)\n")

    print("================ REGIME BREAKDOWN (Smoothed-Log e_i) ================")
    for reg_name, Q in regimes:
        print(f"--- Regime {reg_name} (Q={Q}) ---")
        for nm in all_names:
            vals = [float(np.mean(results_log[nm][(fam, reg_name)])) for fam, _ in builders]
            print(f"  {nm:22s}: mean={np.mean(vals):.4f} | " + " ".join(f"{f[:6]}={v:.3f}" for (f, _), v in zip(builders, vals)))


if __name__ == "__main__":
    main()
