"""Sparse, budgeted AMGr hierarchy construction (MacLachlan–Saad, 2007)."""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class Parameters:
    dominance: float
    degree: int
    width: int
    drop: float
    candidate_sweeps: int
    degree_ties: bool = False
    coarse_dominance: float | None = None
    aggressive: bool = False
    balance: float = 0.0


def canonical(A):
    A = A.tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    return A


def galerkin(A, P):
    G = canonical(P.T) @ A @ P
    return canonical((G + G.T) * 0.5)


def coarse_points(A, theta, min_coarse, degree_ties, max_coarse=None, balance=0.0):
    """AMGr Algorithm 3 with a lazy heap for the dynamic dominance ratios."""
    D = A.diagonal()
    W = abs(A)
    W.setdiag(0.0)
    W.eliminate_zeros()
    if balance:
        # Apply the same AMGr split to a diagonally equilibrated matrix. This
        # changes only the strength of the dominance requirement, not A or P.
        scale = np.power(D, -balance)
        D = D * scale
        W = canonical(W.multiply(scale[None, :]))
    n = len(D)
    ratio = (np.asarray(W.sum(axis=1)).ravel() / D).tolist()
    limit = 1.0 / theta - 1.0
    undecided = [v > limit + 1e-14 for v in ratio]
    # Equal dominance is common on graph Laplacians; use a fixed tie rule.
    tie = (-np.diff(W.indptr)).tolist() if degree_ties else [0] * n
    priority = [round(v, 12) for v in ratio]
    heap = [(-priority[i], tie[i], i) for i in range(n) if undecided[i]]
    heapq.heapify(heap)
    C = []
    diagonal = memoryview(D)
    B = W.T.tocsr() if balance else W
    ptr, idx, val = memoryview(B.indptr), memoryview(B.indices), memoryview(B.data)
    while heap and (max_coarse is None or len(C) < max_coarse):
        key, _, i = heapq.heappop(heap)
        if not undecided[i] or key != -priority[i]:
            continue
        C.append(i)
        undecided[i] = False
        for k in range(ptr[i], ptr[i + 1]):
            j = idx[k]
            if not undecided[j]:
                continue
            ratio[j] -= val[k] / diagonal[j]
            if ratio[j] <= limit + 1e-14:
                undecided[j] = False
            else:
                priority[j] = round(ratio[j], 12)
                heapq.heappush(heap, (-priority[j], tie[j], j))
    if len(C) < min_coarse:
        # Promoting F nodes cannot decrease the F-block diagonal dominance.
        eligible = np.ones(n, dtype=bool)
        eligible[C] = False
        extra = np.flatnonzero(eligible)
        C.extend(extra[np.argsort(np.asarray(ratio)[extra])[-(min_coarse - len(C)):]])
    return np.sort(np.asarray(C, dtype=np.int32))[:n - 1]


def filter_rows(P, width, drop):
    """Keep up to `width` largest entries above a relative drop threshold."""
    C = P.tocoo()
    order = np.lexsort((C.col, -np.abs(C.data), C.row))
    starts = np.repeat(P.indptr[:-1], np.diff(P.indptr))
    val = np.abs(C.data[order])
    keep = (np.arange(P.nnz) - starts < width) & (val >= drop * val[starts])
    selected = order[keep]
    return canonical(sp.csr_matrix((C.data[selected], (C.row[selected], C.col[selected])), shape=P.shape))


def interpolation(A, C, b, degree, width, drop):
    """Truncated Jacobi approximation to ideal interpolation, P_C = I."""
    n = A.shape[0]
    fine = np.ones(n, dtype=bool)
    fine[C] = False
    F = np.flatnonzero(fine)
    inv = (1.0 / A.diagonal()[F])[:, None]
    Aff = A[F, :][:, F]
    V = canonical(-A[F, :][:, C].multiply(inv))
    H = canonical(sp.eye(len(F), format="csr") - Aff.multiply(inv))
    W = V
    for _ in range(1, degree):
        W = filter_rows(canonical(H @ W + V), 2 * width, drop / 10.0)
    W = filter_rows(W, width, drop)

    # Fit the relaxed diffusion candidate after dropping, except on rows with
    # no usable coarse support or severe signed cancellation.
    prediction = W @ b[C]
    magnitude = abs(W) @ b[C]
    good = prediction > np.maximum(1e-12, 1e-3 * magnitude)
    scaling = np.divide(b[F], prediction, out=np.ones_like(prediction), where=good)
    W = W.multiply(np.minimum(scaling, 1e3)[:, None]).tocoo()
    return canonical(sp.csr_matrix(
        (np.r_[W.data, np.ones(len(C))], (np.r_[F[W.row], C], np.r_[W.col, np.arange(len(C))])),
        shape=(n, len(C)),
    ))


def hierarchy(A, cap, gamma_max, params, deadline):
    """Keep full Galerkin products and reserve enough work for a legal V-cycle."""
    levels, transfers, roots = [A], [], []
    remaining = int(gamma_max * A.nnz)
    b = np.ones(A.shape[0])
    inv = 1.0 / A.diagonal()
    for _ in range(params.candidate_sweeps):
        b = np.maximum(1e-4, b - 0.65 * inv * (A @ b))
    while A.shape[0] > cap:
        theta = params.dominance if not roots else params.coarse_dominance or params.dominance
        width = params.width
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("hierarchy setup time exhausted")
            C = coarse_points(A, theta, min(cap, A.shape[0] - 1), params.degree_ties, balance=params.balance)
            P = interpolation(A, C, b, params.degree, width, params.drop)
            Ac = galerkin(A, P)
            if params.aggressive and not roots and len(C) > 2 * cap:
                # Standard aggressive coarsening: compose two successive
                # C/F prolongators, then truncate/refit on the original rows.
                D = coarse_points(Ac, max(theta, 0.53), cap, params.degree_ties, balance=params.balance)
                Q = interpolation(Ac, D, b[C], params.degree, width, params.drop)
                C = C[D]
                P = filter_rows(canonical(P @ Q), width, params.drop)
                p_b = P @ b[C]
                scale = np.divide(b, p_b, out=np.ones_like(p_b), where=p_b > 1e-12)
                P = canonical(P.multiply(np.minimum(scale, 1e3)[:, None]))
                Ac = galerkin(A, P)
            cost = 3 * A.nnz + 2 * P.nnz
            tail = len(C)**2 if len(C) <= cap else max(
                4.1 * Ac.nnz, 3 * Ac.nnz + cap**2) + 2 * len(C)
            if cost + tail <= remaining:
                break
            if width > 1 and (len(C) <= cap or theta <= 0.501):
                width -= 1
            elif theta > 0.501:
                theta = 0.5 + 0.7 * (theta - 0.5)
            else:
                C, P, Ac = capped_level(A, cap, remaining, params)
                cost = 3 * A.nnz + 2 * P.nnz
                break
        levels.append(Ac)
        transfers.append(P)
        roots.append(C)
        remaining -= cost
        A, b = Ac, b[C]
    return levels, transfers, roots


def capped_level(A, cap, allowed, params):
    """The same greedy split, with the C-point count capped for a minimal cycle."""
    C = coarse_points(A, params.dominance, cap, params.degree_ties, max_coarse=cap)
    P = interpolation(A, C, np.ones(A.shape[0]), 3, 1, params.drop)
    if 3 * A.nnz + 2 * P.nnz + len(C)**2 > allowed:
        raise ValueError("cycle work too small for a capped reduction")
    return C, P, galerkin(A, P)
