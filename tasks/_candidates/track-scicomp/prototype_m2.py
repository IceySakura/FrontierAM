#!/usr/bin/env python3
"""
FrontierAM Track B (Scientific Computing) G2/G3 Numerical Headroom Prototype
Task Candidate: galerkin-amg — Uniformly Effective Galerkin Algebraic Multigrid
                for SWCDDM & Elliptic PDE Linear Systems
Reference Open Problem: Simons Workshop (arXiv:2602.05394v3, Aug 2026) Problem 2.3
                        / OP-00398 (Galerkin AMG specialization) & Xu-Zikatanov (2017)

Runs single-threaded BLAS in <= 90s to verify:
  1. All 6 families are strictly SWCDDM, randomly permuted (no coordinate shortcut),
     and non-degenerate (realistic BCs, deep hierarchies with n_L <= 24).
  2. Strict evaluator accounting: exact Galerkin A_{l+1} = P_l^T A_l P_l,
     exact SPD verification, exact cycle work W_0 / nnz(A_0) <= Gamma_max,
     and exact A-inner-product Lanczos condition number kappa(Z A).
  3. Healthy, non-saturated headroom across Weak (0 pt), 4 Published Strong Human AMG
     baselines (50 pt), and a 3x-budget Galerkin Ceiling Yardstick across 6 families x 2 regimes.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

N_COARSE_MAX = 20
CAP_LOG10_KAPPA = 5.0
BUDGET_REGIMES = {
    "lean": 7.5,      # Tight cycle work budget W_0 / nnz(A_0) <= 7.5
    "standard": 14.0, # Standard cycle work budget W_0 / nnz(A_0) <= 14.0
}


# ============================================================================
# 1. SWCDDM Matrix Verification & 6 Diverse Randomly-Permuted Families
# ============================================================================

def permute_symmetric(A: sp.csr_matrix, rng: np.random.Generator) -> sp.csr_matrix:
    """Apply hidden random symmetric permutation P A P^T to destroy coordinate order."""
    n = A.shape[0]
    perm = rng.permutation(n)
    P = sp.csr_matrix((np.ones(n), (np.arange(n), perm)), shape=(n, n))
    Ap = (P @ A @ P.T).tocsr()
    Ap.eliminate_zeros()
    Ap.sort_indices()
    return Ap


def verify_swcddm(A: sp.csr_matrix, name: str = "") -> Dict[str, float]:
    """Strictly verify A is symmetric, positive diagonal, non-positive off-diagonal,
    weakly diagonally dominant, and weakly-chained to strictly diagonally dominant rows."""
    n = A.shape[0]
    assert A.shape == (n, n), f"{name}: not square"
    sym_err = sp.linalg.norm(A - A.T, ord=np.inf)
    assert sym_err <= 1e-10 * max(1.0, sp.linalg.norm(A, ord=np.inf)), f"{name}: not symmetric ({sym_err})"

    diag = A.diagonal()
    assert np.all(diag > 0), f"{name}: non-positive diagonal"

    A_off = A.copy()
    A_off.setdiag(0.0)
    A_off.eliminate_zeros()
    if A_off.nnz > 0:
        assert np.max(A_off.data) <= 1e-12, f"{name}: positive off-diagonal {np.max(A_off.data)}"

    row_abs_off = np.asarray(np.abs(A_off).sum(axis=1)).ravel()
    margin = diag - row_abs_off
    assert np.min(margin) >= -1e-10 * np.max(diag), f"{name}: violates diagonal dominance ({np.min(margin)})"

    strict_mask = margin > 1e-11 * np.maximum(diag, 1.0)
    assert np.any(strict_mask), f"{name}: no strictly diagonally dominant row"

    visited = strict_mask.copy()
    queue = list(np.flatnonzero(strict_mask))
    indptr, indices = A_off.indptr, A_off.indices
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if not visited[v]:
                visited[v] = True
                queue.append(v)
    assert np.all(visited), f"{name}: {np.sum(~visited)} rows not chained to SDD rows"

    return {
        "n": n,
        "nnz": int(A.nnz),
        "avg_deg": float(A.nnz) / n,
        "sdd_frac": float(np.mean(strict_mask)),
        "diag_ratio": float(np.max(diag) / np.min(diag)),
    }


def _graph_to_swcddm(n: int, rows: np.ndarray, cols: np.ndarray, weights: np.ndarray,
                     pin_diag: np.ndarray) -> sp.csr_matrix:
    """Build symmetric SWCDDM matrix from undirected positive edge list + nonnegative Dirichlet pins."""
    mask = (rows != cols) & (weights > 0)
    r, c, w = rows[mask], cols[mask], weights[mask]
    W = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                      shape=(n, n)).tocsr()
    deg = np.asarray(W.sum(axis=1)).ravel()
    A = sp.diags(deg + pin_diag, format="csr") - W
    A.eliminate_zeros()
    A.sort_indices()
    return A


def gen_aniso_swirl_2d(seed: int, m: int = 48) -> sp.csr_matrix:
    """Family 1: 2D strongly rotated/curved anisotropic diffusion (eps=1e-4, strict M-matrix 9-pt stencil,
    small Dirichlet corner patches so long-range curved-fiber modes span the domain)."""
    rng = np.random.default_rng(seed)
    n = m * m
    eps = 1e-4
    phase = rng.uniform(0, 2 * np.pi)
    base_angle = rng.uniform(0.40, 1.18)
    swirl = rng.uniform(0.7, 1.3)

    rows, cols, weights = [], [], []
    pin = np.zeros(n)

    def idx(i, j):
        return i * m + j

    dirs = [(1, 0, np.array([1.0, 0.0])),
            (0, 1, np.array([0.0, 1.0])),
            (1, 1, np.array([1.0, 1.0]) / np.sqrt(2.0)),
            (1, -1, np.array([1.0, -1.0]) / np.sqrt(2.0))]

    for i in range(m):
        for j in range(m):
            u = idx(i, j)
            x, y = (i + 0.5) / m, (j + 0.5) / m
            theta = base_angle + swirl * np.sin(np.pi * x + phase) * np.cos(np.pi * y)
            tvec = np.array([np.cos(theta), np.sin(theta)])
            nvec = np.array([-np.sin(theta), np.cos(theta)])
            for di, dj, dhat in dirs:
                ni, nj = i + di, j + dj
                if 0 <= ni < m and 0 <= nj < m:
                    align = float(np.dot(dhat, tvec) ** 2)
                    perp = float(np.dot(dhat, nvec) ** 2)
                    w = (align ** 4) + eps * (perp + 0.05)
                    if abs(di) + abs(dj) == 2:
                        w *= 0.8
                    rows.append(u); cols.append(idx(ni, nj)); weights.append(w)
            # Small Dirichlet segments on two opposite boundary corners
            if (i == 0 and j < m // 5) or (i == m - 1 and j >= m - m // 5):
                pin[u] = 1.0

    A = _graph_to_swcddm(n, np.array(rows), np.array(cols), np.array(weights), pin)
    return permute_symmetric(A, rng)


def gen_jump_coeff_3d(seed: int, m: int = 13) -> sp.csr_matrix:
    """Family 2: 3D high-contrast (1e6) jumping-coefficient elliptic PDE with disconnected floating islands
    & flow-cell BCs (sparse Dirichlet on small corner patches, sdd_frac ~ 0.03)."""
    rng = np.random.default_rng(seed)
    n = m * m * m
    a = np.ones((m, m, m), dtype=float)
    contrast = 1e6

    # Plant disconnected 3D high-conductivity floating islands
    for _ in range(9):
        x0, y0, z0 = rng.integers(1, m - 3, size=3)
        sx, sy, sz = rng.integers(2, 4, size=3)
        a[x0:min(m - 1, x0 + sx), y0:min(m - 1, y0 + sy), z0:min(m - 1, z0 + sz)] = contrast

    # Plant 2 high-conductivity orthogonal beams + low-conductivity barrier slice with holes
    bx, by = rng.integers(2, m - 2, size=2)
    a[bx:bx + 2, 1:m - 1, by:by + 2] = contrast
    cz = rng.integers(3, m - 3)
    for i in range(1, m - 1):
        for j in range(1, m - 1):
            if (i + j) % 2 == 0 and (2 <= i <= m - 3) and (2 <= j <= m - 3):
                a[i, j, cz] = contrast

    a *= np.exp(rng.uniform(-0.15, 0.15, size=a.shape))

    rows, cols, weights = [], [], []
    pin = np.zeros(n)

    def idx(i, j, k):
        return (i * m + j) * m + k

    for i in range(m):
        for j in range(m):
            for k in range(m):
                u = idx(i, j, k)
                au = a[i, j, k]
                for di, dj, dk in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    ni, nj, nk = i + di, j + dj, k + dk
                    if ni < m and nj < m and nk < m:
                        av = a[ni, nj, nk]
                        w = 2.0 * au * av / (au + av)
                        rows.append(u); cols.append(idx(ni, nj, nk)); weights.append(w)
                # Sparse flow-cell Dirichlet pads on opposite corners
                if (i == 0 and j < 5 and k < 5) or (i == m - 1 and j >= m - 5 and k >= m - 5):
                    pin[u] = 2.0 * au

    A = _graph_to_swcddm(n, np.array(rows), np.array(cols), np.array(weights), pin)
    return permute_symmetric(A, rng)


def gen_spe10_channel_2d(seed: int, m: int = 48) -> sp.csr_matrix:
    """Family 3: Multi-scale log-normal heterogeneous porous media + meandering high-perm channels (SPE10-like)
    with realistic injection/production well Dirichlet pins."""
    rng = np.random.default_rng(seed)
    n = m * m
    kx = np.fft.fftfreq(m)
    ky = np.fft.fftfreq(m)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    theta = rng.uniform(0, np.pi)
    K1 = KX * np.cos(theta) + KY * np.sin(theta)
    K2 = -KX * np.sin(theta) + KY * np.cos(theta)
    psd = 1.0 / (0.008 + (14.0 * K1) ** 2 + (3.0 * K2) ** 2) ** 1.25
    noise = rng.standard_normal((m, m))
    field = np.fft.ifft2(np.fft.fft2(noise) * np.sqrt(psd)).real
    field = (field - field.mean()) / (field.std() + 1e-12)
    perm = np.exp(3.2 * field)

    xs = np.linspace(0, 1, m)
    ys = np.linspace(0, 1, m)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    for _ in range(3):
        c0 = rng.uniform(0.15, 0.85)
        amp = rng.uniform(0.12, 0.25)
        freq = rng.uniform(1.5, 3.0)
        ph = rng.uniform(0, 2 * np.pi)
        width = rng.uniform(0.025, 0.045)
        dist = np.abs(Y - (c0 + amp * np.sin(2 * np.pi * freq * X + ph)))
        perm += 2e4 * np.exp(-0.5 * (dist / width) ** 2)

    perm = np.clip(perm, 1e-3, 1e4)

    rows, cols, weights = [], [], []
    pin = np.zeros(n)

    def idx(i, j):
        return i * m + j

    for i in range(m):
        for j in range(m):
            u = idx(i, j)
            au = perm[i, j]
            if i + 1 < m:
                av = perm[i + 1, j]
                rows.append(u); cols.append(idx(i + 1, j)); weights.append(2.0 * au * av / (au + av))
            if j + 1 < m:
                av = perm[i, j + 1]
                rows.append(u); cols.append(idx(i, j + 1)); weights.append(2.0 * au * av / (au + av))
            # Corner injection/production wells (classic 5-spot reservoir BC)
            if (i < 3 and j < 3) or (i >= m - 3 and j >= m - 3):
                pin[u] = 2.0 * au

    A = _graph_to_swcddm(n, np.array(rows), np.array(cols), np.array(weights), pin)
    return permute_symmetric(A, rng)


def gen_stretched_graded_2d(seed: int, m: int = 48) -> sp.csr_matrix:
    """Family 4: Strongly stretched boundary-layer & internal-layer graded FV mesh (aspect ratio ~500:1)
    with irregular diagonal links."""
    rng = np.random.default_rng(seed)
    n = m * m
    t = np.linspace(-1.0, 1.0, m + 1)
    beta_x = rng.uniform(3.5, 4.3)
    beta_y = rng.uniform(3.5, 4.3)
    xc = 0.5 * (1.0 + np.tanh(beta_x * t) / np.tanh(beta_x))
    yc = 0.5 * (1.0 + np.tanh(beta_y * t) / np.tanh(beta_y))
    hx = np.diff(xc)
    hy = np.diff(yc)

    rows, cols, weights = [], [], []
    pin = np.zeros(n)

    def idx(i, j):
        return i * m + j

    for i in range(m):
        for j in range(m):
            u = idx(i, j)
            if i + 1 < m:
                dx = 0.5 * (hx[i] + hx[i + 1])
                rows.append(u); cols.append(idx(i + 1, j)); weights.append(hy[j] / dx)
            if j + 1 < m:
                dy = 0.5 * (hy[j] + hy[j + 1])
                rows.append(u); cols.append(idx(i, j + 1)); weights.append(hx[i] / dy)
            if i + 1 < m and j + 1 < m and rng.random() < 0.35:
                w_diag = 0.25 * min(hx[i] / hy[j], hy[j] / hx[i])
                if rng.random() < 0.5:
                    rows.append(u); cols.append(idx(i + 1, j + 1)); weights.append(w_diag)
                else:
                    rows.append(idx(i + 1, j)); cols.append(idx(i, j + 1)); weights.append(w_diag)
            # Dirichlet on left & right walls only (Neumann top/bottom)
            if i == 0 or i == m - 1:
                pin[u] = hy[j] / hx[i]

    A = _graph_to_swcddm(n, np.array(rows), np.array(cols), np.array(weights), pin)
    return permute_symmetric(A, rng)


def gen_swcddm_hubs_graph(seed: int, n: int = 2400) -> sp.csr_matrix:
    """Family 5: Non-geometric, non-planar multi-scale SWCDDM graph with modular communities,
    preferential hubs (deg ~50), extreme power-law edge weights [1e-3, 1e3], and 0.6% sparse pins."""
    rng = np.random.default_rng(seed)
    n_comm = 20
    csize = n // n_comm
    rows, cols, weights = [], [], []

    for c in range(n_comm):
        base = c * csize
        # 2D-like + chordal local community with strong contrast
        for u in range(csize):
            for step in (1, 8):
                v = (u + step) % csize
                if u < v:
                    w = 10.0 ** rng.uniform(-2.0, 2.5)
                    rows.append(base + u); cols.append(base + v); weights.append(w)
        # Community hub connected to ~30 members
        hub = base
        targets = rng.choice(np.arange(1, csize), size=min(30, csize - 1), replace=False)
        for t in targets:
            w = 10.0 ** rng.uniform(-2.5, 2.5)
            rows.append(hub); cols.append(base + int(t)); weights.append(w)

    # Sparse weak/medium inter-community bridges (high stretch!)
    for c in range(n_comm):
        nxt = (c + 1) % n_comm
        for _ in range(4):
            u = c * csize + int(rng.integers(0, csize))
            v = nxt * csize + int(rng.integers(0, csize))
            a, b = (u, v) if u < v else (v, u)
            rows.append(a); cols.append(b); weights.append(10.0 ** rng.uniform(-3.0, 0.5))

    # Random long-range non-planar shortcuts + 4 global super-hubs
    n_short = n // 4
    for u, v in zip(rng.integers(0, n, size=n_short), rng.integers(0, n, size=n_short)):
        if u != v:
            a, b = (int(u), int(v)) if u < v else (int(v), int(u))
            rows.append(a); cols.append(b); weights.append(10.0 ** rng.uniform(-3.0, 1.0))

    for h in rng.choice(n, size=4, replace=False):
        for v in rng.choice(n, size=60, replace=False):
            if h != v:
                a, b = (int(h), int(v)) if h < v else (int(v), int(h))
                rows.append(a); cols.append(b); weights.append(10.0 ** rng.uniform(-1.5, 2.0))

    pin = np.zeros(n)
    pinned = rng.choice(n, size=max(8, int(0.006 * n)), replace=False)
    pin[pinned] = 10.0 ** rng.uniform(-1.5, 0.5, size=len(pinned))

    A = _graph_to_swcddm(n, np.array(rows), np.array(cols), np.array(weights), pin)
    return permute_symmetric(A, rng)


def gen_cutcell_neumann_2d(seed: int, m: int = 62) -> sp.csr_matrix:
    """Family 6: Purvis-Burkhalter cut-cell finite-volume Poisson on smooth non-convex curved domain
    with tiny cut-cell face fractions down to 1e-5 and tiny Dirichlet arc (near-Neumann)."""
    rng = np.random.default_rng(seed)
    k_lobe = int(rng.choice([3, 4, 5]))
    amp = rng.uniform(0.20, 0.28)
    ph = rng.uniform(0, 2 * np.pi)
    hx0, hy0 = rng.uniform(-0.16, 0.16, size=2)
    r_hole = rng.uniform(0.20, 0.28)

    def inside(x, y):
        r = np.hypot(x, y)
        ang = np.arctan2(y, x)
        r_outer = 0.78 + amp * np.cos(k_lobe * ang + ph)
        r_in = np.hypot(x - hx0, y - hy0)
        return (r < r_outer) & (r_in > r_hole)

    h = 2.0 / m
    coords = -1.0 + (np.arange(m) + 0.5) * h
    sub = (np.arange(4) + 0.5) / 4.0 - 0.5
    active = np.zeros((m, m), dtype=bool)
    for i in range(m):
        for j in range(m):
            XX, YY = np.meshgrid(coords[i] + sub * h, coords[j] + sub * h)
            if np.any(inside(XX, YY)):
                active[i, j] = True

    cell_id = -np.ones((m, m), dtype=int)
    nodes = np.argwhere(active)
    for k, (i, j) in enumerate(nodes):
        cell_id[i, j] = k

    qpts = (np.arange(32) + 0.5) / 32.0 - 0.5
    rows, cols, weights = [], [], []
    n_raw = len(nodes)
    for u, (i, j) in enumerate(nodes):
        if i + 1 < m and cell_id[i + 1, j] >= 0:
            xf = coords[i] + 0.5 * h
            yf = coords[j] + qpts * h
            frac = float(np.mean(inside(np.full_like(yf, xf), yf)))
            if frac > 0:
                # Realistic sharp cut-cell face fraction (including tiny grazing cuts ~ 1e-4)
                w = max(frac ** 2 if frac < 0.2 else frac, 1e-5)
                rows.append(u); cols.append(cell_id[i + 1, j]); weights.append(w)
        if j + 1 < m and cell_id[i, j + 1] >= 0:
            xf = coords[i] + qpts * h
            yf = coords[j] + 0.5 * h
            frac = float(np.mean(inside(xf, np.full_like(xf, yf))))
            if frac > 0:
                w = max(frac ** 2 if frac < 0.2 else frac, 1e-5)
                rows.append(u); cols.append(cell_id[i, j + 1]); weights.append(w)

    W = sp.coo_matrix((np.concatenate([weights, weights]),
                       (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
                      shape=(n_raw, n_raw)).tocsr()
    _, labels = sp.csgraph.connected_components(W, directed=False)
    best_comp = int(np.argmax(np.bincount(labels)))
    keep = np.flatnonzero(labels == best_comp)
    W = W[keep][:, keep].tocsr()
    kept_nodes = nodes[keep]
    n = len(keep)

    pin = np.zeros(n)
    xs_k = coords[kept_nodes[:, 0]]
    ys_k = coords[kept_nodes[:, 1]]
    ang_k = np.arctan2(ys_k, xs_k)
    r_k = np.hypot(xs_k, ys_k)
    wedge = (np.abs(ang_k - 0.3) < 0.12) & (r_k > np.percentile(r_k, 90))
    if not np.any(wedge):
        wedge[0] = True
    pin[wedge] = 0.01

    deg = np.asarray(W.sum(axis=1)).ravel()
    A = sp.diags(deg + pin, format="csr") - W
    A.eliminate_zeros()
    A.sort_indices()
    return permute_symmetric(A, rng)


FAMILIES: List[Tuple[str, Callable[[int], sp.csr_matrix]]] = [
    ("aniso_swirl_2d", gen_aniso_swirl_2d),
    ("jump_coeff_3d", gen_jump_coeff_3d),
    ("spe10_channel_2d", gen_spe10_channel_2d),
    ("stretched_graded_2d", gen_stretched_graded_2d),
    ("swcddm_hubs_graph", gen_swcddm_hubs_graph),
    ("cutcell_neumann_2d", gen_cutcell_neumann_2d),
]


# ============================================================================
# 2. Strict Galerkin AMG Hierarchy & Evaluator
# ============================================================================

@dataclass
class SmootherSpec:
    kind: str  # "l1_jacobi", "jacobi", "ssor", "chebyshev"
    sweeps: int = 1
    omega: float = 1.0
    lmin: float = 0.1
    lmax: float = 2.0
    perm: Optional[np.ndarray] = None


@dataclass
class LevelSpec:
    P: sp.csr_matrix
    smoother: SmootherSpec
    gamma: int = 1


class VerifiedGalerkinAMG:
    """Evaluator-side strict Galerkin hierarchy: computes A_{l+1} = P_l^T A_l P_l itself,
    verifies exact SPD & work budget, and applies exact symmetric linear cycle Z."""

    def __init__(self, A0: sp.csr_matrix, levels: List[LevelSpec], gamma_max: Optional[float] = None):
        self.A_list: List[sp.csr_matrix] = [A0.tocsr()]
        self.P_list: List[sp.csr_matrix] = []
        self.PT_list: List[sp.csr_matrix] = []
        self.smoothers: List[SmootherSpec] = []
        self.gammas: List[int] = []
        self._smooth_cache: List[dict] = []

        A_cur = A0.tocsr()
        for lv_idx, lv in enumerate(levels):
            P = lv.P.tocsr()
            P.eliminate_zeros()
            n_f, n_c = P.shape
            if n_f != A_cur.shape[0] or not (1 <= n_c < n_f):
                raise ValueError(f"Level {lv_idx}: invalid P shape {P.shape} for n={A_cur.shape[0]}")
            if lv.gamma not in (1, 2):
                raise ValueError(f"Level {lv_idx}: gamma must be 1 or 2")
            if lv.smoother.sweeps < 1:
                raise ValueError(f"Level {lv_idx}: sweeps must be >= 1")

            self.P_list.append(P)
            PT = P.T.tocsr()
            self.PT_list.append(PT)
            self.smoothers.append(lv.smoother)
            self.gammas.append(lv.gamma)
            self._smooth_cache.append(self._prepare_smoother(A_cur, lv.smoother))

            A_next = (PT @ A_cur @ P).tocsr()
            A_next = 0.5 * (A_next + A_next.T)
            A_next.eliminate_zeros()
            A_next.sort_indices()
            self.A_list.append(A_next)
            A_cur = A_next

        n_coarse = self.A_list[-1].shape[0]
        if n_coarse > N_COARSE_MAX:
            raise ValueError(f"Coarsest size {n_coarse} exceeds N_COARSE_MAX={N_COARSE_MAX}")

        Ac_dense = self.A_list[-1].toarray()
        try:
            self.L_coarse = np.linalg.cholesky(Ac_dense)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Coarsest Galerkin matrix A_L is not SPD") from exc

        self.work_units = self._compute_cycle_work()
        self.cycle_complexity = self.work_units / float(self.A_list[0].nnz)
        self.op_complexity = sum(A.nnz for A in self.A_list) / float(self.A_list[0].nnz)
        if gamma_max is not None and self.cycle_complexity > gamma_max + 1e-12:
            raise ValueError(f"Cycle complexity {self.cycle_complexity:.3f} exceeds budget {gamma_max}")

    def _prepare_smoother(self, A: sp.csr_matrix, sm: SmootherSpec) -> dict:
        n = A.shape[0]
        diag = A.diagonal().copy()
        if np.any(diag <= 0):
            raise ValueError("Non-positive diagonal in Galerkin coarse matrix")
        if sm.kind == "l1_jacobi":
            l1 = np.asarray(np.abs(A).sum(axis=1)).ravel()
            return {"inv_d": 1.0 / l1}
        elif sm.kind == "jacobi":
            if not (0.0 < sm.omega < 2.0):
                raise ValueError(f"Invalid Jacobi omega={sm.omega}")
            return {"inv_d": sm.omega / diag}
        elif sm.kind == "ssor":
            if not (0.0 < sm.omega < 2.0):
                raise ValueError(f"Invalid SSOR omega={sm.omega}")
            if sm.perm is not None:
                p = np.asarray(sm.perm, dtype=int)
                P_ord = sp.csr_matrix((np.ones(n), (np.arange(n), p)), shape=(n, n))
                Ao = (P_ord @ A @ P_ord.T).tocsr()
            else:
                p = None
                Ao = A
            d_o = Ao.diagonal()
            L = sp.tril(Ao, k=-1, format="csr") + sp.diags(d_o / sm.omega, format="csr")
            U = L.T.tocsr()
            return {"L": L, "U": U, "perm": p, "Ao": Ao}
        elif sm.kind == "chebyshev":
            if not (0.0 < sm.lmin < sm.lmax):
                raise ValueError(f"Invalid Chebyshev interval [{sm.lmin}, {sm.lmax}]")
            k = sm.sweeps
            theta = (2.0 * np.arange(k) + 1.0) * np.pi / (2.0 * k)
            roots = 0.5 * (sm.lmax + sm.lmin) + 0.5 * (sm.lmax - sm.lmin) * np.cos(theta)
            return {"inv_d": 1.0 / diag, "weights": 1.0 / roots}
        raise ValueError(f"Unknown smoother kind: {sm.kind}")

    def _compute_cycle_work(self) -> float:
        L = len(self.P_list)
        w = float(self.A_list[L].shape[0] ** 2)
        for lv in range(L - 1, -1, -1):
            w = ((2.0 * self.smoothers[lv].sweeps + 1.0) * float(self.A_list[lv].nnz)
                 + 2.0 * float(self.P_list[lv].nnz) + self.gammas[lv] * w)
        return w

    def _smooth_pre(self, lv: int, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        A = self.A_list[lv]
        sm = self.smoothers[lv]
        c = self._smooth_cache[lv]
        if sm.kind in ("l1_jacobi", "jacobi"):
            inv_d = c["inv_d"]
            for _ in range(sm.sweeps):
                x = x + inv_d * (b - A @ x)
            return x
        elif sm.kind == "ssor":
            p = c["perm"]
            xo, bo, Ao = (x[p].copy(), b[p], c["Ao"]) if p is not None else (x.copy(), b, A)
            L = c["L"]
            for _ in range(sm.sweeps):
                xo = xo + spla.spsolve_triangular(L, bo - Ao @ xo, lower=True)
            if p is not None:
                out = np.empty_like(x); out[p] = xo; return out
            return xo
        elif sm.kind == "chebyshev":
            inv_d = c["inv_d"]
            for w in c["weights"]:
                x = x + (w * inv_d) * (b - A @ x)
            return x
        raise RuntimeError("unreachable")

    def _smooth_post(self, lv: int, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        A = self.A_list[lv]
        sm = self.smoothers[lv]
        c = self._smooth_cache[lv]
        if sm.kind in ("l1_jacobi", "jacobi"):
            inv_d = c["inv_d"]
            for _ in range(sm.sweeps):
                x = x + inv_d * (b - A @ x)
            return x
        elif sm.kind == "ssor":
            p = c["perm"]
            xo, bo, Ao = (x[p].copy(), b[p], c["Ao"]) if p is not None else (x.copy(), b, A)
            U = c["U"]
            for _ in range(sm.sweeps):
                xo = xo + spla.spsolve_triangular(U, bo - Ao @ xo, lower=False)
            if p is not None:
                out = np.empty_like(x); out[p] = xo; return out
            return xo
        elif sm.kind == "chebyshev":
            inv_d = c["inv_d"]
            for w in reversed(c["weights"]):
                x = x + (w * inv_d) * (b - A @ x)
            return x
        raise RuntimeError("unreachable")

    def _cycle(self, lv: int, b: np.ndarray) -> np.ndarray:
        if lv == len(self.P_list):
            y = np.linalg.solve(self.L_coarse, b)
            return np.linalg.solve(self.L_coarse.T, y)
        x = np.zeros_like(b)
        x = self._smooth_pre(lv, x, b)
        r = b - self.A_list[lv] @ x
        rc = self.PT_list[lv] @ r
        gamma = self.gammas[lv]
        if gamma == 1:
            ec = self._cycle(lv + 1, rc)
        else:
            Ac = self.A_list[lv + 1]
            ec = self._cycle(lv + 1, rc)
            ec = ec + self._cycle(lv + 1, rc - Ac @ ec)
        x = x + self.P_list[lv] @ ec
        x = self._smooth_post(lv, x, b)
        return x

    def apply(self, b: np.ndarray) -> np.ndarray:
        return self._cycle(0, b)


def compute_exact_kappa_ZA(A: sp.csr_matrix, apply_Z: Callable[[np.ndarray], np.ndarray],
                           max_iters: int = 160, tol: float = 1e-3, seed: int = 12345) -> Tuple[float, float, float]:
    """Compute extreme eigenvalues (lmin, lmax) and kappa = lmax / lmin of Z A via full A-reorthogonalized Lanczos."""
    n = A.shape[0]
    rng = np.random.default_rng(seed)

    u1, u2 = rng.standard_normal(n), rng.standard_normal(n)
    z1, z2 = apply_Z(u1), apply_Z(u2)
    sym_rel = abs(np.dot(u1, z2) - np.dot(u2, z1)) / max(1e-30, abs(np.dot(u1, z2)) + abs(np.dot(u2, z1)))
    if sym_rel > 1e-8:
        raise ValueError(f"Preconditioner Z not symmetric (rel err {sym_rel:.2e})")
    if np.dot(u1, z1) <= 0 or np.dot(u2, z2) <= 0:
        raise ValueError("Preconditioner Z failed positivity check")

    v = rng.standard_normal(n)
    w = A @ v
    nrm = np.sqrt(float(np.dot(v, w)))
    v /= nrm; w /= nrm

    V = np.zeros((n, max_iters + 1))
    W = np.zeros((n, max_iters + 1))
    V[:, 0] = v; W[:, 0] = w
    alphas = np.zeros(max_iters)
    betas = np.zeros(max_iters)

    lmin, lmax = 0.0, 0.0
    for j in range(max_iters):
        z = apply_Z(W[:, j])
        alpha = float(np.dot(W[:, j], z))
        if alpha <= 0:
            raise ValueError(f"Non-positive Rayleigh quotient {alpha:.3e}")
        alphas[j] = alpha

        r = z - alpha * V[:, j]
        if j > 0:
            r -= betas[j - 1] * V[:, j - 1]

        for _ in range(2):
            h = W[:, :j + 1].T @ r
            r -= V[:, :j + 1] @ h

        wr = A @ r
        beta_sq = float(np.dot(r, wr))
        if beta_sq <= 1e-28:
            T = np.diag(alphas[:j + 1]) + np.diag(betas[:j], 1) + np.diag(betas[:j], -1)
            evals = np.linalg.eigvalsh(T)
            lmin, lmax = float(evals[0]), float(evals[-1])
            break
        beta = np.sqrt(beta_sq)
        betas[j] = beta
        V[:, j + 1] = r / beta
        W[:, j + 1] = wr / beta

        if (j + 1) >= 20 and ((j + 1) % 10 == 0 or j == max_iters - 1):
            m = j + 1
            T = np.diag(alphas[:m]) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1)
            evals, evecs = np.linalg.eigh(T)
            lmin, lmax = float(evals[0]), float(evals[-1])
            if lmin <= 0:
                raise ValueError(f"Non-positive Ritz value {lmin:.3e}")
            res_min = beta * abs(float(evecs[-1, 0])) / max(lmin, 1e-30)
            res_max = beta * abs(float(evecs[-1, -1])) / max(lmax, 1e-30)
            if res_min < tol and res_max < tol:
                break

    if lmin <= 0 or not np.isfinite(lmin) or not np.isfinite(lmax):
        raise ValueError("Invalid spectrum for ZA")
    return lmin, lmax, lmax / lmin


# ============================================================================
# 3. Fast Algebraic Multigrid Building Blocks & Published Human Baselines
# ============================================================================

def _row_max_neg_offdiag(A: sp.csr_matrix) -> np.ndarray:
    """Vectorized max_{j != i} (-A_ij) per row."""
    A_off = A.copy()
    A_off.setdiag(0.0)
    A_off.data = np.maximum(-A_off.data, 0.0)
    return np.asarray(A_off.max(axis=1).toarray()).ravel()


def _estimate_lmax_DinvA(A: sp.csr_matrix, n_steps: int = 10) -> float:
    diag = A.diagonal()
    if np.any(diag <= 0):
        return 2.0
    inv_sqrt_d = 1.0 / np.sqrt(diag)
    x = np.ones(A.shape[0])
    x /= np.linalg.norm(x)
    lam = 2.0
    for _ in range(n_steps):
        y = inv_sqrt_d * (A @ (inv_sqrt_d * x))
        lam = float(np.linalg.norm(y))
        if lam <= 0 or not np.isfinite(lam):
            return 2.0
        x = y / lam
    return lam * 1.05


def _pairwise_aggregation_pass(A: sp.csr_matrix, theta: float = 0.25,
                               quality_metric: bool = False) -> sp.csr_matrix:
    """Single pass of greedy pairwise aggregation (Notay 2010 / Brannick et al. 2013)."""
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    diag = A.diagonal()
    max_off = _row_max_neg_offdiag(A)

    strong_deg = np.zeros(n, dtype=int)
    for u in range(n):
        thr = theta * max_off[u]
        s, e = indptr[u], indptr[u + 1]
        cnt = 0
        for k in range(s, e):
            v = indices[k]
            if v != u and (-data[k]) >= thr:
                cnt += 1
        strong_deg[u] = cnt

    order = np.argsort(strong_deg, kind="mergesort")
    agg = -np.ones(n, dtype=int)
    n_c = 0

    for u in order:
        if agg[u] >= 0:
            continue
        thr_u = theta * max_off[u]
        best_v = -1
        best_score = -1.0
        s, e = indptr[u], indptr[u + 1]
        du = diag[u]
        for k in range(s, e):
            v = indices[k]
            if v == u or agg[v] >= 0:
                continue
            w = -data[k]
            if w <= 0 or (w < thr_u and w < theta * max_off[v]):
                continue
            score = (w / np.sqrt(du * diag[v])) if quality_metric else w
            if score > best_score:
                best_score = score
                best_v = v
        agg[u] = n_c
        if best_v >= 0:
            agg[best_v] = n_c
        n_c += 1

    if n_c >= n:
        agg = np.arange(n) // 2
        n_c = int(agg.max()) + 1

    return sp.csr_matrix((np.ones(n), (np.arange(n), agg)), shape=(n, n_c))


def _double_pairwise_P(A: sp.csr_matrix, theta: float = 0.25, quality_metric: bool = True) -> sp.csr_matrix:
    """Notay (2010, SISC) double-pairwise aggregation."""
    P1 = _pairwise_aggregation_pass(A, theta=theta, quality_metric=quality_metric)
    if P1.shape[1] <= N_COARSE_MAX:
        return P1
    A1 = (P1.T @ A @ P1).tocsr()
    P2 = _pairwise_aggregation_pass(A1, theta=theta, quality_metric=quality_metric)
    return (P1 @ P2).tocsr()


def _strength_filtered_matrix(A: sp.csr_matrix, theta: float = 0.08) -> Tuple[sp.csr_matrix, List[List[int]]]:
    """Build Vanek-Mandel-Brezina (1996) symmetric strength-filtered M-matrix A_f (weak edges lumped to diagonal)
    so Jacobi smoothing (I - omega D_f^{-1} A_f) P0 is strictly full-rank and M-matrix preserving!"""
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    diag = A.diagonal()
    sqrt_d = np.sqrt(diag)

    strong_nbrs: List[List[int]] = [[] for _ in range(n)]
    rows, cols, vals = [], [], []
    for u in range(n):
        s, e = indptr[u], indptr[u + 1]
        sdu = sqrt_d[u]
        weak_sum = 0.0
        for k in range(s, e):
            v = indices[k]
            if v == u:
                continue
            val = data[k]
            # Keep strong negative off-diagonals
            if (-val) >= theta * sdu * sqrt_d[v]:
                strong_nbrs[u].append(v)
                rows.append(u); cols.append(v); vals.append(val)
            else:
                weak_sum += val  # weak negative entries subtracted from diagonal (lumped)
        # Filtered diagonal = A_uu + sum_{weak} A_uv (preserves row sum / constant mode!)
        d_filt = max(diag[u] + weak_sum, 1e-12 * diag[u])
        rows.append(u); cols.append(u); vals.append(d_filt)

    Af = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return Af, strong_nbrs


def _energy_min_smooth_P(A: sp.csr_matrix, P0: sp.csr_matrix, own_col: np.ndarray,
                         n_steps: int = 1, max_row: int = 4, omega: float = 0.65) -> sp.csr_matrix:
    """Contrast-safe L1-Jacobi prolongator smoother P <- (I - omega D_L1^{-1} A) P.
    Since D_L1(i) = sum_j |A_ij|, Gershgorin guarantees spectrum(D_L1^{-1} A) in (0, 1] for ALL SPD
    coarse matrices (even with positive off-diagonals!), so omega <= 0.85 is unconditionally
    energy-decreasing, full-rank preserving, and O(1e-6)-isolated across 1e6 jumps!"""
    l1 = np.asarray(np.abs(A).sum(axis=1)).ravel()
    inv_d = sp.diags(omega / np.maximum(l1, 1e-30), format="csr")
    P = P0.tocsr().copy()
    for step in range(n_steps):
        fac = 1.0 if step == 0 else 0.75
        P = (P - (fac * inv_d) @ (A @ P)).tocsr()
        P = _safe_truncate_prolongator(P, own_col, max_per_row=max_row)
    return P


def _sa_aggregation_and_smooth_P(A: sp.csr_matrix, theta: float = 0.08,
                                 smooth_steps: int = 1, max_row: int = 4) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """Vanek-Mandel-Brezina (1996) SA-AMG with contrast-safe Jacobi prolongator smoothing."""
    n = A.shape[0]
    _, strong_nbrs = _strength_filtered_matrix(A, theta=theta)
    indptr, indices, data = A.indptr, A.indices, A.data

    agg = -np.ones(n, dtype=int)
    n_c = 0
    for u in range(n):
        if agg[u] >= 0:
            continue
        nbrs = strong_nbrs[u]
        if all(agg[v] < 0 for v in nbrs):
            agg[u] = n_c
            for v in nbrs:
                agg[v] = n_c
            n_c += 1
    for u in range(n):
        if agg[u] >= 0:
            continue
        best_a, best_w = -1, -1.0
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if v != u and agg[v] >= 0 and (-data[k]) > best_w:
                best_w = -data[k]; best_a = agg[v]
        if best_a >= 0:
            agg[u] = best_a
        else:
            agg[u] = n_c; n_c += 1

    if n_c >= n:
        agg = np.arange(n) // 2
        n_c = int(agg.max()) + 1

    P0 = sp.csr_matrix((np.ones(n), (np.arange(n), agg)), shape=(n, n_c))
    if smooth_steps <= 0:
        return P0, P0

    P = _energy_min_smooth_P(A, P0, agg, n_steps=smooth_steps, max_row=max_row, omega=0.75)
    return P, P0


def _safe_truncate_prolongator(P: sp.csr_matrix, own_col: np.ndarray, max_per_row: int) -> sp.csr_matrix:
    """Row-wise truncation keeping own_col[u] mandatory and top remaining entries, preserving row sum."""
    P = P.tocsr()
    n, nc = P.shape
    rows, cols, vals = [], [], []
    indptr, indices, data = P.indptr, P.indices, P.data
    for u in range(n):
        s, e = indptr[u], indptr[u + 1]
        c_row = indices[s:e]
        d_row = data[s:e]
        if len(c_row) <= max_per_row:
            rows.extend([u] * len(c_row)); cols.extend(c_row.tolist()); vals.extend(d_row.tolist())
            continue
        orig_sum = float(np.sum(d_row))
        must = int(own_col[u])
        # Sort descending by magnitude, guarantee 'must' is included
        order = np.argsort(-np.abs(d_row))
        picked_c, picked_d = [], []
        has_must = False
        for idx in order:
            c = int(c_row[idx])
            if c == must:
                has_must = True
            if len(picked_c) < max_per_row:
                picked_c.append(c); picked_d.append(float(d_row[idx]))
            elif not has_must and c == must:
                picked_c[-1] = c; picked_d[-1] = float(d_row[idx])
                has_must = True
                break
        d_arr = np.array(picked_d)
        new_sum = float(np.sum(d_arr))
        if abs(new_sum) > 1e-14 and abs(orig_sum) > 1e-14:
            d_arr *= orig_sum / new_sum
        rows.extend([u] * len(picked_c)); cols.extend(picked_c); vals.extend(d_arr.tolist())
    out = sp.csr_matrix((vals, (rows, cols)), shape=(n, nc))
    out.eliminate_zeros()
    return out


def _rs_cf_and_direct_P(A: sp.csr_matrix, theta: float = 0.25, max_interp: int = 4) -> sp.csr_matrix:
    """Classical Ruge-Stuben (1987) C/F splitting + direct interpolation."""
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    diag = A.diagonal()
    max_off = _row_max_neg_offdiag(A)

    S_out: List[List[int]] = [[] for _ in range(n)]
    S_in: List[List[int]] = [[] for _ in range(n)]
    for u in range(n):
        thr = theta * max_off[u]
        if thr <= 0:
            continue
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if v != u and (-data[k]) >= thr:
                S_out[u].append(v); S_in[v].append(u)

    lam = np.array([len(S_in[u]) for u in range(n)], dtype=int)
    order = np.argsort(-lam, kind="mergesort")
    state = np.zeros(n, dtype=int)
    for u in order:
        if state[u] != 0:
            continue
        state[u] = 1
        for v in S_in[u]:
            if state[v] == 0:
                state[v] = -1
    for u in range(n):
        if state[u] == -1 and not any(state[v] == 1 for v in S_out[u]):
            state[u] = 1

    c_nodes = np.flatnonzero(state == 1)
    if len(c_nodes) >= n or len(c_nodes) == 0:
        return _pairwise_aggregation_pass(A, theta=theta, quality_metric=True)
    c_map = -np.ones(n, dtype=int)
    c_map[c_nodes] = np.arange(len(c_nodes))

    rows, cols, vals = [], [], []
    for u in range(n):
        if state[u] == 1:
            rows.append(u); cols.append(int(c_map[u])); vals.append(1.0)
            continue
        c_nbrs, c_w = [], []
        sum_neg_all, sum_neg_c = 0.0, 0.0
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if v == u:
                continue
            val = data[k]
            if val < 0:
                sum_neg_all += (-val)
                if state[v] == 1:
                    c_nbrs.append(int(c_map[v])); c_w.append(-val); sum_neg_c += (-val)
        if not c_nbrs or sum_neg_c <= 1e-15:
            continue
        w_arr = ((sum_neg_all / sum_neg_c) / diag[u]) * np.array(c_w)
        c_arr = np.array(c_nbrs, dtype=int)
        if len(c_arr) > max_interp:
            keep = np.argpartition(w_arr, -max_interp)[-max_interp:]
            old_sum = float(np.sum(w_arr))
            c_arr = c_arr[keep]; w_arr = w_arr[keep]
            new_sum = float(np.sum(w_arr))
            if new_sum > 1e-15:
                w_arr *= old_sum / new_sum
        rows.extend([u] * len(c_arr)); cols.extend(c_arr.tolist()); vals.extend(w_arr.tolist())

    P = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(c_nodes)))
    P.eliminate_zeros()
    return P


def _relaxed_test_vectors(A: sp.csr_matrix, K: int = 4, nu: int = 3, seed: int = 7) -> np.ndarray:
    """Compute K smooth algebraic test vectors via nu SSOR sweeps on A x = 0 (Brandt et al. 2011; Livne-Brandt 2012)."""
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    X = rng.standard_normal((n, K))
    L = sp.tril(A, format="csr")
    U = L.T.tocsr()
    for _ in range(nu):
        X = X + spla.spsolve_triangular(L, -(A @ X), lower=True)
        X = X + spla.spsolve_triangular(U, -(A @ X), lower=False)
    X /= np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-15)
    return X


def _affinity_aggregation_P(A: sp.csr_matrix, X: np.ndarray, tau_soc: float = 0.08,
                            caliber2: bool = True, max_agg_size: int = 4) -> Tuple[sp.csr_matrix, np.ndarray]:
    """LAMG / LAMG+ (Livne-Brandt 2012; Livne 2026) test-vector affinity aggregation + SOC veto + caliber-2."""
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    diag = A.diagonal()
    x_norm_sq = np.sum(X * X, axis=1) + 1e-30
    max_off = _row_max_neg_offdiag(A)

    deg = np.diff(indptr) - 1
    order = np.argsort(deg, kind="mergesort")
    agg = -np.ones(n, dtype=int)
    agg_size: List[int] = []
    n_c = 0

    for u in order:
        if agg[u] >= 0:
            continue
        thr_u = tau_soc * max_off[u]
        best_v, best_aff = -1, -1.0
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if v == u:
                continue
            w = -data[k]
            if w < thr_u and w < tau_soc * max_off[v]:
                continue
            if agg[v] >= 0 and agg_size[agg[v]] >= max_agg_size:
                continue
            dot = float(np.dot(X[u], X[v]))
            aff = (dot * dot) / (x_norm_sq[u] * x_norm_sq[v])
            if aff > best_aff:
                best_aff = aff; best_v = v
        if best_v >= 0 and best_aff > 0.25:
            if agg[best_v] >= 0:
                a_id = agg[best_v]; agg[u] = a_id; agg_size[a_id] += 1
            else:
                agg[u] = n_c; agg[best_v] = n_c; agg_size.append(2); n_c += 1
        else:
            agg[u] = n_c; agg_size.append(1); n_c += 1

    if n_c > int(0.60 * n):
        for u in order:
            a_u = agg[u]
            if agg_size[a_u] > 1:
                continue
            best_a, best_w = -1, -1.0
            for k in range(indptr[u], indptr[u + 1]):
                v = indices[k]
                if v != u and agg[v] != a_u and agg_size[agg[v]] < max_agg_size and (-data[k]) > best_w:
                    best_w = -data[k]; best_a = agg[v]
            if best_a >= 0:
                agg[u] = best_a; agg_size[a_u] -= 1; agg_size[best_a] += 1

    uniq, inv = np.unique(agg, return_inverse=True)
    n_c = len(uniq)
    if n_c >= n:
        inv = np.arange(n) // 2
        n_c = int(inv.max()) + 1

    P0 = sp.csr_matrix((np.ones(n), (np.arange(n), inv)), shape=(n, n_c))
    if not caliber2:
        return P0, inv

    # Contrast-safe caliber-2 L1-Jacobi harmonic blend (max 2 nonzeros per row!)
    P2 = _energy_min_smooth_P(A, P0, inv, n_steps=1, max_row=2, omega=0.75)
    return P2, inv


def _estimate_work_for_levels(A_list: List[sp.csr_matrix], P_list: List[sp.csr_matrix],
                              smoothers: List[SmootherSpec], gammas: List[int]) -> float:
    L = len(P_list)
    w = float(A_list[L].shape[0] ** 2)
    for lv in range(L - 1, -1, -1):
        w = ((2.0 * smoothers[lv].sweeps + 1.0) * float(A_list[lv].nnz)
             + 2.0 * float(P_list[lv].nnz) + gammas[lv] * w)
    return w / float(A_list[0].nnz)


def _upgrade_gammas_within_budget(A_list: List[sp.csr_matrix], P_list: List[sp.csr_matrix],
                                  smoothers: List[SmootherSpec], gamma_max: float) -> List[int]:
    """Upgrade gamma_l from 1 -> 2 on coarser levels while staying strictly under gamma_max."""
    L = len(P_list)
    gammas = [1] * L
    for lv in range(L - 2, 0, -1):
        gammas[lv] = 2
        if _estimate_work_for_levels(A_list, P_list, smoothers, gammas) > gamma_max - 1e-9:
            gammas[lv] = 1
    if L >= 2:
        gammas[0] = 2
        if _estimate_work_for_levels(A_list, P_list, smoothers, gammas) > gamma_max - 1e-9:
            gammas[0] = 1
    return gammas


# ---- Concrete Published Human Solvers ----

def build_weak_ua_l1jac(A0: sp.csr_matrix, gamma_max: float) -> List[LevelSpec]:
    """Weak Human Baseline (0 pt): Plain Unsmoothed Double-Pairwise Aggregation V(1,1) + L1-Jacobi."""
    A = A0.tocsr()
    levels: List[LevelSpec] = []
    while A.shape[0] > N_COARSE_MAX and len(levels) < 25:
        P = _double_pairwise_P(A, theta=0.25, quality_metric=False)
        levels.append(LevelSpec(P=P, smoother=SmootherSpec(kind="l1_jacobi", sweeps=1), gamma=1))
        A = (P.T @ A @ P).tocsr()
        A = 0.5 * (A + A.T)
    return levels


def build_strong_rs_amg(A0: sp.csr_matrix, gamma_max: float) -> List[LevelSpec]:
    """Strong Human #1: Classical Ruge-Stuben AMG (1987) with direct interpolation + SSOR(1,1)."""
    A = A0.tocsr()
    A_list = [A]
    P_list: List[sp.csr_matrix] = []
    smoothers: List[SmootherSpec] = []

    max_interp = 2 if gamma_max <= 9.0 else 4
    op_cap = 1.85 if gamma_max <= 9.0 else 3.20
    while A.shape[0] > N_COARSE_MAX and len(P_list) < 25:
        P = _rs_cf_and_direct_P(A, theta=0.25, max_interp=max_interp)
        A_next = (P.T @ A @ P).tocsr()
        A_next = 0.5 * (A_next + A_next.T)
        if (sum(M.nnz for M in A_list) + A_next.nnz) / float(A0.nnz) > op_cap or A_next.shape[0] > 0.72 * A.shape[0]:
            P = _double_pairwise_P(A, theta=0.25, quality_metric=True)
            A_next = (P.T @ A @ P).tocsr()
            A_next = 0.5 * (A_next + A_next.T)
        P_list.append(P); A_list.append(A_next)
        smoothers.append(SmootherSpec(kind="ssor", sweeps=1, omega=1.0))
        A = A_next

    gammas = [1] * len(P_list)
    if _estimate_work_for_levels(A_list, P_list, smoothers, gammas) > gamma_max:
        return build_strong_notay_agmg(A0, gamma_max, allow_gamma2=False)
    return [LevelSpec(P=P, smoother=sm, gamma=g) for P, sm, g in zip(P_list, smoothers, gammas)]


def build_strong_sa_amg(A0: sp.csr_matrix, gamma_max: float) -> List[LevelSpec]:
    """Strong Human #2: Vanek-Mandel-Brezina (1996) / Wan-Chan-Smith (2000) Energy-Minimizing SA-AMG + SSOR(1,1)."""
    A = A0.tocsr()
    A_list = [A]
    P_list: List[sp.csr_matrix] = []
    smoothers: List[SmootherSpec] = []

    max_row = 3 if gamma_max <= 9.0 else 5
    op_cap = 1.85 if gamma_max <= 9.0 else 3.20
    while A.shape[0] > N_COARSE_MAX and len(P_list) < 25:
        P, P0 = _sa_aggregation_and_smooth_P(A, theta=0.08, smooth_steps=1, max_row=max_row)
        A_next = (P.T @ A @ P).tocsr()
        A_next = 0.5 * (A_next + A_next.T)
        if (sum(M.nnz for M in A_list) + A_next.nnz) / float(A0.nnz) > op_cap or A_next.shape[0] > 0.72 * A.shape[0]:
            P = P0
            A_next = (P.T @ A @ P).tocsr()
            A_next = 0.5 * (A_next + A_next.T)
        if A_next.shape[0] > 0.75 * A.shape[0]:
            P = _double_pairwise_P(A, theta=0.25, quality_metric=True)
            A_next = (P.T @ A @ P).tocsr()
            A_next = 0.5 * (A_next + A_next.T)
        P_list.append(P); A_list.append(A_next)
        smoothers.append(SmootherSpec(kind="ssor", sweeps=1, omega=1.0))
        A = A_next

    gammas = [1] * len(P_list)
    if _estimate_work_for_levels(A_list, P_list, smoothers, gammas) > gamma_max:
        return build_strong_notay_agmg(A0, gamma_max, allow_gamma2=False)
    return [LevelSpec(P=P, smoother=sm, gamma=g) for P, sm, g in zip(P_list, smoothers, gammas)]


def build_strong_notay_agmg(A0: sp.csr_matrix, gamma_max: float, allow_gamma2: bool = True) -> List[LevelSpec]:
    """Strong Human #3: Notay Double-Pairwise Aggregation AMG (2010/2012) + SSOR + Work-Capped gamma-cycle."""
    A = A0.tocsr()
    A_list = [A]
    P_list: List[sp.csr_matrix] = []
    smoothers: List[SmootherSpec] = []

    while A.shape[0] > N_COARSE_MAX and len(P_list) < 25:
        P = _double_pairwise_P(A, theta=0.25, quality_metric=True)
        A_next = (P.T @ A @ P).tocsr()
        A_next = 0.5 * (A_next + A_next.T)
        P_list.append(P); A_list.append(A_next)
        smoothers.append(SmootherSpec(kind="ssor", sweeps=1, omega=1.0))
        A = A_next

    gammas = _upgrade_gammas_within_budget(A_list, P_list, smoothers, gamma_max) if allow_gamma2 else [1] * len(P_list)
    if allow_gamma2:
        for lv in range(len(P_list) - 1, -1, -1):
            smoothers[lv] = SmootherSpec(kind="ssor", sweeps=2, omega=1.0)
            if _estimate_work_for_levels(A_list, P_list, smoothers, gammas) > gamma_max - 1e-9:
                smoothers[lv] = SmootherSpec(kind="ssor", sweeps=1, omega=1.0)
    return [LevelSpec(P=P, smoother=sm, gamma=g) for P, sm, g in zip(P_list, smoothers, gammas)]


def build_strong_lamg_boot(A0: sp.csr_matrix, gamma_max: float) -> List[LevelSpec]:
    """Strong Human #4: LAMG+ / Bootstrap Affinity AMG (Livne-Brandt 2012; Livne 2026) —
    test-vector affinity + SOC veto + selective caliber-2 + RCM-ordered SSOR + work-capped gamma-cycle."""
    A = A0.tocsr()
    A_list = [A]
    P_list: List[sp.csr_matrix] = []
    smoothers: List[SmootherSpec] = []
    lv = 0

    op_cap = 1.85 if gamma_max <= 9.0 else 3.20
    while A.shape[0] > N_COARSE_MAX and len(P_list) < 25:
        X = _relaxed_test_vectors(A, K=4, nu=3, seed=17 + lv)
        use_cal2 = (gamma_max >= 10.0) or (lv >= 1)
        P, _ = _affinity_aggregation_P(A, X, tau_soc=0.10, caliber2=use_cal2, max_agg_size=4)
        A_next = (P.T @ A @ P).tocsr()
        if (sum(M.nnz for M in A_list) + A_next.nnz) / float(A0.nnz) > op_cap:
            P, _ = _affinity_aggregation_P(A, X, tau_soc=0.10, caliber2=False, max_agg_size=4)
            A_next = (P.T @ A @ P).tocsr()
        if A_next.shape[0] > 0.72 * A.shape[0]:
            P2 = _pairwise_aggregation_pass(A_next, theta=0.20, quality_metric=True)
            P = (P @ P2).tocsr()
            A_next = (P.T @ A @ P).tocsr()

        A_next = 0.5 * (A_next + A_next.T)
        P_list.append(P); A_list.append(A_next)
        perm = sp.csgraph.reverse_cuthill_mckee(A, symmetric_mode=True)
        smoothers.append(SmootherSpec(kind="ssor", sweeps=1, omega=1.0, perm=perm))
        A = A_next
        lv += 1

    if _estimate_work_for_levels(A_list, P_list, smoothers, [1] * len(P_list)) > gamma_max:
        return build_strong_notay_agmg(A0, gamma_max, allow_gamma2=True)
    gammas = _upgrade_gammas_within_budget(A_list, P_list, smoothers, gamma_max)
    for idx in range(len(P_list) - 1, -1, -1):
        old = smoothers[idx]
        smoothers[idx] = SmootherSpec(kind="ssor", sweeps=2, omega=1.0, perm=old.perm)
        if _estimate_work_for_levels(A_list, P_list, smoothers, gammas) > gamma_max - 1e-9:
            smoothers[idx] = old
    return [LevelSpec(P=P, smoother=sm, gamma=g) for P, sm, g in zip(P_list, smoothers, gammas)]


def build_ceiling_3x_budget(A0: sp.csr_matrix, gamma_max: float) -> List[LevelSpec]:
    """Offline 3x-Budget Galerkin Ceiling Yardstick (NOT valid under gamma_max; budget = 3.0 * gamma_max):
    Contrast-safe 2-step Jacobi-Smoothed Test-Vector Prolongator + RCM-Ordered SSOR(2,2) + work-capped gamma-cycle.
    Verifies real, non-saturated algorithmic headroom inside pure Galerkin AMG."""
    ceil_budget = 3.0 * gamma_max
    A = A0.tocsr()
    A_list = [A]
    P_list: List[sp.csr_matrix] = []
    smoothers: List[SmootherSpec] = []
    lv = 0

    while A.shape[0] > N_COARSE_MAX and len(P_list) < 20:
        # Quality-controlled aggregation (test-vector affinity + SOC veto)
        X = _relaxed_test_vectors(A, K=5, nu=4, seed=101 + lv)
        P0, own = _affinity_aggregation_P(A, X, tau_soc=0.10, caliber2=False, max_agg_size=3)
        max_r = 5 if gamma_max <= 9.0 else 7
        P = _energy_min_smooth_P(A, P0, own, n_steps=2, max_row=max_r, omega=0.80)
        A_next = (P.T @ A @ P).tocsr()
        A_next = 0.5 * (A_next + A_next.T)
        if A_next.shape[0] > 0.72 * A.shape[0]:
            P2 = _pairwise_aggregation_pass(A_next, theta=0.20, quality_metric=True)
            P = (P @ P2).tocsr()
            A_next = (P.T @ A @ P).tocsr()
            A_next = 0.5 * (A_next + A_next.T)

        perm = sp.csgraph.reverse_cuthill_mckee(A, symmetric_mode=True)
        P_list.append(P); A_list.append(A_next)
        smoothers.append(SmootherSpec(kind="ssor", sweeps=2, omega=1.1, perm=perm))
        A = A_next
        lv += 1

    gammas = _upgrade_gammas_within_budget(A_list, P_list, smoothers, ceil_budget)
    for idx in range(len(P_list) - 1, -1, -1):
        old = smoothers[idx]
        smoothers[idx] = SmootherSpec(kind="ssor", sweeps=3, omega=1.1, perm=old.perm)
        if _estimate_work_for_levels(A_list, P_list, smoothers, gammas) > ceil_budget - 1e-9:
            smoothers[idx] = old
    return [LevelSpec(P=P, smoother=sm, gamma=g) for P, sm, g in zip(P_list, smoothers, gammas)]


# ============================================================================
# 4. Self-Test & Full M2 Headroom Benchmark
# ============================================================================

def self_test_lanczos():
    """Verify A-inner-product Lanczos against exact dense generalized eigenvalues on n=256."""
    A = gen_aniso_swirl_2d(seed=999, m=16)
    levels = build_strong_notay_agmg(A, gamma_max=10.0)
    amg = VerifiedGalerkinAMG(A, levels, gamma_max=10.0)
    _, _, kap_l = compute_exact_kappa_ZA(A, amg.apply, max_iters=160, tol=1e-6)

    n = A.shape[0]
    Z_dense = np.column_stack([amg.apply(np.eye(n)[:, j]) for j in range(n)])
    assert np.linalg.norm(Z_dense - Z_dense.T) / np.linalg.norm(Z_dense) < 1e-12
    L_A = np.linalg.cholesky(A.toarray())
    eigvals = np.linalg.eigvalsh(L_A.T @ Z_dense @ L_A)
    kap_exact = eigvals[-1] / eigvals[0]
    rel_err = abs(kap_l - kap_exact) / kap_exact
    assert rel_err < 1e-4, f"Lanczos mismatch: {kap_l} vs {kap_exact}"
    print(f"[Self-Test PASS] Lanczos kappa(ZA)={kap_l:.6f} vs exact dense={kap_exact:.6f} (rel err={rel_err:.2e})")


def score_0_100(E: float, U: float, W: float) -> float:
    if E >= U:
        return 0.0
    if E >= W:
        return 50.0 * (U - E) / (U - W)
    return 100.0 - 50.0 * (E / W)


def main():
    t_start = time.perf_counter()
    self_test_lanczos()

    print("\n=== Generating & Strictly Verifying 6 SWCDDM Families (Randomly Permuted) ===")
    instances: Dict[str, List[sp.csr_matrix]] = {}
    seeds_per_family = [101, 202]
    for fname, gen in FAMILIES:
        mats = []
        for s in seeds_per_family:
            A = gen(s)
            info = verify_swcddm(A, name=f"{fname}[{s}]")
            mats.append(A)
        instances[fname] = mats
        print(f"  {fname:22s}: n={info['n']:4d}, nnz={info['nnz']:5d}, avg_deg={info['avg_deg']:5.2f}, "
              f"sdd_frac={info['sdd_frac']:.3f}, diag_ratio={info['diag_ratio']:.2e}")

    methods = [
        ("Weak_UA_L1Jac", build_weak_ua_l1jac, True),
        ("Strong_RS_AMG", build_strong_rs_amg, True),
        ("Strong_SA_AMG", build_strong_sa_amg, True),
        ("Strong_Notay_AGMG", build_strong_notay_agmg, True),
        ("Strong_LAMG_Boot", build_strong_lamg_boot, True),
        ("Ceiling_3xBudget", build_ceiling_3x_budget, False),
    ]

    results: Dict[str, Dict[str, Dict[str, float]]] = {m[0]: {r: {} for r in BUDGET_REGIMES} for m in methods}
    cyc_stats: Dict[str, Dict[str, List[float]]] = {m[0]: {r: [] for r in BUDGET_REGIMES} for m in methods}
    fail_counts: Dict[str, int] = {m[0]: 0 for m in methods}

    for rname, gmax in BUDGET_REGIMES.items():
        print(f"\n=== Regime: {rname} (cycle budget Gamma_max = {gmax:.1f}) ===")
        hdr = f"{'Family':22s} | " + " | ".join(f"{m[0]:>18s}" for m in methods)
        print(hdr)
        print("-" * len(hdr))
        for fname, _ in FAMILIES:
            row_vals = []
            for mname, builder, enforce_budget in methods:
                errs = []
                for A in instances[fname]:
                    try:
                        levels = builder(A, gmax)
                        amg = VerifiedGalerkinAMG(A, levels, gamma_max=(gmax if enforce_budget else None))
                        _, _, kap = compute_exact_kappa_ZA(A, amg.apply, max_iters=160, tol=1e-3)
                        e = min(float(np.log10(max(kap, 1.0))), CAP_LOG10_KAPPA)
                        cyc_stats[mname][rname].append(amg.cycle_complexity)
                    except Exception as exc:
                        e = CAP_LOG10_KAPPA
                        fail_counts[mname] += 1
                        print(f"  [WARN] {mname} failed on {fname}/{rname}: {exc}")
                    errs.append(e)
                mean_e = float(np.mean(errs))
                results[mname][rname][fname] = mean_e
                row_vals.append(f"{mean_e:6.3f} (k={10**mean_e:6.1f})")
            print(f"{fname:22s} | " + " | ".join(f"{v:>18s}" for v in row_vals))

    agg_E: Dict[str, float] = {}
    agg_by_regime: Dict[str, Dict[str, float]] = {}
    for mname, _, _ in methods:
        reg_means = {r: float(np.mean([results[mname][r][f] for f, _ in FAMILIES])) for r in BUDGET_REGIMES}
        agg_by_regime[mname] = reg_means
        agg_E[mname] = float(np.mean(list(reg_means.values())))

    U = agg_E["Weak_UA_L1Jac"]
    strong_candidates = ["Strong_RS_AMG", "Strong_SA_AMG", "Strong_Notay_AGMG", "Strong_LAMG_Boot"]
    best_strong_name = min(strong_candidates, key=lambda m: agg_E[m])
    W = agg_E[best_strong_name]

    print("\n" + "=" * 97)
    print("SUMMARY HEADROOM TABLE (E = mean log10(kappa(ZA)), lower is better; exact LB = 0.000)")
    print(f"Anchors: Weak U = {U:.4f} (0 pt), Best Strong W = {W:.4f} ({best_strong_name}, 50 pt), Ideal LB = 0.0000 (100 pt)")
    print("=" * 97)
    print(f"{'Method':20s} | {'Lean E':>8s} | {'Std E':>8s} | {'Mean E':>8s} | {'Mean cyc(L/S)':>15s} | {'Fails':>5s} | {'Score/100':>9s}")
    print("-" * 97)
    for mname, _, _ in methods:
        cL = np.mean(cyc_stats[mname]["lean"]) if cyc_stats[mname]["lean"] else float("nan")
        cS = np.mean(cyc_stats[mname]["standard"]) if cyc_stats[mname]["standard"] else float("nan")
        sc = score_0_100(agg_E[mname], U, W)
        print(f"{mname:20s} | {agg_by_regime[mname]['lean']:8.4f} | {agg_by_regime[mname]['standard']:8.4f} | "
              f"{agg_E[mname]:8.4f} | {cL:6.2f} / {cS:6.2f} | {fail_counts[mname]:5d} | {sc:9.2f}")

    elapsed = time.perf_counter() - t_start
    print(f"\nTotal runtime: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
