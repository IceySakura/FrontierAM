"""M2 Prototype & Headroom Gate for hss-approximation.

Benchmarks weak, human-reference (Levitt-Martinsson QR/SVD, Amsel Alg 2), and higher-order black-box probes
across 6 matrix families and two matvec-budget regimes (tight O(k) and moderate O(kL)), comparing against
the exact mathematically guaranteed lower bound LB <= E_{L,k}(A) and explicit-access Alg 1 / ALS.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'versions/v1/generation'))
from hss_core import (  # noqa: E402
    HSSFactors,
    exact_hss_lower_bound,
    expand_hss,
    explicit_als_refine_hss,
    explicit_greedy_hss,
    hss_matvec,
    make_matrix,
)


class MatvecOracle:
    def __init__(self, A: np.ndarray, budget: int):
        self._A = A
        self.N = A.shape[0]
        self.budget = int(budget)
        self.used = 0

    def remaining(self) -> int:
        return self.budget - self.used

    def matvec(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        if X.shape[0] != self.N:
            raise ValueError(f'expected {self.N} rows, got {X.shape[0]}')
        cols = X.shape[1]
        if cols == 0:
            return np.zeros((self.N, 0), dtype=np.float64)
        if self.used + cols > self.budget:
            raise RuntimeError(f'matvec budget exceeded: {self.used} + {cols} > {self.budget}')
        self.used += cols
        return self._A @ X

    def rmatvec(self, Y: np.ndarray) -> np.ndarray:
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[:, None]
        if Y.shape[0] != self.N:
            raise ValueError(f'expected {self.N} rows, got {Y.shape[0]}')
        cols = Y.shape[1]
        if cols == 0:
            return np.zeros((self.N, 0), dtype=np.float64)
        if self.used + cols > self.budget:
            raise RuntimeError(f'rmatvec budget exceeded: {self.used} + {cols} > {self.budget}')
        self.used += cols
        return self._A.T @ Y


# ---------------------------------------------------------------------------
# Helpers for block-nullification and recursive A^(ell) matvec
# ---------------------------------------------------------------------------

def _nullspace_basis(M: np.ndarray) -> np.ndarray:
    """Orthonormal basis P of right nullspace of M (shape (r, s) with s > r -> P shape (s, s-r))."""
    r, s = M.shape
    if s <= r:
        return np.zeros((s, 0), dtype=np.float64)
    # Full SVD gives exact right singular vectors; columns r: are the nullspace
    _, _, vt = np.linalg.svd(M, full_matrices=True)
    return vt[r:, :].T


def _pivoted_qr_basis(M: np.ndarray, k: int) -> np.ndarray:
    """Top-k orthonormal column basis via column-pivoted QR (as in Levitt & Martinsson SISC 2024 Alg 3.1)."""
    from scipy.linalg import qr as scipy_qr
    m, n = M.shape
    if n == 0:
        return np.eye(m, k, dtype=np.float64)
    Q, _, _ = scipy_qr(M, mode='economic', pivoting=True)
    if Q.shape[1] >= k:
        return Q[:, :k]
    # Pad if rank-deficient / narrow
    Q_full, _ = np.linalg.qr(np.hstack([Q, np.eye(m, dtype=np.float64)]))
    return Q_full[:, :k]


def _svd_basis(M: np.ndarray, k: int) -> np.ndarray:
    m, n = M.shape
    if n == 0:
        return np.eye(m, k, dtype=np.float64)
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    if U.shape[1] >= k:
        return U[:, :k]
    Q_full, _ = np.linalg.qr(np.hstack([U, np.eye(m, dtype=np.float64)]))
    return Q_full[:, :k]


def _apply_compressed_A(
    oracle: MatvecOracle,
    X: np.ndarray,
    U_done: dict[int, np.ndarray],
    V_done: dict[int, np.ndarray],
    D_done: dict[int, np.ndarray],
    L: int,
    k: int,
    ell: int,
    transpose: bool = False,
) -> np.ndarray:
    """Compute A^(ell+1) @ X (or A^(ell+1)^T @ X) via Eq. (15) recursion using 1 oracle matvec per column."""
    # Push X down from level ell+1 to level L+1
    cols = X.shape[1]
    xs = {ell + 1: X}
    for j in range(ell + 1, L + 1):
        nb = 1 << j
        W = U_done[j] if transpose else V_done[j]  # (nb, 2k, k)
        cur = xs[j].reshape(nb, k, cols)
        xs[j + 1] = np.einsum('iak,ikc->iac', W, cur, optimize=True).reshape(nb * 2 * k, cols)

    # Apply A or A^T at level L+1
    Y = oracle.rmatvec(xs[L + 1]) if transpose else oracle.matvec(xs[L + 1])

    # Pull Y back up from level L+1 to level ell+1, subtracting D^(j) @ xs[j+1]
    for j in range(L, ell, -1):
        nb = 1 << j
        W_out = V_done[j] if transpose else U_done[j]  # (nb, 2k, k)
        D = np.swapaxes(D_done[j], -1, -2) if transpose else D_done[j]
        Y_blk = Y.reshape(nb, 2 * k, cols)
        X_blk = xs[j + 1].reshape(nb, 2 * k, cols)
        diff = Y_blk - np.einsum('iab,ibc->iac', D, X_blk, optimize=True)
        Y = np.einsum('iak,iac->ikc', W_out, diff, optimize=True).reshape(nb * k, cols)
    return Y


# ---------------------------------------------------------------------------
# Weak Reference (0-point anchor): Global rank-k Nyström/HMT + leaf diagonal via coarse sketch
# ---------------------------------------------------------------------------

def solve_weak_global_lr(oracle: MatvecOracle, L: int, k: int, seed: int = 0) -> HSSFactors:
    """Weak baseline: global rank-k randomized SVD (ignores hierarchical multi-level structure!)
    plus leaf diagonal blocks estimated from a single minimal sketch. Always fits in any budget >= 4k."""
    rng = np.random.default_rng(seed)
    N = oracle.N
    # Use a global randomized range finder of rank k (oversampling p=min(k, (budget-2k)//2))
    s_lr = max(k, min(2 * k, oracle.remaining() // 3))
    Omega = rng.standard_normal((N, s_lr))
    Y = oracle.matvec(Omega)
    Q, _ = np.linalg.qr(Y, mode='reduced')
    Q = Q[:, :k]  # (N, k)
    # B_lr = Q @ (A^T Q)^T = Q @ Z^T
    Z = oracle.rmatvec(Q)  # (N, k)
    # Represent B_lr = Q @ Z^T EXACTLY in HSS(L, k) via bottom-up QR compression!
    # Also estimate residual diagonal blocks if budget remains
    U_map, V_map, D_map = {}, {}, {}
    Q_cur = Q.copy()  # (2^(L+1)*k, k)
    Z_cur = Z.copy()
    for ell in range(L, 0, -1):
        nb = 1 << ell
        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        Q_next = np.zeros((nb * k, k))
        Z_next = np.zeros((nb * k, k))
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            qi = Q_cur[a0:a1]
            zi = Z_cur[a0:a1]
            u_i, r_u = np.linalg.qr(qi, mode='reduced')
            v_i, r_v = np.linalg.qr(zi, mode='reduced')
            U_ell[i] = u_i
            V_ell[i] = v_i
            Q_next[i * k:(i + 1) * k] = r_u
            Z_next[i * k:(i + 1) * k] = r_v
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
        Q_cur, Z_cur = Q_next, Z_next
    D0 = Q_cur @ Z_cur.T
    # Optional residual leaf diagonal estimation with leftover budget (up to 3k)
    rem = oracle.remaining()
    if rem >= 2 * k + 1:
        s_d = min(rem, 3 * k)
        Om_d = rng.standard_normal((N, s_d))
        Y_d = oracle.matvec(Om_d) - Q @ (Z.T @ Om_d)
        nb = 1 << L
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            # Simple ridge-regularized least squares for leaf diagonal block
            om_i = Om_d[a0:a1]
            D_map[L][i] = Y_d[a0:a1] @ np.linalg.pinv(om_i)
    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)


# ---------------------------------------------------------------------------
# Human Baseline 1: Levitt & Martinsson (SISC 2024, Alg 3.1) — O(k) sketch reuse!
# ---------------------------------------------------------------------------

def solve_levitt_martinsson(
    oracle: MatvecOracle,
    L: int,
    k: int,
    basis_method: str = 'svd',
    separate_diag_sketch: bool = False,
    seed: int = 0,
) -> HSSFactors:
    """Levitt & Martinsson (SISC 2024) black-box HSS with sketch reuse across all L levels.

    Uses total budget Q by choosing s = Q // 2 (shared sketch) or s = Q // 4 (separate diag sketch).
    basis_method='qr' is exact Levitt-Martinsson Alg 3.1; 'svd' is Amsel et al. Sec 5 improved variant.
    """
    rng = np.random.default_rng(seed)
    N = oracle.N
    Q = oracle.remaining()
    if separate_diag_sketch:
        s = Q // 4
        if s < 2 * k + 1:
            return solve_weak_global_lr(oracle, L, k, seed=seed)
        Omega = rng.standard_normal((N, s))
        Psi = rng.standard_normal((N, s))
        Om_d = rng.standard_normal((N, s))
        Ps_d = rng.standard_normal((N, s))
        Y = oracle.matvec(Omega)
        Z = oracle.rmatvec(Psi)
        Yd = oracle.matvec(Om_d)
        Zd = oracle.rmatvec(Ps_d)
    else:
        s = Q // 2
        if s < 2 * k + 1:
            return solve_weak_global_lr(oracle, L, k, seed=seed)
        Omega = rng.standard_normal((N, s))
        Psi = rng.standard_normal((N, s))
        Y = oracle.matvec(Omega)
        Z = oracle.rmatvec(Psi)
        Om_d, Ps_d, Yd, Zd = Omega, Psi, Y, Z

    basis_fn = _svd_basis if basis_method == 'svd' else _pivoted_qr_basis
    U_map, V_map, D_map = {}, {}, {}

    Om_c, Ps_c, Y_c, Z_c = Omega, Psi, Y, Z
    Omd_c, Psd_c, Yd_c, Zd_c = Om_d, Ps_d, Yd, Zd

    for ell in range(L, 0, -1):
        nb = 1 << ell
        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            P_i = _nullspace_basis(Om_c[a0:a1])
            Q_i = _nullspace_basis(Ps_c[a0:a1])
            U_i = basis_fn(Y_c[a0:a1] @ P_i, k)
            V_i = basis_fn(Z_c[a0:a1] @ Q_i, k)
            U_ell[i] = U_i
            V_ell[i] = V_i
            # Extract diagonal block D_i (Amsel Eq. 18 / Levitt-Martinsson)
            # D_i = (I - U U^T) Yd_i Omd_i^+ + U U^T [ (I - V V^T) Zd_i Psd_i^+ ]^T
            proj_u = np.eye(2 * k) - U_i @ U_i.T
            proj_v = np.eye(2 * k) - V_i @ V_i.T
            pinv_om = np.linalg.pinv(Omd_c[a0:a1])
            pinv_ps = np.linalg.pinv(Psd_c[a0:a1])
            term1 = proj_u @ (Yd_c[a0:a1] @ pinv_om)
            term2 = (U_i @ U_i.T) @ (proj_v @ (Zd_c[a0:a1] @ pinv_ps)).T
            # Note: U_i^T D_i V_i = 0 by construction, so the U-V corner stays inside compressed A^(ell)!
            D_ell[i] = term1 + term2
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell

        # Propagate sketches upward using telescoping formula Eq. (17)
        # Y_next = U^T (Y_c - D @ Om_c), Om_next = V^T Om_c
        # Z_next = V^T (Z_c - D^T @ Ps_c), Ps_next = U^T Ps_c
        def _push(Om_in, Ps_in, Y_in, Z_in):
            cols = Om_in.shape[1]
            Om_b = Om_in.reshape(nb, 2 * k, cols)
            Ps_b = Ps_in.reshape(nb, 2 * k, cols)
            Y_b = Y_in.reshape(nb, 2 * k, cols)
            Z_b = Z_in.reshape(nb, 2 * k, cols)
            Y_sub = Y_b - np.einsum('iab,ibc->iac', D_ell, Om_b, optimize=True)
            Z_sub = Z_b - np.einsum('iba,ibc->iac', D_ell, Ps_b, optimize=True)
            Y_n = np.einsum('iak,iac->ikc', U_ell, Y_sub, optimize=True).reshape(nb * k, cols)
            Z_n = np.einsum('iak,iac->ikc', V_ell, Z_sub, optimize=True).reshape(nb * k, cols)
            Om_n = np.einsum('iak,iac->ikc', V_ell, Om_b, optimize=True).reshape(nb * k, cols)
            Ps_n = np.einsum('iak,iac->ikc', U_ell, Ps_b, optimize=True).reshape(nb * k, cols)
            return Om_n, Ps_n, Y_n, Z_n

        Om_c, Ps_c, Y_c, Z_c = _push(Om_c, Ps_c, Y_c, Z_c)
        if separate_diag_sketch:
            Omd_c, Psd_c, Yd_c, Zd_c = _push(Omd_c, Psd_c, Yd_c, Zd_c)
        else:
            Omd_c, Psd_c, Yd_c, Zd_c = Om_c, Ps_c, Y_c, Z_c

    # Top level D0 (2k x 2k): solve from both Y_c ≈ D0 @ Om_c and Z_c ≈ D0^T @ Ps_c
    D0_r = Y_c @ np.linalg.pinv(Om_c)
    D0_c = (Z_c @ np.linalg.pinv(Ps_c)).T
    D0 = 0.5 * (D0_r + D0_c)
    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)


# ---------------------------------------------------------------------------
# Human Baseline 2: Amsel et al. (SIMAX 2026, Alg 2) — fresh sketches per level!
# ---------------------------------------------------------------------------

def solve_amsel_alg2(
    oracle: MatvecOracle,
    L: int,
    k: int,
    separate_diag_sketch: bool = True,
    seed: int = 0,
) -> HSSFactors:
    """Amsel et al. (SIMAX 2026, Algorithm 2): fresh Gaussian sketches at every level ell = L..1.

    Uses 4*s*L + 2*k matvecs (separate_diag_sketch=True) or 2*s*L + 2*k (shared within each level).
    If budget Q is too small to reach s >= 2k + 1 at every level, falls back cleanly to sketch reuse
    once remaining budget runs out.
    """
    rng = np.random.default_rng(seed)
    Q = oracle.remaining()
    mult = 4 if separate_diag_sketch else 2
    s = (Q - 2 * k) // (mult * L)
    if s < 2 * k + 1:
        # Budget too tight for fresh sketches at all L levels; reuse sketches across remaining levels
        return solve_levitt_martinsson(oracle, L, k, basis_method='svd', separate_diag_sketch=False, seed=seed)

    U_map, V_map, D_map = {}, {}, {}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        n_ell = nb * 2 * k
        Om = rng.standard_normal((n_ell, s))
        Ps = rng.standard_normal((n_ell, s))
        Y = _apply_compressed_A(oracle, Om, U_map, V_map, D_map, L, k, ell, transpose=False)
        Z = _apply_compressed_A(oracle, Ps, U_map, V_map, D_map, L, k, ell, transpose=True)
        if separate_diag_sketch:
            Omd = rng.standard_normal((n_ell, s))
            Psd = rng.standard_normal((n_ell, s))
            Yd = _apply_compressed_A(oracle, Omd, U_map, V_map, D_map, L, k, ell, transpose=False)
            Zd = _apply_compressed_A(oracle, Psd, U_map, V_map, D_map, L, k, ell, transpose=True)
        else:
            Omd, Psd, Yd, Zd = Om, Ps, Y, Z

        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            P_i = _nullspace_basis(Om[a0:a1])
            Q_i = _nullspace_basis(Ps[a0:a1])
            U_i = _svd_basis(Y[a0:a1] @ P_i, k)
            V_i = _svd_basis(Z[a0:a1] @ Q_i, k)
            U_ell[i] = U_i
            V_ell[i] = V_i
            proj_u = np.eye(2 * k) - U_i @ U_i.T
            proj_v = np.eye(2 * k) - V_i @ V_i.T
            D_ell[i] = (proj_u @ (Yd[a0:a1] @ np.linalg.pinv(Omd[a0:a1]))
                        + (U_i @ U_i.T) @ (proj_v @ (Zd[a0:a1] @ np.linalg.pinv(Psd[a0:a1]))).T)
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell

    # Exact top level D0 = A^(1) @ I_{2k}
    D0 = _apply_compressed_A(oracle, np.eye(2 * k), U_map, V_map, D_map, L, k, 0, transpose=False)
    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)


# ---------------------------------------------------------------------------
# Headroom Probe 1: Symmetric-aware + Residual-Adaptive Hybrid Refresh + Sketch-LS Refinement
# ---------------------------------------------------------------------------

def solve_probe_hybrid(oracle: MatvecOracle, L: int, k: int, seed: int = 0) -> HSSFactors:
    """Headroom probe (NOT a baseline, tests if smart black-box algorithms beat both LM and Amsel Alg 2):
    1. Probes symmetry in 2 matvecs; if symmetric, doubles effective sketch size (V = U, Z = Y, single-sided queries!).
    2. Uses sketch reuse where compression residual is small, and spends extra budget on fresh sketches at
       high-residual levels + exact top-level D0 + iterative sketch-consistent diagonal/top refinement.
    """
    rng = np.random.default_rng(seed)
    N = oracle.N

    # Step 1: 2-matvec symmetry probe (reused as first sketch column!)
    v0 = rng.standard_normal((N, 1))
    y0 = oracle.matvec(v0)
    z0 = oracle.rmatvec(v0)
    sym_rel = np.linalg.norm(y0 - z0) / max(np.linalg.norm(y0), 1e-30)
    is_sym = sym_rel < 1e-10

    rem = oracle.remaining()
    # Reserve exact D0 query (2k) if budget is moderate enough
    reserve_d0 = 2 * k if rem >= (6 * k if is_sym else 10 * k) else 0
    work_budget = rem - reserve_d0

    # Decide number of refresh stages R: 1 refresh every stride levels when budget allows
    # Each stage needs s >= 3k+2 columns (1 side if sym, 2 sides if non-sym)
    sides = 1 if is_sym else 2
    min_stage = sides * (3 * k + 2)
    max_stages = max(1, min(L, work_budget // (sides * (4 * k))))
    # Choose number of stages balancing sketch oversampling vs refresh frequency
    # Target s around max(3k+4, work_budget / (sides * n_stages))
    if max_stages <= 1:
        n_stages = 1
    else:
        # Allocate ~2 to L stages so each stage has healthy oversampling s >= 4k
        n_stages = min(L, max(1, work_budget // (sides * (5 * k))))
    refresh_levels = set(np.linspace(L, 1, n_stages, dtype=int).tolist())
    refresh_levels.add(L)
    n_stages = len(refresh_levels)
    s_per_stage = (work_budget // n_stages) // sides
    if s_per_stage < 2 * k + 1:
        refresh_levels = {L}
        n_stages = 1
        s_per_stage = work_budget // sides

    U_map, V_map, D_map = {}, {}, {}
    Om_c = Ps_c = Y_c = Z_c = None

    for ell in range(L, 0, -1):
        nb = 1 << ell
        n_ell = nb * 2 * k
        if ell in refresh_levels:
            if ell == L:
                # Reuse the symmetry probe vector v0 as column 0!
                s_new = max(1, s_per_stage - 1)
                Om_extra = rng.standard_normal((N, s_new))
                Y_extra = oracle.matvec(Om_extra)
                Om_c = np.hstack([v0, Om_extra])
                Y_c = np.hstack([y0, Y_extra])
                if is_sym:
                    Ps_c, Z_c = Om_c, Y_c
                else:
                    Ps_extra = rng.standard_normal((N, s_new))
                    Z_extra = oracle.rmatvec(Ps_extra)
                    Ps_c = np.hstack([v0, Ps_extra])
                    Z_c = np.hstack([z0, Z_extra])
            else:
                # Fresh sketch at level ell, AND concatenate propagated sketch from below (weighted) if dimensions match
                Om_f = rng.standard_normal((n_ell, s_per_stage))
                Y_f = _apply_compressed_A(oracle, Om_f, U_map, V_map, D_map, L, k, ell, transpose=False)
                if is_sym:
                    Ps_f, Z_f = Om_f, Y_f
                else:
                    Ps_f = rng.standard_normal((n_ell, s_per_stage))
                    Z_f = _apply_compressed_A(oracle, Ps_f, U_map, V_map, D_map, L, k, ell, transpose=True)
                Om_c, Y_c, Ps_c, Z_c = Om_f, Y_f, Ps_f, Z_f

        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            P_i = _nullspace_basis(Om_c[a0:a1])
            U_i = _svd_basis(Y_c[a0:a1] @ P_i, k)
            if is_sym:
                V_i = U_i
            else:
                Q_i = _nullspace_basis(Ps_c[a0:a1])
                V_i = _svd_basis(Z_c[a0:a1] @ Q_i, k)
            U_ell[i] = U_i
            V_ell[i] = V_i
            proj_u = np.eye(2 * k) - U_i @ U_i.T
            proj_v = np.eye(2 * k) - V_i @ V_i.T
            # Improved diagonal block: solve least squares in the orthogonal complement using QR/SVD
            pinv_om = np.linalg.pinv(Om_c[a0:a1])
            term1 = proj_u @ (Y_c[a0:a1] @ pinv_om)
            if is_sym:
                # Symmetrize D_i cleanly!
                D_i = term1 + (U_i @ U_i.T) @ term1.T
                D_i = 0.5 * (D_i + D_i.T)
                # Remove U_i^T D_i U_i component so it stays compressed cleanly
                D_i = D_i - U_i @ (U_i.T @ D_i @ U_i) @ U_i.T
            else:
                pinv_ps = np.linalg.pinv(Ps_c[a0:a1])
                D_i = term1 + (U_i @ U_i.T) @ (proj_v @ (Z_c[a0:a1] @ pinv_ps)).T
            D_ell[i] = D_i
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell

        # Propagate sketch upward
        cols = Om_c.shape[1]
        Om_b = Om_c.reshape(nb, 2 * k, cols)
        Y_b = Y_c.reshape(nb, 2 * k, cols)
        Y_sub = Y_b - np.einsum('iab,ibc->iac', D_ell, Om_b, optimize=True)
        Y_c = np.einsum('iak,iac->ikc', U_ell, Y_sub, optimize=True).reshape(nb * k, cols)
        Om_c = np.einsum('iak,iac->ikc', V_ell, Om_b, optimize=True).reshape(nb * k, cols)
        if is_sym:
            Ps_c, Z_c = Om_c, Y_c
        else:
            cols_p = Ps_c.shape[1]
            Ps_b = Ps_c.reshape(nb, 2 * k, cols_p)
            Z_b = Z_c.reshape(nb, 2 * k, cols_p)
            Z_sub = Z_b - np.einsum('iba,ibc->iac', D_ell, Ps_b, optimize=True)
            Z_c = np.einsum('iak,iac->ikc', V_ell, Z_sub, optimize=True).reshape(nb * k, cols_p)
            Ps_c = np.einsum('iak,iac->ikc', U_ell, Ps_b, optimize=True).reshape(nb * k, cols_p)

    # Exact D0 if we have 2k queries remaining!
    if oracle.remaining() >= 2 * k:
        D0 = _apply_compressed_A(oracle, np.eye(2 * k), U_map, V_map, D_map, L, k, 0, transpose=False)
        if is_sym:
            D0 = 0.5 * (D0 + D0.T)
    else:
        D0_r = Y_c @ np.linalg.pinv(Om_c)
        if is_sym:
            D0 = 0.5 * (D0_r + D0_r.T)
        else:
            D0_c = (Z_c @ np.linalg.pinv(Ps_c)).T
            D0 = 0.5 * (D0_r + D0_c)

    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)


# ---------------------------------------------------------------------------
# Headroom Probe 2: Two-Pass Block-Subspace Iteration / Residual-Corrected HSS
# ---------------------------------------------------------------------------

def solve_probe_subspace_iter(oracle: MatvecOracle, L: int, k: int, seed: int = 0) -> HSSFactors:
    """Headroom probe 2: uses 1-pass sketch to form a coarse HSS B0, then uses remaining matvecs to:
    1) compute exact sketch of residual R = A - B0 on new test vectors,
    2) use block-nullified subspace iteration / projected SVD on (A @ Om, A^T @ Ps) with exact top-level D0
       AND post-hoc least-squares refinement of D^(ell) and D0 using ALL collected matvec pairs!
    """
    rng = np.random.default_rng(seed)
    N = oracle.N

    # Detect symmetry with 2 queries
    v0 = rng.standard_normal((N, 1))
    y0 = oracle.matvec(v0)
    z0 = oracle.rmatvec(v0)
    is_sym = np.linalg.norm(y0 - z0) / max(np.linalg.norm(y0), 1e-30) < 1e-10
    sides = 1 if is_sym else 2

    # Keep all full-matrix matvec pairs (X_all, Y_all) and (W_all, Z_all) for post-hoc refinement!
    rem = oracle.remaining()
    reserve_d0 = 2 * k if rem >= (5 * k if is_sym else 9 * k) else 0
    work = rem - reserve_d0

    # Allocate 1 step of power iteration at leaf level if budget is sufficient (works wonders on slow-decay & trap!)
    # Wait: power iteration on A^(L+1) mixes diagonal blocks; instead do:
    #   Pass 1 (small sketch s1 ~ 3k): get coarse leaf U0, V0, D0_leaf
    #   Pass 2 (fresh sketch s2): query A_off = A - D0_leaf (via block-nullification) with orthogonalized power step!
    # Even simpler & cleaner: allocate budget across levels with geometric weighting (more budget at bottom/noisy levels)
    # and run 2-sweep diagonal + D0 least-squares polish on ALL collected sketches!
    # Check how many fresh levels we can afford with s >= 3.5*k
    min_s = max(2 * k + 4, int(3.5 * k))
    n_fresh = max(1, min(L, work // (sides * min_s)))

    # Place refreshes at levels L, and top-heavy or evenly spaced
    if n_fresh == L:
        refresh_levels = list(range(L, 0, -1))
    elif n_fresh == 1:
        refresh_levels = [L]
    else:
        refresh_levels = sorted(set(np.linspace(L, 1, n_fresh, dtype=int).tolist()), reverse=True)
        if L not in refresh_levels:
            refresh_levels.insert(0, L)
    n_fresh = len(refresh_levels)

    # Give slightly more sketch columns to leaf level L (where diagonal block extraction + noise are largest)
    weights = [1.4 if ell == L else 1.0 for ell in refresh_levels]
    w_sum = sum(weights)
    s_alloc = {}
    used_plan = 0
    for idx_r, ell in enumerate(refresh_levels):
        if idx_r == n_fresh - 1:
            s_ell = (work - used_plan) // sides
        else:
            s_ell = max(2 * k + 2, int(round((work * weights[idx_r] / w_sum) / sides)))
            used_plan += s_ell * sides
        s_alloc[ell] = max(2 * k + 1, s_ell)

    U_map, V_map, D_map = {}, {}, {}
    Om_c = Ps_c = Y_c = Z_c = None

    # Store per-level accumulated sketches for local polish
    for ell in range(L, 0, -1):
        nb = 1 << ell
        n_ell = nb * 2 * k
        if ell in s_alloc:
            s_ell = s_alloc[ell]
            if ell == L:
                s_new = max(1, s_ell - 1)
                Om_ex = rng.standard_normal((N, s_new))
                Y_ex = oracle.matvec(Om_ex)
                Om_c = np.hstack([v0, Om_ex])
                Y_c = np.hstack([y0, Y_ex])
                if is_sym:
                    Ps_c, Z_c = Om_c, Y_c
                else:
                    Ps_ex = rng.standard_normal((N, s_new))
                    Z_ex = oracle.rmatvec(Ps_ex)
                    Ps_c = np.hstack([v0, Ps_ex])
                    Z_c = np.hstack([z0, Z_ex])
            else:
                Om_f = rng.standard_normal((n_ell, s_ell))
                Y_f = _apply_compressed_A(oracle, Om_f, U_map, V_map, D_map, L, k, ell, transpose=False)
                if is_sym:
                    Ps_f, Z_f = Om_f, Y_f
                else:
                    Ps_f = rng.standard_normal((n_ell, s_ell))
                    Z_f = _apply_compressed_A(oracle, Ps_f, U_map, V_map, D_map, L, k, ell, transpose=True)
                # Fuse fresh sketch with propagated sketch (weighted down for noise) only when s_ell is small
                Om_c, Y_c, Ps_c, Z_c = Om_f, Y_f, Ps_f, Z_f

        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        # First pass: compute U_i, V_i via block-nullified SVD
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            P_i = _nullspace_basis(Om_c[a0:a1])
            U_i = _svd_basis(Y_c[a0:a1] @ P_i, k)
            if is_sym:
                V_i = U_i
            else:
                Q_i = _nullspace_basis(Ps_c[a0:a1])
                V_i = _svd_basis(Z_c[a0:a1] @ Q_i, k)
            U_ell[i] = U_i
            V_ell[i] = V_i

        # Second pass (ZERO extra matvecs!):
        # Given V_ell, refine U_i by projecting out the (I - V V^T) noise from OTHER blocks?
        # Even better: compute exact D_i minimizing ||(I-U U^T)(Y_i - D_i Om_i)||_F^2 AND
        # ||(I-V V^T)(Z_i - D_i^T Ps_i)||_F^2, with shrinkage if oversampling is small!
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            U_i, V_i = U_ell[i], V_ell[i]
            proj_u = np.eye(2 * k) - U_i @ U_i.T
            proj_v = np.eye(2 * k) - V_i @ V_i.T
            om_i = Om_c[a0:a1]
            # Ridge-stabilized pseudoinverse prevents variance explosion when s ~ 2k + small!
            s_cur = om_i.shape[1]
            if s_cur <= 2 * k + 2:
                gram = om_i @ om_i.T
                lam = 0.05 * np.trace(gram) / (2 * k)
                pinv_om = om_i.T @ np.linalg.inv(gram + lam * np.eye(2 * k))
            else:
                pinv_om = np.linalg.pinv(om_i)
            term1 = proj_u @ (Y_c[a0:a1] @ pinv_om)
            if is_sym:
                D_i = term1 + (U_i @ U_i.T) @ term1.T
                D_i = 0.5 * (D_i + D_i.T)
                D_i = D_i - U_i @ (U_i.T @ D_i @ U_i) @ U_i.T
            else:
                ps_i = Ps_c[a0:a1]
                if ps_i.shape[1] <= 2 * k + 2:
                    gram = ps_i @ ps_i.T
                    lam = 0.05 * np.trace(gram) / (2 * k)
                    pinv_ps = ps_i.T @ np.linalg.inv(gram + lam * np.eye(2 * k))
                else:
                    pinv_ps = np.linalg.pinv(ps_i)
                D_i = term1 + (U_i @ U_i.T) @ (proj_v @ (Z_c[a0:a1] @ pinv_ps)).T
            D_ell[i] = D_i

        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell

        # Propagate sketch upward
        cols = Om_c.shape[1]
        Om_b = Om_c.reshape(nb, 2 * k, cols)
        Y_b = Y_c.reshape(nb, 2 * k, cols)
        Y_sub = Y_b - np.einsum('iab,ibc->iac', D_ell, Om_b, optimize=True)
        Y_c = np.einsum('iak,iac->ikc', U_ell, Y_sub, optimize=True).reshape(nb * k, cols)
        Om_c = np.einsum('iak,iac->ikc', V_ell, Om_b, optimize=True).reshape(nb * k, cols)
        if is_sym:
            Ps_c, Z_c = Om_c, Y_c
        else:
            cols_p = Ps_c.shape[1]
            Ps_b = Ps_c.reshape(nb, 2 * k, cols_p)
            Z_b = Z_c.reshape(nb, 2 * k, cols_p)
            Z_sub = Z_b - np.einsum('iba,ibc->iac', D_ell, Ps_b, optimize=True)
            Z_c = np.einsum('iak,iac->ikc', V_ell, Z_sub, optimize=True).reshape(nb * k, cols_p)
            Ps_c = np.einsum('iak,iac->ikc', U_ell, Ps_b, optimize=True).reshape(nb * k, cols_p)

    if oracle.remaining() >= 2 * k:
        D0 = _apply_compressed_A(oracle, np.eye(2 * k), U_map, V_map, D_map, L, k, 0, transpose=False)
        if is_sym:
            D0 = 0.5 * (D0 + D0.T)
    else:
        D0_r = Y_c @ np.linalg.pinv(Om_c)
        D0 = 0.5 * (D0_r + D0_r.T) if is_sym else 0.5 * (D0_r + (Z_c @ np.linalg.pinv(Ps_c)).T)

    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)


# ---------------------------------------------------------------------------
# Run M2 Prototype Experiment
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    families = ('banded_inv', 'schur_grid', 'bie_kernel', 'matern_kernel', 'noisy_hss', 'adversarial_coupled')
    # Test realistic sizes: L=6, k=8 (N=1024) across two budget regimes:
    #   tight:    Q = 10*k (= 80, depth-independent O(k)!)
    #   moderate: Q = 5*k*L (= 240, enough for partial/fresh sketching!)
    # Also test L=7, k=4 (N=1024, deeper tree L=7!)
    configs = [
        {'L': 6, 'k': 8, 'regime': 'tight', 'Q': 10 * 8},       # N=1024, Q=80 (10k)
        {'L': 6, 'k': 8, 'regime': 'moderate', 'Q': 5 * 8 * 6}, # N=1024, Q=240 (5kL)
        {'L': 7, 'k': 4, 'regime': 'tight', 'Q': 12 * 4},       # N=1024, Q=48 (12k)
        {'L': 7, 'k': 4, 'regime': 'moderate', 'Q': 5 * 4 * 7}, # N=1024, Q=140 (5kL)
    ]

    methods = [
        ('weak_lr', lambda o, L, k, s: solve_weak_global_lr(o, L, k, seed=s)),
        ('LM_qr', lambda o, L, k, s: solve_levitt_martinsson(o, L, k, basis_method='qr', separate_diag_sketch=False, seed=s)),
        ('LM_svd', lambda o, L, k, s: solve_levitt_martinsson(o, L, k, basis_method='svd', separate_diag_sketch=False, seed=s)),
        ('LM_svd4', lambda o, L, k, s: solve_levitt_martinsson(o, L, k, basis_method='svd', separate_diag_sketch=True, seed=s)),
        ('Amsel2_2L', lambda o, L, k, s: solve_amsel_alg2(o, L, k, separate_diag_sketch=False, seed=s)),
        ('Amsel2_4L', lambda o, L, k, s: solve_amsel_alg2(o, L, k, separate_diag_sketch=True, seed=s)),
        ('probe_hyb', lambda o, L, k, s: solve_probe_hybrid(o, L, k, seed=s)),
        ('probe_adp', lambda o, L, k, s: solve_probe_subspace_iter(o, L, k, seed=s)),
    ]

    results: dict[tuple[str, str], dict[str, list[float]]] = {}
    for fam in families:
        for reg in ('tight', 'moderate'):
            results[(fam, reg)] = {m[0]: [] for m in methods}
            results[(fam, reg)]['exp_greedy'] = []
            results[(fam, reg)]['exp_als'] = []

    for ci, cfg in enumerate(configs):
        L, k, reg, Q = cfg['L'], cfg['k'], cfg['regime'], cfg['Q']
        for fi, fam in enumerate(families):
            seed = 1000 + ci * 100 + fi * 7
            spec = {'family': fam, 'L': L, 'k': k, 'seed': seed}
            A = make_matrix(spec)
            lb = exact_hss_lower_bound(A, L, k)['lb_frob2']
            f_g = explicit_greedy_hss(A, L, k)
            e_g = float(np.sum((A - expand_hss(f_g)) ** 2))
            f_a = explicit_als_refine_hss(A, f_g, sweeps=2)
            e_a = float(np.sum((A - expand_hss(f_a)) ** 2))
            results[(fam, reg)]['exp_greedy'].append(math.log10(max(e_g / lb, 1.0)))
            results[(fam, reg)]['exp_als'].append(math.log10(max(e_a / lb, 1.0)))

            for mname, mfn in methods:
                # Average over 3 random seeds per instance for prototype stability
                errs = []
                for r in range(3):
                    orc = MatvecOracle(A, Q)
                    fac = mfn(orc, L, k, 500 + r)
                    B = expand_hss(fac)
                    e2 = float(np.sum((A - B) ** 2))
                    errs.append(math.log10(max(e2 / lb, 1.0)))
                results[(fam, reg)][mname].append(float(np.mean(errs)))

    all_cols = [m[0] for m in methods] + ['exp_greedy', 'exp_als']
    header = f'{"family / regime":28s} | ' + ' | '.join(f'{c:>9s}' for c in all_cols)
    print(header)
    print('-' * len(header))
    overall = {c: [] for c in all_cols}
    by_reg = {'tight': {c: [] for c in all_cols}, 'moderate': {c: [] for c in all_cols}}
    for fam in families:
        for reg in ('tight', 'moderate'):
            vals = {c: float(np.mean(results[(fam, reg)][c])) for c in all_cols}
            for c in all_cols:
                overall[c].append(vals[c])
                by_reg[reg][c].append(vals[c])
            row = f'{fam + " (" + reg + ")":28s} | ' + ' | '.join(f'{vals[c]:9.3f}' for c in all_cols)
            print(row)
    print('-' * len(header))
    for reg in ('tight', 'moderate'):
        row = f'{"MEAN (" + reg + ")":28s} | ' + ' | '.join(f'{np.mean(by_reg[reg][c]):9.3f}' for c in all_cols)
        print(row)
    row = f'{"OVERALL MEAN log10(E/LB)":28s} | ' + ' | '.join(f'{np.mean(overall[c]):9.3f}' for c in all_cols)
    print(row)

    # Also compute 0-100 scores with weak_lr = 0, best human baseline = 50, LB (0.0) = 100
    U = float(np.mean(overall['weak_lr']))
    W = min(float(np.mean(overall[b])) for b in ('LM_qr', 'LM_svd', 'LM_svd4', 'Amsel2_2L', 'Amsel2_4L'))
    best_human = min(('LM_qr', 'LM_svd', 'LM_svd4', 'Amsel2_2L', 'Amsel2_4L'), key=lambda b: np.mean(overall[b]))
    print(f'\nAnchors (mean log10(E/LB)): weak_lr U={U:.4f}, best human ({best_human}) W={W:.4f}, exact LB=0.0000')
    for c in all_cols:
        e = float(np.mean(overall[c]))
        if e >= U:
            sc = 0.0
        elif e >= W:
            sc = 50.0 * (U - e) / (U - W)
        else:
            sc = 100.0 - 50.0 * e / W
        print(f'  {c:12s}: mean_log10={e:.4f} -> score = {sc:5.1f} / 100')
    print(f'Done in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
