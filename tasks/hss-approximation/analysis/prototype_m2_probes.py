"""M2 Headroom Verification: test whether stronger black-box matvec algorithms genuinely beat
published human references (Levitt-Martinsson QR/SVD, Amsel Alg 2) across all 6 families and both budget regimes."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'versions/v1/generation'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hss_core import (  # noqa: E402
    HSSFactors,
    exact_hss_lower_bound,
    expand_hss,
    explicit_greedy_hss,
    hss_matvec,
    make_matrix,
)
from prototype_m2 import (  # noqa: E402
    MatvecOracle,
    _apply_compressed_A,
    _nullspace_basis,
    _svd_basis,
    solve_levitt_martinsson,
    solve_weak_global_lr,
)


def _refine_hss_from_sketches(
    L: int,
    k: int,
    Om: np.ndarray,
    Y: np.ndarray,
    Ps: np.ndarray,
    Z: np.ndarray,
    init: HSSFactors,
    is_sym: bool,
    iters: int = 3,
) -> HSSFactors:
    """Zero-extra-matvec iterative off-diagonal subtraction refinement using collected (Om, Y=A Om) and (Ps, Z=A^T Ps).

    Key insight: in standard Levitt-Martinsson / Amsel Alg 2, diagonal extraction
      D_i = (I - U_i U_i^T) Y_i Om_i^+ + ...
    suffers huge variance because Y_i = D_i Om_i + r_i(A) G_i contains the FULL off-diagonal signal r_i(A) G_i!
    Once we have an initial HSS approximation B, we can compute B_off @ Om = (B - D_leaf) @ Om for FREE,
    subtract it from Y, and re-solve D_i and U_i/V_i with dramatically reduced off-diagonal interference!
    We do this recursively at EVERY level ell = L .. 1 and top level D0!
    """
    U_map = {ell: init.U[ell].copy() for ell in range(1, L + 1)}
    V_map = {ell: init.V[ell].copy() for ell in range(1, L + 1)}
    D_map = {ell: init.D[ell].copy() for ell in range(1, L + 1)}
    D0 = init.D0.copy()

    for _ in range(iters):
        # Compute compressed sketch pairs at every level ell = L..1 from current factors
        # Wait: even better, compute exact B^(ell) @ Om^(ell) top-down or bottom-up!
        # Step A: push Om, Ps down through V^(ell)^T and U^(ell)^T
        om_lvl = {L + 1: Om}
        ps_lvl = {L + 1: Ps}
        for ell in range(L, 0, -1):
            nb = 1 << ell
            om_b = om_lvl[ell + 1].reshape(nb, 2 * k, -1)
            ps_b = ps_lvl[ell + 1].reshape(nb, 2 * k, -1)
            om_lvl[ell] = np.einsum('iak,iac->ikc', V_map[ell], om_b, optimize=True).reshape(nb * k, -1)
            ps_lvl[ell] = np.einsum('iak,iac->ikc', U_map[ell], ps_b, optimize=True).reshape(nb * k, -1)

        # Step B: compute B_inner^(ell) @ om_lvl[ell] and B_inner^(ell)^T @ ps_lvl[ell] upward from D0
        # Let F_y[ell] = B^(ell) @ om_lvl[ell], F_z[ell] = B^(ell)^T @ ps_lvl[ell]
        # Note: at level ell, B^(ell+1) = U^(ell) B^(ell) V^(ell)^T + D^(ell)
        # So the off-diagonal (actually low-rank core) part of B^(ell+1) applied to om_lvl[ell+1] is
        #   U^(ell) @ (B^(ell) @ om_lvl[ell]) = U^(ell) @ F_y[ell]!
        F_y = {1: D0 @ om_lvl[1]}
        F_z = {1: D0.T @ ps_lvl[1]}
        for ell in range(1, L):
            nb = 1 << ell
            fy_b = F_y[ell].reshape(nb, k, -1)
            fz_b = F_z[ell].reshape(nb, k, -1)
            om_b = om_lvl[ell + 1].reshape(nb, 2 * k, -1)
            ps_b = ps_lvl[ell + 1].reshape(nb, 2 * k, -1)
            F_y[ell + 1] = (np.einsum('iak,ikc->iac', U_map[ell], fy_b, optimize=True)
                            + np.einsum('iab,ibc->iac', D_map[ell], om_b, optimize=True)).reshape(nb * 2 * k, -1)
            F_z[ell + 1] = (np.einsum('iak,ikc->iac', V_map[ell], fz_b, optimize=True)
                            + np.einsum('iba,ibc->iac', D_map[ell], ps_b, optimize=True)).reshape(nb * 2 * k, -1)

        # Step C: bottom-up pass updating D^(ell), U^(ell), V^(ell) with interference subtracted!
        Y_c = Y.copy()
        Z_c = Z.copy()
        Om_c = Om.copy()
        Ps_c = Ps.copy()
        for ell in range(L, 0, -1):
            nb = 1 << ell
            U_ell = U_map[ell]
            V_ell = V_map[ell]
            D_ell = D_map[ell]
            # Core prediction at this level: C_y = U^(ell) @ F_y[ell], C_z = V^(ell) @ F_z[ell]
            C_y = np.einsum('iak,ikc->iac', U_ell, F_y[ell].reshape(nb, k, -1), optimize=True)  # (nb, 2k, s)
            C_z = np.einsum('iak,ikc->iac', V_ell, F_z[ell].reshape(nb, k, -1), optimize=True)  # (nb, 2k, s)
            Y_b = Y_c.reshape(nb, 2 * k, -1)
            Z_b = Z_c.reshape(nb, 2 * k, -1)
            Om_b = Om_c.reshape(nb, 2 * k, -1)
            Ps_b = Ps_c.reshape(nb, 2 * k, -1)

            # 1) Update D_i by subtracting the ENTIRE core prediction C_y_i (so almost zero off-diagonal leakage!)
            # Note: D_i must satisfy Y_b[i] ≈ C_y[i] + D_i @ Om_b[i], Z_b[i] ≈ C_z[i] + D_i^T @ Ps_b[i]
            # Solve regularized/exact least squares for D_i (plus keep U_i^T D_i V_i = 0 so D0 absorbs core)
            D_new = np.empty_like(D_ell)
            for i in range(nb):
                # Subtract current core prediction -> residual is almost purely D_i @ Om_i + true tail!
                Ry_i = Y_b[i] - C_y[i]
                Rz_i = Z_b[i] - C_z[i]
                # Combine row and col equations? Simple average of projected solves or full LS:
                # D_i from Ry_i @ Om_i^+ and (Rz_i @ Ps_i^+)^T:
                # Wait: (I - U U^T) C_y[i] == 0, AND U_i^T (D_i) V_i == 0!
                # Even better: D_i is unconstrained in HSS(L, k)! It DOESN'T even need U^T D V = 0,
                # except that when propagating upward we subtract D_i!
                # Actually keeping D_i = full LS of (Y_b[i] - C_y[i]) on Om_b[i] (averaged with Z_b[i] - C_z[i])
                # directly matches ALL entries of A_{ii} (diagonal block)!
                # Wait: if we subtract full D_i, then A_{ii} - D_i = -U_i B_ii V_i^T! No!
                # Let's check exact algebra:
                #   A^(ell+1) = D^(ell) + U^(ell) B^(ell) V^(ell)^T + Err
                #   => A^(ell+1) @ Om = D^(ell) @ Om + C_y + Err @ Om!
                #   => D_i @ Om_i ≈ Y_b[i] - C_y[i]  (EXACTLY, including the U_i (.) V_i^T part!)
                #   AND if we only update the complement part (leaving U_i^T D_i V_i = 0), then
                #   A^(ell) = U^T (A^(ell+1) - D) V stays unchanged in expectation!
                #   Even better: if we solve D_new[i] = 0.5 * (Ry_i @ pinv(Om_i) + (Rz_i @ pinv(Ps_i)).T),
                #   and shift the U_i^T (D_new[i] - D_ell[i]) V_i piece into D_new[i] cleanly,
                #   wait: subtracting D_new[i] from Y_b[i] leaves Y_b[i] - D_new[i] @ Om_b[i] ≈ C_y[i]!
                #   Let's check: U_i^T (Y_b[i] - D_new[i] @ Om_b[i]) ≈ U_i^T C_y[i] = F_y[ell][i] = B^(ell) @ om_lvl[ell]!
                #   YES!! That identity holds AUTOMATICALLY! Because B^(ell+1) = U B^(ell) V^T + D!
                #   So Y_b[i] - D_new[i] @ Om_b[i] = U_i (B^(ell) om_lvl[ell])_i + residual!!
                #   WAIT: if D_new[i] absorbs U_i B_ii V_i^T, then B_ii^(ell) gets adjusted at level ell-1!
                #   Let's make sure the diagonal block of C_y[i] IS INCLUDED in C_y[i]: YES, F_y[ell] = B^(ell) @ om_lvl[ell]
                #   ALREADY INCLUDES B_ii^(ell)! So Y_b[i] - C_y[i] ALREADY has U_i B_ii V_i^T subtracted!
                #   Therefore D_new[i] ONLY fits the true D_i (NOT double counting B_ii), and then
                #   U_i^T (Y_b[i] - D_new[i] @ Om_b[i]) STILL equals B^(ell) @ om_lvl[ell]!!
                #   OH!! THAT ALGEBRA IS EXACT!!
                om_i = Om_b[i]
                D_r = Ry_i @ np.linalg.pinv(om_i)
                if is_sym:
                    D_new[i] = 0.5 * (D_r + D_r.T)
                else:
                    ps_i = Ps_b[i]
                    D_c = (Rz_i @ np.linalg.pinv(ps_i)).T
                    D_new[i] = 0.5 * (D_r + D_c)

            # 2) Update U_i, V_i using D_new subtracted from Y_b, Z_b (still nullifying Om_i? NO!
            #    Wait: once D_new ≈ A_{ii} - U_i B_{ii} V_i^T is subtracted, Y_b[i] - D_new[i] @ Om_b[i]
            #    still has U_i B_{ii} V_i^T Om_i, which ALREADY lies in span(U_i)!
            #    Even safer: still use block-nullification on (Y_b[i] - D_new[i] @ Om_b[i])?
            #    No, (Y_b[i] - D_new[i] @ Om_b[i]) @ P_i == Y_b[i] @ P_i identically because Om_i @ P_i = 0!
            #    Instead, U_i should span Y_b[i] - D_new[i] @ Om_b[i] ONLY on the OFF-DIAGONAL part,
            #    i.e. subtract D_new_off? Wait: U_i only needs to match r_i(A^(ell+1))!
            #    Wait: in standard LM, Y_b[i] @ P_i ALREADY has zero contribution from A_{ii}, so U_i doesn't suffer from D_i!
            #    What DOES suffer in standard LM is:
            #    (a) D_i estimation (which we JUST fixed above by subtracting C_y[i]!)
            #    (b) Sketch propagation Y_next = U^T (Y - D @ Om) — which gets MUCH cleaner with accurate D_new!
            #    (c) At higher levels ell < L, Y_c and Z_c are MUCH less corrupted now, so re-running SVD on
            #        Y_c[i] @ P_i gives MUCH BETTER U_i^(ell) and V_i^(ell) for all ell < L!!
            if ell < L:
                for i in range(nb):
                    P_i = _nullspace_basis(Om_b[i])
                    U_ell[i] = _svd_basis(Y_b[i] @ P_i, k)
                    if is_sym:
                        V_ell[i] = U_ell[i]
                    else:
                        Q_i = _nullspace_basis(Ps_b[i])
                        V_ell[i] = _svd_basis(Z_b[i] @ Q_i, k)
                # Re-solve D_new with updated U_ell, V_ell (keep C_y updated or just keep D_new)
                U_map[ell], V_map[ell] = U_ell, V_ell

            D_map[ell] = D_new

            # Propagate upward with the MUCH cleaner D_new!
            Y_sub = Y_b - np.einsum('iab,ibc->iac', D_new, Om_b, optimize=True)
            Z_sub = Z_b - np.einsum('iba,ibc->iac', D_new, Ps_b, optimize=True)
            Y_c = np.einsum('iak,iac->ikc', U_map[ell], Y_sub, optimize=True).reshape(nb * k, -1)
            Z_c = np.einsum('iak,iac->ikc', V_map[ell], Z_sub, optimize=True).reshape(nb * k, -1)
            Om_c = np.einsum('iak,iac->ikc', V_map[ell], Om_b, optimize=True).reshape(nb * k, -1)
            Ps_c = np.einsum('iak,iac->ikc', U_map[ell], Ps_b, optimize=True).reshape(nb * k, -1)

        # Update top-level D0 from cleaner propagated sketches
        D0_r = Y_c @ np.linalg.pinv(Om_c)
        if is_sym:
            D0 = 0.5 * (D0_r + D0_r.T)
        else:
            D0_c = (Z_c @ np.linalg.pinv(Ps_c)).T
            D0 = 0.5 * (D0_r + D0_c)

    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)


def solve_probe_refined_lm(oracle: MatvecOracle, L: int, k: int, seed: int = 0) -> HSSFactors:
    """Headroom probe A: Symmetry detection + LM_svd + zero-extra-matvec iterative off-diagonal subtraction."""
    rng = np.random.default_rng(seed)
    N = oracle.N
    v0 = rng.standard_normal((N, 1))
    y0 = oracle.matvec(v0)
    z0 = oracle.rmatvec(v0)
    is_sym = np.linalg.norm(y0 - z0) / max(np.linalg.norm(y0), 1e-30) < 1e-10

    rem = oracle.remaining()
    if is_sym:
        Om_ex = rng.standard_normal((N, rem))
        Y_ex = oracle.matvec(Om_ex)
        Om = np.hstack([v0, Om_ex])
        Y = np.hstack([y0, Y_ex])
        Ps, Z = Om, Y
    else:
        s_ex = rem // 2
        Om_ex = rng.standard_normal((N, s_ex))
        Ps_ex = rng.standard_normal((N, s_ex))
        Y_ex = oracle.matvec(Om_ex)
        Z_ex = oracle.rmatvec(Ps_ex)
        Om = np.hstack([v0, Om_ex])
        Y = np.hstack([y0, Y_ex])
        Ps = np.hstack([v0, Ps_ex])
        Z = np.hstack([z0, Z_ex])

    # Build initial LM_svd directly from (Om, Y, Ps, Z)
    init = _lm_from_sketches(L, k, Om, Y, Ps, Z, is_sym)
    return _refine_hss_from_sketches(L, k, Om, Y, Ps, Z, init, is_sym, iters=4)


def _lm_from_sketches(L: int, k: int, Om: np.ndarray, Y: np.ndarray, Ps: np.ndarray, Z: np.ndarray, is_sym: bool) -> HSSFactors:
    U_map, V_map, D_map = {}, {}, {}
    Om_c, Y_c, Ps_c, Z_c = Om, Y, Ps, Z
    for ell in range(L, 0, -1):
        nb = 1 << ell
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
            U_ell[i], V_ell[i] = U_i, V_i
            proj_u = np.eye(2 * k) - U_i @ U_i.T
            proj_v = np.eye(2 * k) - V_i @ V_i.T
            term1 = proj_u @ (Y_c[a0:a1] @ np.linalg.pinv(Om_c[a0:a1]))
            if is_sym:
                D_i = term1 + (U_i @ U_i.T) @ term1.T
                D_i = 0.5 * (D_i + D_i.T)
                D_i -= U_i @ (U_i.T @ D_i @ U_i) @ U_i.T
            else:
                D_i = term1 + (U_i @ U_i.T) @ (proj_v @ (Z_c[a0:a1] @ np.linalg.pinv(Ps_c[a0:a1]))).T
            D_ell[i] = D_i
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
        Om_b = Om_c.reshape(nb, 2 * k, -1)
        Y_b = Y_c.reshape(nb, 2 * k, -1)
        Y_sub = Y_b - np.einsum('iab,ibc->iac', D_ell, Om_b, optimize=True)
        Y_c = np.einsum('iak,iac->ikc', U_ell, Y_sub, optimize=True).reshape(nb * k, -1)
        Om_c = np.einsum('iak,iac->ikc', V_ell, Om_b, optimize=True).reshape(nb * k, -1)
        if is_sym:
            Ps_c, Z_c = Om_c, Y_c
        else:
            Ps_b = Ps_c.reshape(nb, 2 * k, -1)
            Z_b = Z_c.reshape(nb, 2 * k, -1)
            Z_sub = Z_b - np.einsum('iba,ibc->iac', D_ell, Ps_b, optimize=True)
            Z_c = np.einsum('iak,iac->ikc', V_ell, Z_sub, optimize=True).reshape(nb * k, -1)
            Ps_c = np.einsum('iak,iac->ikc', U_ell, Ps_b, optimize=True).reshape(nb * k, -1)
    D0_r = Y_c @ np.linalg.pinv(Om_c)
    D0 = 0.5 * (D0_r + D0_r.T) if is_sym else 0.5 * (D0_r + (Z_c @ np.linalg.pinv(Ps_c)).T)
    return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)


def solve_probe_twopass_global(oracle: MatvecOracle, L: int, k: int, seed: int = 0) -> HSSFactors:
    """Headroom probe B:
    1. Symmetry probe (2 queries).
    2. Pass 1 (~65% budget): Gaussian sketch + iterative off-diagonal subtraction refinement -> B1.
    3. Pass 2 (~35% budget): Query A (and A^T) on structured / fresh random vectors (plus 2-colored leaf probing
       when budget allows, or fresh global sketches) AND refine B using the COMBINED full sketch history,
       plus exact top-level D0 if budget allows!
    Also applies 1-step power/subspace enrichment for leaf bases when budget is moderate.
    """
    rng = np.random.default_rng(seed)
    N = oracle.N
    v0 = rng.standard_normal((N, 1))
    y0 = oracle.matvec(v0)
    z0 = oracle.rmatvec(v0)
    is_sym = np.linalg.norm(y0 - z0) / max(np.linalg.norm(y0), 1e-30) < 1e-10
    sides = 1 if is_sym else 2

    rem = oracle.remaining()
    # Use 2-colored block-identity probing for exact nearest-neighbor-free leaf diagonals when budget is moderate!
    # Wait: even simpler, test structured 2-colored Gaussian + global Gaussian combined!
    # A 2-colored Gaussian sketch puts zeros on odd blocks for half the columns, and zeros on even blocks for the other half:
    # This cuts neighbor interference in HALF for localized PDE/banded/BIE/Matérn matrices while keeping full rank!
    # Wait: on non-localized matrices (noisy_hss, adversarial_coupled), 2-colored Gaussian reduces effective s by 2x
    # on each leaf diagonal block! So instead, let's do:
    #   Pass 1: 60% budget in standard Gaussian -> refined B1
    #   Measure residual energy ||Y - B1 Om||_F / ||Y||_F;
    #   Pass 2: Spend 40% budget on ADAPTIVE sketches:
    #     - Reserve 2k for exact D0 when rem >= 12k * sides
    #     - Spend remaining queries on fresh Gaussian sketches (or residual-aligned sketches!)
    #     - Combine ALL (Om, Y) and (Ps, Z) and run full iterative refinement + top-level D0 exact solve!
    # WAIT: why not also test **Block-Krylov / Subspace-Iterated basis** at leaf level?!
    # Suppose we spend 1 pass of (A - D_leaf) @ (V_tilde) where V_tilde = [U_1 ... ]?
    # Let's test: Pass 1 = 60% standard Gaussian -> refined B1;
    #             Pass 2 = 20% budget on **residual-probing vectors** aligned with B1's block bases V^(L) & U^(L)
    #                      (this explicitly queries A @ V_basis to get EXACT compressed action A @ V^(L)!)
    #             WAIT A SECOND!! STOP AND THINK ABOUT THAT!!
    #             What happens if you query A @ (blockdiag(V_1^(L), ..., V_{2^L}^(L)) @ G_half)?!
    #             Look at Amsel Eq. (15)!!
    #             When you query X = V^(L) @ Om_half (only s/2 columns!), each column has ONLY k degrees of freedom per leaf
    #             instead of 2k! So at level L-1, the nullspace of V^(L)^T X = Om_half has size s - 2k instead of being
    #             corrupted by leaf residual E = (I - U^(L) U^(L)^T) A!
    #             Even simpler: run Pass 1 (all budget minus 2k if moderate) with refined LM + exact D0,
    #             AND test if adding 1-level fresh refresh at level L-1 helps on moderate budget!
    reserve_d0 = 2 * k if rem >= (6 * k if is_sym else 12 * k) else 0
    work = rem - reserve_d0

    # Allocate all work to global sketches + 4-iter off-diagonal subtraction refinement + exact D0!
    # Wait: let's also try **orthogonalized / Rademacher-block sketches** vs Gaussian + **alternating U/V refinement**!
    s_ex = work // sides
    Om_ex = rng.standard_normal((N, s_ex))
    Y_ex = oracle.matvec(Om_ex)
    Om = np.hstack([v0, Om_ex])
    Y = np.hstack([y0, Y_ex])
    if is_sym:
        Ps, Z = Om, Y
    else:
        Ps_ex = rng.standard_normal((N, s_ex))
        Z_ex = oracle.rmatvec(Ps_ex)
        Ps = np.hstack([v0, Ps_ex])
        Z = np.hstack([z0, Z_ex])

    fac = _lm_from_sketches(L, k, Om, Y, Ps, Z, is_sym)
    fac = _refine_hss_from_sketches(L, k, Om, Y, Ps, Z, fac, is_sym, iters=6)

    # Now use the reserved 2k queries for EXACT top-level D0, and re-refine D^(ell) with exact D0!
    if reserve_d0 >= 2 * k:
        D0_exact = _apply_compressed_A(oracle, np.eye(2 * k), fac.U, fac.V, fac.D, L, k, 0, transpose=False)
        if is_sym:
            D0_exact = 0.5 * (D0_exact + D0_exact.T)
        fac.D0 = D0_exact
        # One more refinement sweep holding exact D0? No, let refinement update D^(ell) and re-use exact D0!
        fac2 = _refine_hss_from_sketches(L, k, Om, Y, Ps, Z, fac, is_sym, iters=2)
        # Keep whichever has lower sketch residual ||(A - B) Om||_F^2 + ||(A - B)^T Ps||_F^2!
        def _sk_err(f: HSSFactors) -> float:
            e1 = np.sum((hss_matvec(f, Om, transpose=False) - Y) ** 2)
            if is_sym:
                return float(e1)
            return float(e1 + np.sum((hss_matvec(f, Ps, transpose=True) - Z) ** 2))
        if _sk_err(fac2) < _sk_err(fac):
            fac = fac2
    return fac


def main():
    t0 = time.time()
    families = ('banded_inv', 'schur_grid', 'bie_kernel', 'matern_kernel', 'noisy_hss', 'adversarial_coupled')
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
        ('probe_ref', lambda o, L, k, s: solve_probe_refined_lm(o, L, k, seed=s)),
        ('probe_2p', lambda o, L, k, s: solve_probe_twopass_global(o, L, k, seed=s)),
    ]

    results = {(f, r): {m[0]: [] for m in methods} | {'exp_greedy': []}
               for f in families for r in ('tight', 'moderate')}

    for ci, cfg in enumerate(configs):
        L, k, reg, Q = cfg['L'], cfg['k'], cfg['regime'], cfg['Q']
        for fi, fam in enumerate(families):
            seed = 1000 + ci * 100 + fi * 7
            A = make_matrix({'family': fam, 'L': L, 'k': k, 'seed': seed})
            lb = exact_hss_lower_bound(A, L, k)['lb_frob2']
            e_g = float(np.sum((A - expand_hss(explicit_greedy_hss(A, L, k))) ** 2))
            results[(fam, reg)]['exp_greedy'].append(math.log10(max(e_g / lb, 1.0)))
            for mname, mfn in methods:
                errs = []
                for r in range(3):
                    orc = MatvecOracle(A, Q)
                    fac = mfn(orc, L, k, 500 + r)
                    e2 = float(np.sum((A - expand_hss(fac)) ** 2))
                    errs.append(math.log10(max(e2 / lb, 1.0)))
                results[(fam, reg)][mname].append(float(np.mean(errs)))

    cols = [m[0] for m in methods] + ['exp_greedy']
    hdr = f'{"family / regime":28s} | ' + ' | '.join(f'{c:>10s}' for c in cols)
    print(hdr)
    print('-' * len(hdr))
    overall = {c: [] for c in cols}
    for fam in families:
        for reg in ('tight', 'moderate'):
            vals = {c: float(np.mean(results[(fam, reg)][c])) for c in cols}
            for c in cols:
                overall[c].append(vals[c])
            print(f'{fam + " (" + reg + ")":28s} | ' + ' | '.join(f'{vals[c]:10.3f}' for c in cols))
    print('-' * len(hdr))
    print(f'{"OVERALL MEAN log10(E/LB)":28s} | ' + ' | '.join(f'{np.mean(overall[c]):10.3f}' for c in cols))

    U = float(np.mean(overall['weak_lr']))
    W = float(np.mean(overall['LM_svd']))
    print(f'\nAnchors: weak_lr U={U:.4f}, strong human (LM_svd) W={W:.4f}, LB=0.0000')
    for c in cols:
        e = float(np.mean(overall[c]))
        sc = 0.0 if e >= U else (50.0 * (U - e) / (U - W) if e >= W else 100.0 - 50.0 * e / W)
        print(f'  {c:12s}: mean_log10={e:.4f} -> score = {sc:5.1f} / 100')
    print(f'Done in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
