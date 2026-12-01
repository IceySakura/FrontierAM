"""Diagnose where LM_svd loses error vs explicit greedy, and verify clean bug-free black-box headroom probes."""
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
from prototype_m2_probes import _lm_from_sketches  # noqa: E402


def _sym_lm(oracle: MatvecOracle, L: int, k: int, seed: int = 0) -> tuple[HSSFactors, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetry-aware LM_svd: 2-query symmetry check (reused!) doubles effective sketch size on symmetric A."""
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
    fac = _lm_from_sketches(L, k, Om, Y, Ps, Z, is_sym)
    return fac, is_sym, Om, Y, Ps, Z


def solve_probe_clean_refine(oracle: MatvecOracle, L: int, k: int, seed: int = 0) -> HSSFactors:
    """Clean, mathematically exact black-box probe:
    1. Symmetry detection (doubles s on symmetric matrices, costs 0 net queries since v0 is reused).
    2. Use ~85% of budget for initial sketch (or all budget if tight), build initial LM_svd.
    3. Exact ZERO-extra-matvec diagonal-block & top-level refinement:
       HOLD U, V FIXED, and sweep bottom-up/top-down updating D^(ell) and D0 using EXACT residual
       R_Y = Y - B(Om), R_Z = Z - B^T(Ps)!
       Because U, V stay fixed during the D-sweep, the basis NEVER drifts; we update D_i^(ell) ONLY in the
       orthogonal complement of U_i (.) V_i^T (so U_i^T delta_D_i V_i = 0) and update D0 in the core!
    4. Even better: at moderate budget, reserve 15-25% of queries to do 1-pass SUBSPACE ITERATION
       (or structured block-colored leaf probing to eliminate adjacent-block interference in D^(L) & U^(L))!
    """
    fac, is_sym, Om, Y, Ps, Z = _sym_lm(oracle, L, k, seed=seed)

    # Exact fixed-(U,V) linear least-squares refinement of D^(1..L) and D0!
    # Look how clean this is: with fixed U, V, B is LINEAR in (D0, D^(1..L))!
    # Given any current B, let Ry = Y - B @ Om, Rz = Z - B^T @ Ps.
    # For each level ell = L .. 1:
    #   Project Ry, Rz down to level ell+1 (or equivalently, push Om/Ps down through V^T/U^T and pull Ry/Rz up through U^T/V^T!)
    #   Wait: at level L, delta_D_i^(L) affects Y_i directly as delta_D_i^(L) @ Om_i!
    #   If we restrict delta_D_i^(L) so that U_i^T delta_D_i^(L) V_i = 0 (orthogonal to core!),
    #   then updating D_i^(L) += delta_D_i^(L) ONLY changes the complement of U_i (.) V_i^T!
    #   And then recomputing Ry = Y - B @ Om, Rz = Z - B^T @ Ps is EXACT!
    def _sketch_loss(f: HSSFactors) -> float:
        e1 = float(np.sum((hss_matvec(f, Om, transpose=False) - Y) ** 2))
        if is_sym:
            return e1
        return e1 + float(np.sum((hss_matvec(f, Ps, transpose=True) - Z) ** 2))

    # Precompute compressed Om, Ps at every level (constant since U, V fixed!)
    om_lvl = {L + 1: Om}
    ps_lvl = {L + 1: Ps}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        om_lvl[ell] = np.einsum('iak,iac->ikc', fac.V[ell], om_lvl[ell + 1].reshape(nb, 2 * k, -1), optimize=True).reshape(nb * k, -1)
        ps_lvl[ell] = np.einsum('iak,iac->ikc', fac.U[ell], ps_lvl[ell + 1].reshape(nb, 2 * k, -1), optimize=True).reshape(nb * k, -1)

    for _ in range(4):
        # Compute exact global residual Ry = Y - B Om, Rz = Z - B^T Ps
        Ry = Y - hss_matvec(fac, Om, transpose=False)
        Rz = Ry if is_sym else (Z - hss_matvec(fac, Ps, transpose=True))
        # Pull Ry, Rz upward through U^T, V^T to every level!
        ry_lvl = {L + 1: Ry}
        rz_lvl = {L + 1: Rz}
        for ell in range(L, 0, -1):
            nb = 1 << ell
            ry_lvl[ell] = np.einsum('iak,iac->ikc', fac.U[ell], ry_lvl[ell + 1].reshape(nb, 2 * k, -1), optimize=True).reshape(nb * k, -1)
            rz_lvl[ell] = np.einsum('iak,iac->ikc', fac.V[ell], rz_lvl[ell + 1].reshape(nb, 2 * k, -1), optimize=True).reshape(nb * k, -1)

        # Update D0 first (top core)
        dD0_r = ry_lvl[1] @ np.linalg.pinv(om_lvl[1])
        if is_sym:
            dD0 = 0.5 * (dD0_r + dD0_r.T)
        else:
            dD0 = 0.5 * (dD0_r + (rz_lvl[1] @ np.linalg.pinv(ps_lvl[1])).T)
        fac.D0 = fac.D0 + dD0

        # Recompute global residual and update each level's complement D^(ell) from ell = 1 .. L!
        for ell in range(1, L + 1):
            Ry = Y - hss_matvec(fac, Om, transpose=False)
            Rz = Ry if is_sym else (Z - hss_matvec(fac, Ps, transpose=True))
            # Pull Ry, Rz up from L+1 to ell+1
            ry_c, rz_c = Ry, Rz
            for j in range(L, ell, -1):
                nb_j = 1 << j
                ry_c = np.einsum('iak,iac->ikc', fac.U[j], ry_c.reshape(nb_j, 2 * k, -1), optimize=True).reshape(nb_j * k, -1)
                rz_c = ry_c if is_sym else np.einsum('iak,iac->ikc', fac.V[j], rz_c.reshape(nb_j, 2 * k, -1), optimize=True).reshape(nb_j * k, -1)
            nb = 1 << ell
            ry_b = ry_c.reshape(nb, 2 * k, -1)
            rz_b = rz_c.reshape(nb, 2 * k, -1)
            om_b = om_lvl[ell + 1].reshape(nb, 2 * k, -1)
            ps_b = ps_lvl[ell + 1].reshape(nb, 2 * k, -1)
            for i in range(nb):
                U_i, V_i = fac.U[ell][i], fac.V[ell][i]
                proj_u = np.eye(2 * k) - U_i @ U_i.T
                proj_v = np.eye(2 * k) - V_i @ V_i.T
                # Only update complement of U_i (.) V_i^T -> completely orthogonal to higher/lower core!
                t1 = proj_u @ (ry_b[i] @ np.linalg.pinv(om_b[i]))
                if is_sym:
                    dD = t1 + (U_i @ U_i.T) @ t1.T
                    dD = 0.5 * (dD + dD.T)
                    dD -= U_i @ (U_i.T @ dD @ U_i) @ U_i.T
                else:
                    t2 = (U_i @ U_i.T) @ (proj_v @ (rz_b[i] @ np.linalg.pinv(ps_b[i]))).T
                    dD = t1 + t2
                fac.D[ell][i] = fac.D[ell][i] + dD
    return fac


def solve_probe_colored_and_refine(oracle: MatvecOracle, L: int, k: int, seed: int = 0) -> HSSFactors:
    """Headroom probe 2:
    Uses structured 2-colored/block-orthogonal probing + global Gaussian sketch + exact fixed-(U,V) residual polish!
    Specifically:
      - In Pass 1, uses 2-colored leaf probing (even leaves / odd leaves separately) for 50% of budget?
        Wait: 2-colored probing puts zeros on odd blocks for half the columns -> STILL full rank on every leaf block
        ONLY if each color gets > 2k columns! So only use 2-coloring when s_total >= 5*k (which holds for moderate
        and symmetric tight!). Even better: use **block-orthogonalized Rademacher/Gaussian** where columns of Om_i
        are exact orthonormal rows (eliminates Wishart pseudoinverse condition-number blowup!), AND in moderate
        budget add 2-colored + exact D0 + global iterative residual polish!
    """
    rng = np.random.default_rng(seed)
    N = oracle.N
    v0 = rng.standard_normal((N, 1))
    y0 = oracle.matvec(v0)
    z0 = oracle.rmatvec(v0)
    is_sym = np.linalg.norm(y0 - z0) / max(np.linalg.norm(y0), 1e-30) < 1e-10
    sides = 1 if is_sym else 2

    rem = oracle.remaining()
    # Reserve 2k queries for exact D0 when budget >= 14k (non-sym) or 7k (sym)
    reserve_d0 = 2 * k if rem >= (7 * k if is_sym else 14 * k) else 0
    work = rem - reserve_d0
    s_total = work // sides

    # Key trick #1: Row-orthonormalize each leaf block of Om (shape 2k x s)!
    # Why? For any block i, pinv(Om_i) = Om_i^T when Om_i @ Om_i^T = I_{2k} (exact tight frame)!
    # That COMPLETELY eliminates the Gaussian Wishart variance blowup factor s / (s - 2k - 1)!!
    # Check: when s = 2.5k, Gaussian Wishart inflates variance by 2.5 / 0.5 = 5x; tight-frame Om_i has factor 1.0x!
    # Wait: if each leaf block Om_i has independent random orthonormal rows (Haar Stiefel!), then:
    #   - Om_i @ P_i = 0 still gives an EXACT (s - 2k)-dim orthogonal complement!
    #   - G_i = Om_{-i} is STILL completely independent of Om_i and isotropic!
    #   - pinv(Om_i) = Om_i^T has ALL singular values EXACTLY 1 (zero condition-number amplification!!)!
    nb_L = 1 << L
    def _make_stiefel_blocks(s: int) -> np.ndarray:
        M = np.empty((N, s), dtype=np.float64)
        scale = math.sqrt(s / (2 * k))
        for i in range(nb_L):
            G = rng.standard_normal((2 * k, s))
            if s >= 2 * k:
                # Orthonormalize rows: G = L Q -> take Q (2k x s) with Q Q^T = I
                Q, _ = np.linalg.qr(G.T, mode='reduced')
                M[i * 2 * k:(i + 1) * 2 * k] = Q.T * scale
            else:
                M[i * 2 * k:(i + 1) * 2 * k] = G
        return M

    # Split s_total: if s_total >= 8*k, put 1/3 into 2-colored leaf probes (zeroing odd/even blocks) to kill
    # adjacent-block interference on PDE/BIE/banded/Matérn, and 2/3 into Stiefel-block global probes!
    if s_total >= 8 * k:
        s_glob = (2 * s_total) // 3
        s_col = (s_total - s_glob) // 2  # each of 2 colors gets s_col >= 1.33*k; wait need >= 2k per color? No, combined with global!
        Om_g = _make_stiefel_blocks(s_glob)
        Om_c0 = _make_stiefel_blocks(s_col)
        Om_c1 = _make_stiefel_blocks(s_col)
        # Zero odd blocks in Om_c0, even blocks in Om_c1 (boost remaining by sqrt(2))
        for i in range(nb_L):
            if i % 2 == 1:
                Om_c0[i * 2 * k:(i + 1) * 2 * k] = 0.0
            else:
                Om_c1[i * 2 * k:(i + 1) * 2 * k] = 0.0
        Om_ex = np.hstack([Om_g, Om_c0 * math.sqrt(2.0), Om_c1 * math.sqrt(2.0)])
        if not is_sym:
            Ps_g = _make_stiefel_blocks(s_glob)
            Ps_c0 = _make_stiefel_blocks(s_col)
            Ps_c1 = _make_stiefel_blocks(s_col)
            for i in range(nb_L):
                if i % 2 == 1:
                    Ps_c0[i * 2 * k:(i + 1) * 2 * k] = 0.0
                else:
                    Ps_c1[i * 2 * k:(i + 1) * 2 * k] = 0.0
            Ps_ex = np.hstack([Ps_g, Ps_c0 * math.sqrt(2.0), Ps_c1 * math.sqrt(2.0)])
    else:
        Om_ex = _make_stiefel_blocks(s_total)
        if not is_sym:
            Ps_ex = _make_stiefel_blocks(s_total)

    Y_ex = oracle.matvec(Om_ex)
    Om = np.hstack([v0, Om_ex])
    Y = np.hstack([y0, Y_ex])
    if is_sym:
        Ps, Z = Om, Y
    else:
        Z_ex = oracle.rmatvec(Ps_ex)
        Ps = np.hstack([v0, Ps_ex])
        Z = np.hstack([z0, Z_ex])

    fac = _lm_from_sketches(L, k, Om, Y, Ps, Z, is_sym)

    # Exact D0 via reserved 2k queries
    if reserve_d0 >= 2 * k:
        D0_ex = _apply_compressed_A(oracle, np.eye(2 * k), fac.U, fac.V, fac.D, L, k, 0, transpose=False)
        fac.D0 = 0.5 * (D0_ex + D0_ex.T) if is_sym else D0_ex

    # Run clean fixed-(U,V) global residual polish for D^(1..L) and D0!
    om_lvl = {L + 1: Om}
    ps_lvl = {L + 1: Ps}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        om_lvl[ell] = np.einsum('iak,iac->ikc', fac.V[ell], om_lvl[ell + 1].reshape(nb, 2 * k, -1), optimize=True).reshape(nb * k, -1)
        ps_lvl[ell] = np.einsum('iak,iac->ikc', fac.U[ell], ps_lvl[ell + 1].reshape(nb, 2 * k, -1), optimize=True).reshape(nb * k, -1)

    for _ in range(4):
        if reserve_d0 < 2 * k:
            Ry = Y - hss_matvec(fac, Om, transpose=False)
            Rz = Ry if is_sym else (Z - hss_matvec(fac, Ps, transpose=True))
            ry_c, rz_c = Ry, Rz
            for j in range(L, 0, -1):
                nb_j = 1 << j
                ry_c = np.einsum('iak,iac->ikc', fac.U[j], ry_c.reshape(nb_j, 2 * k, -1), optimize=True).reshape(nb_j * k, -1)
                rz_c = ry_c if is_sym else np.einsum('iak,iac->ikc', fac.V[j], rz_c.reshape(nb_j, 2 * k, -1), optimize=True).reshape(nb_j * k, -1)
            dD0_r = ry_c @ np.linalg.pinv(om_lvl[1])
            fac.D0 = fac.D0 + (0.5 * (dD0_r + dD0_r.T) if is_sym else 0.5 * (dD0_r + (rz_c @ np.linalg.pinv(ps_lvl[1])).T))

        for ell in range(1, L + 1):
            Ry = Y - hss_matvec(fac, Om, transpose=False)
            Rz = Ry if is_sym else (Z - hss_matvec(fac, Ps, transpose=True))
            ry_c, rz_c = Ry, Rz
            for j in range(L, ell, -1):
                nb_j = 1 << j
                ry_c = np.einsum('iak,iac->ikc', fac.U[j], ry_c.reshape(nb_j, 2 * k, -1), optimize=True).reshape(nb_j * k, -1)
                rz_c = ry_c if is_sym else np.einsum('iak,iac->ikc', fac.V[j], rz_c.reshape(nb_j, 2 * k, -1), optimize=True).reshape(nb_j * k, -1)
            nb = 1 << ell
            ry_b = ry_c.reshape(nb, 2 * k, -1)
            rz_b = rz_c.reshape(nb, 2 * k, -1)
            om_b = om_lvl[ell + 1].reshape(nb, 2 * k, -1)
            ps_b = ps_lvl[ell + 1].reshape(nb, 2 * k, -1)
            for i in range(nb):
                U_i, V_i = fac.U[ell][i], fac.V[ell][i]
                proj_u = np.eye(2 * k) - U_i @ U_i.T
                proj_v = np.eye(2 * k) - V_i @ V_i.T
                t1 = proj_u @ (ry_b[i] @ np.linalg.pinv(om_b[i]))
                if is_sym:
                    dD = t1 + (U_i @ U_i.T) @ t1.T
                    dD = 0.5 * (dD + dD.T)
                    dD -= U_i @ (U_i.T @ dD @ U_i) @ U_i.T
                else:
                    dD = t1 + (U_i @ U_i.T) @ (proj_v @ (rz_b[i] @ np.linalg.pinv(ps_b[i]))).T
                fac.D[ell][i] = fac.D[ell][i] + dD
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
        ('clean_ref', lambda o, L, k, s: solve_probe_clean_refine(o, L, k, seed=s)),
        ('stief_2c', lambda o, L, k, s: solve_probe_colored_and_refine(o, L, k, seed=s)),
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
                for r in range(2):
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
