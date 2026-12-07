"""Core HSS arithmetic, exact computable lower bound, explicit/oracle solvers, and 6-family matrix generator for hss-approximation v5.

Notation follows Amsel, Chen, Duman Keles, Halikias, Musco, Musco, Persson (SIMAX 47(2), 2026, arXiv:2505.16937), Definition 3:
  N = 2^(L+1) * k,  L >= 1, k >= 1.
  B^(1) = D0  (shape 2k x 2k)
  For ell = 1 .. L:
    B^(ell+1) = blockdiag(U^(ell)) @ B^(ell) @ blockdiag(V^(ell))^T + blockdiag(D^(ell))
  where U^(ell), V^(ell) have shape (2^ell, 2k, k) and D^(ell) has shape (2^ell, 2k, 2k).
  B = B^(L+1) in R^(N x N).

v5 data provenance (every family belongs to one of the three admissible categories, statement section 3):

  (A) recognised public dataset --
      `suitesparse_schur`: exact nested-dissection interface Schur complements
        S = K_{Gamma,Gamma} - K_{Gamma,I} K_{I,I}^{-1} K_{I,Gamma}
      of real symmetric positive definite (SPD) PDE/FEM sparse matrices from the SuiteSparse Matrix
      Collection (T. A. Davis & Y. Hu, ACM Trans. Math. Software 38(1), 2011; https://sparse.tamu.edu/).
      14 mutually disjoint matrices are cached under generation/suitesparse/ with full provenance
      (2 for samples, 6 for public, 6 for private). The separator skeleton Gamma of size N is built
      by recursive RCM vertex-separator bisection of the largest remaining subdomain (nested dissection,
      George 1973; Xia et al., SIMAX 31(3), 2009) and ordered by RCM of its fill graph.

  (B) literature-recognised generators with parameters inside published ranges --
      `matern_kernel`: 2D clustered Matern-1/2, Matern-3/2, and Rational Quadratic covariance kernels
      with Morton Z-order hierarchical ordering and diagonal nugget (Rasmussen & Williams 2006, §4.2;
      Ambikasaran et al., IEEE TPAMI 38(2), 2016; Yu et al., SC 2017; Chen, Stein & Martinsson, SISC 2022).
      Published parameter range: ell in [0.11, 0.20], alpha in [0.65, 0.90], nugget in [0.02, 0.15].

      `bie_kernel`: Nystrom discretization of a 2D oscillatory boundary integral operator on smooth
      star-shaped closed curves r(t) = 1 + sum_{m=2}^{M+1} a_m cos(m t + phi_m) (Martinsson & Rokhlin,
      J. Comput. Phys. 205(1), 2005; Gillman, Young & Martinsson, Front. Math. China 7, 2012;
      Levitt & Martinsson, SISC 46(3), 2024, §5.1; Amsel et al., SIMAX 47(2), 2026, §5).
      Published parameter range: M in [4, 7], wavenumber kappa in [10, 20], oscillatory weight in [0.35, 0.60].

      `convdiff_exp`: matrix exponential exp(-tau * L_h) of the 5-point upwind finite-difference
      discretization of the 2D convection-diffusion operator L u = -nu * Delta u + b(x,y) . grad u
      on an n_x x n_y = N grid ordered by Morton Z-order (Massei, Robol & Kressner, SISC 42(2), 2020,
      hm-toolbox §4.1; Benzi & Simoncini, SIAM Rev. 57(4), 2015; Elman, Silvester & Wathen 2014, §3.1).
      Published parameter range: nu in [0.06, 0.14], tau in [0.005, 0.018], ||b|| in [1.5, 3.0].

      `frac_laplacian`: fractional power (-div(a(x,y) grad) + c I)^{-alpha} of a 2D variable-coefficient
      elliptic operator on an n_x x n_y = N grid ordered by Morton Z-order (Massei, Robol & Kressner,
      SISC 42(2), 2020, §4.2; Bonito & Pasciak, Math. Comp. 84(295), 2015; Harbrecht, Peters & Schneider,
      Numer. Math. 120, 2012). Published parameter range: alpha in [0.40, 0.75], diffusivity contrast in
      [0.45, 0.85], shift c in [2.0, 6.0].

  (C) published hard construction --
      `adversarial_coupled`: coupled multi-level trap construction behind Amsel et al. (SIMAX 47(2), 2026),
      Theorem 12 (eq. (B.1)), direct-summed per leaf block with a multi-level planted HSS(L, k1) block so
      that optimal HSS(L, k) beats global rank-k approximation, with parameter delta in [0.10, 0.20].

Admissible transforms (stated in problem.md section 3; they preserve HSS(L, k) and E_{L,k}(A) identically):
  - Frobenius normalization A <- sqrt(N) * A / ||A||_F on all families;
  - Hidden leaf-block orthogonal congruence A <- blockdiag(Q_i) A blockdiag(Q_i)^T (Q_i in O(2k)) on
    `suitesparse_schur` and `frac_laplacian` (preserves SPD, eigenvalues, S_{L,k}, and E_{L,k}(A));
  - Hidden two-sided leaf-block orthogonal transform A <- blockdiag(Q_i) A blockdiag(P_i)^T (Q_i, P_i in O(2k))
    on `convdiff_exp` and `adversarial_coupled` (preserves S_{L,k}, off-diagonal singular values, and E_{L,k}(A)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ERROR_CAP = 3.0  # log10(E / LB) clip ceiling (1000x worse than theoretical lower bound)
SUITESPARSE_DIR = Path(__file__).resolve().parent / 'suitesparse'

FAMILIES = (
    'suitesparse_schur',
    'matern_kernel',
    'bie_kernel',
    'convdiff_exp',
    'frac_laplacian',
    'adversarial_coupled',
)


@dataclass
class HSSFactors:
    L: int
    k: int
    D0: np.ndarray               # (2k, 2k)
    U: dict[int, np.ndarray]     # ell in 1..L -> (2^ell, 2k, k)
    V: dict[int, np.ndarray]     # ell in 1..L -> (2^ell, 2k, k)
    D: dict[int, np.ndarray]     # ell in 1..L -> (2^ell, 2k, 2k)


def validate_factors(factors: HSSFactors) -> None:
    L, k = factors.L, factors.k
    if L < 1 or k < 1:
        raise ValueError(f'invalid L={L}, k={k}')
    if factors.D0.shape != (2 * k, 2 * k) or not np.all(np.isfinite(factors.D0)):
        raise ValueError(f'invalid D0 shape {factors.D0.shape}')
    for ell in range(1, L + 1):
        nb = 1 << ell
        for name, mapping, expected in (
            ('U', factors.U, (nb, 2 * k, k)),
            ('V', factors.V, (nb, 2 * k, k)),
            ('D', factors.D, (nb, 2 * k, 2 * k)),
        ):
            arr = mapping.get(ell)
            if arr is None or arr.shape != expected or not np.all(np.isfinite(arr)):
                raise ValueError(f'invalid {name}[{ell}]: expected {expected}')


def expand_hss(factors: HSSFactors) -> np.ndarray:
    """Reconstruct the full N x N matrix B from its telescoping HSS factors."""
    validate_factors(factors)
    L, k = factors.L, factors.k
    B = np.array(factors.D0, dtype=np.float64, copy=True)
    for ell in range(1, L + 1):
        nb = 1 << ell
        U = factors.U[ell]  # (nb, 2k, k)
        V = factors.V[ell]  # (nb, 2k, k)
        D = factors.D[ell]  # (nb, 2k, 2k)
        B4 = B.reshape(nb, k, nb, k)
        tmp = np.einsum('iak,ikjl->iajl', U, B4, optimize=True)
        B_next = np.einsum('iajl,jbl->iajb', tmp, V, optimize=True).reshape(nb * 2 * k, nb * 2 * k)
        idx = np.arange(nb)
        B_next.reshape(nb, 2 * k, nb, 2 * k)[idx, :, idx, :] += D
        B = B_next
    return B


def hss_matvec(factors: HSSFactors, X: np.ndarray, transpose: bool = False) -> np.ndarray:
    """Exact O(N k * cols) matvec B @ X (or B^T @ X) directly from telescoping factors."""
    L, k = factors.L, factors.k
    X = np.asarray(X, dtype=np.float64)
    squeeze = X.ndim == 1
    if squeeze:
        X = X[:, None]
    cols = X.shape[1]

    xs = {L + 1: X}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        W = factors.U[ell] if transpose else factors.V[ell]
        cur = xs[ell + 1].reshape(nb, 2 * k, cols)
        xs[ell] = np.einsum('iak,iac->ikc', W, cur, optimize=True).reshape(nb * k, cols)

    D0 = factors.D0.T if transpose else factors.D0
    Y = D0 @ xs[1]

    for ell in range(1, L + 1):
        nb = 1 << ell
        W_out = factors.V[ell] if transpose else factors.U[ell]
        D = np.swapaxes(factors.D[ell], -1, -2) if transpose else factors.D[ell]
        Y_blk = Y.reshape(nb, k, cols)
        X_blk = xs[ell + 1].reshape(nb, 2 * k, cols)
        Y = (np.einsum('iak,ikc->iac', W_out, Y_blk, optimize=True)
             + np.einsum('iab,ibc->iac', D, X_blk, optimize=True)).reshape(nb * 2 * k, cols)

    return Y[:, 0] if squeeze else Y


def _tail_sv2(M: np.ndarray, k: int) -> float:
    """Exact sum of squared singular values beyond top-k: ||M - [[M]]_k||_F^2."""
    m, n = M.shape
    if min(m, n) <= k:
        return 0.0
    s = np.linalg.svd(M if m <= n else M.T, full_matrices=False, compute_uv=False)
    if len(s) <= k:
        return 0.0
    return float(np.sum(s[k:] ** 2))


def exact_hss_lower_bound(A: np.ndarray, L: int, k: int) -> dict[str, float]:
    """Guaranteed mathematically exact lower bound LB <= min_{B in HSS(L, k)} ||A - B||_F^2.

    Proof by induction on L:
      For any split depth m in {1, ..., L}, partition A into 2^m x 2^m blocks of size b_m = N / 2^m.
      1. The 2^m diagonal blocks A_{ii} (size b_m x b_m) must each be approximated by a member of HSS(L-m, k),
         and are disjoint from all off-diagonal entries.
      2. The off-diagonal entries outside the 2^m diagonal blocks are partitioned by the 2^m disjoint block-rows
         r_i^(m)(A), and also by the 2^m disjoint block-columns c_i^(m)(A). Every B in HSS(L, k) has
         rank(r_i^(m)(B)) <= k and rank(c_i^(m)(B)) <= k.
      3. By Frobenius orthogonality over disjoint index sets and Eckart-Young:
           E_{L,k}(A) >= max_{1<=m<=L} ( max(E_row^(m)(A), E_col^(m)(A)) + sum_i LB(A_{ii}, L-m, k) ).
    """
    N = A.shape[0]
    assert A.shape == (N, N) and N == (1 << (L + 1)) * k

    e_hodlr = 0.0
    for m in range(1, L + 1):
        nb = 1 << m
        bs = N // nb
        for pair in range(nb // 2):
            i0, i1 = 2 * pair, 2 * pair + 1
            b01 = A[i0 * bs:(i0 + 1) * bs, i1 * bs:(i1 + 1) * bs]
            b10 = A[i1 * bs:(i1 + 1) * bs, i0 * bs:(i0 + 1) * bs]
            e_hodlr += _tail_sv2(b01, k) + _tail_sv2(b10, k)

    dp: dict[int, np.ndarray] = {0: np.zeros(1 << L, dtype=np.float64)}
    for lvl in range(1, L + 1):
        n_parent = 1 << (L - lvl)
        bs_parent = (1 << (lvl + 1)) * k
        dp_lvl = np.zeros(n_parent, dtype=np.float64)
        for p in range(n_parent):
            r0 = p * bs_parent
            sub = A[r0:r0 + bs_parent, r0:r0 + bs_parent]
            best = 0.0
            for m in range(1, lvl + 1):
                nb = 1 << m
                bs = bs_parent // nb
                inner_start = p * nb
                inner_lb = float(np.sum(dp[lvl - m][inner_start:inner_start + nb]))
                row_err = 0.0
                col_err = 0.0
                for i in range(nb):
                    a0, a1 = i * bs, (i + 1) * bs
                    if i == 0:
                        ri = sub[a0:a1, a1:]
                        ci = sub[a1:, a0:a1]
                    elif i == nb - 1:
                        ri = sub[a0:a1, :a0]
                        ci = sub[:a0, a0:a1]
                    else:
                        ri = np.concatenate([sub[a0:a1, :a0], sub[a0:a1, a1:]], axis=1)
                        ci = np.concatenate([sub[:a0, a0:a1], sub[a1:, a0:a1]], axis=0)
                    row_err += _tail_sv2(ri, k)
                    col_err += _tail_sv2(ci, k)
                cand = max(row_err, col_err) + inner_lb
                if cand > best:
                    best = cand
            dp_lvl[p] = best
        dp[lvl] = dp_lvl

    lb_total = max(e_hodlr, float(dp[L][0]))
    return {'lb_frob2': lb_total, 'hodlr_frob2': e_hodlr, 'nested_frob2': float(dp[L][0])}


def explicit_greedy_hss(A: np.ndarray, L: int, k: int) -> HSSFactors:
    """Algorithm 1 (explicit matrix access, exact truncated SVD) from Amsel et al. SIMAX 2026."""
    N = A.shape[0]
    assert A.shape == (N, N) and N == (1 << (L + 1)) * k
    cur = np.array(A, dtype=np.float64, copy=True)
    U_map: dict[int, np.ndarray] = {}
    V_map: dict[int, np.ndarray] = {}
    D_map: dict[int, np.ndarray] = {}

    for ell in range(L, 0, -1):
        nb = 1 << ell
        U_ell = np.zeros((nb, 2 * k, k), dtype=np.float64)
        V_ell = np.zeros((nb, 2 * k, k), dtype=np.float64)
        D_ell = np.zeros((nb, 2 * k, 2 * k), dtype=np.float64)
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            D_ell[i] = cur[a0:a1, a0:a1]
            if i == 0:
                ri = cur[a0:a1, a1:]
                ci = cur[a1:, a0:a1]
            elif i == nb - 1:
                ri = cur[a0:a1, :a0]
                ci = cur[:a0, a0:a1]
            else:
                ri = np.concatenate([cur[a0:a1, :a0], cur[a0:a1, a1:]], axis=1)
                ci = np.concatenate([cur[:a0, a0:a1], cur[a1:, a0:a1]], axis=0)
            u_left, _, _ = np.linalg.svd(ri, full_matrices=False)
            _, _, vt_right = np.linalg.svd(ci, full_matrices=False)
            U_ell[i] = u_left[:, :k]
            V_ell[i] = vt_right[:k, :].T
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
        cur_zero = cur.copy()
        idx = np.arange(nb)
        cur_zero.reshape(nb, 2 * k, nb, 2 * k)[idx, :, idx, :] = 0.0
        C4 = cur_zero.reshape(nb, 2 * k, nb, 2 * k)
        tmp = np.einsum('iak,iajb->ikjb', U_ell, C4, optimize=True)
        cur = np.einsum('ikjb,jbl->ikjl', tmp, V_ell, optimize=True).reshape(nb * k, nb * k)

    return HSSFactors(L=L, k=k, D0=cur, U=U_map, V=V_map, D=D_map)


# ---------------------------------------------------------------------------
# Helpers for admissible leaf-block orthogonal transforms & 2D Morton Z-order
# ---------------------------------------------------------------------------

def _random_block_orth(rng: np.random.Generator, n_blocks: int, bs: int) -> np.ndarray:
    out = np.empty((n_blocks, bs, bs), dtype=np.float64)
    for i in range(n_blocks):
        G = rng.standard_normal((bs, bs))
        Q, R = np.linalg.qr(G)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        out[i] = Q * d[None, :]
    return out


def _apply_leaf_orth(A: np.ndarray, L: int, k: int, rng: np.random.Generator, symmetric: bool) -> np.ndarray:
    """Apply blockdiag(Q_i) A blockdiag(P_i)^T with Haar-random Q_i, P_i in O(2k) (P_i = Q_i if symmetric).
    Exact Frobenius isometry preserving HSS(L, k), E_{L,k}(A), and (when symmetric) SPD spectrum."""
    nb = 1 << L
    bs = 2 * k
    Q = _random_block_orth(rng, nb, bs)
    P = Q if symmetric else _random_block_orth(rng, nb, bs)
    A4 = A.reshape(nb, bs, nb, bs)
    out = np.einsum('iab,ibjc,jdc->iajd', Q, A4, P, optimize=True).reshape(nb * bs, nb * bs)
    if symmetric:
        out = 0.5 * (out + out.T)
    return out


def _grid_dims(N: int) -> tuple[int, int]:
    s = int(math.isqrt(N))
    for d in range(s, 0, -1):
        if N % d == 0:
            return N // d, d
    return N, 1


def _z_order_2d(nx: int, ny: int) -> np.ndarray:
    xs = np.repeat(np.arange(nx), ny)
    ys = np.tile(np.arange(ny), nx)
    z = np.zeros(nx * ny, dtype=np.int64)
    for b in range(10):
        z |= ((xs >> b) & 1) << (2 * b)
        z |= ((ys >> b) & 1) << (2 * b + 1)
    return np.argsort(z, kind='stable')


def _random_planted_hss(rng: np.random.Generator, L: int, k: int, decay: float = 1.35) -> np.ndarray:
    D0 = rng.standard_normal((2 * k, 2 * k))
    U_map, V_map, D_map = {}, {}, {}
    for ell in range(1, L + 1):
        nb = 1 << ell
        U_ell = np.empty((nb, 2 * k, k))
        V_ell = np.empty((nb, 2 * k, k))
        for i in range(nb):
            U_ell[i], _ = np.linalg.qr(rng.standard_normal((2 * k, k)))
            V_ell[i], _ = np.linalg.qr(rng.standard_normal((2 * k, k)))
        scale_d = 1.0 / (decay ** (L - ell))
        D_ell = rng.standard_normal((nb, 2 * k, 2 * k)) * scale_d
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
    H = expand_hss(HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map))
    return H / np.linalg.norm(H, 'fro')


def _nested_dissection_schur(K_csc, target_N: int) -> np.ndarray:
    """Exact nested-dissection interface Schur complement of a real sparse SPD PDE matrix K."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee
    from scipy.sparse.linalg import splu

    K_csr = K_csc.tocsr()
    n = K_csr.shape[0]
    indptr, indices = K_csr.indptr, K_csr.indices
    in_S = np.zeros(n, dtype=bool)
    S_list: list[int] = []

    n_cc, labels = connected_components(K_csr, directed=False)
    subdomains = [np.where(labels == c)[0] for c in range(n_cc)]

    while len(S_list) < target_N and subdomains:
        subdomains.sort(key=len, reverse=True)
        dom = subdomains.pop(0)
        if len(dom) <= 4:
            for v in dom:
                if not in_S[v] and len(S_list) < target_N:
                    in_S[v] = True
                    S_list.append(int(v))
            continue
        sub = K_csr[dom, :][:, dom]
        perm = reverse_cuthill_mckee(sub, symmetric_mode=True)
        ord_dom = dom[perm]
        mid = len(ord_dom) // 2
        left_set = set(ord_dom[:mid].tolist())
        sep: list[int] = []
        right_rem: list[int] = []
        for v in ord_dom[mid:]:
            nbrs = indices[indptr[v]:indptr[v + 1]]
            if any((int(u) in left_set) for u in nbrs):
                sep.append(int(v))
            else:
                right_rem.append(int(v))
        if not sep:
            subdomains.append(ord_dom[:mid])
            subdomains.append(ord_dom[mid:])
            continue
        need = target_N - len(S_list)
        if len(sep) <= need:
            for v in sep:
                in_S[v] = True
                S_list.append(v)
            if mid > 0:
                subdomains.append(ord_dom[:mid])
            if right_rem:
                subdomains.append(np.array(right_rem, dtype=np.int64))
        else:
            s0 = (len(sep) - need) // 2
            for v in sep[s0:s0 + need]:
                in_S[v] = True
                S_list.append(v)
            break

    S_idx = np.array(S_list[:target_N], dtype=np.int64)
    I_idx = np.where(~in_S)[0]

    K_II = K_csc[I_idx, :][:, I_idx].tocsc()
    K_IS = K_csc[I_idx, :][:, S_idx].tocsc()
    K_SS = K_csc[S_idx, :][:, S_idx].toarray()
    n_cc, cc = connected_components(K_II, directed=False)
    S = K_SS.copy()
    for c in range(n_cc):
        loc = np.where(cc == c)[0]
        sub_IS = K_IS[loc, :].tocsc()
        nz = np.where(np.diff(sub_IS.indptr) > 0)[0]
        if len(nz) == 0:
            continue
        sub_II = K_II[loc, :][:, loc].tocsc()
        rhs = sub_IS[:, nz].toarray()
        if len(loc) <= 400:
            X = np.linalg.solve(sub_II.toarray(), rhs)
        else:
            lu = splu(sub_II, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0)
            X = lu.solve(rhs)
        S[np.ix_(nz, nz)] -= rhs.T @ X
    S = 0.5 * (S + S.T)
    fill = (np.abs(K_SS) > 0) | ((np.abs(K_IS.T) @ np.abs(K_IS)).toarray() > 0)
    s_perm = reverse_cuthill_mckee(sparse.csr_matrix(fill), symmetric_mode=True)
    return S[np.ix_(s_perm, s_perm)]


# ---------------------------------------------------------------------------
# Six endorsed-source matrix families (exact deterministic generation)
# ---------------------------------------------------------------------------

def make_matrix(spec: dict) -> np.ndarray:
    """Deterministically build an N x N test matrix from its family specification."""
    family = spec['family']
    L = int(spec['L'])
    k = int(spec['k'])
    N = (1 << (L + 1)) * k
    rng = np.random.default_rng(int(spec['seed']))

    if family == 'suitesparse_schur':
        from scipy import sparse

        grp = str(spec['ss_group'])
        name = str(spec['ss_name'])
        npz_path = SUITESPARSE_DIR / f'{grp}__{name}.npz'
        K = sparse.load_npz(npz_path).tocsc()
        S = _nested_dissection_schur(K, N)
        S = _apply_leaf_orth(S, L, k, rng, symmetric=True)
        return S / np.linalg.norm(S, 'fro') * math.sqrt(N)

    if family == 'matern_kernel':
        ell_scale = float(spec.get('lengthscale', 0.18))
        nu_kind = str(spec.get('nu', '1/2'))
        n_clusters = 8
        centers = rng.uniform(0.1, 0.9, size=(n_clusters, 2))
        c_idx = rng.integers(0, n_clusters, size=N)
        pts = np.clip(centers[c_idx] + rng.normal(0.0, 0.16, size=(N, 2)), 0.0, 1.0)
        qx = np.clip((pts[:, 0] * 1023).astype(np.int64), 0, 1023)
        qy = np.clip((pts[:, 1] * 1023).astype(np.int64), 0, 1023)
        z = np.zeros(N, dtype=np.int64)
        for b in range(10):
            z |= ((qx >> b) & 1) << (2 * b)
            z |= ((qy >> b) & 1) << (2 * b + 1)
        pts = pts[np.argsort(z, kind='stable')]
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=-1))
        r = dist / ell_scale
        if nu_kind == '1/2':
            A = np.exp(-r)
        elif nu_kind == '3/2':
            s3 = math.sqrt(3.0) * r
            A = (1.0 + s3) * np.exp(-s3)
        else:
            alpha = float(spec.get('alpha', 0.75))
            A = (1.0 + r ** 2) ** (-alpha)
        A = A + np.diag(rng.uniform(0.02, 0.15, size=N))
        return A / np.linalg.norm(A, 'fro') * math.sqrt(N)

    if family == 'bie_kernel':
        n_modes = int(spec.get('n_modes', 5))
        kappa = float(spec.get('wavenumber', 14.0))
        t = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
        dt = 2.0 * np.pi / N
        r = np.ones(N)
        dr = np.zeros(N)
        d2r = np.zeros(N)
        for m in range(2, n_modes + 2):
            amp = rng.uniform(0.06, 0.16) / (m ** 0.7)
            phi = rng.uniform(0.0, 2.0 * np.pi)
            r += amp * np.cos(m * t + phi)
            dr += -amp * m * np.sin(m * t + phi)
            d2r += -amp * (m ** 2) * np.cos(m * t + phi)
        x = r * np.cos(t)
        y = r * np.sin(t)
        dx = dr * np.cos(t) - r * np.sin(t)
        dy = dr * np.sin(t) + r * np.cos(t)
        d2x = (d2r - r) * np.cos(t) - 2.0 * dr * np.sin(t)
        d2y = (d2r - r) * np.sin(t) + 2.0 * dr * np.cos(t)
        speed = np.hypot(dx, dy)
        nx = dy / speed
        ny = -dx / speed
        rx = x[:, None] - x[None, :]
        ry = y[:, None] - y[None, :]
        dist2 = rx ** 2 + ry ** 2
        np.fill_diagonal(dist2, 1.0)
        dist = np.sqrt(dist2)
        dot_ny = rx * nx[None, :] + ry * ny[None, :]
        K_dl = -dot_ny / (2.0 * np.pi * dist2)
        K_osc = (np.cos(kappa * dist) + 0.35 * np.sin(kappa * dist)) * (
            dot_ny / (dist2 + 1e-3) + 0.4 / (dist + 0.04)
        )
        curv = (dx * d2y - dy * d2x) / (speed ** 3)
        np.fill_diagonal(K_dl, -curv / (4.0 * np.pi))
        np.fill_diagonal(K_osc, 0.0)
        weight = speed * dt
        A = 0.5 * np.eye(N) + (K_dl + float(spec.get('osc_weight', 0.45)) * K_osc) * weight[None, :]
        return A / np.linalg.norm(A, 'fro') * math.sqrt(N)

    if family == 'convdiff_exp':
        from scipy.linalg import expm

        nu = float(spec.get('viscosity', 0.08))
        tau = float(spec.get('tau', 0.010))
        drift = float(spec.get('drift', 2.2))
        nx, ny = _grid_dims(N)
        hx, hy = 1.0 / (nx + 1), 1.0 / (ny + 1)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        bx = drift * math.cos(theta)
        by = drift * math.sin(theta)
        L_op = np.zeros((N, N), dtype=np.float64)
        for i in range(nx):
            x = (i + 1) * hx
            for j in range(ny):
                y = (j + 1) * hy
                u = i * ny + j
                vx = bx * (1.0 + 0.4 * math.sin(2.0 * np.pi * y + phi))
                vy = by * (1.0 + 0.4 * math.cos(2.0 * np.pi * x + phi))
                L_op[u, u] = 2.0 * nu / (hx * hx) + 2.0 * nu / (hy * hy) + abs(vx) / hx + abs(vy) / hy
                if i > 0:
                    L_op[u, (i - 1) * ny + j] = -nu / (hx * hx) - (vx / hx if vx > 0 else 0.0)
                if i + 1 < nx:
                    L_op[u, (i + 1) * ny + j] = -nu / (hx * hx) - (-vx / hx if vx < 0 else 0.0)
                if j > 0:
                    L_op[u, i * ny + j - 1] = -nu / (hy * hy) - (vy / hy if vy > 0 else 0.0)
                if j + 1 < ny:
                    L_op[u, i * ny + j + 1] = -nu / (hy * hy) - (-vy / hy if vy < 0 else 0.0)
        A = expm(-tau * L_op)
        perm = _z_order_2d(nx, ny)
        A = A[np.ix_(perm, perm)]
        A = _apply_leaf_orth(A, L, k, rng, symmetric=False)
        return A / np.linalg.norm(A, 'fro') * math.sqrt(N)

    if family == 'frac_laplacian':
        alpha = float(spec.get('alpha', 0.55))
        contrast = float(spec.get('contrast', 0.65))
        shift = float(spec.get('shift', 4.0))
        nx, ny = _grid_dims(N)
        hx, hy = 1.0 / (nx + 1), 1.0 / (ny + 1)
        p1, p2 = rng.uniform(0.0, 2.0 * np.pi, size=2)

        def _diff_a(x: float, y: float) -> float:
            return math.exp(
                contrast * (
                    0.6 * math.sin(2.0 * math.pi * x + p1) * math.cos(2.0 * math.pi * y + p2)
                    + 0.4 * math.cos(4.0 * math.pi * (x - y) + p1)
                )
            )

        L_op = np.zeros((N, N), dtype=np.float64)
        for i in range(nx):
            x = (i + 1) * hx
            for j in range(ny):
                y = (j + 1) * hy
                u = i * ny + j
                a_l = _diff_a(x - 0.5 * hx, y) / (hx * hx)
                a_r = _diff_a(x + 0.5 * hx, y) / (hx * hx)
                a_d = _diff_a(x, y - 0.5 * hy) / (hy * hy)
                a_u = _diff_a(x, y + 0.5 * hy) / (hy * hy)
                L_op[u, u] = shift + a_l + a_r + a_d + a_u
                if i > 0:
                    L_op[u, (i - 1) * ny + j] = -a_l
                if i + 1 < nx:
                    L_op[u, (i + 1) * ny + j] = -a_r
                if j > 0:
                    L_op[u, i * ny + j - 1] = -a_d
                if j + 1 < ny:
                    L_op[u, i * ny + j + 1] = -a_u
        L_op = 0.5 * (L_op + L_op.T)
        w, V = np.linalg.eigh(L_op)
        A = (V * (w ** (-alpha))) @ V.T
        A = 0.5 * (A + A.T)
        perm = _z_order_2d(nx, ny)
        A = A[np.ix_(perm, perm)]
        A = _apply_leaf_orth(A, L, k, rng, symmetric=True)
        return A / np.linalg.norm(A, 'fro') * math.sqrt(N)

    if family == 'adversarial_coupled':
        delta = float(spec.get('delta', 0.14))
        noise_ratio = float(spec.get('noise_ratio', 0.04))
        trap_weight = float(spec.get('trap_weight', 0.25))
        nb = 1 << L
        bs = 2 * k
        k1 = max(1, k // 2)
        k2 = k - k1
        bs1, bs2 = 2 * k1, 2 * k2

        H1 = _random_planted_hss(rng, L, k1, decay=1.25)
        H1_4 = H1.reshape(nb, bs1, nb, bs1)

        I2 = np.eye(bs2, dtype=np.float64)
        J2 = np.zeros((bs2, bs2), dtype=np.float64)
        J2[:k2, k2:] = (1.0 + delta) * np.eye(k2)
        J2[k2:, :k2] = np.eye(k2)
        T2_4 = np.zeros((nb, bs2, nb, bs2), dtype=np.float64)
        for i in range(nb):
            for j in range(nb):
                if i == j:
                    T2_4[i, :, j, :] = rng.standard_normal((bs2, bs2)) * 0.2
                elif i + j == nb - 1:
                    T2_4[i, :, j, :] = J2
                else:
                    T2_4[i, :, j, :] = I2
        T2 = T2_4.reshape(nb * bs2, nb * bs2)
        T2 = T2 / np.linalg.norm(T2, 'fro')
        T2_4 = T2.reshape(nb, bs2, nb, bs2)

        A4 = np.zeros((nb, bs, nb, bs), dtype=np.float64)
        A4[:, :bs1, :, :bs1] = (1.0 - trap_weight) * H1_4
        A4[:, bs1:, :, bs1:] = trap_weight * T2_4

        Q = _random_block_orth(rng, nb, bs)
        P = _random_block_orth(rng, nb, bs)
        A = np.einsum('iab,ibjc,jdc->iajd', Q, A4, P, optimize=True).reshape(N, N)
        if noise_ratio > 0:
            E = rng.standard_normal((N, N))
            A = A + noise_ratio * (np.linalg.norm(A, 'fro') / np.linalg.norm(E, 'fro')) * E
        return A / np.linalg.norm(A, 'fro') * math.sqrt(N)

    raise ValueError(f'unknown family {family!r}')


def log10_excess(err_frob2: float, lb_frob2: float, cap: float = ERROR_CAP) -> float:
    if not math.isfinite(err_frob2) or err_frob2 < 0:
        return cap
    ratio = max(err_frob2 / lb_frob2, 1.0)
    return min(math.log10(ratio), cap)


if __name__ == '__main__':
    sample_specs = [
        {'family': 'suitesparse_schur', 'ss_group': 'Nasa', 'ss_name': 'nasa4704', 'L': 4, 'k': 4, 'seed': 42},
        {'family': 'matern_kernel', 'L': 4, 'k': 4, 'seed': 42},
        {'family': 'bie_kernel', 'L': 4, 'k': 4, 'seed': 42},
        {'family': 'convdiff_exp', 'L': 4, 'k': 4, 'seed': 42},
        {'family': 'frac_laplacian', 'L': 4, 'k': 4, 'seed': 42},
        {'family': 'adversarial_coupled', 'L': 4, 'k': 4, 'seed': 42},
    ]
    for sp in sample_specs:
        A = make_matrix(sp)
        lb = exact_hss_lower_bound(A, sp['L'], sp['k'])
        fg = explicit_greedy_hss(A, sp['L'], sp['k'])
        eg = float(np.sum((A - expand_hss(fg)) ** 2))
        assert lb['lb_frob2'] <= eg * (1 + 1e-10)
        print(f'{sp["family"]:20s} | LB={lb["lb_frob2"]:.3e} | greedy/LB={eg/lb["lb_frob2"]:.3f} '
              f'| log10={log10_excess(eg, lb["lb_frob2"]):.3f}')
