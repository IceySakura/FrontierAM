"""Core HSS arithmetic, exact computable lower bound, explicit/oracle solvers, and 6-family matrix generator.

Notation follows Amsel, Chen, Duman Keles, Halikias, Musco, Musco, Persson (SIMAX 2026, arXiv:2505.16937), Definition 3:
  N = 2^(L+1) * k,  L >= 1, k >= 1.
  B^(1) = D0  (shape 2k x 2k)
  For ell = 1 .. L:
    B^(ell+1) = blockdiag(U^(ell)) @ B^(ell) @ blockdiag(V^(ell))^T + blockdiag(D^(ell))
  where U^(ell), V^(ell) have shape (2^ell, 2k, k) and D^(ell) has shape (2^ell, 2k, 2k).
  B = B^(L+1) in R^(N x N).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ERROR_CAP = 3.0  # log10(E / LB) clip ceiling (1000x worse than theoretical lower bound)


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
# Six diverse matrix families (exact deterministic generation from seed + spec)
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


def make_matrix(spec: dict) -> np.ndarray:
    """Deterministically build an N x N test matrix from its family specification."""
    family = spec['family']
    L = int(spec['L'])
    k = int(spec['k'])
    N = (1 << (L + 1)) * k
    rng = np.random.default_rng(int(spec['seed']))

    if family == 'banded_inv':
        # SciPy is imported here, not at module level: the scoring code imports this module in an environment without it.
        from scipy import sparse
        from scipy.sparse.linalg import splu

        bw = int(spec.get('bandwidth', 2 * k + 2))
        nonsym = float(spec.get('nonsym', 0.25))
        diag = np.zeros(N, dtype=np.float64)
        rows, cols, vals = [], [], []
        for offset in range(1, bw + 1):
            decay = (0.78 ** (offset - 1)) / math.sqrt(bw)
            c_sym = rng.standard_normal(N - offset) * decay
            c_skew = rng.standard_normal(N - offset) * (decay * nonsym)
            idx = np.arange(N - offset)
            upper = c_sym + c_skew
            lower = c_sym - c_skew
            rows.extend([idx, idx + offset])
            cols.extend([idx + offset, idx])
            vals.extend([upper, lower])
            np.add.at(diag, idx, np.abs(upper))
            np.add.at(diag, idx + offset, np.abs(lower))
        shift = float(spec.get('diag_margin', 0.12))
        diag = diag * (1.0 + shift) + 0.05
        rows.append(np.arange(N))
        cols.append(np.arange(N))
        vals.append(diag)
        M = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        A0 = splu(M).solve(np.eye(N, dtype=np.float64))
        # v2 hardening: add a weak non-banded smooth + full-rank background perturbation so A^{-1} is dense
        # (prevents exact banded-inverse row regression shortcuts while preserving rich HSS-like decay).
        perturb = float(spec.get('perturb', 0.08))
        if perturb > 0.0:
            coords = np.linspace(0.0, 1.0, N)
            dist = np.abs(coords[:, None] - coords[None, :])
            kern = 1.0 / (0.12 + dist)
            # Mix smooth non-banded kernel + weak full-rank noise; preserve symmetry iff nonsym == 0
            r_low = rng.standard_normal((N, max(2 * k, 8)))
            if nonsym == 0.0:
                bg = kern * 0.4 + (r_low @ r_low.T) / max(2 * k, 8) * 0.25
                noise = rng.standard_normal((N, N))
                noise = 0.5 * (noise + noise.T)
                bg = bg / np.linalg.norm(bg, 'fro') + 0.35 * noise / np.linalg.norm(noise, 'fro')
            else:
                r_right = rng.standard_normal((N, max(2 * k, 8)))
                asym_k = np.sin(6.0 * (coords[:, None] - coords[None, :])) / (0.15 + dist)
                bg = kern * 0.3 + asym_k * 0.25 + (r_low @ r_right.T) / max(2 * k, 8) * 0.25
                noise = rng.standard_normal((N, N))
                bg = bg / np.linalg.norm(bg, 'fro') + 0.35 * noise / np.linalg.norm(noise, 'fro')
            A = A0 / np.linalg.norm(A0, 'fro') + perturb * (bg / np.linalg.norm(bg, 'fro'))
        else:
            A = A0
        return A / np.linalg.norm(A, 'fro') * math.sqrt(N)

    if family == 'schur_grid':
        # Exact nested-dissection Schur complement S = L33 - L31 L11^{-1} L13 - L32 L22^{-1} L23
        # on an N x (2*width + 1) heterogeneous weighted 2D grid graph (Levitt-Martinsson 2024 & Amsel 2026 Sec 5).
        # Row-major node ordering gives exact bandwidth = width for fast exact banded Cholesky!
        from scipy.linalg import cho_solve_banded, cholesky_banded

        width = int(spec.get('grid_width', 10))
        het = float(spec.get('heterogeneity', 1.2))
        n_side = N * width

        def _side(r: np.random.Generator):
            ab = np.zeros((width + 1, n_side), dtype=np.float64)
            rr, cc = np.divmod(np.arange(n_side), width)
            mv = rr < N - 1
            u = np.arange(n_side)[mv]
            v = u + width
            wv = np.exp(r.standard_normal(len(u)) * het)
            ab[0, v] = -wv
            ab[width, u] += wv
            ab[width, v] += wv
            mh = cc < width - 1
            u = np.arange(n_side)[mh]
            v = u + 1
            wh = np.exp(r.standard_normal(len(u)) * het)
            ab[width - 1, v] = -wh
            ab[width, u] += wh
            ab[width, v] += wh
            u_sep = np.arange(N) * width + (width - 1)
            w_sep = np.exp(r.standard_normal(N) * het)
            ab[width, u_sep] += w_sep
            u_bnd = np.arange(N) * width
            ab[width, u_bnd] += 0.25 * np.exp(r.standard_normal(N) * 0.5)
            cb = cholesky_banded(ab, lower=False, check_finite=False)
            rhs = np.zeros((n_side, N), dtype=np.float64)
            rhs[u_sep, np.arange(N)] = -w_sep
            sol = cho_solve_banded((cb, False), rhs, check_finite=False)
            return -(w_sep[:, None]) * sol[u_sep, :], w_sep

        c1, w1 = _side(rng)
        c2, w2 = _side(rng)
        w_sv = np.exp(rng.standard_normal(N - 1) * het)
        L33 = np.diag(w1 + w2)
        idx = np.arange(N - 1)
        L33[idx, idx] += w_sv
        L33[idx + 1, idx + 1] += w_sv
        L33[idx, idx + 1] -= w_sv
        L33[idx + 1, idx] -= w_sv
        S = 0.5 * ((L33 - c1 - c2) + (L33 - c1 - c2).T)
        return S / np.linalg.norm(S, 'fro') * math.sqrt(N)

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
        K_osc = (np.cos(kappa * dist) + 0.35 * np.sin(kappa * dist)) * (dot_ny / (dist2 + 1e-3) + 0.4 / (dist + 0.04))
        curv = (dx * d2y - dy * d2x) / (speed ** 3)
        np.fill_diagonal(K_dl, -curv / (4.0 * np.pi))
        np.fill_diagonal(K_osc, 0.0)
        weight = speed * dt
        A = 0.5 * np.eye(N) + (K_dl + float(spec.get('osc_weight', 0.45)) * K_osc) * weight[None, :]
        return A / np.linalg.norm(A, 'fro') * math.sqrt(N)

    if family == 'matern_kernel':
        dim = int(spec.get('point_dim', 2))
        ell_scale = float(spec.get('lengthscale', 0.18))
        nu_kind = str(spec.get('nu', '1/2'))
        if dim == 1:
            pts = np.sort(rng.uniform(0.0, 1.0, size=N))[:, None]
        else:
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
            pts = pts[np.argsort(z)]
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

    if family == 'noisy_hss':
        noise_ratio = float(spec.get('noise_ratio', 0.18))
        H0 = _random_planted_hss(rng, L, k, decay=1.35)
        E_gauss = rng.standard_normal((N, N))
        E_gauss /= np.linalg.norm(E_gauss, 'fro')
        r_extra = 3 * k
        E_lr = rng.standard_normal((N, r_extra)) @ rng.standard_normal((r_extra, N))
        E_lr /= np.linalg.norm(E_lr, 'fro')
        E = 0.7 * E_gauss + 0.3 * E_lr
        E /= np.linalg.norm(E, 'fro')
        A = H0 + noise_ratio * E
        return A / np.linalg.norm(A, 'fro') * math.sqrt(N)

    if family == 'adversarial_coupled':
        # Direct sum (per leaf block) of:
        #   - multi-level planted HSS(L, k1) with rich intermediate-level structure (beats global low-rank!), AND
        #   - generalized Theorem-12 coupled trap of rank k2 (traps greedy level-by-level SVD!),
        # mixed by independent Haar-random leaf orthogonal rotations Q_i, P_i in O(2k) (preserves HSS(L, k)!).
        delta = float(spec.get('delta', 0.14))
        noise_ratio = float(spec.get('noise_ratio', 0.04))
        trap_weight = float(spec.get('trap_weight', 0.25))
        nb = 1 << L
        bs = 2 * k
        k1 = max(1, k // 2)
        k2 = k - k1
        bs1, bs2 = 2 * k1, 2 * k2

        H1 = _random_planted_hss(rng, L, k1, decay=1.25)  # shape (nb*bs1, nb*bs1)
        H1_4 = H1.reshape(nb, bs1, nb, bs1)

        # Build Theorem-12 trap of size (nb*bs2, nb*bs2)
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

        # Assemble direct-sum matrix in block form (nb, 2k, nb, 2k)
        A4 = np.zeros((nb, bs, nb, bs), dtype=np.float64)
        A4[:, :bs1, :, :bs1] = (1.0 - trap_weight) * H1_4
        A4[:, bs1:, :, bs1:] = trap_weight * T2_4

        # Apply hidden Haar-random leaf orthogonal rotations Q_i, P_i in O(2k)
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
    for fam in ('banded_inv', 'schur_grid', 'bie_kernel', 'matern_kernel', 'noisy_hss', 'adversarial_coupled'):
        L, k = 4, 4
        A = make_matrix({'family': fam, 'L': L, 'k': k, 'seed': 42})
        lb = exact_hss_lower_bound(A, L, k)
        fg = explicit_greedy_hss(A, L, k)
        eg = float(np.sum((A - expand_hss(fg)) ** 2))
        assert lb['lb_frob2'] <= eg * (1 + 1e-10)
        print(f'{fam:20s} | LB={lb["lb_frob2"]:.3e} | greedy/LB={eg/lb["lb_frob2"]:.3f} '
              f'| log10={log10_excess(eg, lb["lb_frob2"]):.3f}')
