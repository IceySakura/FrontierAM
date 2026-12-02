"""HSS(L, k) approximation from matvec / rmatvec queries.

Pipeline (see README.md for the reasoning behind each step)
  1. Symmetry probe: one vector x is sent through both A and A^T.  If A x == A^T x (to rounding),
     A is treated as symmetric and the whole remaining budget becomes one wider sketch (Z = Y).
  2. For several internal rank schedules k' >= k: Levitt-Martinsson block nullification with
     sketch reuse (SVD bases of the nullified sketches), then a least-squares refit of all
     diagonal / coupling blocks against the sketch data.  For k' > k the rank-k' estimate is
     recompressed to HSS(L, k) by the explicit greedy algorithm applied to the estimate.
  3. A few sketch columns are held out; every candidate is scored by its held-out prediction
     error ||Y_h - B Om_h||^2 + ||Z_h - B^T Psi_h||^2 (an accurate estimate of ||A - B||_F^2 up to
     scaling, because A - B has high effective rank).  The winning schedule is refit on all
     columns and returned.
"""
from __future__ import annotations

import time

import numpy as np


# ----------------------------------------------------------------------------------------------
# Block nullification with sketch reuse, variable ranks
# ----------------------------------------------------------------------------------------------

def _top_left(M: np.ndarray, r: int) -> np.ndarray:
    """Top-r left singular vectors of each M[i] (batched), via the Gram matrix."""
    C = M @ M.transpose(0, 2, 1)
    _, vecs = np.linalg.eigh(C)
    return vecs[:, :, ::-1][:, :, :r].copy()


def _null_project(Yb: np.ndarray, Ob: np.ndarray):
    """Return Yb (I - Ob^+ Ob) and Yb Ob^+ (batched over blocks)."""
    G = Ob @ Ob.transpose(0, 2, 1)
    m = G.shape[1]
    G = G + (1e-13 * np.trace(G, axis1=1, axis2=2) / m)[:, None, None] * np.eye(m)
    Ginv = np.linalg.inv(G)
    YOp = Yb @ (Ob.transpose(0, 2, 1) @ Ginv)
    return Yb - YOp @ Ob, YOp


def node_sizes(L: int, k: int, ranks: dict) -> dict:
    m = {L: 2 * k}
    for ell in range(L - 1, 0, -1):
        m[ell] = 2 * ranks[ell + 1]
    return m


def _root_ls(Y, O, Z, P):
    """argmin_X ||X O - Y||^2 + ||X^T P - Z||^2 (small square X)."""
    w1, Q1 = np.linalg.eigh(O @ O.T)
    w2, Q2 = np.linalg.eigh(P @ P.T)
    R = Y @ O.T + P @ Z.T
    den = w2[:, None] + w1[None, :]
    den = np.maximum(den, 1e-12 * max(float(den.max()), 1e-300))
    return Q2 @ ((Q2.T @ R @ Q1) / den) @ Q1.T


def lm_reuse(Y, Om, Z, Ps, L, k, ranks, pool=0.0):
    """Block nullification with sketch reuse.  Returns D0 and dicts U, V, D indexed by level.

    pool > 0 appends the other side's nullified sketch (scaled by pool) when computing a basis;
    useful when A is nearly symmetric, so that row and column bases (almost) coincide."""
    m = node_sizes(L, k, ranks)
    U, V, D = {}, {}, {}
    Yc, Oc, Zc, Pc = Y, Om, Z, Ps
    for ell in range(L, 0, -1):
        nb = 1 << ell
        mm, r = m[ell], ranks[ell]
        Yb = Yc.reshape(nb, mm, -1)
        Ob = Oc.reshape(nb, mm, -1)
        Zb = Zc.reshape(nb, mm, -1)
        Pb = Pc.reshape(nb, mm, -1)
        Yn, YOp = _null_project(Yb, Ob)
        Zn, ZPp = _null_project(Zb, Pb)
        if pool > 0:
            Ue = _top_left(np.concatenate([Yn, pool * Zn], axis=2), r)
            Ve = _top_left(np.concatenate([Zn, pool * Yn], axis=2), r)
        else:
            Ue = _top_left(Yn, r)
            Ve = _top_left(Zn, r)
        D1 = YOp - Ue @ (Ue.transpose(0, 2, 1) @ YOp)
        Dt = ZPp - Ve @ (Ve.transpose(0, 2, 1) @ ZPp)
        De = D1 + Ue @ (Ue.transpose(0, 2, 1) @ Dt.transpose(0, 2, 1))
        U[ell], V[ell], D[ell] = Ue, Ve, De
        Yc = (Ue.transpose(0, 2, 1) @ (Yb - De @ Ob)).reshape(nb * r, -1)
        Oc = (Ve.transpose(0, 2, 1) @ Ob).reshape(nb * r, -1)
        Zc = (Ve.transpose(0, 2, 1) @ (Zb - De.transpose(0, 2, 1) @ Pb)).reshape(nb * r, -1)
        Pc = (Ue.transpose(0, 2, 1) @ Pb).reshape(nb * r, -1)
    return _root_ls(Yc, Oc, Zc, Pc), U, V, D


# ----------------------------------------------------------------------------------------------
# Telescoping products and the least-squares refit (bases fixed)
# ----------------------------------------------------------------------------------------------

def compress_sketches(Om, Ps, U, V, L, k, ranks):
    m = node_sizes(L, k, ranks)
    Oc = {L + 1: Om}
    Pc = {L + 1: Ps}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        Oc[ell] = (V[ell].transpose(0, 2, 1) @ Oc[ell + 1].reshape(nb, m[ell], -1)).reshape(nb * ranks[ell], -1)
        Pc[ell] = (U[ell].transpose(0, 2, 1) @ Pc[ell + 1].reshape(nb, m[ell], -1)).reshape(nb * ranks[ell], -1)
    return Oc, Pc


def apply_hss(D0, U, V, D, L, k, ranks, Oc, Pc):
    """B Om and B^T Psi given the compressed sketches of Om and Psi."""
    m = node_sizes(L, k, ranks)
    W = D0 @ Oc[1]
    Wt = D0.T @ Pc[1]
    for ell in range(1, L + 1):
        nb = 1 << ell
        r, mm = ranks[ell], m[ell]
        Wn = D[ell] @ Oc[ell + 1].reshape(nb, mm, -1) + U[ell] @ W.reshape(nb, r, -1)
        Wtn = D[ell].transpose(0, 2, 1) @ Pc[ell + 1].reshape(nb, mm, -1) + V[ell] @ Wt.reshape(nb, r, -1)
        W = Wn.reshape(nb * mm, -1)
        Wt = Wtn.reshape(nb * mm, -1)
    return W, Wt


def _adjoint(RY, RZ, U, V, Oc, Pc, L, k, ranks):
    m = node_sizes(L, k, ranks)
    G = {}
    R, Rt = RY, RZ
    for ell in range(L, 0, -1):
        nb = 1 << ell
        mm, r = m[ell], ranks[ell]
        Rb = R.reshape(nb, mm, -1)
        Rtb = Rt.reshape(nb, mm, -1)
        G[ell] = (Rb @ Oc[ell + 1].reshape(nb, mm, -1).transpose(0, 2, 1)
                  + Pc[ell + 1].reshape(nb, mm, -1) @ Rtb.transpose(0, 2, 1))
        R = (U[ell].transpose(0, 2, 1) @ Rb).reshape(nb * r, -1)
        Rt = (V[ell].transpose(0, 2, 1) @ Rtb).reshape(nb * r, -1)
    return G, R @ Oc[1].T + (Rt @ Pc[1].T).T


def _gauge(G, U, V):
    return {l: G[l] - U[l] @ (U[l].transpose(0, 2, 1) @ G[l] @ V[l]) @ V[l].transpose(0, 2, 1) for l in G}


def ls_refit(Y, Om, Z, Ps, D0, U, V, D, L, k, ranks, iters=40):
    """CG on the normal equations of min ||Y - B Om||^2 + ||Z - B^T Psi||^2 over the fills."""
    Oc, Pc = compress_sketches(Om, Ps, U, V, L, k, ranks)
    Dl = _gauge({l: D[l].copy() for l in D}, U, V)
    X0 = D0.copy()

    def dot(a, a0, b, b0):
        return sum(float(np.sum(a[l] * b[l])) for l in a) + float(np.sum(a0 * b0))

    BY, BZ = apply_hss(X0, U, V, Dl, L, k, ranks, Oc, Pc)
    R, R0 = _adjoint(Y - BY, Z - BZ, U, V, Oc, Pc, L, k, ranks)
    R = _gauge(R, U, V)
    P = {l: R[l].copy() for l in R}
    P0 = R0.copy()
    rs = dot(R, R0, R, R0)
    rs0 = rs
    if not np.isfinite(rs0) or rs0 <= 0:
        return X0, U, V, Dl
    for _ in range(iters):
        FY, FZ = apply_hss(P0, U, V, P, L, k, ranks, Oc, Pc)
        AP, AP0 = _adjoint(FY, FZ, U, V, Oc, Pc, L, k, ranks)
        AP = _gauge(AP, U, V)
        den = dot(P, P0, AP, AP0)
        if not den > 0:
            break
        alpha = rs / den
        for l in Dl:
            Dl[l] += alpha * P[l]
            R[l] -= alpha * AP[l]
        X0 += alpha * P0
        R0 -= alpha * AP0
        rsn = dot(R, R0, R, R0)
        if rsn < 1e-14 * rs0:
            break
        beta = rsn / rs
        for l in P:
            P[l] = R[l] + beta * P[l]
        P0 = R0 + beta * P0
        rs = rsn
    return X0, U, V, Dl


# ----------------------------------------------------------------------------------------------
# Dense reconstruction and greedy recompression to rank k
# ----------------------------------------------------------------------------------------------

def _sandwich(U, X, V):
    """Blockwise U_i^T X_ij V_j for X of shape (nb, m, nb, m), U, V (nb, m, r): returns (nb, r, nb, r)."""
    nb, m, _, _ = X.shape
    r = U.shape[2]
    C = (U.transpose(0, 2, 1) @ X.reshape(nb, m, nb * m)).reshape(nb, r, nb, m)       # (i, c, j, b)
    C = C.transpose(2, 0, 1, 3).reshape(nb, nb * r, m) @ V                             # (j, i c, d)
    return C.reshape(nb, nb, r, V.shape[2]).transpose(1, 2, 0, 3)                      # (i, c, j, d)


def _expand(U, X, V):
    """Blockwise U_i X_ij V_j^T for X of shape (nb, r, nb, r): returns (nb, m, nb, m)."""
    nb, r, _, _ = X.shape
    m = U.shape[1]
    C = (U @ X.reshape(nb, r, nb * r)).reshape(nb, m, nb, r)                            # (i, a, j, d)
    C = C.transpose(2, 0, 1, 3).reshape(nb, nb * m, r) @ V.transpose(0, 2, 1)          # (j, i a, b)
    return C.reshape(nb, nb, m, V.shape[1]).transpose(1, 2, 0, 3)                      # (i, a, j, b)


def dense_hss(D0, U, V, D, L, k, ranks):
    m = node_sizes(L, k, ranks)
    B = D0
    for ell in range(1, L + 1):
        nb = 1 << ell
        r, mm = ranks[ell], m[ell]
        T = np.ascontiguousarray(_expand(U[ell], B.reshape(nb, r, nb, r), V[ell]))
        idx = np.arange(nb)
        T[idx, :, idx, :] += D[ell]
        B = T.reshape(nb * mm, nb * mm)
    return B


def greedy_dense(A, L, k):
    """Explicit greedy (Algorithm 1 of Amsel et al.) with Gram-matrix eigendecompositions."""
    m = 2 * k
    U, V, D = {}, {}, {}
    Acur = A
    for ell in range(L, 0, -1):
        nb = 1 << ell
        Ab = Acur.reshape(nb, m, nb, m).copy()
        idx = np.arange(nb)
        D[ell] = Ab[idx, :, idx, :].copy()
        Ab[idx, :, idx, :] = 0.0
        R2 = Ab.reshape(nb, m, nb * m)
        Gr = R2 @ R2.transpose(0, 2, 1)
        C2 = np.ascontiguousarray(Ab.transpose(2, 3, 0, 1)).reshape(nb, m, nb * m)
        Gc = C2 @ C2.transpose(0, 2, 1)
        _, ur = np.linalg.eigh(Gr)
        _, vc = np.linalg.eigh(Gc)
        Ue = ur[:, :, ::-1][:, :, :k].copy()
        Ve = vc[:, :, ::-1][:, :, :k].copy()
        U[ell], V[ell] = Ue, Ve
        Acur = np.ascontiguousarray(_sandwich(Ue, Ab, Ve)).reshape(nb * k, nb * k)
    return Acur, U, V, D


# ----------------------------------------------------------------------------------------------
# Refinement of the nested bases (beyond greedy): block-coordinate ascent of the captured energy
# ----------------------------------------------------------------------------------------------

def _bigbases(U, L, k):
    """Nested bases U_hat (nb, |node|, k) of every level from leaf bases and transfer matrices."""
    Ub = {L: U[L]}
    for ell in range(L - 1, 0, -1):
        ch = Ub[ell + 1]
        sz = ch.shape[1]
        nb = 1 << ell
        W = np.zeros((nb, 2 * sz, 2 * k))
        W[:, :sz, :k] = ch[0::2]
        W[:, sz:, k:] = ch[1::2]
        Ub[ell] = W @ U[ell]
    return Ub


def _sibling_blocks(A, L):
    out = {}
    N = A.shape[0]
    for ell in range(1, L + 1):
        nb = 1 << ell
        sz = N // nb
        idx = np.arange(nb)
        out[ell] = A.reshape(nb, sz, nb, sz)[idx, :, idx ^ 1, :]       # A[I_i, I_sib(i)]
    return out


def _polar(G):
    u, _, vt = np.linalg.svd(G, full_matrices=False)
    return u @ vt


def _row_sweep(blocks, U, Vb, L, k, gpm_steps):
    """One top-down sweep over the row transfer matrices with the column bases fixed.

    Maximizes F = sum over sibling pairs ||U_hat_I^T A_IJ V_hat_J||_F^2.  F is jointly convex in the
    transfer matrices of one level (the others fixed), so the simultaneous generalized power step
    T <- polar(grad F) never decreases F."""
    M = {l: blocks[l] @ Vb[l][np.arange(1 << l) ^ 1] for l in range(1, L + 1)}
    Ub = _bigbases(U, L, k)
    for ell in range(1, L + 1):
        nb = 1 << ell
        T = U[ell]
        if ell < L:
            ch = Ub[ell + 1]
            csz = ch.shape[1]
            UL, UR = ch[0::2], ch[1::2]                                  # (nb, csz, k)

            def Wt(Z):                                                   # W_i^T Z_i, Z: (nb, 2csz, k)
                return np.concatenate([UL.transpose(0, 2, 1) @ Z[:, :csz], UR.transpose(0, 2, 1) @ Z[:, csz:]], axis=1)
        else:
            def Wt(Z):
                return Z
        sz = (Ub[ell].shape[1])
        Xs, Cs = [], []
        for lp in range(ell, 0, -1):
            rep = 1 << (ell - lp)
            Ur = Ub[lp].reshape(-1, rep, sz, k).reshape(nb, sz, k)       # rows of node i inside its ancestor
            Mr = M[lp].reshape(-1, rep, sz, k).reshape(nb, sz, k)
            WU = Wt(Ur)                                                  # (nb, 2k, k) = T C
            Cs.append(T.transpose(0, 2, 1) @ WU)                         # C = T^T W^T U_P[rows]
            Xs.append(Wt(Mr))                                            # X = W^T M_P[rows]
        for _ in range(gpm_steps):
            grad = np.zeros_like(T)
            for j, lp in enumerate(range(ell, 0, -1)):
                rep = 1 << (ell - lp)
                contrib = Cs[j].transpose(0, 2, 1) @ T.transpose(0, 2, 1) @ Xs[j]     # (nb, k, k)
                G = contrib.reshape(-1, rep, k, k).sum(axis=1)                         # per ancestor
                Y = np.repeat(G, rep, axis=0)
                grad += Xs[j] @ Y.transpose(0, 2, 1) @ Cs[j].transpose(0, 2, 1)
            T = _polar(grad)
        U[ell] = T
        Ub = _bigbases(U, L, k)
    return U


def refine_bases(B, U, V, L, k, sweeps=3, gpm_steps=2, deadline=None):
    """Alternating row / column sweeps on the explicit matrix B starting from bases U, V."""
    U = {l: U[l].copy() for l in U}
    V = {l: V[l].copy() for l in V}
    blocks = _sibling_blocks(B, L)
    blocksT = {l: blocks[l].transpose(0, 2, 1) for l in blocks}
    for _ in range(sweeps):
        if deadline is not None and time.monotonic() > deadline:
            break
        U = _row_sweep(blocks, U, _bigbases(V, L, k), L, k, gpm_steps)
        # column sweep: the same problem for B^T; the sibling block of B^T at (i, sib) is B[sib, i]^T
        Vt = {l: blocksT[l][np.arange(1 << l) ^ 1] for l in blocksT}
        V = _row_sweep(Vt, V, _bigbases(U, L, k), L, k, gpm_steps)
    return U, V


def compress_fixed(A, U, V, L, k):
    """Optimal diagonal / coupling blocks of A for fixed nested bases (explicit access)."""
    m = 2 * k
    D = {}
    Acur = A
    for ell in range(L, 0, -1):
        nb = 1 << ell
        Ab = Acur.reshape(nb, m, nb, m).copy()
        idx = np.arange(nb)
        D[ell] = Ab[idx, :, idx, :].copy()
        Ab[idx, :, idx, :] = 0.0
        Acur = np.ascontiguousarray(_sandwich(U[ell], Ab, V[ell])).reshape(nb * k, nb * k)
    return Acur, {l: U[l] for l in U}, {l: V[l] for l in V}, D


# ----------------------------------------------------------------------------------------------
# Candidate fitting and selection
# ----------------------------------------------------------------------------------------------

def _schedule(L, k, kp):
    """Rank schedule: kp = (leaf rank, rank of all upper levels[, pooling weight])."""
    kl, ku = kp[0], kp[1]
    return {ell: (kl if ell == L else ku) for ell in range(1, L + 1)}


def fit_candidate(Y, Om, Z, Ps, L, k, kp, iters=30, sweeps=2, deadline=None, basis_data=None):
    """Rank-k' estimate (LM + LS refit); if k' != (k, k) it is recompressed to rank k by the greedy
    algorithm on the explicit estimate followed by `sweeps` refinement sweeps.  Returns rank-k factors.

    basis_data, if given, replaces (Y, Om, Z, Ps) in the block-nullification (basis) stage; the
    least-squares refit always uses the genuine data."""
    ranks = _schedule(L, k, kp)
    pool = kp[2] if len(kp) > 2 else 0.0
    fac = lm_reuse(*(basis_data if basis_data is not None else (Y, Om, Z, Ps)), L, k, ranks, pool=pool)
    fac = ls_refit(Y, Om, Z, Ps, *fac, L, k, ranks, iters=iters)
    if kp[:2] == (k, k):
        return fac
    Bp = dense_hss(*fac, L, k, ranks)
    D0, U, V, D = greedy_dense(Bp, L, k)
    if sweeps > 0:
        U, V = refine_bases(Bp, U, V, L, k, sweeps=sweeps, gpm_steps=2, deadline=deadline)
        D0, U, V, D = compress_fixed(Bp, U, V, L, k)
    fill = kp[3] if len(kp) > 3 else 'proj'
    if fill == 'refit':
        rk = {ell: k for ell in range(1, L + 1)}
        return ls_refit(Y, Om, Z, Ps, D0, U, V, D, L, k, rk, iters=iters)
    return D0, U, V, D


def heldout_error(fac, L, k, Oh, Yh, Ph, Zh):
    ranks = {ell: k for ell in range(1, L + 1)}
    D0, U, V, D = fac
    if Ph.shape[1] == 0:                      # forward side only
        Ph, Zh = Oh, None
    Oc, Pc = compress_sketches(Oh, Ph, U, V, L, k, ranks)
    BY, BZ = apply_hss(D0, U, V, D, L, k, ranks, Oc, Pc)
    err = float(np.sum((Yh - BY) ** 2))
    return err if Zh is None else err + float(np.sum((Zh - BZ) ** 2))


def _finite(fac):
    D0, U, V, D = fac
    return np.all(np.isfinite(D0)) and all(np.all(np.isfinite(D[l])) and np.all(np.isfinite(U[l]))
                                           and np.all(np.isfinite(V[l])) for l in D)


def candidate_ranks(L, k, s_fit, margin=3):
    """(leaf rank, upper rank) schedules whose nullified sketches keep >= rank + margin columns."""
    def ok(kl, ku):
        if kl < k or ku < k or kl > 2 * k or ku > 2 * kl:   # ranks cannot exceed node sizes
            return False
        if s_fit - 2 * k < kl + margin:            # leaf level
            return False
        if L >= 2 and s_fit - 2 * kl < ku + margin:  # level L-1
            return False
        if L >= 3 and s_fit - 2 * ku < ku + margin:  # levels < L-1
            return False
        return True
    r = lambda x: int(round(x * k))
    raw = [(k, k), (r(1.5), k), (2 * k, k), (r(1.5), r(1.5)), (2 * k, r(1.5)), (2 * k, 2 * k),
           (2 * k, r(3)), (2 * k, 4 * k)]
    out = []
    for kp in raw:
        if kp not in out and ok(*kp):
            out.append(kp)
    return out


HOLDOUT_SYM = 3
MARGIN = 2
NEAR_SYM = 0.08
HYBRID_ASYM = 0.0   # hybrid design disabled (see README)
HYBRID_OFF = 0.6
SEL_ITERS = 6
REFIT_VARIANTS = True
H_WIDE = (3, 2)
SEL_SWEEPS = 1
FINAL_SWEEPS = 16
FINAL_ITERS = 12


def solve(N, L, k, budget, matvec, rmatvec, seed=0, time_budget=12.0, final_budget=22.0):
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    sym = hybrid = False
    asym_off = None
    if budget >= 2:
        x = rng.standard_normal((N, 1))
        ax = matvec(x)
        atx = rmatvec(x)
        asym = float(np.linalg.norm(ax - atx) / max(np.linalg.norm(ax), 1e-300))
        sym = asym <= 1e-9
        rem = budget - 2
        # nearly symmetric matrix and a narrow budget: spend almost all queries on forward products,
        # take the bases from the forward sketch (as if A were symmetric) and fit the blocks to both sides.
        # The global ratio above is dominated by the (symmetric-looking) diagonal blocks, so a second probe,
        # supported on even leaves and read on odd-leaf rows, measures the asymmetry of off-diagonal blocks.
        x1 = ax1 = atx1 = None
        if (not sym) and asym < HYBRID_ASYM and rem // 2 + 1 < 10 * k and rem >= 2 + k and N >= 4 * k:
            nbl = N // (2 * k)
            x1 = rng.standard_normal((nbl, 2 * k))
            x1[1::2] = 0.0
            x1 = x1.reshape(N, 1)
            ax1 = matvec(x1)
            atx1 = rmatvec(x1)
            rem -= 2
            d_odd = (ax1 - atx1).reshape(nbl, 2 * k)[1::2]
            a_odd = ax1.reshape(nbl, 2 * k)[1::2]
            asym_off = float(np.linalg.norm(d_odd) / max(np.linalg.norm(a_odd), 1e-300))
            hybrid = asym_off < HYBRID_OFF
        if x1 is not None:                    # the extra probe pair is reused as sketch columns
            x = np.hstack([x, x1])
            ax = np.hstack([ax, ax1])
            atx = np.hstack([atx, atx1])
    else:
        x = ax = atx = None
        asym = 1.0
        rem = budget
    if sym:
        G = rng.standard_normal((N, rem))
        Om = np.hstack([x, G])
        Y = np.hstack([ax, matvec(G)]) if rem > 0 else ax
        Ps, Z = Om, Y
    elif hybrid:
        mz = min(max(1, k // 2), rem)
        G2 = rng.standard_normal((N, mz))
        G1 = rng.standard_normal((N, rem - mz))
        Z1 = rmatvec(G2)
        Y1 = matvec(G1) if rem - mz > 0 else np.zeros((N, 0))
        Om, Y = np.hstack([x, G1]), np.hstack([ax, Y1])
        Ps, Z = np.hstack([x, G2]), np.hstack([atx, Z1])
    else:
        sy = rem // 2
        sz = rem - sy
        G1 = rng.standard_normal((N, sy))
        G2 = rng.standard_normal((N, sz))
        Y1 = matvec(G1) if sy > 0 else np.zeros((N, 0))
        Z1 = rmatvec(G2) if sz > 0 else np.zeros((N, 0))
        if x is not None:
            Om, Y = np.hstack([x, G1]), np.hstack([ax, Y1])
            Ps, Z = np.hstack([x, G2]), np.hstack([atx, Z1])
        else:
            Om, Y, Ps, Z = G1, Y1, G2, Z1
    s = Om.shape[1] if hybrid else min(Om.shape[1], Ps.shape[1])
    m = 2 * k
    if s < m + k + 1:
        return _fallback(N, L, k, Y, Om, Z, Ps)
    basis_all = (Y, Om, Y, Om) if hybrid else None

    # hold out the last h columns (of each side) for model selection
    if sym or hybrid:
        h = HOLDOUT_SYM if s < 10 * k else H_WIDE[0]
    else:
        h = 1 if s < 10 * k else H_WIDE[1]
    cands = candidate_ranks(L, k, s - h, margin=MARGIN)
    if (not sym and not hybrid and asym < NEAR_SYM and s < 10 * k
            and (asym_off is None or asym_off < HYBRID_OFF)):
        cands = cands + [kp + (1.0,) for kp in cands]
    if REFIT_VARIANTS and s < 10 * k:
        cands = cands + [(kp + (0.0,) if len(kp) == 2 else kp) + ('refit',) for kp in cands if kp[:2] != (k, k)]
    best = (None, (k, k))
    if len(cands) > 1 and s - h >= m + k + 2:
        basis_fit = None
        if sym:
            fit = (Y[:, :-h], Om[:, :-h], Y[:, :-h], Om[:, :-h])
            ho = (Om[:, -h:], Y[:, -h:], Om[:, -h:], Y[:, -h:])
        elif hybrid:
            fit = (Y[:, :-h], Om[:, :-h], Z, Ps)
            basis_fit = (Y[:, :-h], Om[:, :-h], Y[:, :-h], Om[:, :-h])
            ho = (Om[:, -h:], Y[:, -h:], Om[:, :0], Y[:, :0])
        else:
            fit = (Y[:, :-h], Om[:, :-h], Z[:, :-h], Ps[:, :-h])
            ho = (Om[:, -h:], Y[:, -h:], Ps[:, -h:], Z[:, -h:])
        scores = {}
        for kp in cands:
            if time.monotonic() - t0 > time_budget:
                break
            try:
                fac = fit_candidate(*fit, L, k, kp, iters=SEL_ITERS, sweeps=SEL_SWEEPS,
                                    deadline=t0 + time_budget, basis_data=basis_fit)
            except np.linalg.LinAlgError:
                continue
            if not _finite(fac):
                continue
            scores[kp] = heldout_error(fac, L, k, *ho)
        if scores:
            best = (scores, min(scores, key=scores.get))
    kp = best[1]
    try:
        fac = fit_candidate(Y, Om, Z, Ps, L, k, kp, iters=FINAL_ITERS, sweeps=FINAL_SWEEPS,
                            deadline=t0 + final_budget, basis_data=basis_all)
        if not _finite(fac):
            raise np.linalg.LinAlgError('non-finite')
    except np.linalg.LinAlgError:
        fac = fit_candidate(Y, Om, Z, Ps, L, k, (k, k), basis_data=basis_all)
    D0, U, V, D = fac
    return (D0, [U[l] for l in range(1, L + 1)], [V[l] for l in range(1, L + 1)],
            [D[l] for l in range(1, L + 1)],
            {'sym': sym, 'hybrid': hybrid, 'asym': asym, 'asym_off': asym_off, 's': int(s), 'kp': kp,
             'scores': best[0]})


def _fallback(N, L, k, Y, Om, Z, Ps):
    """Tiny budgets: global low-rank approximation in telescoping form."""
    m = 2 * k
    U = [np.tile(np.eye(m)[:, :k], (1 << ell, 1, 1)) for ell in range(1, L + 1)]
    V = [u.copy() for u in U]
    D = [np.zeros((1 << ell, m, m)) for ell in range(1, L + 1)]
    D0 = np.zeros((m, m))
    if Y.shape[1] >= 1:
        Q, _ = np.linalg.qr(Y)
        Q = Q[:, :k]
        W = np.linalg.lstsq(Om.T, Y.T @ Q, rcond=None)[0]
        kk = Q.shape[1]
        Qc = np.zeros((N, k))
        Qc[:, :kk] = Q
        Wc = np.zeros((N, k))
        Wc[:, :kk] = W
        for ell in range(L, 0, -1):
            nb = 1 << ell
            Uq, Rq = np.linalg.qr(Qc.reshape(nb, m, k))
            Uw, Rw = np.linalg.qr(Wc.reshape(nb, m, k))
            U[ell - 1], V[ell - 1] = Uq, Uw
            Qc, Wc = Rq.reshape(nb * k, k), Rw.reshape(nb * k, k)
        D0 = Qc @ Wc.T
    return D0, U, V, D, {'sym': False, 's': int(Y.shape[1]), 'kp': k, 'scores': None}
