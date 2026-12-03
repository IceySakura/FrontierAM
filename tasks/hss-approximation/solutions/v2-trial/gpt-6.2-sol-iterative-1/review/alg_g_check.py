"""Independent implementation of Algorithm G (THEORY.md §3-4) and of the Theorem 2 displacement transfer (§8).

Algorithm G: per depth h, node probes X_h[j] = G_j H_j (p = 16k, H_j of size p x 2p) for A and, independently, for
A^T; bottom-up frames U_t = J_t Q_t from the nullified samples J_t^T Y_h[t] R_t (R_t spans ker H_t); a fresh
Gaussian Omega with s = 2(L+2)k+1 columns and the per-leaf row-template regression; output Pi(A~). Every query is
fixed before any answer. Checks: query count (66L+4)k+1, output cut ranks <= k, exact recovery of planted HSS inputs,
errors on noisy inputs against the exact lower bound and the explicit greedy compressor (AMSEL26-T6).

Theorem 2: T = D_a A + A D_b sketched with 2k+2 columns forward and back (8k+8 queries), entrywise division, then
the explicit greedy compressor; compared with 8L E + 80L F on Cauchy-like inputs plus noise.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path('/data/workspace/FrontierAM/tasks/hss-approximation/versions/v2/generation')))
from hss_core import _random_planted_hss, exact_hss_lower_bound, expand_hss, explicit_greedy_hss  # noqa: E402


def nodes(L, k, h):
    w = (1 << (L + 1 - h)) * k
    return [(j, slice(j * w, (j + 1) * w)) for j in range(1 << h)]


def frames(A_or_T, L, k, rng, queries):
    """Shared basis stage for one side: returns {(h, j): frame (|t| x k)}."""
    N = A_or_T.shape[0]
    p = 16 * k
    probes = {}
    Y = {}
    for h in range(1, L + 1):
        X = np.zeros((N, 2 * p))
        for j, sl in nodes(L, k, h):
            G = rng.standard_normal((sl.stop - sl.start, p))
            H = rng.standard_normal((p, 2 * p))
            probes[(h, j)] = H
            X[sl] = G @ H
        Y[h] = A_or_T @ X
        queries[0] += 2 * p
    U = {}
    for h in range(L, 0, -1):
        for j, sl in nodes(L, k, h):
            if h == L:
                J = np.eye(2 * k)
            else:
                U1, U2 = U[(h + 1, 2 * j)], U[(h + 1, 2 * j + 1)]
                J = np.zeros((U1.shape[0] + U2.shape[0], 2 * k))
                J[:U1.shape[0], :k] = U1
                J[U1.shape[0]:, k:] = U2
            _, _, vt = np.linalg.svd(probes[(h, j)])
            R = vt[p:].T                                   # 2p x p, H R = 0
            sample = J.T @ Y[h][sl] @ R
            q, _, _ = np.linalg.svd(sample, full_matrices=False)
            U[(h, j)] = J @ q[:, :k]
    return U


def project(At, U, V, L, k):
    N = At.shape[0]
    B = np.zeros_like(At)
    for j, sl in nodes(L, k, L):
        B[sl, sl] = At[sl, sl]
    for h in range(1, L + 1):
        for j, sl in nodes(L, k, h):
            sb = nodes(L, k, h)[j ^ 1][1]
            Ut, Vs = U[(h, j)], V[(h, j ^ 1)]
            B[sl, sb] = Ut @ (Ut.T @ At[sl, sb] @ Vs) @ Vs.T
    return B


def algorithm_g(A, L, k, rng):
    N = A.shape[0]
    queries = [0]
    U = frames(A, L, k, rng, queries)
    V = frames(A.T, L, k, rng, queries)
    d = (L + 2) * k
    s = 2 * d + 1
    Om = rng.standard_normal((N, s))
    Yo = A @ Om
    queries[0] += s
    At = np.zeros_like(A)
    for j, sl in nodes(L, k, L):
        cols = [np.eye(N)[:, sl]]
        for h in range(L, 0, -1):
            jj = j >> (L - h)
            sb = nodes(L, k, h)[jj ^ 1][1]
            ext = np.zeros((N, k))
            ext[sb] = V[(h, jj ^ 1)]
            cols.append(ext)
        Z = np.concatenate(cols, axis=1)
        At[sl] = Yo[sl] @ np.linalg.pinv(Z.T @ Om) @ Z.T
    return project(At, U, V, L, k), queries[0]


def max_cut_rank(B, L, k, tol=1e-9):
    worst = 0
    scale = np.linalg.norm(B)
    for h in range(1, L + 1):
        for j, sl in nodes(L, k, h):
            mask = np.ones(B.shape[0], bool)
            mask[sl] = False
            for M in (B[sl][:, mask], B[mask][:, sl]):
                sv = np.linalg.svd(M, compute_uv=False)
                worst = max(worst, int(np.sum(sv > tol * max(scale, 1e-300))))
    return worst


def greedy_err(A, L, k):
    return float(np.sum((A - expand_hss(explicit_greedy_hss(A, L, k))) ** 2))


rng = np.random.default_rng(20261203)
print('Algorithm G')
for L, k in [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2)]:
    N = (1 << (L + 1)) * k
    for noise in (0.0, 1e-3, 1e-1, 1.0):
        errs, lbs, gre, ranks = [], [], [], []
        for rep in range(6):
            H = _random_planted_hss(rng, L, k)
            E = rng.standard_normal((N, N))
            A = H + noise * E / np.linalg.norm(E)
            B, q = algorithm_g(A, L, k, rng)
            errs.append(float(np.sum((A - B) ** 2)))
            lbs.append(exact_hss_lower_bound(A, L, k)['lb_frob2'])
            gre.append(greedy_err(A, L, k))
            ranks.append(max_cut_rank(B, L, k))
        assert q == (66 * L + 4) * k + 1, q
        ratio_g = np.mean(errs) / max(np.mean(gre), 1e-300)
        ratio_lb = np.mean(errs) / max(np.mean(lbs), 1e-300)
        print(f'  L={L} k={k} N={N:3d} noise={noise:6.0e} queries={q:4d} max_cut_rank={max(ranks)} '
              f'mean_err={np.mean(errs):.3e} mean_LB={np.mean(lbs):.3e} err/greedy={ratio_g:8.3f} '
              f'err/LB={ratio_lb:9.3f} bound 4KL={4 * 2**20 * L}')

print('Theorem 2 (displacement transfer)')
for L, k in [(2, 1), (2, 2), (3, 1), (3, 2)]:
    N = (1 << (L + 1)) * k
    a = 1 + np.arange(1, N + 1) / (N + 1)
    b = a.copy()
    for noise in (0.0, 1e-3, 1e-1):
        out = []
        for rep in range(6):
            Uc, Vc = rng.standard_normal((N, k)), rng.standard_normal((N, k))
            M = (Uc @ Vc.T) / (a[:, None] + b[None, :])
            M /= np.linalg.norm(M)
            E = rng.standard_normal((N, N))
            A = M + noise * E / np.linalg.norm(E)
            s0 = 2 * k + 2
            Om = rng.standard_normal((N, s0))
            Y = a[:, None] * (A @ Om) + A @ (b[:, None] * Om)
            Q, _ = np.linalg.qr(Y)
            TtQ = b[:, None] * (A.T @ Q) + A.T @ (a[:, None] * Q)
            That = Q @ TtQ.T
            Atil = That / (a[:, None] + b[None, :])
            Bc = expand_hss(explicit_greedy_hss(Atil, L, k))
            err = float(np.sum((A - Bc) ** 2))
            lb = exact_hss_lower_bound(A, L, k)['lb_frob2']
            F = noise ** 2
            out.append((err, lb, F, greedy_err(A, L, k), max_cut_rank(Bc, L, k)))
        err, lb, F, ge, rk = (np.mean([o[i] for o in out]) for i in range(5))
        print(f'  L={L} k={k} N={N:3d} noise={noise:6.0e} queries={4 * (2 * k + 2)} max_cut_rank={int(rk)} '
              f'err={err:.3e} LB={lb:.3e} greedy_on_A={ge:.3e} 8L*LB+80L*F={8 * L * lb + 80 * L * F:.3e}')
