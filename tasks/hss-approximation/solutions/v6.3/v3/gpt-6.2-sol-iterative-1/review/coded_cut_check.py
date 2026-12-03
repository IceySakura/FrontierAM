"""Independent implementation of the coded-cut-sketch algorithm of THEORY.md at the theorem's widths (not the
candidate code): p = t = 64k per code, two orientations per depth, s = 2k(L+2)+2 fit columns.

Checks: exact query count 258kL+4k+2; output cut ranks <= k at every nonroot node; exact recovery on random exact
HSS matrices (E_{L,k} = 0); on noisy inputs A = H + sigma*G the error ||A-B||^2 against ||A-H||^2 >= E_{L,k}(A).
"""
import numpy as np

def nodes(N, ell):
    size = N // 2 ** ell
    return [np.arange(b * size, (b + 1) * size) for b in range(2 ** ell)]

def random_hss(L, k, rng):
    N = 2 ** (L + 1) * k
    def basis_tree():
        W = {}
        for b, idx in enumerate(nodes(N, L)):
            W[(L, b)] = np.linalg.qr(rng.standard_normal((2 * k, k)))[0]
        for ell in range(L - 1, 0, -1):
            for b in range(2 ** ell):
                R = np.linalg.qr(rng.standard_normal((2 * k, k)))[0]
                T = np.zeros((N // 2 ** ell, 2 * k))
                h = N // 2 ** (ell + 1)
                T[:h, :k] = W[(ell + 1, 2 * b)]; T[h:, k:] = W[(ell + 1, 2 * b + 1)]
                W[(ell, b)] = T @ R
        return W
    U, V = basis_tree(), basis_tree()
    A = np.zeros((N, N))
    for b, idx in enumerate(nodes(N, L)):
        A[np.ix_(idx, idx)] = rng.standard_normal((2 * k, 2 * k))
    for ell in range(1, L + 1):
        nd = nodes(N, ell)
        for b in range(0, 2 ** ell, 2):
            I, J = nd[b], nd[b + 1]
            A[np.ix_(I, J)] = U[(ell, b)] @ rng.standard_normal((k, k)) @ V[(ell, b + 1)].T
            A[np.ix_(J, I)] = U[(ell, b + 1)] @ rng.standard_normal((k, k)) @ V[(ell, b)].T
    return A

def coded_cut(A, L, k, rng):
    N = A.shape[0]; p = t = 64 * k
    queries = 0
    bases = {}
    for orient, M in ((0, A), (1, A.T)):
        F = {}
        for ell in range(1, L + 1):
            nd = nodes(N, ell)
            X = np.zeros((N, p + t)); codes = []
            for idx in nd:
                G = rng.standard_normal((len(idx), p)); C = rng.standard_normal((p, p + t))
                X[idx] = G @ C; codes.append(C)
            Y = M @ X; queries += p + t
            for b, idx in enumerate(nd):
                Z = np.linalg.svd(codes[b])[2][p:].T          # orthonormal kernel of C_I, (p+t) x t
                F[(ell, b)] = Y[idx] @ Z
        W = {}
        for ell in range(L, 0, -1):
            for b, idx in enumerate(nodes(N, ell)):
                if ell == L:
                    T = np.eye(2 * k)
                else:
                    h = len(idx) // 2
                    T = np.zeros((len(idx), 2 * k))
                    T[:h, :k] = W[(ell + 1, 2 * b)]; T[h:, k:] = W[(ell + 1, 2 * b + 1)]
                u = np.linalg.svd(T.T @ F[(ell, b)])[0][:, :k]
                W[(ell, b)] = T @ u
        bases[orient] = W
    U, V = bases[0], bases[1]
    d = k * (L + 2); s = 2 * d + 2
    Om = rng.standard_normal((N, s)); H = A @ Om; queries += s
    At = np.zeros((N, N))
    for leaf, K in enumerate(nodes(N, L)):
        cols = []
        E = np.zeros((N, 2 * k)); E[K, np.arange(2 * k)] = 1.0; cols.append(E)
        for ell in range(L, 0, -1):
            b = leaf >> (L - ell)
            J = nodes(N, ell)[b ^ 1]
            Vj = np.zeros((N, k)); Vj[J] = V[(ell, b ^ 1)]; cols.append(Vj)
        WK = np.hstack(cols)
        TK = H[K] @ np.linalg.pinv(WK.T @ Om)
        At[K] = TK @ WK.T
    B = At.copy()
    for ell in range(1, L + 1):
        nd = nodes(N, ell)
        for b in range(2 ** ell):
            I, J = nd[b], nd[b ^ 1]
            B[np.ix_(I, J)] = U[(ell, b)] @ U[(ell, b)].T @ At[np.ix_(I, J)]
    return B, queries

def max_cut_rank(B, L, k):
    N = B.shape[0]; worst = 0
    for ell in range(1, L + 1):
        for idx in nodes(N, ell):
            out = np.setdiff1d(np.arange(N), idx)
            for M in (B[np.ix_(idx, out)], B[np.ix_(out, idx)]):
                sv = np.linalg.svd(M, compute_uv=False)
                worst = max(worst, int(np.sum(sv > 1e-9 * max(sv[0], 1e-300))))
    return worst

def main():
    rng = np.random.default_rng(20261203)
    for L, k in ((1, 1), (2, 1), (2, 2), (3, 1), (3, 2)):
        rel_exact, ratios, ranks = [], [], []
        for trial in range(4):
            Hm = random_hss(L, k, rng)
            B, q = coded_cut(Hm, L, k, rng)
            assert q == 258 * k * L + 4 * k + 2, q
            rel_exact.append(np.linalg.norm(Hm - B) / np.linalg.norm(Hm))
            ranks.append(max_cut_rank(B, L, k))
            for sigma in (1e-3, 1e-1, 1.0):
                A = Hm + sigma * rng.standard_normal(Hm.shape)
                B, _ = coded_cut(A, L, k, rng)
                ratios.append(np.sum((A - B) ** 2) / np.sum((A - Hm) ** 2))
                ranks.append(max_cut_rank(B, L, k))
        print(f'L={L} k={k}: queries {258*k*L+4*k+2}; exact-HSS relative error max {max(rel_exact):.1e}; '
              f'max output cut rank {max(ranks)} (k={k}); noisy ||A-B||^2/||A-H||^2 mean {np.mean(ratios):.2f} max {max(ratios):.2f} '
              f'(theorem constant 3*C0*L = {3*(2+48*32**4)*L:.1e})', flush=True)

if __name__ == '__main__':
    main()
