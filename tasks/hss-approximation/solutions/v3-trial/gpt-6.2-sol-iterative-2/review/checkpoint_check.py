"""Independent check of THEORY.md sections 2-4 and 8 (not the candidate code).

Part 1: CHECKPOINT steps A-C written from the pseudocode: masked label sketches at retained depths (labels uniform on
[-1,1], within-node block removed by subtraction), bottom-up retained frames of working rank p with detail frames,
signed cross readout and the r-column detail readout, giving S_est. Checks the exact query count 4sm + 2pm + r,
exact recovery on exact HSS inputs (E = 0), and on noisy inputs A = H + sigma*G the intermediate error
||A - S_est||^2 / ||A - H||^2 for working rank p = k versus oversampled p > k at the same retained depths.
Part 2 (section 8 algebra): the detail maps P_I = H_I - U_I U_I^T H_I satisfy sum_I P_I P_I^T = I_N, and the cross
estimate Zhat does not enter the diagonal groups (P_I^T Zhat Q_I = 0), so M_II = P_I^T A Q_I.
"""
import numpy as np

def node_idx(N, d, j):
    size = N // 2 ** d
    return np.arange(j * size, (j + 1) * size)

def random_hss(L, k, rng):
    N = 2 ** (L + 1) * k
    def tree():
        W = {}
        for b in range(2 ** L):
            W[(L, b)] = np.linalg.qr(rng.standard_normal((2 * k, k)))[0]
        for d in range(L - 1, 0, -1):
            for b in range(2 ** d):
                h = N // 2 ** (d + 1)
                T = np.zeros((2 * h, 2 * k)); T[:h, :k] = W[(d + 1, 2 * b)]; T[h:, k:] = W[(d + 1, 2 * b + 1)]
                W[(d, b)] = T @ np.linalg.qr(rng.standard_normal((2 * k, k)))[0]
        return W
    U, V = tree(), tree()
    A = np.zeros((N, N))
    for b in range(2 ** L):
        I = node_idx(N, L, b); A[np.ix_(I, I)] = rng.standard_normal((2 * k, 2 * k))
    for d in range(1, L + 1):
        for b in range(0, 2 ** d, 2):
            I, J = node_idx(N, d, b), node_idx(N, d, b + 1)
            A[np.ix_(I, J)] = U[(d, b)] @ rng.standard_normal((k, k)) @ V[(d, b + 1)].T
            A[np.ix_(J, I)] = U[(d, b + 1)] @ rng.standard_normal((k, k)) @ V[(d, b)].T
    return A

def checkpoint(A, depths, p, s, rng):
    """depths: retained depths d_1 < ... < d_m (d_m = coarse leaves). Returns S_est, queries, frames."""
    N = A.shape[0]; queries = 0
    frames = {}
    for orient, T in ((0, A), (1, A.T)):
        sketch = {}
        for d in depths:
            X = rng.standard_normal((N, s)); alpha = rng.uniform(-1, 1, (2 ** d, s))
            lab = np.repeat(alpha, N // 2 ** d, axis=0)
            Y1, Y2 = T @ X, T @ (lab * X); queries += 2 * s
            for j in range(2 ** d):
                I = node_idx(N, d, j)
                sketch[(d, j)] = Y2[I] - alpha[j] * Y1[I]
        keep, detail = {}, {}
        for t in range(len(depths) - 1, -1, -1):
            d = depths[t]
            for j in range(2 ** d):
                I = node_idx(N, d, j)
                if t == len(depths) - 1:
                    H = np.eye(len(I))
                else:
                    dn = depths[t + 1]; g = 2 ** (dn - d)
                    H = np.zeros((len(I), 0))
                    for c in range(g):
                        Uc = keep[(dn, j * g + c)]
                        blk = np.zeros((len(I), Uc.shape[1])); off = c * (len(I) // g)
                        blk[off:off + len(I) // g] = Uc; H = np.hstack([H, blk])
                u_full = np.linalg.svd(H.T @ sketch[(d, j)], full_matrices=True)[0]
                keep[(d, j)] = H @ u_full[:, :p]; detail[(d, j)] = H @ u_full[:, p:]
        d1 = depths[0]; g = 2 ** d1
        detail[(0, 0)] = np.zeros((N, 0))
        for c in range(g):
            Uc = keep[(d1, c)]; blk = np.zeros((N, Uc.shape[1])); blk[node_idx(N, d1, c)] = Uc
            detail[(0, 0)] = np.hstack([detail[(0, 0)], blk])
        frames[orient] = (keep, detail)
    (U, F), (V, G) = frames[0], frames[1]
    def ext(M, N, d, j):
        out = np.zeros((N, M.shape[1])); out[node_idx(N, d, j)] = M; return out
    Zhat = np.zeros((N, N))
    for d in depths:
        a = rng.choice([-1.0, 1.0], 2 ** d); b = rng.choice([-1.0, 1.0], 2 ** d)
        Va = sum(a[j] * ext(V[(d, j)], N, d, j) for j in range(2 ** d))
        Ub = sum(b[j] * ext(U[(d, j)], N, d, j) for j in range(2 ** d))
        Ya, Yb = A @ Va, A.T @ Ub; queries += Va.shape[1] + Ub.shape[1]
        for j in range(2 ** d):
            Fj, Gj = ext(F[(d, j)], N, d, j), ext(G[(d, j)], N, d, j)
            Vj, Uj = ext(V[(d, j)], N, d, j), ext(U[(d, j)], N, d, j)
            Zhat += Fj @ (a[j] * Fj.T @ Ya) @ Vj.T + Uj @ (b[j] * Yb.T @ Gj) @ Gj.T
    nodes = [(0, 0)] + [(d, j) for d in depths for j in range(2 ** d)]
    full = lambda key, M: M if key == (0, 0) else ext(M, N, *key)
    r = max(F[key].shape[1] for key in nodes)
    e = {key: rng.choice([-1.0, 1.0]) for key in nodes}
    X0 = np.zeros((N, r))
    for key in nodes:
        Gk = full(key, G[key]); X0[:, :Gk.shape[1]] += e[key] * Gk
    Y0 = A @ X0; queries += r
    S = Zhat.copy()
    for key in nodes:
        Fk, Gk = full(key, F[key]), full(key, G[key])
        Dk = e[key] * Fk.T @ (Y0 - Zhat @ X0)[:, :Gk.shape[1]]
        S += Fk @ Dk @ Gk.T
    return S, queries, (U, F, V, G, Zhat, depths)

def part1(rng):
    print('Part 1: CHECKPOINT acquisition and orthogonal-front readout')
    # theorem structure: coarse leaves at depth D = L - h (size 2^(h+1) k >= p), retained depths min(j h, D)
    for L, k, h, ps in ((4, 1, 1, [1, 2]), (5, 1, 2, [1, 2, 4]), (5, 2, 2, [2, 4, 8]), (6, 1, 2, [1, 2, 4])):
        D = L - h
        depths = sorted({min(j * h, D) for j in range(1, -(-D // h) + 1)})
        for p in ps:
            s = 256 * p
            ex, ratios = [], []
            for trial in range(3):
                H = random_hss(L, k, rng)
                S, q, fr = checkpoint(H, depths, p, s, rng)
                m = len(depths)
                r = max(fr[1][(0, 0)].shape[1], max(fr[1][(d, j)].shape[1] for d in depths for j in range(2 ** d)))
                assert q == 4 * s * m + 2 * p * m + r, (q, 4 * s * m + 2 * p * m + r)
                ex.append(np.linalg.norm(H - S) / np.linalg.norm(H))
                for sigma in (1e-2, 0.3):
                    A = H + sigma * rng.standard_normal(H.shape)
                    S, _, _ = checkpoint(A, depths, p, s, rng)
                    ratios.append(np.sum((A - S) ** 2) / np.sum((A - H) ** 2))
            print(f'  L={L} k={k} h={h} depths={depths} p={p}: queries {q}; exact-HSS relative error max {max(ex):.1e}; '
                  f'noisy ||A-S_est||^2/||A-H||^2 mean {np.mean(ratios):.3f} max {max(ratios):.3f}', flush=True)

def part2(rng):
    print('Part 2: section 8 detail maps')
    L, k, depths, p = 6, 1, [2, 4], 2
    N = 2 ** (L + 1) * k
    A = random_hss(L, k, rng) + 0.1 * rng.standard_normal((N, N))
    S, q, (U, F, V, G, Zhat, depths) = checkpoint(A, depths, p, 256 * p, rng)
    def ext(M, d, j):
        out = np.zeros((N, M.shape[1])); out[node_idx(N, d, j)] = M; return out
    keys = [(0, 0)] + [(d, j) for d in depths for j in range(2 ** d)]
    Ps = {key: (F[key] if key == (0, 0) else ext(F[key], *key)) for key in keys}
    Qs = {key: (G[key] if key == (0, 0) else ext(G[key], *key)) for key in keys}
    PP = sum(P @ P.T for P in Ps.values()); QQ = sum(Q @ Q.T for Q in Qs.values())
    leak = max(np.abs(Ps[key].T @ Zhat @ Qs[key]).max() for key in keys)
    print(f'  ||sum P_I P_I^T - I|| = {np.abs(PP - np.eye(N)).max():.1e}, ||sum Q_I Q_I^T - I|| = {np.abs(QQ - np.eye(N)).max():.1e}, '
          f'max |P_I^T Zhat Q_I| = {leak:.1e} (scale of Zhat {np.abs(Zhat).max():.1e})', flush=True)

if __name__ == '__main__':
    rng = np.random.default_rng(20261203)
    part1(rng)
    part2(rng)
