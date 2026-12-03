"""Independent Monte Carlo check of THEORY.md Theorem 1 (not the candidate code).

Levitt-Martinsson compression implemented from the published pseudocode (arXiv:2205.02990v3, "Compressing an HBS
matrix"): P = null(Omega_tau, r) as the last r columns of the full QR of Omega_tau^T, U = col(Y_tau P, r) by truncated
QR, the published D_tau formula, parent samples U*(Y - D Omega), V*(Z - D* Psi), test rows V* Omega, U* Psi, and the
root solve D0 = Y Omega^+. The telescoping factors are assembled densely. Input A_eta = e0 e2^T + eta e1 e3^T, rank
r = k = 1, leaf size 2, N = 2^(L+1); E_{L,1}(A_eta) = eta^2 (THEORY.md section 3). Reports the mean cross-root-block
energy ||B[H0,H1]||_F^2, the mean total error and the ratio to eta^2, against the bound eta / (2^32 s^2).
"""
import numpy as np

def null(M, r):
    q, _ = np.linalg.qr(M.T, mode='complete')
    return q[:, -r:]

def col(M, r):
    q, _ = np.linalg.qr(M, mode='reduced')
    return q[:, :r]

def compress(A, L, r, s, rng):
    N = A.shape[0]
    Om, Ps = rng.standard_normal((N, s)), rng.standard_normal((N, s))
    Y, Z = A @ Om, A.T @ Ps
    level = []
    nodes = [dict(Om=Om[i:i + 2], Ps=Ps[i:i + 2], Y=Y[i:i + 2], Z=Z[i:i + 2]) for i in range(0, N, 2)]
    for ell in range(L, 0, -1):
        facts, parents = [], []
        for t in nodes:
            P, Q = null(t['Om'], r), null(t['Ps'], r)
            U, V = col(t['Y'] @ P, r), col(t['Z'] @ Q, r)
            I = np.eye(U.shape[0])
            D = (I - U @ U.T) @ t['Y'] @ np.linalg.pinv(t['Om']) + \
                U @ U.T @ ((I - V @ V.T) @ t['Z'] @ np.linalg.pinv(t['Ps'])).T
            facts.append((U, V, D))
            parents.append(dict(Om=V.T @ t['Om'], Ps=U.T @ t['Ps'],
                                Y=U.T @ (t['Y'] - D @ t['Om']), Z=V.T @ (t['Z'] - D.T @ t['Ps'])))
        level.append(facts)
        nodes = [{key: np.vstack([parents[2 * j][key], parents[2 * j + 1][key]]) for key in parents[0]}
                 for j in range(len(parents) // 2)]
    root = nodes[0]
    B = root['Y'] @ np.linalg.pinv(root['Om'])
    for facts in reversed(level):          # coarse to fine: B <- D + U B V^T, blockwise
        Ub = block_diag([f[0] for f in facts]); Vb = block_diag([f[1] for f in facts]); Db = block_diag([f[2] for f in facts])
        B = Db + Ub @ B @ Vb.T
    return B

def block_diag(ms):
    rows = sum(m.shape[0] for m in ms); cols = sum(m.shape[1] for m in ms)
    out = np.zeros((rows, cols)); i = j = 0
    for m in ms:
        out[i:i + m.shape[0], j:j + m.shape[1]] = m; i += m.shape[0]; j += m.shape[1]
    return out

def main():
    rng = np.random.default_rng(20261203)
    trials = 2000
    print(f'{"L":>2} {"s":>3} {"eta":>8} {"E||B[H0,H1]||^2":>16} {"bound":>10} {"E||A-B||^2/eta^2":>17}')
    for L in (2, 3):
        N = 2 ** (L + 1)
        for s in (3, 6, 12):
            for eta in (1e-2, 1e-3, 1e-4):
                A = np.zeros((N, N)); A[0, 2] = 1.0; A[1, 3] = eta
                cross, total = 0.0, 0.0
                for _ in range(trials):
                    B = compress(A, L, 1, s, rng)
                    cross += np.sum(B[:N // 2, N // 2:] ** 2)
                    total += np.sum((A - B) ** 2)
                cross /= trials; total /= trials
                print(f'{L:>2} {s:>3} {eta:>8.0e} {cross:>16.3e} {eta / (2**32 * s * s):>10.1e} {total / eta**2:>17.3e}', flush=True)

if __name__ == '__main__':
    main()
