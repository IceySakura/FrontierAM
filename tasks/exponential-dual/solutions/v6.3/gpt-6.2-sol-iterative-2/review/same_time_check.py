"""Independent check of R1 (sqrt(1+3S) and sqrt(1+k+S), no degree discount) and R2 (two-point lower bound).

Diagonal A (the 2-norm problem is orthogonally invariant), orthonormal Krylov basis by Arnoldi with two full
reorthogonalisation passes in float64, lan_k = V expm(-t V^T A V) V^T b, best error = distance from expm(-tA) b to
span(V). Spectra mix clusters, gaps, a zero eigenvalue and wide ranges; S = t ||A|| from 0.1 to 1e3. Cases whose best
error is at roundoff level (< 1e-9 ||b||) or whose Krylov space is invariant are skipped. Worst ratios are compared with
both bounds; the R2 example is checked against (1 - e^{-1/2}) sqrt(1+S).
"""
import numpy as np

rng = np.random.default_rng(20261203)


def case(ev, b, t, k):
    exact = np.exp(-t * ev) * b
    V = np.zeros((len(ev), k))
    v = b / np.linalg.norm(b)
    m = 0
    for j in range(k):
        for _ in range(2):
            v = v - V[:, :j] @ (V[:, :j].T @ v)
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            break
        V[:, j] = v / nv
        m = j + 1
        v = ev * V[:, j]
    V = V[:, :m]
    T = V.T @ (ev[:, None] * V)
    w, Q = np.linalg.eigh(0.5 * (T + T.T))
    lan = V @ (Q @ (np.exp(-t * w) * (Q.T @ (V.T @ b))))
    best = np.linalg.norm(exact - V @ (V.T @ exact))
    return np.linalg.norm(exact - lan), best, m


rows = []
for trial in range(4000):
    n = int(rng.integers(6, 40))
    kind = trial % 4
    if kind == 0:
        ev = np.sort(rng.uniform(0, 1, n))
    elif kind == 1:
        ev = np.sort(np.concatenate([[0.0], rng.uniform(0, 1e-3, n // 2), rng.uniform(0.9, 1, n - n // 2 - 1)]))
    elif kind == 2:
        ev = np.sort(10.0 ** rng.uniform(-4, 0, n))
    else:
        ev = np.sort(np.concatenate([[0.0], np.linspace(0, 1, n - 1) ** 3]))
    S = float(10 ** rng.uniform(-1, 3))
    t = S / ev.max()
    b = rng.standard_normal(n) * (10.0 ** rng.uniform(-2, 0, n))
    for k in sorted({1, 2, 3, int(rng.integers(1, n))}):
        err, best, m = case(ev, b, t, k)
        if m < k or best < 1e-9 * np.linalg.norm(b):
            continue
        r = err / best
        rows.append((r, S, k, r / np.sqrt(1 + 3 * S), r / np.sqrt(1 + k + S), r / np.sqrt(1 + S)))

rows.sort(key=lambda w: -w[3])
print(f'{len(rows)} nonexact cases; max ratio/sqrt(1+3S) = {rows[0][3]:.4f}; '
      f'max ratio/sqrt(1+k+S) = {max(w[4] for w in rows):.4f}; max ratio/sqrt(1+S) = {max(w[5] for w in rows):.4f}')
for r, S, k, q1, q2, q3 in rows[:6]:
    print(f'  ratio={r:9.3f} S={S:9.2f} k={k:2d} ratio/sqrt(1+3S)={q1:.4f} ratio/sqrt(1+k+S)={q2:.4f}')

print('R2 two-point example (t = 1, k = 1, A = diag(0, S))')
for S in (0.5, 1.0, 10.0, 100.0, 1000.0):
    eps = 0.5 if S < 1 else 1 / (2 * S)
    b = np.array([np.sqrt(1 - eps), np.sqrt(eps)])
    err, best, _ = case(np.array([0.0, S]), b, 1.0, 1)
    lower = (1 - np.exp(-0.5)) * np.sqrt(1 + S)
    print(f'  S={S:7.1f} ratio={err / best:9.4f} lower (1-e^-1/2)sqrt(1+S)={lower:8.4f} upper sqrt(1+3S)={np.sqrt(1 + 3 * S):8.4f}')
