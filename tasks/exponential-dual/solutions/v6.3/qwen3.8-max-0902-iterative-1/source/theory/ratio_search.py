"""Worst-case study of  ratio(mu,m) = ||f - lan_m|| / min_{deg p<m} ||f - p(A)b||
for f(x)=exp(-t x), t=1, over spectral measures mu supported in [0,Lambda].

Also reports the two analytic quantities that the proof bounds the ratio by:
  Q    = <s^2>_nu / <s>_nu^2      with dnu = omega_m^2 dmu, s = |f[theta_1..theta_m, x]|
  Kant = 1/4 (sqrt(R)+1/sqrt(R))  with R = max s / min s over supp mu
"""
import sys
import numpy as np


def lanczos_diag(lam, w, m, t=1.0):
    n = len(lam)
    b = np.sqrt(w / np.sum(w))
    V = np.zeros((m, n)); al = np.zeros(m); be = np.zeros(max(m - 1, 1))
    V[0] = b
    for j in range(m):
        u = lam * V[j]
        al[j] = u @ V[j]; u -= al[j] * V[j]
        if j > 0:
            u -= be[j - 1] * V[j - 1]
        for _ in range(2):
            u -= V[:j + 1].T @ (V[:j + 1] @ u)
        bt = np.linalg.norm(u)
        if bt < 1e-11:
            return None
        if j + 1 < m:
            V[j + 1] = u / bt; be[j] = bt
    return V, al, be, b


def divdiff(nodes, vals):
    """divided difference f[x_0..x_k] from nodes/values (may be repeated? no)."""
    v = np.array(vals, float); x = np.array(nodes, float)
    k = len(x)
    for j in range(1, k):
        v[j:] = (v[j:] - v[j - 1:-1]) / (x[j:] - x[:-j])
    return v[-1]


def analyse(lam, w, m, t=1.0):
    r = lanczos_diag(lam, w, m, t)
    if r is None:
        return None
    V, al, be, b = r
    T = np.diag(al) + (np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1) if m > 1 else 0.0)
    ev, Q = np.linalg.eigh(T)
    coef = Q @ (np.exp(-t * ev) * Q[0])
    fb = np.exp(-t * lam) * b
    errL = np.linalg.norm(fb - V.T @ coef)
    E = np.linalg.norm(fb - V.T @ (V @ fb))
    if E <= 1e-300:
        return None
    ratio = errL / E
    # nu = omega_m^2 mu  and sigma on supp(mu)
    om = np.ones_like(lam)
    for th in ev:
        om *= (lam - th)
    nu = om ** 2 * w
    if nu.sum() <= 0:
        return None
    sig = np.array([abs(divdiff(np.append(ev, x), np.append(np.exp(-t * ev), np.exp(-t * x))))
                    for x in lam])
    nun = nu / nu.sum()
    mean_s = sig @ nun
    Qval = (sig ** 2) @ nun / mean_s ** 2 if mean_s > 0 else np.inf
    R = sig.max() / max(sig.min(), 1e-300)
    Kant = 0.5 * (np.sqrt(R) + 1.0 / np.sqrt(R)) if np.isfinite(R) else np.inf
    return dict(ratio=ratio, Q=Qval, R=R, Kant=Kant, nu_min=nun.min(),
                inv_numin=1.0 / max(nun.min(), 1e-300))


def search(m, Lam, n, tries=1500, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        lam = np.sort(rng.uniform(0, Lam, n))
        if rng.random() < 0.6:
            lam = np.sort(np.concatenate([[1e-12 * Lam, Lam], rng.uniform(0, Lam, max(0, n - 2))]))
        lam = np.unique(lam)
        if len(lam) < m + 1:
            continue
        w = rng.random(len(lam)) ** rng.uniform(0.2, 6)
        if rng.random() < 0.4:
            w = np.exp(-rng.uniform(0, 14, len(lam)))
        r = analyse(lam, w, m)
        if r is None:
            continue
        if best is None or r['ratio'] > best['ratio']:
            best = r; best['lam'] = lam / Lam; best['w'] = w / w.sum()
    return best


if __name__ == '__main__':
    print('%3s %9s %3s %9s %9s %9s %9s %9s' % ('m', 'Lambda', 'n', 'ratio', 'sqrtQ', 'Kant', 'R', '1/nu_min'))
    for m in [2, 3, 4, 5, 6, 8, 10]:
        for Lam in [0.5, 2.0, 10.0, 100.0, 1e3, 1e5]:
            n = min(m + 3, 16)
            b = search(m, Lam, n, tries=900, seed=m * 977 + int(np.log10(Lam) * 131))
            if b is None:
                print('%3d %9.4g %3d  none' % (m, Lam, n)); sys.stdout.flush(); continue
            print('%3d %9.4g %3d %9.4f %9.4f %9.3g %9.3g %9.3g' %
                  (m, Lam, n, b['ratio'], np.sqrt(b['Q']), b['Kant'], b['R'], b['inv_numin']))
            print('     lam/Lam=%s' % np.array2string(b['lam'], precision=4, max_line_width=250))
            print('     w      =%s' % np.array2string(b['w'], precision=4, max_line_width=250))
            sys.stdout.flush()
