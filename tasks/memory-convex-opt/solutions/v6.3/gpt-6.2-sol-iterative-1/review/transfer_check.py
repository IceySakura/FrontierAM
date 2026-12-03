"""Independent numerical check of the exact transfer (THEORY.md §3) and the offset removal (§3, last part).

For random convex 1-Lipschitz max-affine f on the unit ball with |f(0)| <= 1 (slopes of norm <= 1, the maximizing
piece as the legal selector), build H(x) = (s_x (f(y_x) + 4) - 4 r) / 16 + mu Q(x) with the replies (3) and test:
  supporting inequalities H(z) >= H(x) + <G(x), z - x> on random pairs (inside, outside, on ||x|| = r and ||x|| = 1),
  ||G(x)|| <= 1 (global 1-Lipschitz), convexity of H - (mu/2)||x||^2 on the ball (midpoint test),
  a global minimizer within the radius-r ball (H(x) >= H(r y_x)),
  the error transfer H(xh) - min H >= (r/16)(f(y_xh) - f(w)) - (mu/2)(r ||w||)^2 for random xh and w.
Offset removal: a_b(u) = 8 floor((u - b + 4) / 8) + b recovers 4n for offsets up to 1e6.
"""
import numpy as np

rng = np.random.default_rng(20261203)
worst = {'support': 0.0, 'lip': 0.0, 'strong': 0.0, 'minball': 0.0, 'transfer': 0.0}


def make_f(d, pieces):
    G = rng.normal(size=(pieces, d))
    G /= np.maximum(1.0, np.linalg.norm(G, axis=1, keepdims=True)) / rng.uniform(0.2, 1.0, size=(pieces, 1))
    G /= np.maximum(1.0, np.linalg.norm(G, axis=1, keepdims=True))
    c = rng.uniform(-0.5, 0.5, size=pieces)

    def f(y):
        v = G @ y + c
        i = int(np.argmax(v))
        return float(v[i]), G[i]
    return f


def lifted(f, r, mu):
    def H(x):
        nx = np.linalg.norm(x)
        s = max(r, nx)
        y = x / s
        fy, gy = f(y)
        b = fy + 4.0 - gy @ y
        v = np.zeros_like(x) if nx <= r else x / nx
        Q = nx * nx / 2 if nx <= 1 else nx - 0.5
        p = x / max(1.0, nx)
        return (s * (fy + 4.0) - 4.0 * r) / 16.0 + mu * Q, (gy + b * v) / 16.0 + mu * p, y, fy
    return H


def sample_points(d, r, k):
    pts = []
    for _ in range(k):
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        kind = rng.integers(5)
        rad = [rng.uniform(0, r), r, rng.uniform(r, 1), 1.0, rng.uniform(1, 3)][kind]
        pts.append(rad * u)
    return pts


for trial in range(300):
    d = int(rng.integers(2, 7))
    f = make_f(d, int(rng.integers(3, 12)))
    r = float(rng.uniform(0.05, 1.0))
    mu = float(rng.uniform(0.0, 0.5))
    H = lifted(f, r, mu)
    pts = sample_points(d, r, 60)
    vals = [H(x) for x in pts]
    for (hx, gx, _, _), x in zip(vals, pts):
        worst['lip'] = max(worst['lip'], np.linalg.norm(gx) - 1.0)
        for (hz, _, _, _), z in zip(vals, pts):
            worst['support'] = max(worst['support'], hx + gx @ (z - x) - hz)
    ball = [x for x in pts if np.linalg.norm(x) <= 1]
    for x in ball:
        for z in ball:
            m = (x + z) / 2
            phi = lambda w: H(w)[0] - mu / 2 * (w @ w)
            worst['strong'] = max(worst['strong'], phi(m) - (phi(x) + phi(z)) / 2)
    for (hx, _, y, _), x in zip(vals, pts):
        worst['minball'] = max(worst['minball'], H(r * y)[0] - hx)
    for _ in range(40):
        w = rng.normal(size=d)
        w *= rng.uniform(0, 1) / np.linalg.norm(w)
        xh = sample_points(d, r, 1)[0]
        hxh, _, yh, fyh = H(xh)
        minH = min(H(x)[0] for x in sample_points(d, r, 200) + [r * w])
        fw = f(w)[0]
        lower = r / 16 * (fyh - fw) - mu / 2 * (r * np.linalg.norm(w)) ** 2
        worst['transfer'] = max(worst['transfer'], lower - (hxh - minH))

print('max violations (<= ~1e-12 means the claim holds on all samples):')
for k, v in worst.items():
    print(f'  {k:9s} {v:.3e}')

bad = 0
for _ in range(100000):
    offset = rng.uniform(-1e6, 1e6)
    v = offset + rng.uniform(-1, 1)
    n = int(np.floor((v + 2) / 4))
    b = 4 * (n % 2)
    u = v + rng.uniform(-1, 1)
    a = 8 * np.floor((u - b + 4) / 8) + b
    bad += int(a != 4 * n or abs((v - a) / 2) > 1)
print(f'offset removal: {bad} failures in 100000 random offsets up to 1e6')
