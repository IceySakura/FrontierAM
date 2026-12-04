"""Author's independent check of the memory-convex-opt v2 trial theory (FPS). The claimed source of the improvement is
the stratified tile estimator: within a fixed random 2-plane each ridge line crosses O(q) of the q^2 tiles, so the
averaged gradient has variance O(W^2/q^3) instead of the O(W^2/q^2) of i.i.d. sampling in the square. This script
rebuilds a ridge-hinge sum, the exact smoothed gradient, and both estimators, and measures the exponent."""
import numpy as np


def ridge_hinge(d, N, rng):
    U = rng.standard_normal((N, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    w = rng.uniform(0.2, 1.0, N)
    w *= 2.0 / w.sum()                       # 1-Lipschitz scale: sum w_nu <= 2
    b = rng.uniform(-0.5, 0.5, N)
    a = np.zeros(d)
    return a, U, w, b


def grad(x, a, U, w, b):
    act = (U @ x - b) > 0
    return a + (w * act) @ U


def plane(d, s, rng):
    return rng.uniform(-1, 1, (2, d)) / s


def estim(y, V, delta, pts, a, U, w, b):
    X = y + delta * (pts @ V)
    act = (X @ U.T - b[None, :]) > 0
    return (a + ((act * w[None, :]) @ U)).mean(axis=0)


def stratified_pts(q, rng):
    i, j = np.meshgrid(np.arange(q), np.arange(q), indexing='ij')
    lo = np.stack([-1 + 2 * i.ravel() / q, -1 + 2 * j.ravel() / q], axis=1)
    return lo + (2.0 / q) * rng.random((q * q, 2))


def main():
    rng = np.random.default_rng(7)
    d, N, delta, trials = 48, 400, 1.0 / 32, 220
    s = int(np.ceil(np.sqrt(d)))
    a, U, w, b = ridge_hinge(d, N, rng)
    V = plane(d, s, rng)
    y = np.zeros(d)
    ref = estim(y, V, delta, stratified_pts(160, rng), a, U, w, b)   # dense proxy for grad H(y)
    for _ in range(6):
        ref = 0.5 * ref + 0.5 * estim(y, V, delta, stratified_pts(160, rng), a, U, w, b)
    print(f'ridge-hinge sum: d={d} N={N} sum_w={w.sum():.3f} delta={delta}')
    print(f'{"q":>4s} {"stratified E||U-gradH||^2":>26s} {"i.i.d. same budget":>20s} {"ratio":>7s}')
    prev = {}
    for q in (4, 8, 16, 32):
        st = np.mean([np.sum((estim(y, V, delta, stratified_pts(q, rng), a, U, w, b) - ref) ** 2) for _ in range(trials)])
        iid = np.mean([np.sum((estim(y, V, delta, rng.uniform(-1, 1, (q * q, 2)), a, U, w, b) - ref) ** 2) for _ in range(trials)])
        line = f'{q:4d} {st:26.3e} {iid:20.3e} {iid / st:7.2f}'
        if prev:
            r = np.log(prev['st'] / st) / np.log(q / prev['q'])
            ri = np.log(prev['iid'] / iid) / np.log(q / prev['q'])
            line += f'   decay exponent: stratified q^-{r:.2f}, i.i.d. q^-{ri:.2f}'
        print(line, flush=True)
        prev = {'q': q, 'st': st, 'iid': iid}
    print('claim: stratified ~ q^-3 (theory bound 3W^2/q^3), i.i.d. ~ q^-2')


main()
