"""1D singularity detection on uniform probe lines: candidates via 4th differences, classification by local
least-squares fits (cubic + step vs cubic + ramp), localisation by bisection (jumps) or break fitting (kinks)."""
import numpy as np


def _fit_res(T, G, cols):
    A = np.stack([np.ones_like(T), T, T * T, T ** 3] + cols, 1)
    coef, *_ = np.linalg.lstsq(A, G, rcond=None)
    r = A @ coef - G
    return float(r @ r), coef


def candidates(t, g, rel=10.0, max_c=12):
    """Return list of breaks (kind, info): ('jump', k) jump in (t_k, t_k+1); ('kink', s) kink near s."""
    m = len(g)
    if m < 14:
        return []
    h = t[1] - t[0]
    D = np.abs(g[:-4] - 4 * g[1:-3] + 6 * g[2:-2] - 4 * g[3:-1] + g[4:])
    scale = float(np.max(np.abs(g))) + 1e-300
    spread = float(np.max(g) - np.min(g))
    floor = max(float(np.median(D)), 1e-10 * scale, 2e-8 * spread)
    order = np.argsort(-D)
    taken = np.zeros(m, bool)
    out = []
    for j in order[:4 * max_c]:
        if D[j] < rel * floor or len(out) >= max_c:
            break
        c = j + 2
        if taken[max(0, c - 2):min(m, c + 3)].any():
            continue
        lo, hi = max(0, c - 6), min(m, c + 7)
        T = (t[lo:hi] - t[c]) / h
        G = g[lo:hi]
        if len(T) < 10:
            continue
        r0, _ = _fit_res(T, G, [T ** 4])
        tiny = 1e-28 * scale * scale * len(T)
        opts = []
        for k in range(max(lo, c - 4), min(hi - 1, c + 4)):
            opts.append(('jump', k, ((t[lo:hi] > (t[k] + t[k + 1]) / 2) * 1.0)))
        for s in np.linspace(-4.0, 4.0, 33):
            opts.append(('kink', t[c] + s * h, np.maximum(T - s, 0.0)))
        best1 = (np.inf, None)
        for o in opts:
            r, _ = _fit_res(T, G, [o[2]])
            if r < best1[0]:
                best1 = (r, [o])
        best = best1
        if best1[0] > 1e-3 * r0 + tiny:
            best2 = (np.inf, None)
            for a in range(len(opts)):
                for b in range(a + 1, len(opts)):
                    oa, ob = opts[a], opts[b]
                    if oa[0] == 'jump' and ob[0] == 'jump' and oa[1] == ob[1]:
                        continue
                    r, _ = _fit_res(T, G, [oa[2], ob[2]])
                    if r < best2[0]:
                        best2 = (r, [oa, ob])
            if best2[0] < 0.1 * best1[0]:
                best = best2
        if best[0] < 0.05 * r0 + tiny:
            for o in best[1]:
                out.append((o[0], o[1]))
            taken[max(0, c - 3):min(m, c + 4)] = True
    # merge duplicates
    res = []
    for kind, info in sorted(out, key=lambda z: (t[z[1]] if z[0] == 'jump' else z[1])):
        pos = t[info] + h / 2 if kind == 'jump' else info
        if res and abs(res[-1][2] - pos) < 0.6 * h and res[-1][0] == kind:
            continue
        res.append((kind, info, pos))
    return [(k, i) for k, i, p in res]


def _pred(ts, gs, t0, deg=3):
    ts, gs = np.asarray(ts), np.asarray(gs)
    deg = min(deg, len(ts) - 1)
    if deg <= 0:
        return gs[-1] if len(gs) else 0.0
    sc = max(np.max(np.abs(ts - t0)), 1e-300)
    c = np.polyfit((ts - t0) / sc, gs, deg)
    return c[-1]


def locate_jump(f1d, t, g, k, tol=1e-8, maxit=40, lo_lim=None, hi_lim=None):
    """Jump in (t_k, t_{k+1}); side nodes restricted to [lo_lim, hi_lim]. Returns (s, J, ok)."""
    m = len(g)
    lo_lim = 0 if lo_lim is None else lo_lim
    hi_lim = m - 1 if hi_lim is None else hi_lim
    L = list(range(max(lo_lim, k - 3), k + 1))
    R = list(range(k + 1, min(hi_lim + 1, k + 5)))
    tl, gl = [t[i] for i in L], [g[i] for i in L]
    tr, gr = [t[i] for i in R], [g[i] for i in R]
    if len(tl) < 1 or len(tr) < 1:
        return None
    a, b = t[k], t[k + 1]
    it = 0
    while b - a > tol and it < maxit:
        it += 1
        mid = 0.5 * (a + b)
        v = float(f1d(np.array([mid]))[0])
        pl = _pred(tl[-4:], gl[-4:], mid)
        pr = _pred(tr[:4], gr[:4], mid)
        if abs(v - pl) <= abs(v - pr):
            a = mid
            tl.append(mid); gl.append(v)
        else:
            b = mid
            tr.insert(0, mid); gr.insert(0, v)
    s = 0.5 * (a + b)
    # one-sided limits from the closest points (they are within ~tol of s)
    J = gr[0] - gl[-1]
    # check: jump must persist at tiny scale relative to the smooth variation
    slope = abs(_pred(tl[-4:], gl[-4:], s) - _pred(tl[-4:], gl[-4:], s - 1e-3)) / 1e-3 if len(tl) >= 2 else 0
    ok = abs(J) > 1e3 * slope * (b - a) + 1e-12 * (abs(gl[-1]) + 1)
    return s, J, ok


def locate_kink(f1d, t, g, s0, rounds=3):
    """Refine a kink near s0 by fitting cubic + ramp with the break scanned; adds points. Returns (s, dslope)."""
    h = t[1] - t[0]
    near = np.argsort(np.abs(t - s0))[:12]
    ts, gs = list(t[near]), list(g[near])
    s_best = s0
    width = 1.5 * h
    for r in range(rounds):
        T, G = np.array(ts), np.array(gs)
        sc = h
        grid = np.linspace(s_best - width, s_best + width, 41)
        best = (np.inf, s_best)
        for s in grid:
            X = (T - s) / sc
            res, _ = _fit_res(X, G, [np.maximum(X, 0.0)])
            if res < best[0]:
                best = (res, s)
        s_best = best[1]
        width /= 6.0
        new = s_best + width * np.array([-2.0, -0.7, 0.7, 2.0])
        new = new[(new > 0) & (new < 1)]
        if len(new):
            v = f1d(new)
            ts += list(new); gs += list(v)
    T, G = np.array(ts), np.array(gs)
    X = (T - s_best) / h
    _, coef = _fit_res(X, G, [np.maximum(X, 0.0)])
    return s_best, coef[4] / h
