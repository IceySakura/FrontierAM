"""Core machinery: profile knot detection, line/hyperplane control variates."""
import time as _time

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.optimize import minimize


class Budget:
    def __init__(self, f, budget):
        self.f = f; self.used = 0; self.budget = budget

    def __call__(self, X):
        X = np.clip(np.atleast_2d(np.asarray(X, float)), 0.0, 1.0)
        assert len(X) + self.used <= self.budget, 'budget exceeded'
        self.used += len(X)
        return self.f(X)

    @property
    def left(self):
        return self.budget - self.used


def gl(n):
    x, w = leggauss(n)
    return (x + 1) / 2, w / 2


def poly_basis(s, p):
    return legvander(2 * s - 1, p)


def _scan(s, r, m=4, nk=12, excl=None):
    """For every node interval, compare a local quadratic fit with a local quadratic + step / hinge fit.
    Returns per interval: ratio, kind, kappa, amplitude."""
    n = len(s); ni = n - 1
    idx = np.arange(ni)
    a = np.clip(idx - m + 1, 0, n - 2 * m)
    W = np.arange(2 * m)[None, :] + a[:, None]
    sw = s[W]; rw = r[W]
    lo = s[idx]; hi = s[idx + 1]; wd = hi - lo
    kap = lo[:, None] + wd[:, None] * (np.arange(nk)[None, :] + 0.5) / nk
    un = (sw[:, None, :] - kap[:, :, None]) / wd[:, None, None]
    base = np.stack([np.ones_like(un), un, un ** 2], -1)
    X0 = np.stack([np.ones_like(sw), sw, sw ** 2], -1)
    c0 = np.linalg.solve(X0.transpose(0, 2, 1) @ X0 + 1e-14 * np.eye(3), (X0.transpose(0, 2, 1) @ rw[..., None]))
    r0 = rw - (X0 @ c0)[..., 0]
    rss0 = np.einsum('ij,ij->i', r0, r0)
    best = (np.zeros(ni), np.zeros(ni), np.zeros(ni), np.zeros(ni, dtype=int))
    if excl is not None:
        best[0][excl] = 0.0
    for kind in (0, 1):
        col = (un > 0).astype(float) if kind == 0 else np.maximum(un, 0.0)
        X = np.concatenate([base, col[..., None]], -1)
        XtX = np.einsum('ijkp,ijkq->ijpq', X, X) + 1e-12 * np.eye(4)
        Xty = np.einsum('ijkp,ik->ijp', X, rw)
        c = np.linalg.solve(XtX, Xty[..., None])[..., 0]
        res = rw[:, None, :] - np.einsum('ijkp,ijp->ijk', X, c)
        rss = np.einsum('ijk,ijk->ij', res, res)
        j = np.argmin(rss, axis=1)
        ar = np.arange(ni)
        rmin = rss[ar, j]; amp = c[ar, j, 3]; kb = kap[ar, j]
        ratio = rss0 / np.maximum(rmin, 1e-300)
        better = ratio > best[0]
        best = (np.where(better, ratio, best[0]), np.where(better, amp, best[1]), np.where(better, kb, best[2]),
                np.where(better, kind, best[3]))
    return best


def greedy_knots_global(s, y, p, max_knots=5, tol=1e-12, cpp=16):
    """Sequential detection with a global polynomial + step/hinge model (partial coefficients)."""
    n = len(s)
    Q, _ = np.linalg.qr(poly_basis(s, p))
    r = y - Q @ (Q.T @ y)
    knots = []
    mids = np.linspace(s[:-1], s[1:], cpp + 2)[1:-1].T.ravel()
    for _ in range(max_knots):
        if np.max(np.abs(r)) < tol:
            break
        best = (0.0, None, None, None, 0.0)
        for kind in (0, 1):
            V = (s[None, :] > mids[:, None]).astype(float) if kind == 0 else np.maximum(s[None, :] - mids[:, None], 0.0)
            Vp = V - (V @ Q) @ Q.T
            nrm2 = np.einsum('ij,ij->i', Vp, Vp)
            ok = nrm2 > 1e-10
            sc = np.zeros(len(mids))
            sc[ok] = (Vp[ok] @ r) ** 2 / nrm2[ok]
            i = int(np.argmax(sc))
            if sc[i] > best[0]:
                best = (sc[i], mids[i], kind, Vp[i] / np.sqrt(nrm2[i]), float(np.sqrt(nrm2[i])))
        if best[0] < tol ** 2:
            break
        q = best[3]
        proj = float(q @ r)
        coef = proj / best[4]
        Q = np.column_stack([Q, q])
        r = r - q * proj
        knots.append([best[1], best[2], coef])
    out = []
    for k, kind, coef in knots:
        i = int(np.searchsorted(s, k))
        lo, hi = s[max(i - 1, 0)], s[min(i, n - 1)]
        out.append(dict(k=float(k), kind=kind, amp=coef, lo=float(lo), hi=float(hi)))
    return out


def greedy_knots_local(s, y, max_knots=4, m=4, thr=30.0, nk=12):
    """Sequential detection with local (quadratic + step/hinge) window fits on the raw data."""
    n = len(s)
    work = y.copy()
    knots = []
    excl = np.zeros(len(s) - 1, dtype=bool)
    for _ in range(max_knots):
        ratio, amp, kap, kind = _scan(s, work, m, nk, excl)
        i = int(np.argmax(ratio))
        if ratio[i] < thr:
            break
        k = float(kap[i])
        work = work - (amp[i] * (s > k) if kind[i] == 0 else amp[i] * np.maximum(s - k, 0.0))
        excl[max(i - 1, 0):i + 2] = True
        knots.append(dict(k=k, kind=int(kind[i]), amp=float(amp[i]), lo=float(s[i]), hi=float(s[i + 1])))
    return knots


def greedy_knots(s, y, p, max_knots=6, **kw):
    out = greedy_knots_local(s, y)
    for kn in greedy_knots_global(s, y, p, max_knots=5):
        if not any(kn['kind'] == o['kind'] and abs(kn['k'] - o['k']) < 0.03 for o in out):
            out.append(kn)
    return out, 0.0


def analyze_profiles(s, Y, p, max_knots=6, scale=None):
    """Y: (n, m) array, column j = profile at fixed coordinate s[j]."""
    from steps1d import detect_steps
    if scale is None:
        scale = float(np.max(np.abs(Y)))
    rows = []
    for j in range(Y.shape[1]):
        knots = []
        for q in detect_steps(s, Y[:, j], rel=8.0, top=3, min_sep=3):
            knots.append(dict(k=q['k'], kind=0, amp=q['amp'], lo=q['lo'], hi=q['hi'], row=j))
        for kn in greedy_knots_global(s, Y[:, j], p, max_knots=5):
            if kn['kind'] == 1 and not any(o['kind'] == 1 and abs(kn['k'] - o['k']) < 0.03 for o in knots):
                kn['row'] = j
                knots.append(kn)
        rows.append(knots)
    return rows, scale


def group_lines(s, rows, kind, tol, min_inliers=3, max_lines=12, deadline=None):
    """RANSAC grouping of knots of one kind into lines kappa(x1) = c0 + c1 * x1."""
    pts = [(kn['row'], kn['k'], kn['amp'], kn['lo'], kn['hi']) for row in rows for kn in row
           if kn['kind'] == kind]
    if len(pts) > 200:
        pts = sorted(pts, key=lambda q: -abs(q[2]))[:200]
    lines = []
    while len(pts) >= 2 and len(lines) < max_lines:
        if deadline is not None and _time.monotonic() > deadline:
            break
        J = np.array([q[0] for q in pts]); K = np.array([q[1] for q in pts])
        A = np.array([q[3] for q in pts]); B = np.array([q[4] for q in pts])
        SJ = s[J]
        dS = SJ[None, :] - SJ[:, None]
        dK = K[None, :] - K[:, None]
        ok = np.abs(dS) > 1e-9
        beta = np.where(ok, dK / np.where(ok, dS, 1.0), 0.0)
        alpha = K[:, None] - beta * SJ[:, None]
        pred = alpha[:, :, None] + beta[:, :, None] * SJ[None, None, :]
        if kind == 0:
            inl = (pred >= A[None, None, :] - 0.3 * (B - A)[None, None, :] - 2e-3) & (pred <= B[None, None, :] + 0.3 * (B - A)[None, None, :] + 2e-3)
        else:
            inl = np.abs(pred - K[None, None, :]) < tol
        cnt = inl.sum(axis=2)
        cnt[~ok] = 0
        a, b = np.unravel_index(np.argmax(cnt), cnt.shape)
        if cnt[a, b] < min_inliers:
            break
        sel = np.where(inl[a, b])[0]
        if kind == 0:
            c1 = beta[a, b]; c0 = alpha[a, b]
        else:
            c1, c0 = np.polyfit(SJ[sel], K[sel], 1)
        lines.append(dict(c0=float(c0), c1=float(c1), rows=[int(J[i]) for i in sel], kind=kind))
        # remove inliers (one per row)
        used_rows = set()
        keep = []
        for i, q in enumerate(pts):
            if i in sel and q[0] not in used_rows:
                used_rows.add(q[0])
            else:
                keep.append(q)
        pts = keep
    return lines



# ---------------------------------------------------------------- 2D solver
def _cross(ln, orient, j, x):
    if ln['orient'] == orient:
        return ln['c0'] + ln['c1'] * x[j]
    if abs(ln['c1']) < 1e-12:
        return None
    return (x[j] - ln['c0']) / ln['c1']


def _cols(x, k):
    return np.column_stack([(x > k).astype(float), np.maximum(x - k, 0.0)])


def fit_amplitude(x, F, lines, ln, p):
    """Joint fit of the amplitude of line ln (step J for kind 0, kink s for kind 1) over the profiles of its
    orientation, dropping profiles whose residual is an outlier (another feature in the same node interval)."""
    orient = ln['orient']
    Y = F if orient == 'r' else F.T
    which = 0 if ln['kind'] == 0 else 1
    data = []
    for j in range(len(x)):
        cols = [poly_basis(x, p)]
        for o in lines:
            if o is ln:
                continue
            k = _cross(o, orient, j, x)
            if k is None or k < -0.05 or k > 1.05:
                continue
            cols.append(_cols(x, k))
        k = ln['c0'] + ln['c1'] * x[j]
        if k < -0.02 or k > 1.02:
            continue
        Q, _ = np.linalg.qr(np.column_stack(cols))
        r = Y[:, j] - Q @ (Q.T @ Y[:, j])
        c = _cols(x, k)[:, which]
        Vp = c - Q @ (Q.T @ c)
        data.append((float(Vp @ Vp), float(Vp @ r), r, Vp))
    use = list(range(len(data)))
    a = b = 0.0
    for _ in range(3):
        if not use:
            break
        a = sum(data[i][0] for i in use); b = sum(data[i][1] for i in use)
        if a <= 1e-9:
            break
        amp = b / a
        res = [float(np.max(np.abs(data[i][2] - data[i][3] * amp))) for i in use]
        med = float(np.median(res))
        keep = [i for i, rv in zip(use, res) if rv <= 10 * med + 1e-9]
        if len(keep) == len(use) or len(keep) < 2:
            break
        use = keep
    amp = b / a if a > 1e-9 else 0.0
    ref = ln.get('probe_jump', None)
    if ref is None and 'probe_amp' in ln:
        ref = float(np.mean([q[which] for q in ln['probe_amp']]))
    if ref is not None and abs(amp - ref) > 1e-3 * abs(ref) + 1e-6:
        amp = ref                       # grid fit polluted by neighbouring features: trust the direct measurement
    return dict(J0=amp, J1=0.0, s0=0.0, s1=0.0) if which == 0 else dict(J0=0.0, J1=0.0, s0=amp, s1=0.0)


def local_fit(s, y, nscan=300, kind=1):
    """Fit y ~ a + b u + c u^2 + d u^3 + J H(u) (kind 0) or + s u_+ (kind 1), u = s - kappa, scanning kappa."""
    best = (np.inf, None, None, None)
    c = 0.5 * (s[0] + s[-1]); hw = 0.5 * (s[-1] - s[0])
    lo, hi = c - 0.5 * hw, c + 0.5 * hw
    for grid in (np.linspace(lo, hi, nscan), None):
        if grid is None:
            step = (hi - lo) / (nscan - 1)
            grid = np.linspace(best[1] - step, best[1] + step, nscan)
        for k in grid:
            u = s - k
            col = (u > 0).astype(float) if kind == 0 else np.maximum(u, 0.0)
            M = np.column_stack([np.ones_like(u), u, u * u, u ** 3, col])
            c, *_ = np.linalg.lstsq(M, y, rcond=None)
            rss = float(np.sum((y - M @ c) ** 2))
            if rss < best[0]:
                best = (rss, float(k), float(c[4]) if kind == 0 else 0.0, 0.0 if kind == 0 else float(c[4]))
    return best[1], best[2], best[3], best[0]


WINDOWS = (0.012, 0.002, 0.0004)
OFFS = np.array([-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


def local_refine(func, point, k0, stages=(0, 1, 2), kind=1):
    """Nested local fits around k0. Returns kappa, J, s (finest scale), rss, history (empty if not sharp)."""
    k = k0; hist = []
    for st in stages:
        w = WINDOWS[st]
        for attempt in range(2 if st == 0 else 1):
            s = np.clip(k + w * OFFS, 0.0, 1.0)
            if np.min(np.diff(s)) < 1e-7:
                return k, 0.0, 0.0, 1.0, []
            y = np.array([float(func(point(sv))[0]) for sv in s])
            k2, J, s_, rss = local_fit(s, y, kind=kind)
            recenter = abs(k2 - k) > 0.3 * w
            k = k2
            if not recenter:
                break
        hist.append((k, J, s_, rss))
        if st == 1:
            _, J1, s1, _ = hist[0]
            if abs(s_) < 0.4 * abs(s1) and abs(J) < 0.4 * abs(J1):
                return k, J, s_, rss, []
    return k, J, s_, rss, hist


def bisect_row(func, a, b, fa, fb, point, nbit):
    for _ in range(nbit):
        m = 0.5 * (a + b)
        fm = float(func(point(m))[0])
        if abs(fm - fa) < abs(fm - fb):
            a, fa = m, fm
        else:
            b, fb = m, fm
    return 0.5 * (a + b), a, b, fa, fb


def _point(orient, j, x):
    if orient == 'r':
        return lambda s: [s, x[j]]
    return lambda s: [x[j], s]


def refine_step_line(func, ln, x, F, others=(), nbit=16, nprobe=3, scale=1.0, verbose=False):
    orient = ln['orient']
    Y = F if orient == 'r' else F.T
    info = ln['info']
    width = np.array([q[2] - q[1] for q in info])
    good = [q for q in info if (q[2] - q[1]) > 0.3 * width.max()]
    good.sort(key=lambda q: x[q[0]])
    if len(good) < 2:
        return False

    def alone(q):
        for o in others:
            k = _cross(o, orient, q[0], x)
            if k is not None and abs(k - q[4]) < 2.0 * (q[2] - q[1]) + 0.01:
                return False
        return True
    clean = [q for q in good if alone(q)]
    pool = clean if len(clean) >= 2 else good
    pairs = []
    for a in range(len(pool)):
        for b in range(a + 1, len(pool)):
            pairs.append((abs(x[pool[b][0]] - x[pool[a][0]]), a, b))
    pairs.sort(reverse=True)
    for _, a, b in pairs[:4]:
        if func.left < (nbit + 2) * 2 + 2:
            break
        sel = [pool[a], pool[b]]
        if nprobe >= 3 and len(pool) >= 3:
            mid = min(pool, key=lambda q: abs(x[q[0]] - 0.5 * (x[pool[a][0]] + x[pool[b][0]])))
            if mid not in sel:
                sel.append(mid)
        if func.left < (nbit + 2) * len(sel) + 2:
            break
        pts = []; jumps = []
        for (j, lo, hi, amp, kn) in sel:
            i0 = int(np.argmin(np.abs(x - lo)))
            fa, fb = Y[i0, j], Y[i0 + 1, j]
            pt = _point(orient, j, x)
            k, a, b, fa2, fb2 = bisect_row(func, lo, hi, fa, fb, pt, nbit)
            dl = k - a; dr = b - k
            if k - 4 * dl < 0.0 or k + 4 * dr > 1.0:
                jump = fb2 - fa2
            else:
                f_l = float(func(pt(k - 4 * dl))[0]); f_r = float(func(pt(k + 4 * dr))[0])
                jump = (4 * fb2 - f_r) / 3 - (4 * fa2 - f_l) / 3
            if abs(jump) < 0.1 * abs(amp) or abs(jump) < 1e-5 * scale:
                if verbose:
                    print('    probe failed: jump %.5f vs amp %.5f' % (jump, amp))
                return False
            pts.append((x[j], k)); jumps.append(jump)
        t = np.array([q[0] for q in pts]); kk = np.array([q[1] for q in pts])
        if len(pts) >= 3 and np.ptp(t) > 0.05:
            c1, c0 = np.polyfit(t, kk, 1)
            if np.max(np.abs(kk - (c0 + c1 * t))) > 2e-5:
                return False
        else:
            c1 = (kk[-1] - kk[0]) / (t[-1] - t[0]); c0 = kk[0] - c1 * t[0]
        if np.ptp(jumps) > 1e-3 * abs(jumps[0]) + 2e-5:
            if verbose:
                print('    jumps disagree', jumps)
            continue
        bad = sum(1 for (j, lo, hi, amp, kn) in info
                  if c0 + c1 * x[j] < lo - 0.3 * (hi - lo) - 2e-3 or c0 + c1 * x[j] > hi + 0.3 * (hi - lo) + 2e-3)
        if bad > 0.2 * len(info):
            if verbose:
                print('    interval consistency failed', bad, 'of', len(info))
            continue
        ln['c0'], ln['c1'] = float(c0), float(c1)
        ln['probe_jump'] = float(np.mean(jumps))
        return True
    return False


def refine_kink_line(func, ln, x, nprobe=3):
    info = ln['info']
    good = sorted(info, key=lambda q: x[q[0]])
    if len(good) < 2:
        return False
    t0, t1 = x[good[0][0]], x[good[-1][0]]
    a = min(good, key=lambda q: abs(x[q[0]] - (t0 + 0.15 * (t1 - t0))))
    b = min(good, key=lambda q: abs(x[q[0]] - (t0 + 0.85 * (t1 - t0))))
    if a[0] == b[0]:
        a, b = good[0], good[-1]
    probes = [a, b]
    if nprobe >= 3 and len(good) >= 3:
        mid = min(good, key=lambda q: abs(x[q[0]] - 0.5 * (x[a[0]] + x[b[0]])))
        if mid not in probes:
            probes.append(mid)
    pts = []; amps = []
    for (j, lo, hi, amp, kn) in probes:
        if getattr(func, 'left', 10 ** 9) < 46:
            break
        k, J, s, rss, hist = local_refine(func, _point(ln['orient'], j, x), ln['c0'] + ln['c1'] * x[j], kind=1)
        if not hist:
            return False
        _, J2, s2, _ = hist[1]
        if abs(s2) < 0.5 * abs(amp) and abs(J2) < 0.5 * abs(amp):
            return False
        pts.append((x[j], k)); amps.append((J, s))
    if len(pts) < 2:
        return False
    amps = np.array(amps)
    if np.ptp(amps[:, 1]) > 0.02 * np.max(np.abs(amps[:, 1])) + 1e-4:
        return False
    t = np.array([q[0] for q in pts]); kk = np.array([q[1] for q in pts])
    if len(pts) >= 3 and np.ptp(t) > 0.05:
        c1, c0 = np.polyfit(t, kk, 1)
        if np.max(np.abs(kk - (c0 + c1 * t))) > 2e-5:
            return False
    else:
        c1 = (kk[-1] - kk[0]) / (t[-1] - t[0]); c0 = kk[0] - c1 * t[0]
    bad = sum(1 for (j, lo, hi, amp, kn) in info if abs(c0 + c1 * x[j] - kn) > 6e-3)
    if bad > 0.2 * len(info):
        return False
    ln['c0'], ln['c1'] = float(c0), float(c1)
    ln['probe_amp'] = amps
    return True


def cv_points(X, lines):
    out = np.zeros(len(X))
    for ln in lines:
        if ln['orient'] == 'r':
            d = X[:, 0] - (ln['c0'] + ln['c1'] * X[:, 1]); t = X[:, 1]
        else:
            d = X[:, 1] - (ln['c0'] + ln['c1'] * X[:, 0]); t = X[:, 0]
        out += (ln['J0'] + ln['J1'] * t) * (d > 0) + (ln['s0'] + ln['s1'] * t) * np.maximum(d, 0.0)
    return out


def cv_grid(x, lines):
    C = np.zeros((len(x), len(x)))
    for ln in lines:
        k = ln['c0'] + ln['c1'] * x
        if ln['orient'] == 'r':
            d = x[:, None] - k[None, :]; t = x[None, :]
        else:
            d = x[None, :] - k[:, None]; t = x[:, None]
        C += (ln['J0'] + ln['J1'] * t) * (d > 0) + (ln['s0'] + ln['s1'] * t) * np.maximum(d, 0.0)
    return C


def cv_integral(ln):
    c0, c1 = ln['c0'], ln['c1']
    brk = [0.0, 1.0]
    if abs(c1) > 1e-14:
        for target in (0.0, 1.0):
            tt = (target - c0) / c1
            if 0 < tt < 1:
                brk.append(tt)
    brk = np.unique(brk)
    total = 0.0
    for a, b in zip(brk[:-1], brk[1:]):
        xg, wg = gl(20)
        tt = a + (b - a) * xg
        kk = c0 + c1 * tt
        g = (ln['J0'] + ln['J1'] * tt) * np.clip(1 - kk, 0, 1) + 0.5 * (ln['s0'] + ln['s1'] * tt) * np.maximum(1 - kk, 0) ** 2
        total += (b - a) * float(np.sum(wg * g))
    return total


def tail_energy(x, w, R, m0=12):
    """Energy of the high-degree Legendre coefficients of all rows and columns (a roughness measure)."""
    P = poly_basis(x, len(x) - 1)[:, m0:]
    wt = (np.arange(m0, len(x)) + 0.5)[:, None]
    C = (P * w[:, None]).T @ R * wt            # (n - m0, n) coefficients of the columns
    Cr = (P * w[:, None]).T @ R.T * wt
    return float(np.sum(C * C) + np.sum(Cr * Cr))


def _same_line(a, b, x, tol=0.01):
    return max(abs((a['c0'] + a['c1'] * t) - (b['c0'] + b['c1'] * t)) for t in (0.25, 0.75)) < tol


def smooth_resid(x, R, p=24):
    """Median over rows and columns of the max-norm residual of a degree-p polynomial fit (roughness measure)."""
    Q, _ = np.linalg.qr(poly_basis(x, p))
    A = R - Q @ (Q.T @ R)
    B = R.T - Q @ (Q.T @ R.T)
    return float(np.median(np.concatenate([np.max(np.abs(A), axis=0), np.max(np.abs(B), axis=0)])))


def find_candidates(x, R, p, scale, rejected, lines=(), verbose=False, deadline=None):
    cands = []
    for orient in ('r', 'c'):
        Y = R if orient == 'r' else R.T
        rows, _ = analyze_profiles(x, Y, p, scale=scale)
        for kind, thr, tol in ((0, 1e-4 * scale, 0.02), (1, 1e-3 * scale, 3e-3)):
            rows_f = []
            for row in rows:
                rr = []
                for kn in row:
                    if abs(kn['amp']) <= thr:
                        continue
                    rr.append(kn)
                rows_f.append(rr)
            for ln in group_lines(x, rows_f, kind, tol, deadline=deadline):
                if verbose:
                    print('   raw candidate', orient, kind, round(ln['c0'], 5), round(ln['c1'], 5), len(ln['rows']))
                if orient == 'c' and abs(ln['c1']) > 1.0 + 1e-9:
                    continue
                if any(o == orient and kd == kind and _same_line(dict(c0=c0, c1=c1), ln, x)
                       for (o, kd, c0, c1) in rejected):
                    continue
                if any(o['orient'] == orient and o['kind'] == kind and _same_line(o, ln, x) for o in lines):
                    continue
                ln['orient'] = orient; ln['kind'] = kind
                info = []
                for j, row in enumerate(rows_f):
                    cand = [kn for kn in row if kn['kind'] == kind and abs(kn['k'] - (ln['c0'] + ln['c1'] * x[j])) < 3 * tol]
                    if cand:
                        kn = max(cand, key=lambda q: abs(q['amp']))
                        info.append((j, kn['lo'], kn['hi'], kn['amp'], kn['k']))
                ln['info'] = info
                if any(c['orient'] == orient and c['kind'] == kind and _same_line(c, ln, x) and len(info) <= len(c['info'])
                       for c in cands):
                    continue
                amps = np.array([q[3] for q in ln['info']])
                med = float(np.median(amps))
                frac = 0.25 if kind == 1 else 0.5
                cons = [q for q in ln['info'] if abs(q[3] - med) <= frac * abs(med) + 1e-6]
                if len(cons) < max(3, 0.6 * len(ln['info'])) or abs(med) > 50 * scale:
                    continue
                ln['info'] = cons
                ln['priority'] = len(cons) * abs(med)
                cands.append(ln)
    cands.sort(key=lambda l: -l['priority'])
    return cands


def solve_2d(func, budget=2048, n=41, verbose=False, time_limit=12.0):
    import time as _time
    t_start = _time.monotonic()
    if budget < 1900:
        n = max(8, int(np.sqrt(0.8 * budget)))
    x, w = gl(n)
    G0, G1 = np.meshgrid(x, x, indexing='ij')
    F = func(np.column_stack([G0.ravel(), G1.ravel()])).reshape(n, n)
    scale = float(np.max(np.abs(F)))
    p = min(24, n - 1 - 6)
    lines = []
    rejected = []
    R = F.copy()
    ntest = 0
    for it in range(5):
        cands = find_candidates(x, R, p, scale, rejected, lines, verbose=verbose, deadline=t_start + time_limit - 1.5)
        accepted = 0
        for cand in cands:
            if _time.monotonic() - t_start > time_limit:
                break
            nprobe = 3 if func.left >= (220 if cand['kind'] == 0 else 300) else 2
            need = (18 if cand['kind'] == 0 else 46) * nprobe + 2
            if func.left < need or ntest >= 14:
                break
            ntest += 1
            class _Rem:
                def __init__(self, f, ls):
                    self.f = f; self.ls = ls

                def __call__(self, X):
                    return self.f(X) - cv_points(np.atleast_2d(X), self.ls)

                @property
                def left(self):
                    return self.f.left
            frem = _Rem(func, list(lines))
            if cand['kind'] == 0:
                ok = refine_step_line(frem, cand, x, R, others=lines, nprobe=nprobe, scale=scale, verbose=verbose)
            else:
                ok = refine_kink_line(frem, cand, x, nprobe=nprobe)
            if not ok:
                if verbose:
                    print(f"  rejected {cand['orient']} kind={cand['kind']} c0={cand['c0']:.4f} c1={cand['c1']:.4f} rows={len(cand['info'])} used={func.used}")
                rejected.append((cand['orient'], cand['kind'], cand.get('c0', 0.0), cand.get('c1', 0.0)))
                continue
            am = fit_amplitude(x, F, lines, cand, p)
            cand.update(am)
            if verbose:
                print(f"  candidate {cand['orient']} kind={cand['kind']} c0={cand['c0']:.5f} c1={cand['c1']:.5f} probe={cand.get('probe_jump')} amp={am['J0'] + am['s0']:.5f}")
            # verify on the remainder at one probe that the feature is gone
            class _Rem2(_Rem):
                def __init__(self, f, ls):
                    self.f = f; self.ls = ls
            rem = _Rem2(func, lines + [cand])
            if cand['kind'] == 0:
                j0 = cand['info'][0][0]
                kk = cand['c0'] + cand['c1'] * x[j0]
                pv = _point(cand['orient'], j0, x)
                left = float(rem(pv(kk - 1e-5))[0]); right = float(rem(pv(kk + 1e-5))[0])
                verified = abs(right - left) < 0.05 * abs(am['J0']) + 1e-6
            else:
                j0 = cand['info'][0][0]
                kk = cand['c0'] + cand['c1'] * x[j0]
                k2, J2, s2, rss2, hist2 = local_refine(rem, _point(cand['orient'], j0, x), kk, stages=(0, 1), kind=1)
                verified = (not hist2) or (abs(s2) < 0.15 * abs(am['s0']) + 1e-3 and abs(J2) < 0.02 * abs(am['s0']) + 1e-3)
            if False:
                if verbose:
                    print('  rejected (verification failed) %s kind=%d c0=%.4f c1=%.4f' % (cand['orient'], cand['kind'], cand['c0'], cand['c1']))
                rejected.append((cand['orient'], cand['kind'], cand['c0'], cand['c1']))
                continue
            Rnew = F - cv_grid(x, lines + [cand])
            E0 = tail_energy(x, w, R)
            bad = tail_energy(x, w, Rnew) > 0.8 * E0
            if bad:
                if verbose:
                    print(f"  rejected (no roughness reduction) {cand['orient']} kind={cand['kind']} c0={cand['c0']:.4f} c1={cand['c1']:.4f} "
                          f"amp={am['J0'] + am['s0']:.5f} E {E0:.2e} -> {smooth_resid(x, Rnew):.2e}")
                if not any(o['orient'] == cand['orient'] and o['kind'] == cand['kind'] and _same_line(o, cand, x) for o in lines):
                    rejected.append((cand['orient'], cand['kind'], cand['c0'], cand['c1']))
                continue
            if verbose:
                print(f"  line {cand['orient']} kind={cand['kind']} c0={cand['c0']:.6f} c1={cand['c1']:.6f} "
                      f"J={am['J0']:.5f}+{am['J1']:.5f}t s={am['s0']:.5f}+{am['s1']:.5f}t rows={len(cand['info'])} used={func.used}")
            lines.append(cand)
            R = F - cv_grid(x, lines)
            accepted += 1
        if accepted == 0:
            break
    # grid nodes lying within the position accuracy of a detected line are unreliable: replace them by
    # the average of their neighbours along the profile
    for ln in lines:
        k = ln['c0'] + ln['c1'] * x
        for j in range(n):
            i = int(np.argmin(np.abs(x - k[j])))
            if abs(x[i] - k[j]) < 2e-5 and 0 < i < n - 1:
                if ln['orient'] == 'r':
                    R[i, j] = 0.5 * (R[i - 1, j] + R[i + 1, j])
                else:
                    R[j, i] = 0.5 * (R[j, i - 1] + R[j, i + 1])
    est = float((w[:, None] * w[None, :] * R).sum() + sum(cv_integral(ln) for ln in lines))
    plain = float((w[:, None] * w[None, :] * F).sum())
    return est, plain, lines
