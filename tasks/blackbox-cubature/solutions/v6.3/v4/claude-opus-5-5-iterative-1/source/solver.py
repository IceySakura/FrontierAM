"""Cubature strategy: axis probes -> singularity detection (axis-aligned and oblique ridge kinks/steps) ->
Bayesian quadrature with matching features."""
import math
import time

import numpy as np

import bq
import detect
import hyper

INCLUDE_PROBES = True


class DeadlineOracle:
    """Oracle proxy used during detection: refuses new queries after `t` (monotonic seconds)."""

    def __init__(self, oracle, t):
        self._o = oracle
        self._t = t

    def __call__(self, pts):
        if self._t is not None and time.monotonic() > self._t:
            raise TimeoutError('detection deadline')
        return self._o(pts)

    def __getattr__(self, name):
        return getattr(self._o, name)

RESERVE = {"n": 150}
NU_FEAT = 2.5
NU_ROUGH = 1.5
JUMP_SCREEN = 0.05
REUSE_ALL = True
DET_DEADLINE = {"t": None}


def probe_and_locate(oracle, d, m, b, max_evals):
    t = (np.arange(m) + 0.5) / m
    P = np.repeat(b[None], m * d, 0)
    for i in range(d):
        P[i * m:(i + 1) * m, i] = t
    v = oracle(P)
    start = oracle.used
    crossings = []
    for i in range(d):
        g = v[i * m:(i + 1) * m]
        try:
            cands = detect.candidates(t, g)
        except Exception:
            continue
        pos = [(info if kind == 'kink' else t[info] + 0.5 / m) for kind, info in cands]

        def f1d(ts, i=i):
            Q = np.repeat(b[None], len(ts), 0)
            Q[:, i] = ts
            return oracle(Q)
        for j, (kind, info) in enumerate(cands):
            if oracle.used - start > max_evals or oracle.left() < RESERVE["n"]:
                break
            try:
                if kind == 'jump':
                    lo = 0 if j == 0 else int(np.floor(pos[j - 1] * m - 0.5)) + 1
                    hi = m - 1 if j == len(cands) - 1 else int(np.floor(pos[j + 1] * m - 0.5))
                    r = detect.locate_jump(f1d, t, g, info, lo_lim=lo, hi_lim=hi)
                    if r is not None and r[2]:
                        crossings.append((i, 'step', r[0], r[1]))
                else:
                    s, ds = detect.locate_kink(f1d, t, g, info)
                    if 0 < s < 1 and np.isfinite(ds):
                        crossings.append((i, 'kink', s, ds))
            except Exception:
                pass
    # drop negligible singularities and duplicates (same axis, same kind, within 1e-4)
    scale = float(np.max(v) - np.min(v)) + 1e-12 * (float(np.max(np.abs(v))) + 1e-300)
    clean = []
    for cr in sorted(crossings, key=lambda z: (z[0], z[2])):
        i, kind, s, amp = cr
        if kind == 'step' and abs(amp) < 1e-6 * scale:
            continue
        if kind == 'kink' and abs(amp) < 1e-4 * scale:
            continue
        if clean and clean[-1][0] == i and clean[-1][1] == kind and abs(clean[-1][2] - s) < 1e-4:
            continue
        clean.append(cr)
    return P, v, clean


def _jump_at(oracle, q, i, eps=1e-6):
    Q = np.repeat(q[None], 2, 0)
    Q[0, i] -= eps
    Q[1, i] += eps
    if Q[0, i] <= 0 or Q[1, i] >= 1:
        return None
    v = oracle(Q)
    return v[1] - v[0]


def _dslope_at(oracle, q, i, e=1e-3):
    xs = q[i] + e * np.array([-3, -2, -1, 1, 2, 3])
    if xs.min() <= 0 or xs.max() >= 1:
        return None
    Q = np.repeat(q[None], 6, 0)
    Q[:, i] = xs
    v = oracle(Q)
    cl = np.polyfit(xs[:3] - q[i], v[:3], 2)
    cr = np.polyfit(xs[3:] - q[i], v[3:], 2)
    return cr[1] - cl[1], abs(cr[2] - cl[2]), abs(cl[0]) + abs(cr[0])


def _find_jump_on_line(oracle, q, i, J, lo, hi, n=17):
    """Search x_i in [lo,hi] (others fixed at q) for a jump of signed size ~J; bisect it. Returns x_i or None."""
    ts = np.linspace(max(lo, 1e-6), min(hi, 1 - 1e-6), n)
    Q = np.repeat(q[None], n, 0)
    Q[:, i] = ts
    g = oracle(Q)
    dg = np.diff(g)
    k = int(np.argmin(np.abs(dg - J)))
    if abs(dg[k] - J) > 0.25 * abs(J):
        return None
    a, b, ga, gb = ts[k], ts[k + 1], g[k], g[k + 1]
    for _ in range(40):
        if b - a < 2e-10:
            break
        mid = 0.5 * (a + b)
        Q1 = q.copy()
        Q1[i] = mid
        v = float(oracle(Q1[None])[0])
        if abs(v - ga) <= abs(v - gb):
            a, ga = mid, v
        else:
            b, gb = mid, v
    if abs((gb - ga) - J) > 0.05 * abs(J) + 1e-9:
        return None
    return 0.5 * (a + b)


def _plane_minnorm(b, pts):
    """w with w.(p - b) = 1 for all p (min-norm), returned as unit (w, c)."""
    A = np.asarray(pts) - b[None]
    w = np.linalg.lstsq(A, np.ones(len(A)), rcond=None)[0]
    c = 1.0 + float(w @ b)
    nrm = float(np.linalg.norm(w))
    return w / nrm, c / nrm, A


def _fit_step_plane(oracle, d, b, grp, J, rng, budget_left):
    pts = []
    for i, kind, t, amp in grp:
        p = b.copy()
        p[i] = t
        pts.append(p)
    start = oracle.used
    fails = 0
    while oracle.used - start < budget_left and fails < 3:
        w, c, A = _plane_minnorm(b, pts)
        rank = np.linalg.matrix_rank(A, tol=1e-9)
        # verify / extend at a random on-plane point
        istar = int(np.argmax(np.abs(w)))
        q = None
        for _ in range(20):
            qq = rng.random(d)
            qq[istar] = (c - (w @ qq - w[istar] * qq[istar])) / w[istar]
            if 0.02 < qq[istar] < 0.98:
                q = qq
                break
        if q is None:
            return None
        Jdir = J * math.copysign(1.0, w[istar])
        J2 = _jump_at(oracle, q, istar)
        if J2 is not None and abs(J2 - Jdir) < 0.05 * abs(J) + 1e-9:
            if rank >= d or len(pts) >= d + 2:
                return w, c
            p = q.copy()
            pts.append(p)  # a verified on-plane point adds a constraint too
            continue
        x = _find_jump_on_line(oracle, q, istar, Jdir, q[istar] - 0.35, q[istar] + 0.35, n=25)
        if x is None:
            fails += 1
            continue
        p = q.copy()
        p[istar] = x
        pts.append(p)
    w, c, A = _plane_minnorm(b, pts)
    if np.linalg.matrix_rank(A, tol=1e-9) >= d:
        return w, c
    return None


def classify(oracle, d, b, crossings, rng, log=None, det_budget=600):
    groups, singles = hyper.group_crossings(b, crossings)
    axis_feats = {i: [] for i in range(d)}
    oblique = []
    start = oracle.used
    rest = []
    for (i, kind, s, amp) in singles:
        if oracle.left() < RESERVE["n"]:
            break
        aligned = False
        for _ in range(2):
            q = rng.random(d)
            q[i] = s
            if kind == 'step':
                J2 = _jump_at(oracle, q, i, eps=min(1e-7, 0.5 * s, 0.5 * (1 - s)))
                if J2 is not None and abs(J2) > 1e-4 * abs(amp) + 1e-12:
                    aligned = True
                    break
            else:
                r = _dslope_at(oracle, q, i)
                if r is not None:
                    ds2, gap, curv = r
                    if abs(ds2) > 0.05 * abs(amp) and abs(ds2) > 10 * curv * 1e-3 and gap < 0.3 * abs(ds2) * 1e-3 + 1e-10:
                        aligned = True
                        break
        if aligned:
            axis_feats[i].append((kind, s, amp))
        else:
            rest.append([(i, kind, s, amp)])
    # oblique step planes: groups first, then large single crossings
    cand = [g for g in groups if g[0][1] == 'step'] + sorted([g for g in rest if g[0][1] == 'step'], key=lambda g: -abs(g[0][3]))
    for grp in cand:
        used = oracle.used - start
        if used > det_budget or oracle.left() < RESERVE["n"]:
            break
        i0, t0, a0 = grp[0][0], grp[0][2], grp[0][3]
        J = a0 * math.copysign(1.0, t0 - b[i0])
        try:
            r = _fit_step_plane(oracle, d, b, grp, J, rng, min(40 * d + 40, det_budget - used))
        except Exception:
            r = None
        if r is not None:
            w_, c_ = r
            sgn = 1.0 if float(w_ @ (np.eye(d)[i0] * (t0 - b[i0]))) > 0 else -1.0
            oblique.append(('step', w_, c_, J * sgn))
    # oblique kink planes (groups only, zero assumption) verified by slope change at on-plane points
    for grp in [g for g in groups if g[0][1] == 'kink']:
        if oracle.used - start > det_budget or oracle.left() < RESERVE["n"]:
            break
        w, c = hyper.plane_from_group(b, grp, d)
        istar = int(np.argmax(np.abs(w)))
        ok_cnt, tries, amps = 0, 0, []
        for _ in range(12):
            if tries >= 2:
                break
            q = rng.random(d)
            q[istar] = (c - (w @ q - w[istar] * q[istar])) / w[istar]
            if not (0.002 < q[istar] < 0.998):
                continue
            tries += 1
            r = _dslope_at(oracle, q, istar, e=3e-4)
            if r is not None and abs(r[0]) > 20 * r[2] * 3e-4 + 1e-9 and r[1] < 0.3 * abs(r[0]) * 3e-4 + 1e-10:
                ok_cnt += 1
                amps.append(r[0] / abs(w[istar]))
        if tries >= 1 and ok_cnt == tries:
            oblique.append(('kink', w, c, float(np.mean(amps))))
    if log is not None:
        log['groups'] = groups
        log['singles'] = singles
        log['axis_feats'] = axis_feats
        log['oblique'] = oblique
    return axis_feats, oblique


def complete_families(oracle, d, oblique, m, rng, det_budget):
    """For each distinct oblique normal w, probe the corner-to-corner diagonal spanning w.x, detect all breaks,
    verify each as a plane (w, c) and add it."""
    start = oracle.used
    dirs = []
    for kind, w, c, amp in oblique:
        wn = w if w[np.argmax(np.abs(w))] > 0 else -w
        if not any(abs(abs(float(wn @ u)) - 1.0) < 1e-6 for u in dirs):
            dirs.append(wn)
    out = list(oblique)

    def known(w, c):
        for k2, w2, c2, a2 in out:
            dot = float(w @ w2)
            if abs(abs(dot) - 1.0) < 1e-6 and abs(c - math.copysign(1.0, dot) * c2) < 1e-6:
                return True
        return False
    for w in dirs:
        if oracle.used - start > det_budget or oracle.left() < RESERVE["n"]:
            break
        vmin = np.where(w > 0, 0.0, 1.0)
        vmin[np.abs(w) < 1e-12] = 0.5
        vmax = np.where(w > 0, 1.0, 0.0)
        vmax[np.abs(w) < 1e-12] = 0.5
        ts = (np.arange(m) + 0.5) / m
        P = vmin[None] + ts[:, None] * (vmax - vmin)[None]
        g = oracle(P)

        def f1d(tt):
            return oracle(vmin[None] + np.asarray(tt)[:, None] * (vmax - vmin)[None])
        try:
            cands = detect.candidates(ts, g)
        except Exception:
            continue
        pos = [(info if kind == 'kink' else ts[info] + 0.5 / m) for kind, info in cands]
        for j, (kind, info) in enumerate(cands):
            if oracle.used - start > det_budget or oracle.left() < RESERVE["n"]:
                break
            try:
                if kind == 'jump':
                    lo = 0 if j == 0 else int(np.floor(pos[j - 1] * m - 0.5)) + 1
                    hi = m - 1 if j == len(cands) - 1 else int(np.floor(pos[j + 1] * m - 0.5))
                    r = detect.locate_jump(f1d, ts, g, info, lo_lim=lo, hi_lim=hi)
                    if r is None or not r[2]:
                        continue
                    p = vmin + r[0] * (vmax - vmin)
                    c = float(w @ p)
                    if known(w, c):
                        continue
                    J = r[1]  # along +w direction since w.(vmax-vmin) > 0
                    istar = int(np.argmax(np.abs(w)))
                    ok = False
                    for _ in range(10):
                        q = rng.random(d)
                        q[istar] = (c - (w @ q - w[istar] * q[istar])) / w[istar]
                        if 0.01 < q[istar] < 0.99:
                            J2 = _jump_at(oracle, q, istar)
                            ok = J2 is not None and abs(J2 - J * math.copysign(1.0, w[istar])) < 0.05 * abs(J) + 1e-9
                            break
                    if ok:
                        out.append(('step', w.copy(), c, J))
                else:
                    s, ds = detect.locate_kink(f1d, ts, g, info)
                    p = vmin + s * (vmax - vmin)
                    c = float(w @ p)
                    if known(w, c):
                        continue
                    istar = int(np.argmax(np.abs(w)))
                    ok = False
                    for _ in range(10):
                        q = rng.random(d)
                        q[istar] = (c - (w @ q - w[istar] * q[istar])) / w[istar]
                        if 0.01 < q[istar] < 0.99:
                            rr = _dslope_at(oracle, q, istar, e=3e-4)
                            ok = rr is not None and abs(rr[0]) > 20 * rr[2] * 3e-4 + 1e-9 and rr[1] < 0.3 * abs(rr[0]) * 3e-4 + 1e-10
                            break
                    if ok:
                        out.append(('kink', w.copy(), c, rr[0] / abs(w[istar])))
            except Exception:
                pass
    return out


def make_axes(d, nu, feats):
    axes = []
    for i in range(d):
        fl = []
        for kind, s, amp in sorted(feats.get(i, []), key=lambda z: z[1]):
            if kind == 'step':
                fl.append(('step', s, 1.0))
            else:
                fl.append(('kink', s, 1.0 / max(1 - s, 0.05)))
        axes.append(bq.Axis(nu, fl))
    return axes


def make_oblique(oblique):
    uniq = []
    for o in oblique:
        if not _same_plane(o[1], o[2], uniq, tol_w=1e-6, tol_c=1e-6):
            uniq.append(o)
    oblique = uniq
    if not oblique:
        return None, None
    W = np.array([o[1] for o in oblique])
    C = np.array([o[2] for o in oblique])
    kinds = [o[0] for o in oblique]
    ints = []
    for k, w, c, amp in oblique:
        s, r = hyper.ridge_integrals(w, c)
        ints.append(s if k == 'step' else r)

    def fn(X):
        Z = X @ W.T - C[None, :]
        out = np.empty_like(Z)
        for j, k in enumerate(kinds):
            out[:, j] = (Z[:, j] > 0) * 1.0 if k == 'step' else np.maximum(Z[:, j], 0.0)
        return out
    return fn, np.array(ints)


def loo_rel(B, X, y):
    """Relative LOO RMS error of the fitted GP on (X, y): small for functions the kernel resolves."""
    import scipy.linalg as sl
    p = B.unpack(B.v)
    n = len(X)
    K = B.kernel(X, X, p)
    K[np.diag_indices(n)] += p['eta']
    c = sl.cho_factor(K, lower=True, check_finite=False)
    Ki = sl.cho_solve(c, np.eye(n), check_finite=False)
    Fm = B.F(X)
    KiF = Ki @ Fm
    beta = np.linalg.solve(Fm.T @ KiF + 1e-12 * np.eye(Fm.shape[1]), KiF.T @ y)
    a = Ki @ (y - Fm @ beta)
    e = a / np.diag(Ki)
    return float(np.sqrt(np.mean(e * e)) / (np.std(y) + 1e-300))


def solve_bq(oracle, d, budget, seed, deadline=None, nu=2.5, m=None, log=None, detect_on=True, state=None,
             loo_thresh=0.08):
    from scipy.stats import qmc
    rng = np.random.default_rng(seed)
    nnet = 1 << int(math.log2(max(budget, 2)))
    half = nnet // 2
    RESERVE["n"] = max(64, budget // 16)
    sob = qmc.Sobol(d, scramble=True, seed=seed).random(nnet)
    y1 = oracle(sob[:half])
    if state is not None:
        state['best'] = float(np.mean(y1))
    rel = 1.0
    v_init = None
    try:
        B0 = bq.ProductBQ(d, nu=nu)
        B0.deadline = deadline
        B0.fit(sob[:min(256, half)], y1[:min(256, half)], maxiter=40)
        v_init = B0.v
        rel = loo_rel(B0, sob[:half], y1)
    except Exception:
        rel = 1.0
    if log is not None:
        log['rel'] = rel
    axis_feats, oblique = {}, []
    Xp, yp = np.zeros((0, d)), np.zeros(0)
    go = False
    if detect_on and rel >= loo_thresh:
        # cheap screening: two probe lines along the most influential axes; full detection only if a
        # significant jump shows up (otherwise keep the Sobol net as complete as possible)
        try:
            det0 = DeadlineOracle(oracle, DET_DEADLINE['t'])
            pv = B0.unpack(B0.v)
            infl = pv['theta'] / (1.0 + pv['theta']) / pv['ell']
            axes = list(np.argsort(-infl)[:2])
            b0 = rng.uniform(0.1, 0.9, d)
            ms = 48
            ts = (np.arange(ms) + 0.5) / ms
            P = np.repeat(b0[None], ms * len(axes), 0)
            for j, i in enumerate(axes):
                P[j * ms:(j + 1) * ms, i] = ts
            gv = det0(P)
            Xp, yp = P, gv
            sd = float(np.std(y1)) + 1e-300
            for j, i in enumerate(axes):
                g = gv[j * ms:(j + 1) * ms]
                for kind, info in detect.candidates(ts, g):
                    if kind == 'jump' and abs(g[info + 1] - g[info]) > JUMP_SCREEN * sd:
                        go = True
            if log is not None:
                log['screen'] = (axes, go)
        except Exception:
            go = False
    if go:
        m = m or (64 if d <= 3 else 48 if d <= 5 else 40)
        b = rng.uniform(0.1, 0.9, d)
        det = DeadlineOracle(oracle, DET_DEADLINE['t'])
        try:
            Xs, ys_ = Xp, yp
            Xp, yp, crossings = probe_and_locate(det, d, m, b, max_evals=int(0.3 * budget))
            Xp, yp = np.concatenate([Xs, Xp]), np.concatenate([ys_, yp])
            if log is not None:
                log['crossings'] = crossings
            axis_feats, oblique = classify(det, d, b, crossings, rng, log=log, det_budget=int(0.25 * budget))
            if oblique:
                try:
                    oblique = complete_families(det, d, oblique, 64, rng, det_budget=int(0.15 * budget))
                except Exception:
                    pass
                if log is not None:
                    log['oblique'] = oblique
        except Exception as exc:
            if log is not None:
                log['error'] = repr(exc)
    k = min(oracle.left(), nnet - half)
    y2 = oracle(sob[half:half + k]) if k > 0 else np.zeros(0)
    pts = sob[:half + k]
    ys = np.concatenate([y1, y2])
    if state is not None:
        state['best'] = float(np.mean(ys))
    if INCLUDE_PROBES and len(Xp):
        if REUSE_ALL and len(oracle.X):
            Xa = np.concatenate(oracle.X)
            ya = np.concatenate(oracle.Y)
            # net points first so they survive the de-duplication, then everything else
            Xa = np.concatenate([pts, Xa])
            ya = np.concatenate([ys, ya])
            keys = np.floor(Xa * 1000.0).astype(np.int64)
            _, first = np.unique(keys, axis=0, return_index=True)
            first = np.sort(first)
            X, y = Xa[first], ya[first]
        else:
            X = np.concatenate([pts, Xp])
            y = np.concatenate([ys, yp])
    else:
        X, y = pts, ys
    fn, fint = make_oblique(oblique)
    est = None
    try:
        has_feat = fn is not None or any(axis_feats.get(i) for i in range(d))
        nu_m = NU_FEAT if has_feat else (NU_ROUGH if rel >= loo_thresh else nu)
        B = bq.ProductBQ(d, nu=nu_m, axes=make_axes(d, nu_m, axis_feats), feat_fn=fn, feat_int=fint)
        B.deadline = deadline
        nfit = min(512, len(pts))
        idx = np.arange(nfit)  # leading Sobol points form a net
        v0 = None
        if v_init is not None and not has_feat and nu_m == nu:
            v0 = v_init
        B.fit(pts[idx], ys[idx], v0=v0, maxiter=30 if v0 is not None else 50)
        est, _ = B.integrate(X, y)
    except Exception:
        est = None
    if est is None or not math.isfinite(est):
        try:
            B = bq.ProductBQ(d, nu=nu)
            B.deadline = deadline + 3.0 if deadline else None
            B.fit(pts[:min(256, len(pts))], ys[:min(256, len(pts))], maxiter=20)
            est, _ = B.integrate(pts, ys)
        except Exception:
            est = None
    if est is None or not math.isfinite(est):
        est = float(np.mean(ys))
    return est


def solve(oracle, d, budget, seed, t0, state):
    deadline = t0 + 21.0
    DET_DEADLINE['t'] = t0 + (12.0 if d == 2 else 9.0)
    if d == 2:
        return solve_2d(oracle, budget, seed, state=state)
    return solve_bq(oracle, d, budget, seed, deadline=deadline, state=state)


def detect_all(oracle, d, budget, rng, m, log=None):
    axis_feats, oblique = {i: [] for i in range(d)}, []
    Xp, yp = np.zeros((0, d)), np.zeros(0)
    b = rng.uniform(0.1, 0.9, d)
    try:
        Xp, yp, crossings = probe_and_locate(oracle, d, m, b, max_evals=int(0.3 * budget))
        if log is not None:
            log['crossings'] = crossings
        axis_feats, oblique = classify(oracle, d, b, crossings, rng, log=log, det_budget=int(0.25 * budget))
        if oblique:
            oblique = complete_families(oracle, d, oblique, 64, rng, det_budget=int(0.15 * budget))
            if log is not None:
                log['oblique'] = oblique
    except Exception as exc:
        if log is not None:
            log['error'] = repr(exc)
    return axis_feats, oblique, Xp, yp


def composite_gl(breaks, n):
    """Composite Gauss-Legendre on [0,1] split at `breaks`, about n nodes in total."""
    edges = [0.0] + sorted(s for s in set(breaks) if 1e-9 < s < 1 - 1e-9) + [1.0]
    L = np.diff(edges)
    keep = L > 1e-12
    edges = [edges[0]] + [e for e, k in zip(edges[1:], keep) if k]
    L = np.diff(edges)
    k = np.maximum(2, np.floor(n * L + 0.5).astype(int))
    while k.sum() > n and k.max() > 2:
        k[np.argmax(k / L)] -= 1
    xs, ws = [], []
    for a, bb, kk in zip(edges[:-1], edges[1:], k):
        x, w = np.polynomial.legendre.leggauss(int(kk))
        xs.append(a + (bb - a) * (x + 1) / 2)
        ws.append((bb - a) / 2 * w)
    return np.concatenate(xs), np.concatenate(ws)


def _probe_line(oracle, base, i, m):
    t = (np.arange(m) + 0.5) / m
    P = np.repeat(base[None], m, 0)
    P[:, i] = t
    g = oracle(P)

    def f1d(ts):
        Q = np.repeat(base[None], len(ts), 0)
        Q[:, i] = ts
        return oracle(Q)
    out = []
    try:
        cands = detect.candidates(t, g)
    except Exception:
        return out, g
    pos = [(info if kind == 'kink' else t[info] + 0.5 / m) for kind, info in cands]
    for j, (kind, info) in enumerate(cands):
        if oracle.left() < RESERVE["n"]:
            break
        try:
            if kind == 'jump':
                lo = 0 if j == 0 else int(np.floor(pos[j - 1] * m - 0.5)) + 1
                hi = m - 1 if j == len(cands) - 1 else int(np.floor(pos[j + 1] * m - 0.5))
                r = detect.locate_jump(f1d, t, g, info, lo_lim=lo, hi_lim=hi)
                if r is not None and r[2]:
                    out.append(('step', r[0], r[1]))
            else:
                sk, ds = detect.locate_kink(f1d, t, g, info, rounds=5)
                if 0 < sk < 1 and np.isfinite(ds):
                    out.append(('kink', sk, ds))
        except Exception:
            pass
    scale = float(np.max(g) - np.min(g)) + 1e-12 * (float(np.max(np.abs(g))) + 1e-300)
    clean = []
    for kind, sk, amp in sorted(out, key=lambda z: z[1]):
        if kind == 'step' and abs(amp) < 1e-6 * scale:
            continue
        if kind == 'kink' and abs(amp) < 1e-4 * scale:
            continue
        if clean and clean[-1][0] == kind and abs(clean[-1][1] - sk) < 1e-4:
            continue
        clean.append((kind, sk, amp))
    return clean, g


def _verify_line(oracle, w, c, kind, amp_w, rng, ntest=2):
    """On-line tests. steps: jump along the dominant axis ~ amp_w*sign(w_i); kinks: slope change ~ beta*|w_i|.
    Returns (ok, refined amplitude)."""
    d = len(w)
    istar = int(np.argmax(np.abs(w)))
    vals = []
    for _ in range(40):
        if len(vals) >= ntest:
            break
        q = rng.random(d)
        q[istar] = (c - (w @ q - w[istar] * q[istar])) / w[istar]
        if not (0.01 < q[istar] < 0.99):
            continue
        if kind == 'step':
            J2 = _jump_at(oracle, q, istar)
            if J2 is None:
                continue
            vals.append(J2 * math.copysign(1.0, w[istar]))
        else:
            r = _dslope_at(oracle, q, istar, e=1e-3)
            if r is None:
                continue
            if r[1] > 0.3 * abs(r[0]) * 1e-3 + 1e-10 or abs(r[0]) < 20 * r[2] * 1e-3:
                return False, None
            vals.append(r[0] / abs(w[istar]))
    if not vals:
        return False, None
    vals = np.array(vals)
    if amp_w is not None:
        tol = 0.02 if kind == 'step' else 0.25
        if np.any(np.abs(vals - amp_w) > tol * abs(amp_w) + 1e-12):
            return False, None
    if np.ptp(vals) > (0.01 if kind == 'step' else 0.05) * np.max(np.abs(vals)) + 1e-12:
        return False, None
    return True, float(np.mean(vals))


def _canon(w, c):
    k = int(np.argmax(np.abs(w)))
    return (w, c) if w[k] > 0 else (-w, -c)


def _same_plane(w, c, lines, tol_w=1e-4, tol_c=1e-3):
    w, c = _canon(w, c)
    for ln in lines:
        w2, c2 = _canon(ln[1], ln[2])
        if float(w @ w2) > 1 - tol_w and abs(c - c2) < tol_c:
            return True
    return False


def detect_2d(oracle, budget, rng, m=80, log=None):
    """Lines in [0,1]^2 from two horizontal and two vertical probes."""
    bases = [rng.uniform(0.15, 0.85, 2), rng.uniform(0.15, 0.85, 2)]
    if abs(bases[0][0] - bases[1][0]) < 0.2:
        bases[1][0] = (bases[0][0] + 0.5) % 1.0 * 0.7 + 0.15
    if abs(bases[0][1] - bases[1][1]) < 0.2:
        bases[1][1] = (bases[0][1] + 0.5) % 1.0 * 0.7 + 0.15
    cr = []  # (probe, axis, point, kind, amp_along_axis)
    for pi, b in enumerate(bases):
        for i in range(2):
            found, _ = _probe_line(oracle, b, i, m)
            for kind, sk, amp in found:
                p = b.copy()
                p[i] = sk
                cr.append((pi * 2 + i, i, p, kind, amp))
            if pi == 0 and i == 1 and not cr:
                break  # nothing on the first pair of probes: treat as smooth
        if pi == 0 and not cr:
            break
    splits = {0: [], 1: []}
    lines = []
    used = [False] * len(cr)
    cands = []
    for a in range(len(cr)):
        for bidx in range(a + 1, len(cr)):
            A, B = cr[a], cr[bidx]
            if A[0] == B[0] or A[3] != B[3]:
                continue
            if A[1] == B[1]:
                if abs(A[2][A[1]] - B[2][B[1]]) < 3e-4:
                    cands.append((0.0, a, bidx, 'axis'))
                    continue
                rel = abs(A[4] - B[4]) / (abs(A[4]) + 1e-300)
                if rel < (2e-3 if A[3] == 'step' else 0.2):
                    cands.append((rel, a, bidx, 'pair'))
            else:
                if A[3] == 'step':
                    rel = abs(abs(A[4]) - abs(B[4])) / (abs(A[4]) + 1e-300)
                    if rel < 2e-3:
                        cands.append((rel, a, bidx, 'pair'))
                else:
                    dvec = B[2] - A[2]
                    wv = np.array([-dvec[1], dvec[0]])
                    if np.linalg.norm(wv) < 1e-9:
                        continue
                    ratio_geo = abs(wv[A[1]]) / (abs(wv[B[1]]) + 1e-300)
                    ratio_amp = abs(A[4]) / (abs(B[4]) + 1e-300)
                    rel = abs(math.log(max(ratio_geo, 1e-300) / max(ratio_amp, 1e-300)))
                    if rel < 0.25:
                        cands.append((rel, a, bidx, 'pair'))
    cands.sort(key=lambda z: z[0])
    for rel, a, bidx, typ in cands:
        if used[a] or used[bidx] or oracle.left() < RESERVE["n"]:
            continue
        A, B = cr[a], cr[bidx]
        if typ == 'axis':
            splits[A[1]].append(float(A[2][A[1]]))
            used[a] = used[bidx] = True
            continue
        dvec = B[2] - A[2]
        w = np.array([-dvec[1], dvec[0]])
        w /= np.linalg.norm(w)
        if abs(w[0]) < 2e-3 or abs(w[1]) < 2e-3:
            continue
        c = float(w @ A[2])
        if _same_plane(w, c, lines):
            used[a] = used[bidx] = True
            continue
        ia = A[1]
        if A[3] == 'step':
            amp_w = A[4] * math.copysign(1.0, w[ia])
        else:
            amp_w = A[4] / abs(w[ia])
        ok, amp = _verify_line(oracle, w, c, A[3], amp_w, rng)
        if ok:
            w2, c2 = _canon(w, c)
            if A[3] == 'step' and float(w2 @ w) < 0:
                amp = -amp  # step amplitude is the jump along +w
            lines.append((A[3], w2, c2, amp))
            used[a] = used[bidx] = True
    # remaining crossings seen on both parallel probes at the same place were handled; singles on one probe:
    # test axis alignment cheaply
    for k, A in enumerate(cr):
        if used[k] or oracle.left() < RESERVE["n"]:
            continue
        i = A[1]
        sk = float(A[2][i])
        q = rng.uniform(0.05, 0.95, 2)
        q[i] = sk
        if A[3] == 'step':
            J2 = _jump_at(oracle, q, i, eps=min(1e-7, 0.5 * sk, 0.5 * (1 - sk)))
            if J2 is not None and abs(J2) > 1e-4 * abs(A[4]) + 1e-12:
                splits[i].append(sk)
                used[k] = True
        else:
            r = _dslope_at(oracle, q, i)
            if r is not None and abs(r[0]) > 0.05 * abs(A[4]) and abs(r[0]) > 10 * r[2] * 1e-3 and r[1] < 0.3 * abs(r[0]) * 1e-3 + 1e-10:
                splits[i].append(sk)
                used[k] = True
    if lines:
        lines = complete_families(oracle, 2, lines, 80, rng, det_budget=int(0.10 * budget))
        uniq = []
        for ln in lines:
            if abs(ln[1][0]) < 2e-3 or abs(ln[1][1]) < 2e-3:
                continue
            if not _same_plane(ln[1], ln[2], uniq):
                uniq.append(ln)
        lines = uniq
    if log is not None:
        log['crossings2d'] = [(c_[0], c_[1], np.round(c_[2], 5), c_[3], round(c_[4], 4)) for c_ in cr]
        log['axis_feats'] = {i: [('split', sp, 0.0) for sp in v] for i, v in splits.items()}
        log['oblique'] = lines
    return splits, lines


def solve_2d(oracle, budget, seed, log=None, detect_on=True, state=None):
    rng = np.random.default_rng(seed)
    RESERVE["n"] = int(0.61 * budget)
    splits, oblique = {0: [], 1: []}, []
    if detect_on:
        try:
            splits, oblique = detect_2d(DeadlineOracle(oracle, DET_DEADLINE['t']), budget, rng, log=log)
        except Exception as exc:
            if log is not None:
                log['error'] = repr(exc)
    left = oracle.left()
    bx, by = sorted(set(splits[0])), sorted(set(splits[1]))
    n = int(math.isqrt(left))
    nx = ny = n
    if bx or by:
        nx = n + min(len(bx), 6) - min(len(by), 6) // 2
        nx = max(8, min(nx, left // 8))
        ny = max(8, left // nx)
    x, wx = composite_gl(bx, nx)
    y, wy = composite_gl(by, ny)
    while len(x) * len(y) > left:
        if len(x) >= len(y):
            nx -= 1
            x, wx = composite_gl(bx, nx)
        else:
            ny -= 1
            y, wy = composite_gl(by, ny)
    G = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    v = oracle(G).reshape(len(x), len(y))
    W = np.outer(wx, wy)
    est = float(np.sum(W * v))
    if state is not None:
        state['best'] = est
    corr = 0.0
    for kind, w, c, amp in oblique:
        z = G @ w - c
        phi = (z > 0) * 1.0 if kind == 'step' else np.maximum(z, 0.0)
        s_int, r_int = hyper.ridge_integrals(w, c)
        exact = s_int if kind == 'step' else r_int
        dc = amp * (float(np.sum(W.ravel() * phi)) - exact)
        if math.isfinite(dc):
            corr += dc
    if log is not None:
        log['gl'] = (len(x), len(y), est, corr)
    return est - corr
