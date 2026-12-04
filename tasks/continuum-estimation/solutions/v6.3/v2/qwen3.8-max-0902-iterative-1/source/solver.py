"""solver.py -- continuum extrapolation of a sampled observable to x = 0.

The input is a handful of samples (x_i, y_i) of a quantity that depends on a
discretisation parameter x (mesh size, inverse resolution, ...) and that admits
an asymptotic expansion

    y(x) = L + c0 x^e0 + c1 x^e1 + ...        e0 < e1 < ... ,   x -> 0

The continuum limit is the intercept L = y(0).  Three difficulties shape the
design:

1. With only a few samples the leading exponent is *not* identifiable from an
   in-sample residual: a model with as many parameters as samples interpolates
   the data exactly for every exponent.  The exponent (and the number of
   correction terms) is therefore chosen by cross-validation that holds out the
   samples *closest to zero* -- those are the ones an extrapolation to x = 0 has
   to reproduce, so their prediction error is the honest proxy for the error on
   L itself.
2. Plain least squares is dominated by the large-x samples, where the correction
   term is biggest, while the information about L lives in the small-x samples.
   The fit is weighted by w_i = x_i^(-alpha p), i.e. least squares is applied to
   the *relative* size of the correction term.
3. No single model shape is right for every data set, so exponent spacings
   e_j = p + j and e_j = (j+1)p and several correction counts are tried and the
   cross-validation score arbitrates; the winner's neighbours are averaged in to
   damp the selection noise of the exponent grid.

Pure standard library (only `math`), IEEE double precision: the scored loss
saturates at a relative error of 1e-12 and double precision leaves room for it.
All loops honour a wall-clock deadline so the answer is always produced.
"""

import math
import time

WFLOOR = 1e-10          # floor for normalised weights (keeps fits conditioned)

# geometric-convergence rates r = exp(-k): k on a log grid covers r from ~0.98
# (very slow) down to ~1e-9 (converged to machine precision in a few terms)
EXP_GRID = [0.02 * (1.12 ** i) for i in range(56)]

DEF = dict(
    pmin=0.20,          # smallest leading exponent considered
    pmax=8.0,           # largest leading exponent considered
    coarse=0.05,        # coarse grid step
    fine=0.005,         # refinement step around the coarse optimum
    fine_span=0.12,     # +- window refined around each coarse optimum
    alpha=1.0,          # weight exponent, w_i = x_i^(-alpha*p)
    wfloor=1e-10,       # weights below wfloor*max are floored (conditioning)
    spacings=('add', 'mul', 'int', 'exp'),
    cv_filter=100.0,    # ignore families whose CV is this many times the best
    fam_top=0,          # if >0, only the this-many best families vote
    kmax=2,             # highest number of correction terms
    holdout=2,          # how many smallest-x samples to hold out for the CV
    average=6,          # average the L of the best this-many grid points
    reject=1e6,         # reject |L| above reject * max|y|
    span_mul=10.0,      # L must stay within span_mul * spread(y) of the data
    budget=None,        # wall-clock deadline (time.time() value) or None
)


# ------------------------------------------------------------ linear algebra
def solve_lstsq(A, b):
    """Least squares solve of A c = b via normal equations (A small, few rows).

    Returns the coefficient list or None if the system is singular/ill-formed.
    """
    n = len(A)
    m = len(A[0])
    if n < m:
        return None
    M = [[0.0] * (m + 1) for _ in range(m)]
    for i in range(m):
        Mi = M[i]
        for k in range(n):
            aik = A[k][i]
            if aik == 0.0:
                continue
            rowk = A[k]
            for j in range(i, m):
                Mi[j] += aik * rowk[j]
        Mi[m] = sum(A[k][i] * b[k] for k in range(n))
    for i in range(m):
        for j in range(i + 1, m):
            M[j][i] = M[i][j]
    for i in range(m):
        piv = -1
        best = 0.0
        for r in range(i, m):
            v = abs(M[r][i])
            if v > best:
                best = v
                piv = r
        if piv < 0 or best <= 1e-300:
            return None
        if piv != i:
            M[i], M[piv] = M[piv], M[i]
        pv = M[i][i]
        for r in range(i + 1, m):
            f = M[r][i] / pv
            if f == 0.0:
                continue
            Mr = M[r]
            Mi = M[i]
            for c in range(i, m + 1):
                Mr[c] -= f * Mi[c]
    sol = [0.0] * m
    for i in range(m - 1, -1, -1):
        s = M[i][m]
        Mi = M[i]
        for j in range(i + 1, m):
            s -= Mi[j] * sol[j]
        if Mi[i] == 0.0:
            return None
        sol[i] = s / Mi[i]
        if not math.isfinite(sol[i]):
            return None
    return sol


# ------------------------------------------------------------------- model ---
def exponents(p, K, spacing):
    if spacing == 'add':
        return [p + j for j in range(K + 1)]
    if spacing == 'int':
        return [float(j + 1) for j in range(K + 1)]
    return [p * (j + 1) for j in range(K + 1)]


def columns(xs, p, K, spacing):
    """The correction-term columns of the design matrix.

    'add'/'mul'/'int' give powers x^e; 'exp' gives r^j with r = exp(-p/x), the
    geometric convergence seen in continued fractions, fixed-point iterations
    and spectrally convergent schemes (x = 1/n makes r = e^{-p n}).
    """
    n = len(xs)
    cols = []
    if spacing == 'exp':
        base = []
        for xi in xs:
            if xi <= 0.0:
                return None
            try:
                v = math.exp(-p / xi)
            except (OverflowError, ValueError):
                return None
            base.append(v if math.isfinite(v) else 0.0)
        bmax = max(base) if base else 0.0
        if bmax <= 0.0 or bmax < 1e-100:
            return None            # every term underflows: nothing to fit
        cur = list(base)
        for _ in range(K + 1):
            cols.append(list(cur))
            cur = [c * b for c, b in zip(cur, base)]
        return cols
    ex = exponents(p, K, spacing)
    for e in ex:
        col = []
        for xi in xs:
            try:
                v = xi ** e
            except (OverflowError, ValueError):
                return None
            if not math.isfinite(v):
                return None
            col.append(v)
        cols.append(col)
    return cols


def design(xs, p, K, spacing):
    cols = columns(xs, p, K, spacing)
    if cols is None:
        return None
    m = len(cols)
    return [[1.0] + [cols[j][i] for j in range(m)] for i in range(len(xs))]


def scale_col(xs, p, K, spacing):
    """Magnitude of the leading correction term -- the natural weight scale."""
    if spacing == 'exp':
        out = []
        for xi in xs:
            if xi <= 0.0:
                return None
            try:
                v = math.exp(-p / xi)
            except (OverflowError, ValueError):
                return None
            out.append(v if math.isfinite(v) else 0.0)
        if not out or max(out) < 1e-100:
            return None
        return out
    return [xi ** p if xi > 0 else 0.0 for xi in xs]


def weights(scale, alpha):
    """1/scale^alpha, normalised to a maximum of 1 (keeps the fit conditioned).

    Weighting by the size of the correction term means least squares minimises
    its *relative* error, which is what the extrapolation to x = 0 depends on.
    """
    n = len(scale)
    if alpha == 0.0 or scale is None:
        return [1.0] * n
    w = []
    for v in scale:
        v = abs(v)
        if v <= 0.0:
            w.append(1e20)
        else:
            try:
                w.append(v ** (-alpha))
            except OverflowError:
                w.append(1e20)
    mx = max(w)
    if not math.isfinite(mx) or mx <= 0.0:
        return [1.0] * n
    return [max(v / mx, WFLOOR) if math.isfinite(v / mx) else 1.0 for v in w]


def fit(xs, ys, p, K, spacing, w):
    A = design(xs, p, K, spacing)
    if A is None:
        return None, None
    m = len(A[0])
    Aw = [[A[i][j] * w[i] for j in range(m)] for i in range(len(A))]
    yw = [ys[i] * w[i] for i in range(len(ys))]
    sol = solve_lstsq(Aw, yw)
    return sol, A


def cv_error(xs, ys, p, K, spacing, alpha, holdout):
    """Prediction error on the `holdout` smallest-x samples (rms, weighted)."""
    n = len(xs)
    npar = K + 2
    if npar > n - 1:
        return None
    k = min(holdout, n - npar)
    if k <= 0:
        return None
    sc = scale_col(xs, p, K, spacing)
    if sc is None:
        return None
    a = 0.0 if spacing == 'int' else alpha
    w_all = weights(sc, a)
    tot = 0.0
    for h in range(k):
        sub = [i for i in range(n) if i != h]
        sxs = [xs[i] for i in sub]
        sys_ = [ys[i] for i in sub]
        sw = [w_all[i] for i in sub]
        sol, _ = fit(sxs, sys_, p, K, spacing, sw)
        if sol is None:
            return None
        rowk = design([xs[h]], p, K, spacing)
        if rowk is None:
            return None
        pred = 0.0
        for j in range(len(sol)):
            pred += rowk[0][j] * sol[j]
        e = pred - ys[h]
        if not math.isfinite(e):
            return None
        tot += (e * w_all[h]) ** 2
    return math.sqrt(tot / k)


# --------------------------------------------------------------- estimator ---
def _scan(xs, ys, grid, o):
    """Evaluate every (spacing, K, p) on `grid`; return sorted candidates."""
    n = len(xs)
    yscale = max(abs(v) for v in ys) or 1.0
    lim = o['reject'] * yscale
    ymin, ymax = min(ys), max(ys)
    lo = ymin - o['span_mul'] * (ymax - ymin)
    hi = ymax + o['span_mul'] * (ymax - ymin)
    out = []
    deadline = o['budget']
    tick = 0
    for spacing in o['spacings']:
        for K in range(0, o['kmax'] + 1):
            if K + 2 > n - 1:
                continue
            if spacing == 'int':
                pset = [0.0]
            elif spacing == 'exp':
                pset = o.get('exp_grid') or EXP_GRID
            else:
                pset = grid
            for p in pset:
                tick += 1
                if deadline is not None and (tick & 63) == 0 and time.time() > deadline:
                    return out, True
                e = cv_error(xs, ys, p, K, spacing, o['alpha'], o['holdout'])
                if e is None or not math.isfinite(e) or e <= 0.0:
                    continue
                sc = scale_col(xs, p, K, spacing)
                if sc is None:
                    continue
                w = weights(sc, 0.0 if spacing == 'int' else o['alpha'])
                sol, _ = fit(xs, ys, p, K, spacing, w)
                if sol is None:
                    continue
                L = sol[0]
                if not math.isfinite(L) or abs(L) > lim:
                    continue
                if L < lo or L > hi:
                    # a degenerate fit (e.g. an underflowed basis) throws the
                    # intercept far outside anything the data supports
                    continue
                out.append((e, L, spacing, K, p))
    out.sort(key=lambda c: c[0])
    return out, False


def estimate(xs, ys, opt=None):
    """Estimate y(0) from samples with x > 0 sorted ascending.

    The exponent grid is scanned coarsely, refined around each model family's
    own optimum, and the family results are combined by their median: with a
    handful of samples no single model shape is trustworthy, but the families
    that describe the data agree, and the median rejects the ones that do not.

    Returns (L, info); (None, {...}) when nothing could be fitted.
    """
    o = dict(DEF)
    if opt:
        o.update(opt)
    n = len(xs)
    if n == 0:
        return None, {}
    if n == 1:
        return ys[0], {'model': 'single'}
    if n == 2:
        x0, y0, x1, y1 = xs[0], ys[0], xs[1], ys[1]
        if x1 == x0:
            return y0, {'model': 'dup'}
        return y0 - (y1 - y0) * x0 / (x1 - x0), {'model': 'linear'}

    t0 = time.time()
    grid = []
    p = o['pmin']
    while p <= o['pmax'] + 1e-12:
        grid.append(p)
        p += o['coarse']
    coarse, truncated = _scan(xs, ys, grid, o)
    if not coarse:
        return None, {'error': 'no candidate'}

    # ---- refine each model family around its own coarse optimum ------------
    per_family = {}
    for c in coarse:
        per_family.setdefault((c[2], c[3]), []).append(c)
    fine_pool = []
    if not truncated:
        seeds = set()
        for key, lst in per_family.items():
            seeds.add(round(lst[0][4] / o['fine']))
        fine_grid = set()
        for key, lst in per_family.items():
            if key[0] in ('int', 'exp'):
                continue
            p0 = lst[0][4]
            q = p0 - o['fine_span']
            while q <= p0 + o['fine_span'] + 1e-12:
                if o['pmin'] - 1e-12 <= q <= o['pmax'] + 1e-12:
                    fine_grid.add(round(q, 6))
                q += o['fine']
        if fine_grid:
            more, _ = _scan(xs, ys, sorted(fine_grid), o)
            for c in more:
                per_family.setdefault((c[2], c[3]), []).append(c)
    for key in per_family:
        per_family[key].sort(key=lambda c: c[0])

    # ---- one value per family: average over the best grid points -----------
    fam = []
    navg = max(1, o['average'])
    for key, lst in per_family.items():
        top = lst[:navg]
        L = sum(c[1] for c in top) / len(top)
        if math.isfinite(L):
            fam.append((lst[0][0], L, key, lst[0][4]))
    if not fam:
        return None, {'error': 'no family'}
    fam.sort(key=lambda f: f[0])
    # families that cannot predict their own near-limit samples are not voting
    keep = [f for f in fam if f[0] <= o['cv_filter'] * fam[0][0]]
    if not keep:
        keep = fam[:1]
    if o['fam_top'] and len(keep) > o['fam_top']:
        keep = keep[:o['fam_top']]
    vals = sorted(f[1] for f in keep)
    m = len(vals)
    L = vals[m // 2] if m % 2 else 0.5 * (vals[m // 2 - 1] + vals[m // 2])
    if not math.isfinite(L):
        L = fam[0][1]
    info = {'cv': fam[0][0], 'spacing': fam[0][2][0], 'K': fam[0][2][1],
            'p': fam[0][3], 'n_fam': len(fam), 'n_used': len(keep),
            't': time.time() - t0, 'truncated': truncated,
            'fam': [(f[2][0], f[2][1], round(f[3], 3), f[1]) for f in fam]}
    return L, info


def holdout_rmse(xs, ys, spacing, K, p, holdout=2):
    """Unweighted prediction error on the samples nearest the limit.

    Used to compare two *directions* of the limit on a common scale.
    """
    n = len(xs)
    npar = K + 2
    if npar > n - 1:
        return None
    k = min(holdout, n - npar)
    if k <= 0:
        return None
    w = [1.0] * n
    tot = 0.0
    for h in range(k):
        sub = [i for i in range(n) if i != h]
        sol, _ = fit([xs[i] for i in sub], [ys[i] for i in sub], p, K, spacing, w)
        if sol is None:
            return None
        row = design([xs[h]], p, K, spacing)
        if row is None:
            return None
        pred = 0.0
        for j in range(len(sol)):
            pred += row[0][j] * sol[j]
        e = pred - ys[h]
        if not math.isfinite(e):
            return None
        tot += e * e
    return math.sqrt(tot / k)


def estimate_direction(xs, ys, opt=None):
    """Estimate the limit in the direction the data actually supports.

    The samples may be indexed by a quantity that shrinks to zero (mesh size) or
    by one that grows without bound (number of sites, cutoff); the latter is the
    former in the variable u = 1/x.  Both are fitted and the one that predicts
    its own near-limit samples better wins, with a strong prior for x -> 0.
    """
    La, infoa = estimate(xs, ys, opt)
    if La is None:
        return None, infoa
    holdout = (opt or {}).get('holdout', DEF['holdout'])
    ca = holdout_rmse(xs, ys, infoa.get('spacing', 'add'), infoa.get('K', 0),
                      infoa.get('p', 1.0), holdout)
    # --- same thing in u = 1/x ------------------------------------------
    try:
        pairs = sorted((1.0 / v, w) for v, w in zip(xs, ys) if v > 0)
    except Exception:
        pairs = []
    if len(pairs) < 3:
        infoa['direction'] = 'zero'
        return La, infoa
    xu = [a for a, _ in pairs]
    yu = [b for _, b in pairs]
    Lb, infob = estimate(xu, yu, opt)
    if Lb is None:
        infoa['direction'] = 'zero'
        return La, infoa
    cb = holdout_rmse(xu, yu, infob.get('spacing', 'add'), infob.get('K', 0),
                      infob.get('p', 1.0), holdout)
    infoa['cv_zero'] = ca
    infoa['cv_inf'] = cb
    if ca is not None and cb is not None and cb * 10.0 < ca:
        infob['direction'] = 'infinity'
        infob['cv_zero'] = ca
        infob['cv_inf'] = cb
        return Lb, infob
    infoa['direction'] = 'zero'
    return La, infoa


def quick_estimate(xs, ys):
    """Cheap, always-available estimate: quadratic-in-x intercept, else y_min."""
    n = len(xs)
    if n == 0:
        return None
    if n == 1:
        return ys[0]
    for deg in (min(3, n - 1), min(2, n - 1), 1):
        if deg + 1 > n:
            continue
        A = [[xs[i] ** j for j in range(deg + 1)] for i in range(n)]
        sol = solve_lstsq(A, list(ys))
        if sol is not None and math.isfinite(sol[0]):
            scale = max(abs(v) for v in ys) or 1.0
            if abs(sol[0]) <= 1e6 * scale:
                return sol[0]
    i = min(range(n), key=lambda k: xs[k])
    return ys[i]


def prepare(xs, ys):
    """Normalise: finite, x > 0, sorted ascending, duplicate x removed."""
    pts = []
    for xi, yi in zip(xs, ys):
        try:
            xf = float(xi)
            yf = float(yi)
        except Exception:
            continue
        if not (math.isfinite(xf) and math.isfinite(yf)):
            continue
        if xf <= 0.0:
            continue
        pts.append((xf, yf))
    pts.sort(key=lambda t: t[0])
    out = []
    for xf, yf in pts:
        if out and abs(out[-1][0] - xf) <= 1e-14 * max(1.0, abs(xf)):
            out[-1] = (xf, 0.5 * (out[-1][1] + yf))
            continue
        out.append((xf, yf))
    return [p[0] for p in out], [p[1] for p in out]


def candidates(xs, ys, opt=None):
    """All (cv_error, L, spacing, K, p) candidates, sorted by cv error."""
    o = dict(DEF)
    if opt:
        o.update(opt)
    n = len(xs)
    if n < 3:
        return []
    grid = []
    p = o['pmin']
    while p <= o['pmax'] + 1e-12:
        grid.append(p)
        p += o['coarse']
    c, _ = _scan(xs, ys, grid, o)
    return c
