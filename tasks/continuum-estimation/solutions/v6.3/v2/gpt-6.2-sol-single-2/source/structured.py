"""Structured priors for endpoint errors and non-Taylor corrections."""

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import qmc


def choice(u, vals, weights):
    w = np.asarray(weights, dtype=float)
    cum = np.cumsum(w / w.sum())
    return np.asarray(vals)[np.minimum(np.searchsorted(cum, u), len(w)-1)]


def logsample(u, lo, hi, center, width):
    ll, hh = ndtr((np.log([lo, hi])-math.log(center))/width)
    return center*np.exp(width*ndtri(ll+(hh-ll)*u))


def spectral_order(u, pdis, standard, lo=.14, hi=9.):
    vals, w = standard
    ok = (vals >= lo) & (vals <= hi)
    p = logsample(np.minimum(u/(1.-pdis), 1.), lo, hi, 1.35, .87)
    if pdis:
        known = u >= (1.-pdis)
        p[known] = choice((u[known]-(1.-pdis))/pdis, vals[ok], w[ok])
    return p


def root_anchors(post):
    """Find useful centers for quadrature in a continuous leading order."""
    g = post.g
    n = post.n
    roots = []
    # Powers are encoded as a multiplier of p followed by a fixed offset.
    # Log degrees give repeated roots of the asymptotic exponent spectrum.
    a = (1., 0., 0)
    b = (1., 0., 1)
    c = (1., 0., 2)
    o = (1., 1., 0)
    e = (1., 2., 0)
    q = (0., 2., 0)
    r = (0., 4., 0)
    f = (0., 1., 0)
    fs = [(a, b), (a, o), (a, e), (a, q), (a, r), (a, f)]
    if n == 5:
        fs += [(a, b, c), (a, b, q), (a, b, r), (a, b, o), (a, b, e),
               (a, q, r), (a, f, q), (a, o, q), (a, o, r), (a, o, e),
               (a, e, q), (a, e, (1., 4., 0))]
    nodes = np.unique(np.r_[np.geomspace(.138, 8.75, 161), .5, 1., 1.5, 2., 2.5, 3., 4.])
    y = post.y[1:]
    wt = np.minimum(1e5, 1./np.sqrt(np.maximum(-np.expm1(g[0]-g[1:]), 1e-12)))
    yt = y*wt
    for spec in fs:
        if len(spec) == 2 and n == 5:
            use = (np.array([0, 1, 2]), np.array([0, 2, 3]), np.array([1, 2, 3]))
        else:
            use = (np.arange(n-1),)

        def fvec(p):
            vs = []
            for mult, base, l in spec:
                p0 = (p*mult+base)[:, None]
                x = np.exp(p0*g[1:])
                h = np.expm1(p0*(g[0]-g[1:]))
                if l:
                    vs.append(x*((g[1:]**l-g[0]**l)-g[0]**l*h)*wt)
                else:
                    vs.append(-x*h*wt)
            return np.stack(vs, axis=-1)

        mat = np.concatenate([fvec(nodes), np.broadcast_to(yt[:, None], (len(nodes), n-1, 1))], axis=2)
        for ix in use:
            vals = np.linalg.det(mat[:, ix, :])
            change = np.flatnonzero(np.signbit(vals[1:]) != np.signbit(vals[:-1]))

            def det(p):
                v = fvec(np.array([p]))[0, ix]
                return float(np.linalg.det(np.column_stack([v, yt[ix]])))

            for i in change:
                # Differences of powers vanish when their exponents coincide.
                try:
                    v = brentq(det, nodes[i], nodes[i+1], xtol=1e-13)
                except (ValueError, RuntimeError):
                    continue
                p0 = [v*m+s for m, s, l in spec if not l]
                if len(p0)>1 and np.min(np.diff(np.sort(p0))) < .00001:
                    continue
                if all(abs(v-w)>max(1e-9, 1e-7*v) for w in roots):
                    roots.append(v)
    return roots[:72]


def p_quadrature(roots, standard, discrete, center=1.45, sd=.86, hi=8.5, fine=True):
    lo = .135
    edges = np.r_[np.linspace(math.log(lo), math.log(hi), 118)]
    if roots:
        shifts = np.array([-1., 1.])[:, None] * np.array(
            [1.6e-7, 2e-6, 2e-5, 1.5e-4, .0012, .006, .029] if fine else [8e-5, .0009, .007, .035])
        close = (np.log(roots)[:, None, None]+shifts).ravel()
        edges = np.unique(np.r_[edges, close[(close > edges[0]) & (close < edges[-1])], np.log(roots)])
    delta = np.diff(edges)
    mid = edges[:-1] + delta*.5
    weight = delta*np.exp(-.5*((mid-math.log(center))/sd)**2)
    vals, w = standard
    active = (vals>=lo)&(vals<=hi)
    return np.r_[np.exp(mid), vals[active]], np.r_[weight*(1.-discrete)/weight.sum(),
                                                   w[active]*(discrete/w[active].sum())]


def endpoints(post, roots, standard, mass=.27, logmass=.16):
    # An endpoint contribution can have a noninteger exponent. Away from the
    # endpoint, the quadrature error has its own, usually even, power series.
    h = qmc.Sobol(5, scramble=True, seed=509).random_base2(7)
    gamma = logsample(h[:, 0], .025, 6.5, .63, 1.15)
    scale = logsample(h[:, 1], .00045, .67, .080, 1.36)
    q = choice(h[:, 2], [1., 2., 4.], [1.3, 5.6, 1.55])
    s = choice(h[:, 3], [0, 1, 2], [.37, .48, .15])
    b = logsample(h[:, 4], .025, .85, .225, .86)
    basej = np.arange(7)
    qj = np.tile(basej[None, :]*2., (len(q), 1))
    odd = q == 1.
    qj[odd, 1:] -= 1.
    shifted = np.arange(1, 7)
    shift = np.where(s == 2, 2., 1.)
    for logs, mw, dprior in [(0, mass, .24), (1, logmass*.65, .38), (2, logmass*.35, .50)]:
        ps, ws = p_quadrature(roots, standard, dprior, center=1.34, fine=(logs < 2))
        for l in range(0, len(ps), 24):
            p = np.repeat(ps[l:l+24], len(h))
            w = np.repeat(ws[l:l+24]*mw/len(h), len(h))
            ix = np.tile(np.arange(len(h)), len(p)//len(h))
            a = scale[ix]
            qr = q[ix, None]+qj[ix]
            sp = p[:, None]+shift[ix, None]*np.arange(7)
            sq = gamma[ix, None]*(a[:, None]**(qr-p[:, None]))*np.exp(-.010*(qr-q[ix, None])**2)
            ss = a[:, None]**(sp-p[:, None])
            ss[:, 1:] *= (s[ix] != 0)[:, None]
            fl = post.powers(np.concatenate([sp, qr], axis=1))
            blocks = [fl * np.concatenate([ss, sq], axis=1)[..., None]]
            for j in range(1, logs+1):
                bb = (b[ix] if j == 1 else .36*b[ix]**1.60)
                blocks.append(post.logpowers(sp[:, :4], j) * (ss[:, :4]*bb[:, None])[..., None])
            post.add(np.concatenate(blocks, axis=1), w, "endpoint_log" if logs else "endpoint")


def logarithmic(post, roots, standard, mass=.20):
    h = qmc.Sobol(5, scramble=True, seed=213).random_base2(7)
    gap = choice(h[:, 0], [.5, .75, 1., 1.5, 2., 2.55, 3.], [.6, .5, 2., 1., 1.5, .5, .4])
    r = logsample(h[:, 1], .00012, 1.36, .28, 1.55)
    b = logsample(h[:, 2], .012, 1.6, .28, 1.09)
    c = logsample(h[:, 3], .003, .82, .087, 1.14)
    mode = choice(h[:, 4], [1, 2, 3], [.23, .64, .13])
    ps, ws = p_quadrature(roots, standard, .47, center=1.73, fine=False)
    # Higher log coefficients need not be small relative to the first log
    # coefficient: shifts of the logarithm can cancel the latter.
    for l in range(0, len(ps), 24):
        p = np.repeat(ps[l:l+24], len(h))
        w = np.repeat(ws[l:l+24]*mass/len(h), len(h))
        ix = np.tile(np.arange(len(h)), len(p)//len(h))
        j = np.arange(11)
        exp = p[:, None]+gap[ix, None]*j
        std = r[ix, None]**j*np.exp(-.031*j*j)
        f = post.powers(exp)*std[..., None]
        f1 = post.logpowers(exp[:, :4], 1)*(std[:, :4]*b[ix, None])[..., None]
        cc = c[ix]*(mode[ix] >= 2)
        f2 = post.logpowers(exp[:, :2], 2)*(std[:, :2]*cc[:, None])[..., None]
        f3 = post.logpowers(exp[:, :1], 3)*(cc*b[ix]*(mode[ix] == 3)*.34)[:, None, None]
        post.add(np.concatenate([f, f1, f2, f3], axis=1), w, "log_flexible")


def scattered(post, standard, mass=.23):
    seq = qmc.Sobol(9, scramble=True, seed=931).random_base2(15)
    for h in np.array_split(seq, 16):
        p = spectral_order(h[:, 0], .39, standard)
        g1 = logsample(h[:, 1], .19, 4., 1.13, .67)
        g2 = logsample(h[:, 2], .20, 4.1, 1.17, .68)
        g3 = logsample(h[:, 3], .26, 3.8, 1.12, .70)
        j = np.arange(9)
        g = np.column_stack([np.zeros(len(h)), g1, g2, g3,
                             np.broadcast_to((.58+1.5*h[:, 4])[:, None], (len(h), len(j)-4))])
        corr = logsample(h[:, 5], .012, 1.56, .45, 1.04)
        tail = logsample(h[:, 6], .014, 1.45, .50, 1.05)
        # A smaller branch covers a smooth but pre-asymptotic coarsest level.
        extra = np.log(4.)+h[:, 7]*np.log(6.)
        q = np.column_stack([p[:, None]+np.cumsum(g, axis=1), p+np.exp(extra)])
        std = np.column_stack([np.ones(len(h)), corr[:, None]*(tail[:, None]**(j[1:]-1.))
                              *np.exp(-.037*(j[1:]-1.)**2), np.where(h[:, 8] > .79, .44*corr, 0.)])
        f = post.powers(q)*std[..., None]
        post.add(f, np.full(len(h), mass/len(seq)), "scattered")


def warped(post, standard, mass=.34):
    seq = qmc.Sobol(7, scramble=True, seed=847).random_base2(15)
    for h in np.array_split(seq, 16):
        p = spectral_order(h[:, 0], .64, standard)
        gap = choice(h[:, 1], [.5, .75, 1., 1.5, 2., 2.6, 3.], [.52, .33, 3.4, .48, 2.5, .3, .23])
        start = choice(h[:, 2], [0, 1, 2], [1.15, 1., 1.05])
        beta = (2.*h[:, 3]-1.)
        t = logsample(h[:, 4], .0023, 1.17, .23, 1.26)
        shape = choice(h[:, 5], [1., 1.85, .50, -1., 0.], [4.4, .82, .62, .38, 1.25])
        pole = beta * np.where(beta < 0, .84, 1.14)
        g = post.g[None, :]
        z = np.exp(gap[:, None]*g)
        rem = np.where(shape[:, None] != 0, -shape[:, None]*np.log1p(pole[:, None]*z),
                       1.75*beta[:, None]*z)
        j = np.arange(12)
        lp = (p[:, None]+gap[:, None]*j)[:, :, None]*g + (j>=start[:, None])[:, :, None]*rem[:, None, :]
        coef = np.exp(lp[:, :, 1:]) * (-np.expm1(np.clip(lp[:, :, :1]-lp[:, :, 1:], -754., 698.)))
        f = np.concatenate([coef, -np.exp(lp[:, :, :1])], axis=-1)
        # A smoother tail for some analytic shapes, geometric for the others.
        std = t[:, None]**j*np.exp(-(.022+.045*h[:, 6,None])*j*j)
        f *= std[..., None]
        post.add(f, np.full(len(h), mass/len(seq)), "warped")


def correlated(post, standard, mass=.24):
    # Real or complex analytic singularities correlate successive Taylor
    # coefficients. Entire trends can have still faster coefficient decay.
    seq = qmc.Sobol(8, scramble=True, seed=1801).random_base2(15)
    g = post.g[None, :]
    j = np.arange(13)
    lj = np.r_[0., np.cumsum(np.log(np.arange(1, len(j))))]
    for h in np.array_split(seq, 16):
        p = spectral_order(h[:, 0], .76, standard)
        gap = choice(h[:, 1], [.5, 1., 1.45, 2., 2.75], [.85, 5.8, .55, 4.2, .34])
        start = choice(h[:, 2], [0, 1, 2], [.32, .31, .37])
        decay = logsample(h[:, 3], .016, 1.12, .25, 1.23)
        pole = logsample(h[:, 4], .025, .92, .44, .91)
        angle = math.pi*h[:, 5]
        u = np.exp(gap[:, None]*g)
        a = pole[:, None]*u
        polar = -np.log((a-np.cos(angle)[:, None])**2+np.sin(angle)[:, None]**2)
        entire = (2.9*(h[:, 5]-.5))[:, None]*u+(2.*h[:, 4]-1.)[:, None]*(.64*u*u)
        mode = h[:, 6] >= .46
        rem = np.where(mode[:, None], entire, polar)
        lp = (p[:, None]+gap[:, None]*j)[:, :, None]*g + (j>=start[:, None])[:, :, None]*rem[:, None, :]
        df = np.exp(lp[:, :, 1:]) * (-np.expm1(lp[:, :, :1]-lp[:, :, 1:]))
        f = np.concatenate([df, -np.exp(lp[:, :, :1])], axis=-1)
        std = decay[:, None]**j*np.exp(-(np.where(mode, .42, .095)+.21*h[:, 7])[:, None]*lj-.015*j*j)
        post.add(f*std[..., None], np.full(len(h), mass/len(seq)), "correlated")


def add_structured(post, standard, *, extended=True):
    roots = root_anchors(post)
    logstandard = np.array([.25, 1/3, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 3., 3.5, 4., 5.])
    q = np.array([.17, .26, 1.3, .57, 5.8, .59, 3.6, .45, 5.4, .49, 2.2, 1.45, .48, 1.7, .37])
    logstd = (logstandard, q/q.sum())
    endpoints(post, roots, logstd)
    logarithmic(post, roots, logstd)
    if extended:
        scattered(post, standard)
        warped(post, standard)
        correlated(post, standard)
