"""Euler-Maclaurin profiles for mesh quadrature at algebraic endpoints."""

import numpy as np
from scipy.special import zeta


BERNOULLI = np.array([
    1./12., -1./720., 1./30240., -1./1209600.,
    1./47900160., -691./1307674368000., 1./74724249600.,
    -3617./10670622842880000., 43867./5109094217170944000.,
    -174611./802857662698291200000.,
])


def rule_factor(typ, order):
    return np.where(typ == 1, np.exp2(1.-order)-1.,
                    np.where(typ == 2, (np.exp2(2.-order)-1.) / 3., 1.))


def mesh_errors(n, p, typ):
    """Error of composite quadrature for t**(p-1) on [0,1].

    typ: trapezoid (0), midpoint (1), Simpson (2), right rectangle (3).
    The endpoint values at zero are taken as zero for positive alpha.
    """
    h = 1. / n
    alpha = p - 1.
    lead = zeta(-alpha) * rule_factor(typ, p)
    out = lead[..., None] * h ** p[..., None]
    d = alpha.copy()
    for j, b in enumerate(BERNOULLI, 1):
        order = 2*j
        term = d * (b * rule_factor(typ, order))
        out += term[..., None] * h ** order
        d *= (alpha-(order-1)) * (alpha-order)
    out += .5 * h * (typ == 3)[..., None]
    for i in np.flatnonzero(n < 8.):
        k = int(n[i])
        u = np.arange(1, k+1) / k
        v = np.arange(1, 2*k+1) / (2*k)
        s = (u**alpha[..., None]).mean(axis=-1)
        t = s - .5/k
        m = (((np.arange(k)+.5)/k)**alpha[..., None]).mean(axis=-1)
        s2 = (v**alpha[..., None]).mean(axis=-1) - .25/k
        a = np.where(typ == 0, t, np.where(typ == 1, m, np.where(typ == 2, (4*s2-t)/3, s)))
        out[..., i] = a - 1./p
    # The above continuation at alpha=0 treats the value at zero as zero.
    # For candidates with exactly this exponent the standard rules use 1.
    out = np.where((alpha == 0.)[..., None], 0., out)
    return out


def add_models(obs, grid, n, mass):
    if mass <= 0:
        return
    p, w, _ = grid
    modes = ([0, 1, 2, 3], [.34, .27, .33, .06])
    mult = ([1., 2.], [.86, .14])
    coeff = ([1e-7, 1e-4, .023, .096, .26, .57, .93],
             [.053, .072, .125, .20, .24, .2, .11])

    def model(p, typ, multiple, a):
        # Some quadratures use twice the subdivision count implied by
        # the reciprocal grid (e.g., a panel with a midpoint).
        result = np.empty((len(p), 5, obs.n))
        pp = np.maximum(p, np.where(typ == 1, .02, 1.00001))
        for m in (1., 2.):
            j = multiple == m
            if np.any(j):
                result[j] = mesh_errors(n*m, pp[j, None]+np.arange(5.),
                                        typ[j, None])
        # A smooth endpoint factor can have several Taylor terms. Use their
        # absolute sizes here, because the leading quadrature error can
        # be accidentally small close to an integer singularity.
        norm = np.maximum(np.max(abs(result), axis=(1, 2), keepdims=True), 1e-24)
        model_basis = result / norm * a[:, None, None]**np.arange(5)[None, :, None]
        s = np.where(typ == 2, 4., np.where(typ == 3, 1., 2.))
        k = np.arange(4.)
        support = obs.pow(s[:, None]+2.*k)
        tweak = (.37*a[:, None, None])**(k[None, :, None]+1.)
        return np.concatenate((model_basis, support*tweak), axis=1)

    # All midpoint powers p>0 are integrable. Other rules below p=1 have
    # special endpoint conventions and belong to the generic models.
    mid = (modes[0][:1]+modes[0][2:], [.46, .46, .08])
    density_power = lambda p: np.exp(-.5*(np.log(p/1.6)/.79)**2)/p
    obs.family("quadrature", mass*.28, grid, (([1], [1]), mult, coeff), model)
    edges = np.r_[1.00002, np.linspace(1.017, 3.1, 116), np.linspace(3.13, 6.5, 61)]
    po = .5*(edges[:-1]+edges[1:])
    pri = (po, density_power(po)*np.diff(edges), edges)
    obs.family("quadrature", mass*.72, pri, (mid, mult, coeff), model)
