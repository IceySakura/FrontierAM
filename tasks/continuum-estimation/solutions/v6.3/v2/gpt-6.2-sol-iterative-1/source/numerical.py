"""Error profiles suggested by numerical methods and convergent sums."""

import math
from fractions import Fraction

import numpy as np
from scipy.special import zeta

import quadrature
import dynamics


def subdivisions(x):
    """Smallest integer subdivision counts compatible with a reciprocal grid."""
    ratios = x[0] / x
    r = [Fraction(float(z)).limit_denominator(4096) for z in ratios]
    q = math.lcm(*(v.denominator for v in r))
    if q > 8192:
        return None
    n = np.array([v.numerator*(q//v.denominator) for v in r], dtype=float)
    if min(n) < 1. or not np.allclose(n/q, ratios, atol=0., rtol=2.4e-13):
        return None
    return n


def grid_from_edges(edges, density):
    p = (edges[:-1] + edges[1:]) * .5
    return p, np.diff(edges)*density(p), edges


def error_series(n, p, a):
    e = zeta(1. + p[..., None], n + a[..., None])
    return e / np.maximum(abs(e[..., -1:]), 1e-280)


def add_series(obs, grid, n, mass):
    if mass <= 0:
        return
    ratio = 1./n[-1]
    shifts = ([.5, 1., 1.5, 2.5], [.12, .54, .24, .1])
    tiny = 0.012*ratio
    dec = ([1e-10, 2e-8, 2e-6, .018*ratio, .10*ratio, .42*ratio, 1.2*ratio],
           [.11, .09, .10, .15, .20, .20, .15])
    k = np.arange(4., dtype=float)

    def basic(p, a, q):
        lead = error_series(n, p, a)
        tail = error_series(n, p[:, None]+1.+k, a[:, None])
        amp = q[:, None, None] * (.6 * ratio) ** k[None, :, None]
        return np.concatenate((lead[:, None, :], amp * tail), axis=1)

    obs.family("series-pure", mass*.42, grid, (shifts, dec), basic)
    gaps = ([.4, .7, 1., 1.5, 2.2, 3.1], [.07, .12, .26, .23, .23, .09])
    decay = ([.024, .085, .28, .65, 1.3], [.19, .25, .29, .19, .08])

    def mixed(p, gap, q):
        a = np.full_like(p, 1.)
        lead = error_series(n, p, a)
        extra = error_series(n, p+gap, a)
        last = obs.pow(p[:, None]+gap[:, None]+.8+k)
        # Account for small uncertainty in the shift as well as in the
        # functional form of the summand.
        c = np.stack((lead, q[:, None]*extra,
                      (tiny + .17*ratio)*error_series(n, p+1., a)), axis=1)
        return np.concatenate((c, q[:, None, None] * (.22 * q[:, None, None]) *
                               .35 ** k[None, :, None] * last), axis=1)

    obs.family("series-mixed", mass*.34, grid, (gaps, decay), mixed)

    def logarithmic(p, q):
        a = np.full_like(p, 1.)
        lead = error_series(n, p, a)
        h = 4e-4
        deriv = ((8*(error_series(n,p+h,a)-error_series(n,p-h,a)) -
                  (error_series(n,p+2*h,a)-error_series(n,p-2*h,a)))/(12*h))
        tail = q[:, None, None] * obs.pow(p[:, None]+1.+k) * .29**k[None, :, None]
        return np.concatenate((lead[:, None, :], (.55*deriv)[:, None, :], tail), axis=1)

    obs.family("series-log", mass*.24, grid,
               (([2e-7, .025*ratio, .28*ratio, .023, .084, .23],
                 [.08, .13, .20, .25, .22, .12]),), logarithmic)


def profile_norm(e, fallback):
    denom = np.max(abs(e), axis=-1, keepdims=True)
    return np.where(denom > 1e-250, e / np.maximum(denom, 1e-250), fallback)


def rk_error(lam, n, p, method):
    z = lam[:, None]/n
    sums = np.ones_like(z)
    term = np.ones_like(z)
    for j in range(1, 5):
        term *= z/j
        sums += (p >= j)[:, None]*term
    # The discarded exponential tail avoids a subtraction of two
    # nearly equal numbers, even at the highest orders and finest levels.
    term = z**(p[:, None]+1)/np.array([2., 6., 24., 120.])[p-1, None]
    tail = term.copy()
    for j in range(2, 23):
        term *= z/(p[:, None]+j)
        tail += term
    corr = -tail*np.exp(-z)
    lg = np.log1p(np.maximum(-.999999999999999, corr))
    masked = sums < 0
    rel = np.where(masked, np.log(np.maximum(abs(sums), 1e-300)) - z, lg)
    yn = np.expm1(np.minimum(600. / n, rel)*n)
    # Negative stability factors are only meaningful for integer counts.
    yn = np.where(masked & ((n.astype(int) % 2) > 0), -2. - yn, yn)
    if np.any(method > 0):
        zz = np.clip(z, -.99, .99)
        ii = -np.log1p(-zz)-zz
        jj = np.log1p(zz*.5)-np.log1p(-zz*.5)-zz
        yn = np.where((method == 1)[:, None], np.expm1(n*ii), yn)
        yn = np.where((method == 2)[:, None], np.expm1(n*jj), yn)
    return yn


def add_ode(obs, n, mass):
    if mass <= 0:
        return
    ratio = 1./n[-1]
    # lambda is the dimensionless exponential growth rate over the integration
    # interval. Keep the coarse step sizes in the smoothly convergent regime.
    low = -min(14., 1.85*n[-1])
    high = min(8., 1.5*n[-1])

    def density(theta):
        return np.exp(-.5*((theta+.78)/3.3)**2)

    levels = grid_from_edges(np.linspace(low, high, 171), density)
    types = ([1, 2, 3, 4, 5, 6], [.23, .24, .065, .345, .075, .045])
    mult = ([1., 2., 3.], [.77, .16, .07])
    decay = ([3e-8, 3e-6, 3e-4, .026, .14, .42], [.052, .065, .09, .22, .33, .243])
    k = np.arange(1., 6.)

    def model(theta, t, a, q):
        order = np.array([1, 2, 3, 4, 1, 2])[t - 1]
        method = np.maximum(0, t-4)
        nn = n[None, :] * a[:, None]
        width = np.maximum(2.3*ratio/a, .012)
        f = profile_norm(rk_error(theta, nn, order, method), obs.pow(order))
        ampl = np.minimum(.82, width + .22*q)
        tail = obs.pow(order[:, None]+k) * (q[:, None, None] * ampl[:, None, None] **
                                           (k[None, :, None]-1.))
        return np.concatenate((f[:, None, :], tail), axis=1)

    obs.family("ode", mass, levels, (types, mult, decay), model, density)


def even_profiles(t, typ, sign, p):
    # B_n/n!, for the Euler-Maclaurin series in an analytic mode,
    # with the leading factors of each rule divided out later.
    bern = np.array([1./12., -1./720., 1./30240., -1./1209600.,
                     1./47900160., -691./1307674368000., 1./74724249600.,
                     -3617./10670622842880000., 43867./5109094217170944000.,
                     -174611./802857662698291200000.])
    f = np.zeros_like(t)
    z2 = sign[:, None] * t*t
    zpow = np.ones_like(t)
    for k in range(1, 11):
        w = np.ones(len(t))
        w = np.where(typ == 1, 2.**(1-2*k)-1., w)
        w = np.where(typ == 2, (2.**(2-2*k)-1.)/3., w)
        w = np.where(typ == 3, (4.-2.**(2*k))/3., w)
        f += bern[k-1]*w[:, None]*zpow
        zpow *= np.where(2*k >= p, z2.T, 1.).T
    return f


def add_even(obs, grid_is_discrete, mass):
    if mass <= 0:
        return
    freq = ([.18, .38, .65, .98, 1.37, 1.84, 2.47, 3.18, 4.1],
            [.06, .10, .13, .15, .15, .15, .12, .095, .045])
    variant = ([0, 1, 2], [.44, .22, .34])
    option = ([-1., 1.], [.32, .68])
    dec = ([2e-6, .001, .012, .045, .16, .41], [.07, .08, .13, .26, .28, .18])
    f, m, sign, q = [a.ravel() for a in np.meshgrid(freq[0], variant[0], option[0], dec[0], indexing="ij")]
    ww = np.prod(np.meshgrid(freq[1], variant[1], option[1], dec[1], indexing="ij"), axis=0).ravel()
    ww /= ww.sum()
    p = np.where(m == 2, 4., 2.)
    if grid_is_discrete:
        shape = even_profiles(f[:, None]*obs.z, m, sign, p)
        lead = obs.pow(p) * shape
    else:
        z2 = sign[:, None]*(f[:, None]*obs.z)**2
        shape = np.zeros_like(z2)
        zpow = np.ones_like(z2)
        for k in range(1, 11):
            coeff = np.where(m == 2, (4.**(1-k)-1.)/3., 1.)/float(math.factorial(2*k+1))
            shape += coeff[:, None]*zpow
            zpow *= np.where(2*k >= p, z2.T, 1.).T
        lead = obs.pow(p) * shape
    lead = profile_norm(lead, obs.pow(p))
    k = np.arange(1., 6.)
    tail = obs.pow(p[:, None]+2*k) * q[:, None, None] * (.036+.36*q[:, None, None])**(k[None, :, None]-1)
    obs.add("even-profile", mass, ww, obs.fit(np.concatenate((lead[:, None, :], tail), axis=1)))


def add_models(obs, grid):
    n = subdivisions(obs.x)
    if n is not None:
        w = min(1., n[-1]/35.)
        add_series(obs, grid, n, .058+.24*w)
        add_ode(obs, n, .15-.054*w)
        add_even(obs, True, .099)
        quadrature.add_models(obs, grid, n, .185)
        dynamics.add_models(obs, n, .18)
    else:
        add_even(obs, False, .061)
