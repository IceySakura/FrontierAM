"""Short expansions and correlated analytic corrections."""

import math

import numpy as np


def add_truncated(obs, grid, orders, half, continuous_mass=.1, fixed_mass=.18):
    # A short expansion can have a sizeable first correction and still have
    # essentially no higher terms. A single geometric-decay parameter does
    # not model that case well.
    remainder = ([5e-11, 6e-8, 1e-5, .0011, .014, .105],
                 [.062, .056, .078, .19, .31, .304])
    gaps = ([.45, .71, 1., 1.31, 1.62, 2., 2.7, 3.6, 5.],
            [.06, .10, .23, .11, .10, .21, .09, .06, .04])
    gains = ([.058, .26, .81, 1.8], [.12, .33, .37, .18])
    q0 = np.arange(4.)

    def single(p, d, eps):
        k = q0 + 1.
        base = obs.pow(p[:, None] + d[:, None] * k)
        q = np.maximum(.17, np.sqrt(eps))[:, None, None]
        return np.concatenate((obs.pow(p)[:, None, :],
                               base * eps[:, None, None] * q**q0[None, :, None]), axis=1)

    def pair(p, d, a, eps):
        k = q0 + 2.
        base = obs.pow(p[:, None] + d[:, None] * k)
        q = np.maximum(.21, np.sqrt(eps))[:, None, None]
        return np.concatenate((obs.pow(p)[:, None, :], (a[:, None] * obs.pow(p+d))[:, None, :],
                               base * (eps*(.15+.85*a))[:, None, None] * q**q0[None, :, None]), axis=1)

    def log_pair(p, d, a, eps):
        e = obs.pow(p)
        q = np.maximum(.23, np.sqrt(eps))[:, None, None]
        tail = obs.pow(p[:, None]+d[:, None]*(q0+1.))
        return np.concatenate((e[:, None, :], (a[:, None] * e * obs.lz)[:, None, :],
                               tail * (eps*(.25+.75*a))[:, None, None] * q**q0[None, :, None]), axis=1)

    def trio(p, d, a, eps):
        k = q0 + 3.
        base = obs.pow(p[:, None] + d[:, None] * k)
        q = np.maximum(.27, np.sqrt(eps))[:, None, None]
        start = obs.pow(p[:, None] + d[:, None]*np.arange(3.))
        start *= a[:, None, None]**np.array([0., 1., 1.7])[None, :, None]
        tail = base * (eps*(.08+a*a))[:, None, None] * q**q0[None, :, None]
        return np.concatenate((start, tail), axis=1)

    little = ([1., 2.], [.60, .40])
    eps_var = ([5e-9, 1e-6, 1e-4, .0021, .021, .12],
               [.065, .053, .091, .20, .31, .281])
    obs.family("short-int", fixed_mass*.28, orders, (little, remainder), single)
    obs.family("short-int", fixed_mass*.34, orders, (gaps, gains, remainder), pair)
    obs.family("short-int-log", fixed_mass*.11, orders, (little, gains, remainder), log_pair)
    if obs.n == 5:
        obs.family("short-int", fixed_mass*.27, orders, (little, gains, remainder), trio)
    obs.family("short-half", fixed_mass*.13, half, (little, remainder), single)
    obs.family("short-half", fixed_mass*.11, half, (gaps, gains, remainder), pair)
    obs.family("short-free", continuous_mass*.60, grid, (little, eps_var), single)
    if obs.n == 5:
        sd = ([.5, 1., 1.5, 2., 3., 4.], [.07, .33, .11, .31, .12, .06])
        obs.family("short-free", continuous_mass*.76, grid, (sd, gains, eps_var), pair)
        obs.family("short-free-log", continuous_mass*.31, grid, (little, gains, eps_var), log_pair)
    else:
        obs.family("short-free", continuous_mass*.32, grid, (gaps, gains, eps_var), pair)
        obs.family("short-free-log", continuous_mass*.20, grid, (little, gains, eps_var), log_pair)


def add_taylor(obs, orders, mass, is_discrete):
    stride = ([1., 2.], [.39, .61] if is_discrete else [.31, .69])
    tscale = ([.045, .11, .24, .43, .73, 1.13, 1.65, 2.29, 3.3, 4.65],
              [.043, .079, .13, .153, .175, .165, .13, .077, .036, .012])
    sig = ([0, 1, 2], [.56, .25, .19])
    k = np.arange(7., dtype=float)[None, :]

    def model(p, d, a, m):
        # Moment bounds of analytic errors, ranging from factorial decay
        # to geometric decay. The lower orders still vary independently.
        expo = p[:, None] + d[:, None]*k
        coeff = (a[:, None] ** (d[:, None]*k))
        shape = np.exp(np.vectorize(math.lgamma)(p[:, None]+2.) -
                       np.vectorize(math.lgamma)(expo+2.))
        shape **= np.array([1., .76, .52])[m, None]
        return obs.pow(expo)*(coeff*shape)[..., None]

    obs.family("taylor", mass, orders, (stride, tscale, sig), model)


def add_correlated(obs, orders, half, mass):
    edges = np.r_[np.linspace(-1.8, -.92, 31)[:-1], np.linspace(-.92, .95, 105)[:-1],
                  np.linspace(.95, 2.45, 61)]
    t = (edges[1:] + edges[:-1])*.5

    def density(theta):
        return 1. / (1.+(theta/.63)**2)

    grid = (t, np.diff(edges)*density(t), edges)
    typ = ([0, 1, 2, 3], [.40, .23, .225, .145])
    stride = ([1., 2.], [.57, .43])
    qamp = ([1e-7, .001, .016, .06, .19, .46], [.06, .08, .17, .29, .28, .12])
    k = np.arange(1., 6.)[None, :, None]
    for sched, mult in [(orders, .83), (half, .17)]:
        def model(t, p, d, typ, q):
            zz = obs.pow(d)
            a = t[:, None] * zz
            sinc = np.tanh(.6*t)[:, None] * zz
            alg = np.maximum(.09, 1. - sinc)
            u = np.where((typ < 2)[:, None], np.exp(a), alg**np.where(
                (typ == 2)[:, None], -1., -.5))
            u *= np.where((typ == 1)[:, None], 1.-.46*a, 1.)
            lead = obs.pow(p) * u / np.maximum(np.max(abs(u), axis=1, keepdims=True), 1e-20)
            # For a strong rational correction use the same regular
            # coordinate for the remaining coefficients.
            w = np.where((typ < 2)[:, None], zz, zz * alg[:, -1:] / alg)
            tail = (obs.pow(p)[:, None, :] * w[:, None, :]**k *
                    q[:, None, None] * (.1+.59*q[:, None, None])**(k-1))
            return np.concatenate((lead[:, None, :], tail), axis=1)

        obs.family("correlated", mass*mult, grid, (sched, stride, typ, qamp), model, density)


def add_moment_models(obs, mass):
    if mass <= 0:
        return
    order = ([1, 2, 3, 4, 6], [.23, .32, .06, .31, .08])
    step = ([1, 2], [.45, .55])
    center = ([-2.8, -1.5, -.72, -.27, .13, .52, 1.13, 2.17, 3.15],
              [.027, .082, .15, .18, .21, .16, .112, .053, .026])
    width = ([.065, .23, .57, 1.1, 2.0], [.075, .195, .32, .30, .11])
    geometry = ([0, 1, 2, 3], [.36, .30, .27, .07])
    tail = ([.0013, .019, .10], [.18, .48, .34])
    nodes = np.array([-2.3, -1.48, -.73, 0., .73, 1.48, 2.3])
    gw = np.exp(-.5*nodes*nodes)
    gw = np.sqrt(gw/gw.sum())

    def model(p, d, a, s, g, q):
        expo = np.clip(a[:, None] + s[:, None]*nodes, -6., 6.)
        u = obs.z[None, None, :] * expo[:, :, None]
        shape = np.ones_like(u)
        term = np.ones_like(u)
        v = np.where((g >= 2)[:, None, None], -u*u, u*u)
        v = np.where((d == 2)[:, None, None], v, u)
        extra = np.where(g == 1, 0., np.where(g == 3, 2., 1.))
        for j in range(1, 25):
            power = p + d*j + extra
            den = power * np.where(d == 2, power-1, 1.)
            term *= v / den[:, None, None]
            shape += term
        lead = obs.pow(p)
        k = np.arange(1., 5.)
        other = (obs.pow(p[:, None]+d[:, None]*k) * q[:, None, None] *
                 (.13+.44*q[:, None, None])**(k[None, :, None]-1.))
        cols = gw[None, :, None]*shape*lead[:, None, :]
        cols /= np.maximum(np.linalg.norm(cols[:, :, -1], axis=1), .12)[:, None, None]
        return np.concatenate((cols, other), axis=1)

    obs.family("moment", mass, order, (step, center, width, geometry, tail), model)


def add_mixed_orders(obs, grid, mass):
    known = ([1., 2., 3., 4., 6.], [.27, .37, .074, .255, .031])
    strength = ([.048, .16, .46, 1.02], [.11, .26, .40, .23])
    rem = ([1e-8, 3e-5, .002, .027, .14],
           [.047, .066, .175, .385, .327])
    variant = ([0, 1], [.81, .19])
    k = np.arange(4., dtype=float)

    def basis(p, q, a, r, v):
        lo = np.minimum(p, q)
        hi = np.maximum(p, q)
        f, g = obs.pow(p), obs.pow(q)
        f *= np.where((v == 1)[:, None], 1.-.69*obs.lz, 1.)
        zero = p <= q
        lead = np.where(zero[:, None], f, g)
        correction = a[:, None] * np.where(zero[:, None], g, f)
        low_term = r[:, None] * obs.pow(lo+1.)
        terms = obs.pow(hi[:, None]+1.+k) * (
            r[:, None, None] * (.14+.26*a[:, None, None])**k[None, :, None])
        return np.concatenate((lead[:, None, :], correction[:, None, :],
                               low_term[:, None, :], terms), axis=1)

    obs.family("mixed-order", mass, grid, (known, strength, rem, variant), basis)
