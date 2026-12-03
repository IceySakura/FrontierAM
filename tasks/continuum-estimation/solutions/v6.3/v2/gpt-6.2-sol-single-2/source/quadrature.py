"""Euler--Maclaurin shape priors for composite quadrature."""

import math

import numpy as np
from scipy.special import bernoulli, zeta
from scipy.stats import qmc

from sparse import lognormal
from structured import choice, logsample, spectral_order


DEGREES = np.r_[1, np.arange(2, 26, 2)]
BERN = bernoulli(int(DEGREES[-1]))[DEGREES].copy()
BERN[0] = .5
BN = BERN / np.array([float(math.factorial(int(k))) for k in DEGREES])


def riemann_at_one():
    # Compute derivatives of zeta(1-p) at p=1 by Euler--Maclaurin, in
    # extended precision. The logarithmic basis uses only this fixed point.
    n = np.longdouble(20.)
    lgn = np.log(n)
    lg = np.log(np.arange(1., n, dtype=np.longdouble))
    ans = np.array([-.5, np.sum(lg) - n*(lgn-1.)+.5*lgn,
                    np.sum(lg*lg)-n*(lgn*lgn-2*lgn+2)+.5*lgn*lgn],
                   dtype=np.longdouble)
    product = np.array([1., 0., 0.], dtype=np.longdouble)
    for j in range(1, int(DEGREES[-1])):
        a = j-1.
        f0, f1, f2 = product
        product[:] = a*f0, a*f1-f0, a*f2-2*f1
        if j % 2:
            k = j+1
            ans += (BN[k//2]*(n**(-j)) *
                    np.array([product[0], product[1]+lgn*product[0],
                              product[2]+2*lgn*product[1]+lgn*lgn*product[0]]))
    return ans.astype(float)


Z0 = riemann_at_one()


def bern_coeff(p, mode):
    """Coefficients for the regular endpoint; p is one plus the singularity."""
    q = p[..., None] - np.arange(1, int(DEGREES[-1]), dtype=float)
    c = np.concatenate([np.ones_like(p)[..., None], np.cumprod(q, axis=-1)[..., DEGREES[1:]-2]], axis=-1)
    q = DEGREES
    mode = np.asarray(mode)[..., None]
    w1 = np.where(mode == 0, (2.**(1.-q)-1.), 1.)
    w2 = np.where(mode == 3, (4.*2.**(-q)-1.)/3., 1.)
    trig = w1*w2*np.where((q == 1)&(mode >= 2), 0., 1.)
    return c*BN*trig


def sing_coeff(p, mode):
    v = zeta(1.-p)
    return v * np.where(mode == 0, np.exp2(1.-p)-1.,
                        np.where(mode == 3, (4.*np.exp2(-p)-1.)/3., 1.))


def match_quadrature(m, orders):
    u = np.exp(m.g)
    gm = m.g
    mode_options = [(0,.014), (1,.009), (2,.01), (3,.008)]
    for mode, mass in mode_options:
        def monomial(p, logr):
            r = np.exp(logr)
            am = bern_coeff(np.asarray(p), mode)
            e = sing_coeff(p, mode)*u**p + (am*r**(DEGREES-p)) @ u[None, :]**DEGREES[:, None]
            return e / max(1e-8, np.max(abs(e)))

        if m.d == 4 and mode in (0, 1, 2):
            lo = .17 if mode < 2 else 1.03
            observed = np.median([p for _,_,_,p in orders]) if orders else 1.1
            pgrid = np.geomspace(lo*1.05, 4.3, 19)
            pgrid = np.sort(np.r_[pgrid, np.clip(observed, lo+.002, 4.40)])
            m.multidim(monomial, [lo,-7.2], [4.5,-1.90],
                       [pgrid, [-6.4, -5.1, -3.9, -2.8, -2.08]],
                       lambda p,a: mass*lognormal(p,1.22,.71)
                       *math.exp(-.5*((a+3.90)/1.23)**2)/(1.23*math.sqrt(2.*math.pi)),
                       "exact_endpoint", gate=.002, max_seeds=4)
        for p0 in ([.5, .75, 1.5, 2.5] if mode < 2 else [1.5, 2.5, 3.5]):
            m.scalar(lambda a: monomial(p0, a), -7.4, -1.88,
                     lambda a: mass*.07*math.exp(-.5*((a+3.9)/1.16)**2), "exact_endpoint", nodes=17)

    # At p=1 the cutoff derivatives yield the exact logarithmic monomial
    # asymptotics for right and midpoint sums.
    for mode in (0, 1):
        zm = Z0.copy()
        if mode == 0:
            log2 = math.log(2.)
            zm[:] = (0., -log2*Z0[0], log2**2*Z0[0]-2*log2*Z0[1])
        c1 = np.zeros(len(DEGREES))
        c2 = np.zeros(len(DEGREES))
        val = np.array([1.,0.,0.])
        for i in range(1, int(DEGREES[-1])):
            f0,f1,f2 = val
            val[:] = (1.-i)*f0, (1.-i)*f1+f0, (1.-i)*f2+2*f1
            if (i % 2) == 1:
                c1[(i+1)//2], c2[(i+1)//2] = val[1:]
        scale = BN*(np.exp2(1.-DEGREES)-1. if mode == 0 else 1.)
        for j in (1, 2):
            def logarithm(a):
                r = np.exp(a)
                g = gm+a
                if j == 1:
                    sing = zm[1]+g*zm[0]
                    reg = c1*scale
                else:
                    sing = zm[2]+2*g*zm[1]+g*g*zm[0]
                    reg = c2*scale
                return u*sing + (reg*r**(DEGREES-1)) @ u[None, :]**DEGREES[:, None]

            m.scalar(logarithm, -7.6, -1.90,
                     lambda a: .0044*math.exp(-.5*((a+3.9)/1.27)**2),
                     "exact_endpoint_log", nodes=20)


def em_shape(post, standard, mass=.25):
    # A draw of the leading singularity changes both branches of the error.
    # Use its monomial correction plus small analytic remainders.
    seq = qmc.Sobol(7, scramble=True, seed=491).random_base2(15)
    for h in np.array_split(seq, 16):
        p = spectral_order(h[:, 0], .21, standard, lo=.14, hi=4.52)
        r = logsample(h[:, 1], .0013, .167, .023, 1.18)
        mode = choice(h[:, 2], [0,1,2,3], [.41,.17,.26,.16])
        active = (mode < 2) | (p > 1.)
        ps = p[:, None]+np.arange(5)
        rr = r[:, None]
        sq = logsample(h[:, 3], .10, 2.9, .63, .83)
        base = sing_coeff(ps, mode[:, None])
        qw = bern_coeff(ps, mode[:, None]) * r[:, None, None]**(DEGREES[None, None, :]-ps[:, :, None])
        f = post.powers(ps)*base[..., None]
        q = post.powers(np.broadcast_to(DEGREES, (len(h), len(DEGREES))))
        f += qw @ q
        f *= ((sq[:, None] * rr)**np.arange(5)/np.sqrt(1.+np.arange(5)))[..., None]
        b0 = logsample(h[:, 4], .03, 2.6, .35, 1.17)
        a = np.where(mode == 3, 4., np.where(mode == 1, 1., 2.))
        k = a[:, None]+2.*np.arange(7)
        k[mode==1, 1:] -= 1.
        w = b0[:, None]*r[:, None]**(k-p[:, None])
        wr = logsample(h[:, 5], .35, 2.9, 1.03, .68)
        w *= wr[:, None]**np.arange(7)
        f2 = post.powers(k)*w[..., None]
        # Treat the amplitude of the singularity and the regular part as
        # independent enough to cover mixtures of endpoint and smooth terms.
        forig = post.powers(ps[:, :2])*(r[:, None]**np.arange(2))[..., None]
        fc = forig * (h[:, 6] > .58)[:, None, None] * .10
        post.add(np.concatenate([f, f2, fc], axis=1)[active],
                 np.full(np.count_nonzero(active), mass/len(seq)), "em")
