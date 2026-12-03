"""Correlated error models for convergent series and weak corrections."""

import math

import numpy as np
from scipy.stats import qmc

from quadrature import BN, DEGREES
from structured import choice, logsample, spectral_order


def sumtail(post, standard, mass=.24):
    """Asymptotic tails of inverse-power summands with unknown shift."""
    seq = qmc.Sobol(8, scramble=True, seed=673).random_base2(15)
    g = post.g
    u = np.exp(g)
    k = DEGREES[1:8]
    bn = BN[1:8]
    for a in np.array_split(seq, 16):
        p = spectral_order(a[:, 0], .20, standard, lo=.155, hi=7.85)
        r = logsample(a[:, 1], .0023, .27, .038, 1.23)
        shift = choice(a[:, 2], [.5, 1.], [.18, .82])
        shift = np.where(a[:, 3] < .54, shift, -.48+3.9*a[:, 4])
        lp = np.log1p((shift*r)[:, None]*u)
        g2 = g-lp
        v = r[:, None]*np.exp(g2)
        gap = choice(a[:, 5], [.50, .75, 1., 1.5, 2., 2.7], [.38, .30, 1.80, .68, 1.26, .37])
        j = np.arange(8)
        ps = p[:, None]+gap[:, None]*j[None, :]
        zk = np.cumprod(ps[:, :, None]+np.arange(1, k[-1], dtype=float), axis=-1)
        coef = (ps[:, :, None] * zk[:, :, k-2]) * bn
        terms = (v[:, None, :] ** k[None, :, None])
        fp = 1.+.5*ps[..., None]*v[:, None, :]+coef @ terms
        z = np.exp(ps[:, :, None]*g2[:, None, :]) * fp
        f = np.concatenate([z[:, :, 1:]-z[:, :, :1], -z[:, :, :1]], axis=-1)
        scale = logsample(a[:, 6], .018, 3.5, .48, 1.25)
        size = (scale*r)**.58
        s = np.where(a[:, 7] < .52, size, r*scale)
        f *= (s[:, None]**j*np.exp(-.031*j*j))[..., None]
        post.add(f, np.full(len(a), mass/len(seq)), "sumtail")


def slow(post, orders, mass=.012):
    # Also allow genuinely logarithmic (rather than log-corrected power)
    # convergence if the observed apparent power is very low.
    if orders and min(q for _, _, _, q in orders) > .85:
        return
    y = np.diff(post.y)
    if np.any(y > 4*post.noise) and np.any(y < -4*post.noise):
        return
    seq = qmc.Sobol(3, scramble=True, seed=302).random_base2(11)
    p = logsample(seq[:, 0], .22, 6.2, 1.28, .82)
    q = logsample(seq[:, 1], .047, 2.35, .44, .82)
    r = logsample(seq[:, 2], .021, .95, .30, .91)
    j = np.arange(10)
    lg = -np.log1p(-post.g*q[:, None])
    mg = (p[:, None]+j)[:, :, None]*lg[:, None, :]
    val = np.exp(mg[:, :, 1:]) * (-np.expm1(mg[:, :, :1]-mg[:, :, 1:]))
    f = np.concatenate([val, -np.exp(mg[:, :, :1])], axis=-1)
    f *= (r[:, None]**j*np.exp(-.042*j*j))[..., None]
    post.add(f, np.full(len(p), mass/len(p)), "slow")
