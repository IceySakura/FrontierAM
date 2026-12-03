"""Asymptotic models with logarithmic and localized higher-order terms."""

import numpy as np


def add_logs(obs, grid, orders, half, mass):
    gap = ([.52, .82, 1., 1.42, 2., 3.1], [.08, .105, .31, .12, .30, .085])
    loc = ([-.75, .22, .95, 2.4], [.09, .18, .385, .345])
    weight = ([.018, .071, .23, .61, 1.22], [.077, .185, .295, .29, .153])
    k = np.arange(4.)

    def higher(p, d, shift, a):
        e = obs.pow(p)
        f = obs.pow(p+d)
        qq = .012+.38*a
        tail = obs.pow(p[:, None]+d[:, None]+(k+1.)) * (
            (qq*a)[:, None, None] * qq[:, None, None]**k[None, :, None])
        g = f * (shift[:, None]-obs.lz) / (1.+abs(shift[:, None]))
        return np.concatenate((e[:, None, :], (a[:, None]*g)[:, None, :], tail), axis=1)

    obs.family("higher-log", mass*.62, grid, (gap, loc, weight), higher)
    obs.family("higher-log-int", mass*.30, orders, (gap, loc, weight), higher)
    obs.family("higher-log-half", mass*.08, half, (gap, loc, weight), higher)
    c = ([.48, 1.2, 2.85], [.20, .46, .34])
    e = ([-1.7, -.9, .64, 1.3, 2.], [.15, .17, .19, .28, .21])
    amp = ([.006, .038, .15, .46], [.08, .21, .36, .35])

    def factor(p, a, beta, q):
        lead = obs.pow(p)*np.exp(beta[:, None]*np.log1p(-obs.lz/a[:, None]))
        basis = obs.pow(p[:, None]+(k+1.))
        return np.concatenate((lead[:, None, :],
                               basis*q[:, None, None]**(k[None, :, None]+1.)), axis=1)

    obs.family("log-factor", mass*.45, grid, (c, e, amp), factor)
    obs.family("log-factor-int", mass*.16, orders, (c, e, amp), factor)


def add_coarse(obs, grid, orders, mass):
    ex = ([6., 13., min(45., max(9., -2.35/min(-1e-9, obs.lz[-2])))],
          [.49, .32, .19])
    hwt = ([.095, .36, 1.23], [.22, .44, .34])
    reg = ([.012, .061, .21, .49], [.086, .24, .42, .254])
    k = np.arange(5.)

    def model(p, j, a, q):
        usual = obs.pow(p[:, None]+k)*q[:, None, None]**k[None, :, None]
        high = obs.pow(np.stack((p+j, p+j+6.), axis=1))*a[:, None, None]
        return np.concatenate((usual, high), axis=1)

    obs.family("coarse-free", mass*.55, grid, (ex, hwt, reg), model)
    obs.family("coarse-int", mass*.45, orders, (ex, hwt, reg), model)
