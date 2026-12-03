"""Variable projection for two distinct unknown positive powers."""

import math
import numpy as np
from scipy.optimize import least_squares


def fit(x, y, noise, minimum):
    if len(x) != 5:
        return None
    lx = np.log(x)
    def evaluate(parameters):
        p, gap = parameters
        g = np.exp(lx[:, None]*np.array([p, p+gap]))
        a = np.column_stack((np.ones(len(x)), g))
        c, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
        if rank != 3:
            raise ValueError("degenerate powers")
        return c, a@c-y, a
    def residual(parameters):
        return evaluate(parameters)[1]
    def jacobian(parameters):
        c, r, a = evaluate(parameters)
        derivatives = a[:, 1:]*lx[:, None]
        full = np.column_stack((derivatives@c[1:], derivatives[:, 1]*c[2]))
        inverse = np.linalg.pinv(a)
        projected = full-a@(inverse@full)
        corrections = np.array([[0., 0.], [derivatives[:, 0]@r, 0.],
                                [derivatives[:, 1]@r, derivatives[:, 1]@r]])
        return projected-inverse.T@corrections
    starts = [(p, gap) for p in [.15, .7, 1.3, 2.5, 4.]
              for gap in [1., 2.5, .4, 5.]]
    for start in starts:
        try:
            result = least_squares(residual, start, jac=jacobian,
                                   bounds=([minimum, .08], [6., 8.]),
                                   ftol=1e-12, xtol=1e-12, gtol=None, max_nfev=100)
            c, r, a = evaluate(result.x)
            if np.max(np.abs(r)) > max(12*noise, 2e-13):
                continue
            if result.x[0] < minimum*1.001 or result.x[1] < .0801:
                continue
            p, gap = result.x
            derivatives = a[:, 1:]*lx[:, None]
            jac = np.column_stack((a, derivatives@c[1:], derivatives[:, 1]*c[2]))
            if np.linalg.cond(jac) > 1e12:
                continue
            return c, p, gap, jac
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
    return None


def components(x, y, noise, ratios, ratio_prior, minimum=.03, prior=.05):
    result = fit(x, y, noise, minimum)
    if result is None:
        return [], [], [], []
    c, p, gap, jac = result
    sign, determinant = np.linalg.slogdet(jac)
    if sign == 0:
        return [], [], [], []
    variance = np.column_stack((np.ones(len(ratios)), ratios**2))
    rss = np.maximum(1e-300, np.sum(c[None, 1:]**2/variance, axis=1))
    pnorm = (math.exp(-.16*minimum)-math.exp(-.16*6.))/.16
    gnorm = 2*(math.exp(-.08/2.)-math.exp(-8./2.))
    logprior = math.log(prior)-.16*p-math.log(pnorm)-gap/2.-math.log(gnorm)
    weights = (-determinant-.5*np.log(variance).sum(axis=1)-np.log(rss) +
               math.log(math.pi)+logprior+np.log(ratio_prior))
    width = noise*np.linalg.norm(np.linalg.inv(jac)[0])
    return ([float(c[0])]*len(ratios), [float(width)]*len(ratios), weights.tolist(),
            [("two-power", gap, p, r) for r in ratios])
