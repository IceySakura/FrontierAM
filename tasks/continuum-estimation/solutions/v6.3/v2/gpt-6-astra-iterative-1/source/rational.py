"""Evidence and extrapolations for pole-free rational error expansions."""

import math
import numpy as np
from scipy.special import gammaln, logsumexp


def denominator_ok(b):
    points = [0., 1.]
    if len(b) == 2 and b[1] > 0:
        vertex = -b[0]/(2*b[1])
        if 0 < vertex < 1:
            points.append(vertex)
    return min(1+sum(c*v**(j+1) for j,c in enumerate(b)) for v in points) > .03


def fits(x, y, p, gap, count_denominator):
    n = len(x)
    ell = count_denominator
    k = n-1-ell
    u = x**gap
    numerator = x[:, None]**(p+gap*np.arange(k))
    denominator = u[:, None]**np.arange(1, ell+1)
    normalized = numerator/np.linalg.norm(numerator, axis=0)
    nodes = np.arange(ell+2, dtype=float)-1
    determinants = []
    for t in nodes:
        delta = y-t
        matrix = np.column_stack((normalized, delta[:, None]*denominator, delta))
        determinants.append(np.linalg.det(matrix))
    polynomial = np.linalg.solve(np.polynomial.polynomial.polyvander(nodes, ell+1),
                                 np.array(determinants))
    size = np.max(np.abs(polynomial))
    if not size > 0:
        return
    while len(polynomial) > 1 and abs(polynomial[-1]) < size*1e-12:
        polynomial = polynomial[:-1]
    roots = np.polynomial.polynomial.polyroots(polynomial)
    for root in roots:
        if abs(root.imag) > 1e-7*max(1., abs(root.real)):
            continue
        t = float(root.real)
        if not math.isfinite(t) or abs(t) > 1e5:
            continue
        delta = y-t
        a = np.column_stack((numerator, -delta[:, None]*denominator))
        coefficients, _, rank, singular = np.linalg.lstsq(a, delta, rcond=None)
        if rank != n-1 or singular[-1] < singular[0]*1e-12:
            continue
        c, b = coefficients[:k], coefficients[k:]
        if not denominator_ok(b):
            continue
        valid = True
        for _ in range(5):
            d = 1+denominator@b
            error = (numerator@c)/d
            residual = t+error-y
            jac = np.column_stack((np.ones(n), numerator/d[:, None],
                                   -error[:, None]*denominator/d[:, None]))
            if not np.all(np.isfinite(jac)):
                valid = False
                break
            try:
                step = np.linalg.solve(jac, residual)
            except np.linalg.LinAlgError:
                valid = False
                break
            t -= step[0]
            c -= step[1:k+1]
            b -= step[k+1:]
            if not denominator_ok(b):
                valid = False
                break
            if np.max(np.abs(step)) < 2e-13:
                break
        if not valid:
            continue
        d = 1+denominator@b
        error = numerator@c/d
        jac = np.column_stack((np.ones(n), numerator/d[:, None],
                               -error[:, None]*denominator/d[:, None]))
        if np.max(np.abs(t+error-y)) > 2e-9:
            continue
        sign, logdet = np.linalg.slogdet(jac)
        if sign == 0 or np.linalg.cond(jac) > 1e12:
            continue
        yield t, c, b, jac, logdet


def components(x, y, noise, orders, order_prior, ratios, ratio_prior, prior=.1):
    m = len(x)-1
    means, widths, logs, labels = [], [], [], []
    structures = [(1, 1.)] if len(x) == 4 else [(1, .7), (2, .3)]
    denominator_scales = np.array([.08, .2, .5, 1.])
    denominator_prior = np.array([.15, .3, .4, .15])
    for p, pw in zip(orders, order_prior):
        for gap, qw in [(1., .75), (2., .25)]:
            for ell, sw in structures:
                k = m-ell
                try:
                    candidates = list(fits(x, y, p, gap, ell))
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    continue
                for t, c, b, jac, logdet in candidates:
                    variance = ratios[:, None]**(2*np.arange(k)[None, :])
                    rss = np.maximum(1e-300, np.sum(c[None, :]**2/variance, axis=1))
                    bvar = denominator_scales[:, None]**(2*np.arange(1, ell+1)[None, :])
                    bloglike = (-.5*np.sum(b[None, :]**2/bvar+np.log(bvar), axis=1) -
                                .5*ell*math.log(2*math.pi))
                    bloglike = logsumexp(bloglike+np.log(denominator_prior))
                    ll = (-logdet-.5*np.log(variance).sum(axis=1)-.5*k*np.log(rss) +
                          gammaln(k/2)-gammaln(m/2)+.5*ell*math.log(math.pi) +
                          bloglike + math.log(prior*pw*qw*sw)+np.log(ratio_prior))
                    width = noise*np.linalg.norm(np.linalg.inv(jac)[0])
                    means.extend([t]*len(ratios))
                    widths.extend([width]*len(ratios))
                    logs.extend(ll)
                    labels.extend([("rational"+str(ell), gap, p, r) for r in ratios])
    return means, widths, logs, labels
