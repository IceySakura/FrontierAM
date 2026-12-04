import math
from decimal import Decimal, localcontext

import numpy as np
from scipy.interpolate import BSpline, PPoly


def positive_power_mean(direction, offset, power):
    with localcontext() as ctx:
        ctx.prec = 160
        weights = [Decimal(float(abs(v))) for v in direction if abs(v) > 1e-17]
        d = len(weights)
        start = Decimal(float(offset))-sum(weights)/2
        points = [(start, (-1)**d)]
        for w in weights:
            points += [(v+w, -s) for v, s in points]
        total = sum(Decimal(sign)*max(v, 0)**(d+power) for v, sign in points)
        denom = Decimal(math.factorial(d+power))
        for w in weights:
            denom *= w
        return total*math.factorial(power)/denom


def cubic_profile_integral(direction, knots, coefficients):
    weights = np.asarray(direction)/np.abs(direction).sum()
    pp = PPoly.from_spline(BSpline(knots, coefficients, 3))
    valid = np.flatnonzero(np.diff(pp.x) > 0)
    first = int(valid[0])
    base = pp.c[:, first][::-1]
    with localcontext() as ctx:
        ctx.prec = 160
        total = sum(Decimal(float(c))*positive_power_mean(weights, .5, p)
                    for p, c in enumerate(base))
        previous = pp.c[0, first]
        for idx in valid[1:]:
            if pp.x[idx] >= 1:
                break
            change = pp.c[0, idx]-previous
            total += Decimal(float(change))*positive_power_mean(
                weights, .5-float(pp.x[idx]), 3)
            previous = pp.c[0, idx]
        return float(total)


def cubic_basis_means(direction, knots):
    weights = np.asarray(direction)/np.abs(direction).sum()
    nbasis = len(knots)-4
    spline = BSpline(knots, np.eye(nbasis), 3)
    breaks = np.unique(knots)
    mids = (breaks[1:]+breaks[:-1])/2
    third = spline.derivative(3)(mids)
    base = [spline.derivative(p)(0.)/math.factorial(p) for p in range(4)]
    moments = [positive_power_mean(weights, .5, p) for p in range(4)]
    interior = breaks[1:-1]
    tails = [positive_power_mean(weights, .5-float(t), 3) for t in interior]
    changes = np.diff(third, axis=0)/6
    values = []
    with localcontext() as ctx:
        ctx.prec = 160
        for j in range(nbasis):
            value = sum(Decimal(float(base[p][j]))*moments[p] for p in range(4))
            value += sum(Decimal(float(change[j]))*tail for change, tail in zip(changes, tails))
            values.append(float(value))
    return np.array(values)
