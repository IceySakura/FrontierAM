"""Overdetermined checks for common smooth numerical error functions."""

import math
import numpy as np
from scipy.optimize import minimize_scalar, least_squares, brentq
from scipy.special import bernoulli, gammaln, zeta


def operator_series():
    result = []
    j = np.arange(41)
    sinhc = np.exp(-gammaln(2*j+2))
    result.append((2., 2., sinhc[1:]/sinhc[1], 12.))
    half = sinhc/4.**j
    for power in [2, 4]:
        coefficients = np.polynomial.polynomial.polypow(half, power)[:41]
        result.append((2., 2., coefficients[1:]/coefficients[1], 12.))
    b = bernoulli(80)
    even = np.arange(1, 41)
    trapezoid = b[2*even]*np.exp(-gammaln(2*even+1))
    midpoint = trapezoid*(2./4.**even-1.)
    simpson = trapezoid*(4./4.**even-1.)/3.
    result.append((2., 2., trapezoid/trapezoid[0], 12.))
    result.append((2., 2., midpoint/midpoint[0], 12.))
    result.append((4., 2., simpson[1:]/simpson[1], 12.))
    forward = np.exp(-gammaln(j+2))
    for power in [1, 2, 3, 4]:
        coefficients = np.polynomial.polynomial.polypow(forward, power)[:41]
        result.append((1., 1., coefficients[1:]/coefficients[1], 2.))
        extrapolated = coefficients*(2./2.**j-1.)
        result.append((2., 1., extrapolated[2:]/extrapolated[2], 2.))
    rectangle = b[1:]*np.exp(-gammaln(np.arange(1, 81)+1))
    result.append((1., 1., rectangle/rectangle[0], 2.))
    return result


OPERATORS = operator_series()


def one_parameter(x, y, noise, precision):
    verified = []
    for p, gap, coefficients, bound in OPERATORS:
        xq = x**gap
        xp = x**p
        derivative = np.polynomial.polynomial.polyder(coefficients)
        def fit(theta, refine=False):
            g = xp*np.polynomial.polynomial.polyval(theta*xq, coefficients)
            a = np.column_stack((np.ones(len(x)), g))
            c = np.linalg.lstsq(a, y, rcond=None)[0]
            residual = a@c-y
            if not refine:
                return float(np.dot(residual, residual))
            dg = c[1]*xp*xq*np.polynomial.polynomial.polyval(theta*xq, derivative)
            return c, residual, a, dg
        grid = np.linspace(-bound, bound, 17)
        values = np.array([fit(theta) for theta in grid])
        peaks = [i for i in range(1, len(grid)-1)
                 if values[i] <= min(values[i-1], values[i+1])]
        for i in sorted(peaks, key=lambda i: values[i])[:2]:
            opt = minimize_scalar(fit, bounds=(grid[i-1], grid[i+1]), method="bounded",
                                  options={"xatol": 1e-13, "maxiter": 60})
            theta = opt.x
            for _ in range(8):
                c, residual, a, dg = fit(theta, True)
                projected = dg-a@np.linalg.lstsq(a, dg, rcond=None)[0]
                denom = np.dot(projected, projected)
                if denom < 1e-28:
                    break
                step = float(np.dot(residual, projected)/denom)
                theta = float(np.clip(theta-step, -bound, bound))
                if abs(step) < 5e-13:
                    break
            c, residual, a, dg = fit(theta, True)
            tolerance = 12*noise+2e-15*max(1., abs(c[1]))
            if np.max(np.abs(residual)) > tolerance:
                continue
            jac = np.column_stack((a, dg))
            if np.linalg.cond(jac) > 1e12:
                continue
            width = noise*np.linalg.norm(np.linalg.pinv(jac)[0])
            if width > precision*1000:
                continue
            verified.append((c[0], width, float(np.dot(residual, residual))))
    return verified


def zeta_models(x, y, noise, precision):
    if len(x) != 5:
        return []
    verified = []
    for shift in [0., .5, 1.]:
        def kernel(parameters):
            exponent, logn = parameters
            n = math.exp(logn)
            g = zeta(exponent, n/x+shift)
            return g/g[-1]
        def derivatives(parameters):
            exponent, logn = parameters
            n = math.exp(logn)
            step = 1e-4
            ds = (-kernel([exponent+2*step, logn])+8*kernel([exponent+step, logn]) -
                  8*kernel([exponent-step, logn])+kernel([exponent-2*step, logn]))/(12*step)
            raw = zeta(exponent, n/x+shift)
            gradient = -exponent*n*zeta(exponent+1, n/x+shift)/x
            dn = gradient/raw[-1]-raw*gradient[-1]/raw[-1]**2
            return np.column_stack((ds, dn))
        def model(parameters, full=False):
            g = kernel(parameters)
            a = np.column_stack((np.ones(len(x)), g))
            c = np.linalg.lstsq(a, y, rcond=None)[0]
            residual = a@c-y
            return (c, residual, a) if full else residual
        def jacobian(parameters):
            c, residual, a = model(parameters, True)
            dg = derivatives(parameters)
            inverse = np.linalg.pinv(a)
            full = c[1]*dg
            return full-a@(inverse@full)-inverse[1, :, None]*(residual@dg)[None, :]
        for exponent in [1.5, 2.5, 4.5]:
            opt = least_squares(model, [exponent, math.log(12.)],
                                bounds=([1.10, math.log(1.)], [8., math.log(1000.)]),
                                jac=jacobian, ftol=1e-13, xtol=1e-13,
                                gtol=None, max_nfev=120)
            c, residual, a = model(opt.x, True)
            if np.max(np.abs(residual)) > 12*noise+3e-14:
                continue
            if opt.x[1] > math.log(900.):
                continue
            jac = np.column_stack((a, c[1]*derivatives(opt.x)))
            if np.linalg.cond(jac) > 1e12:
                continue
            width = noise*np.linalg.norm(np.linalg.pinv(jac)[0])
            if width <= precision*1000:
                verified.append((c[0], width, float(np.dot(residual, residual))))
    return verified


def ode_models(x, y, noise, precision):
    if len(x) != 5:
        return []
    differences = np.diff(y[:3])
    if differences[0]*differences[1] <= 0:
        return []
    ratio = differences[0]/differences[1]
    loga, logb = np.log(x[0]/x[1]), np.log(x[1]/x[2])
    def order_residual(p):
        return np.exp(p*logb)*np.expm1(p*loga)/np.expm1(p*logb)-ratio
    try:
        observed_order = brentq(order_residual, .05, 8.)
    except ValueError:
        return []
    verified = []
    for order in [1, 2, 4]:
        if abs(order-observed_order) > .8:
            continue
        tail_coefficients = np.exp(-gammaln(np.arange(order+2, order+42)))
        powers = order+np.arange(4)
        poly = np.column_stack((np.ones(len(x)), x[:, None]**powers))
        cpoly = np.linalg.lstsq(poly, y, rcond=None)[0]
        guessed = abs(cpoly[2]/cpoly[1])*(order+2)/(order+1) if cpoly[1] else .2
        guessed = float(np.clip(guessed, .01, .8))
        for sign in [-1., 1.]:
            upper_alpha = .9 if order == 1 and sign < 0 else 2.
            def kernel(parameters):
                alpha, total = sign*np.exp(parameters)
                v = alpha*x
                tail = v**(order+1)*np.polynomial.polynomial.polyval(v, tail_coefficients)
                w = -np.exp(-v)*tail
                j = np.arange(1, 21)
                small = w*np.polynomial.polynomial.polyval(w, (-1.)**(j+1)/j)
                remainder = np.where(np.abs(w) < .05, small, np.log1p(w))
                error = np.expm1(total*remainder/v)
                return error/error[-1]
            def derivatives(parameters):
                columns = []
                for j in range(2):
                    changed = np.array(parameters, dtype=complex)
                    changed[j] += 1e-20j
                    columns.append(np.imag(kernel(changed))/1e-20)
                return np.column_stack(columns)
            def model(parameters, full=False):
                g = kernel(parameters)
                a = np.column_stack((np.ones(len(x)), g))
                c = np.linalg.lstsq(a, y, rcond=None)[0]
                residual = a@c-y
                return (c, residual, a) if full else residual
            def jacobian(parameters):
                c, residual, a = model(parameters, True)
                dg = derivatives(parameters)
                inverse = np.linalg.pinv(a)
                full = c[1]*dg
                return full-a@(inverse@full)-inverse[1, :, None]*(residual@dg)[None, :]
            starts = [(guessed, .5), (guessed, 3.), (.2, 1.)]
            for alpha, total in starts:
                try:
                    opt = least_squares(model, np.log([min(alpha, upper_alpha*.9), total]),
                                        jac=jacobian,
                                        bounds=(np.log([1e-4, .01]), np.log([upper_alpha, 8.])),
                                        ftol=1e-13, xtol=1e-13, gtol=None, max_nfev=120)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                c, residual, a = model(opt.x, True)
                if np.max(np.abs(residual)) > 12*noise+3e-14:
                    continue
                if np.exp(opt.x[1]-opt.x[0]) < 1.:
                    continue
                jac = np.column_stack((a, c[1]*derivatives(opt.x)))
                if np.linalg.cond(jac) > 1e12:
                    continue
                width = noise*np.linalg.norm(np.linalg.pinv(jac)[0])
                if width <= precision*1000:
                    verified.append((c[0], width, float(np.dot(residual, residual))))
    return verified


def verified(x, y, noise, precision):
    candidates = one_parameter(x, y, noise, precision)
    candidates.extend(zeta_models(x, y, noise, precision))
    candidates.extend(ode_models(x, y, noise, precision))
    if not candidates:
        return None
    candidates.sort(key=lambda row: row[2]/max(noise**2, 1e-30)+
                    math.log1p(row[1]/precision))
    value, width, residual = candidates[0]
    for other, uncertainty, _ in candidates:
        if abs(other-value) > max(precision*1000, 30*(width+uncertainty)):
            return None
    return float(value)
