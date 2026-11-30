"""Small value-driven models used as integration control variates."""

import math
import warnings

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial import cKDTree


def fourier_predict(x, parameters):
    return (parameters[0] + parameters[1] * np.cos(x @ parameters[3:])
            + parameters[2] * np.sin(x @ parameters[3:]))


def _complex_moment(w, power):
    if abs(w) < 1e-10:
        return complex(1 / (power + 1), 0)
    iw = complex(0, w)
    if power == 0:
        return (np.exp(1j * w) - 1) / iw
    first = np.exp(1j * w) / iw - (np.exp(1j * w) - 1) / iw ** 2
    if power == 1:
        return first
    return np.exp(1j * w) / iw - 2 * first / iw


def _modulated_features(x, w):
    n, d = x.shape
    projection = x @ w
    columns = [np.ones(n), x]
    integrals = [1.0]
    integrals.extend([0.5] * d)
    for harmonic in [1, 2, 3]:
        hw = harmonic * w
        sinc = np.ones(d)
        nonzero = np.abs(hw) > 1e-12
        sinc[nonzero] = 2 * np.sin(hw[nonzero] / 2) / hw[nonzero]
        common = float(np.prod(sinc))
        columns.extend([np.cos(harmonic * projection), np.sin(harmonic * projection)])
        integrals.extend([common * np.cos(np.sum(hw) / 2),
                          common * np.sin(np.sum(hw) / 2)])
    monomials = []
    for i in range(d):
        powers = np.zeros(d)
        powers[i] = 1
        monomials.append(powers)
    for i in range(d):
        for j in range(i, d):
            powers = np.zeros(d)
            powers[i] += 1
            powers[j] += 1
            monomials.append(powers)
    for powers in monomials:
        values = np.prod(x ** powers, axis=1)
        moments = [_complex_moment(w[j], int(powers[j])) for j in range(d)]
        product = complex(1)
        for moment in moments:
            product *= moment
        columns.extend([values * np.cos(projection), values * np.sin(projection)])
        integrals.extend([product.real, product.imag])
    return np.column_stack(columns), np.asarray(integrals)


def modulated_fourier_predict(x, model):
    features, _ = _modulated_features(x, model["parameters"][3:])
    return features @ model["coefficients"]


def _modulated_fit(x, y, parameters, simple_rmse):
    features, integrals = _modulated_features(x, parameters[3:])
    coef = np.linalg.solve(
        features.T @ features + 1e-6 * np.eye(features.shape[1]),
        features.T @ y)
    scale = max(float(np.std(y)), 1e-15)
    rmse = float(np.sqrt(np.mean((features @ coef - y) ** 2)) / scale)
    if rmse >= simple_rmse:
        return None
    return {
        "estimate": float(integrals @ coef),
        "relative_rmse": rmse,
        "parameters": parameters,
        "coefficients": coef,
        "modulated": True,
        "scale": scale,
    }


def line_fourier_fit(x, y, query, max_frequency=192.0, two_rate=False,
                     allow_rough=False):
    """Detect a Fourier ridge using coordinate-line probes."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = x.shape
    base = x[int(np.argmin(np.abs(y - np.median(y))))].copy()

    def line_frequency(count):
        coordinate = np.linspace(0.0, 1.0, count, endpoint=False)
        line = np.tile(base, (count, 1))
        line[:, j] = coordinate
        observed = query(line)
        centered = observed - np.mean(observed)
        scale = max(float(np.std(observed)), 1e-15)
        if scale < 1e-13:
            return 0.0, 0.0
        transformed = np.fft.rfft(centered, n=32768)
        power = np.abs(transformed) ** 2
        grid = 2 * np.pi * np.fft.rfftfreq(32768, d=1.0 / count)
        best_index = int(np.argmax(power))
        step = grid[1] - grid[0]

        def objective(w):
            amplitude = np.exp(-1j * coordinate * float(w)) @ centered
            return -float(abs(amplitude) ** 2) / scale ** 2

        refinement = minimize_scalar(
            objective,
            bounds=(max(0.0, grid[best_index] - 2 * step),
                    min(np.pi * count, grid[best_index] + 2 * step)),
            method="bounded", options={"xatol": 1e-12},
        )
        best_frequency = (float(refinement.x)
                          if -refinement.fun >= power[best_index] / scale ** 2
                          else float(grid[best_index]))
        design = np.column_stack([
            np.ones(count), np.cos(coordinate * best_frequency),
            np.sin(coordinate * best_frequency),
        ])
        coefficients = np.linalg.lstsq(design, observed, rcond=1e-10)[0]
        initial = np.r_[coefficients, best_frequency]

        def residual(p):
            return (p[0] + p[1] * np.cos(coordinate * p[3])
                    + p[2] * np.sin(coordinate * p[3]) - observed)

        fit = least_squares(
            residual, initial, bounds=(
                [-np.inf, -np.inf, -np.inf, 0.0],
                [np.inf, np.inf, np.inf, np.pi * count],
            ), x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12,
            max_nfev=100,
        )
        error = float(np.sqrt(np.mean(fit.fun ** 2)) / scale)
        return float(fit.x[3]), error

    def aliases(frequency, count):
        period = 2 * np.pi * count
        values = []
        for k in range(int(max_frequency / period) + 2):
            for value in (k * period + frequency, k * period - frequency):
                if 1e-10 < value <= max_frequency:
                    values.append(float(value))
        return values

    frequencies = []
    for j in range(d):
        first, first_error = line_frequency(64)
        if first_error > 1e-7 and not allow_rough:
            return None
        if not two_rate:
            frequencies.append(first)
            continue
        second, second_error = line_frequency(67)
        if second_error > 1e-7 and not allow_rough:
            return None
        if first == 0.0 and second == 0.0:
            frequencies.append(0.0)
            continue
        best = None
        for left in aliases(first, 64):
            for right in aliases(second, 67):
                difference = abs(left - right)
                if best is None or difference < best[0]:
                    best = (difference, (left + right) / 2)
        if best is None or best[0] > max(1e-3, 1e-5 * best[1]):
            return None
        frequencies.append(best[1])
    frequencies = np.asarray(frequencies)

    # A line determines only a frequency magnitude. Global cosine/sine
    # coefficients determine the relative signs.
    best = None
    for mask in range(1 << max(0, d - 1)):
        signs = np.ones(d)
        for j in range(1, d):
            if mask & (1 << (j - 1)):
                signs[j] = -1
        w = signs * frequencies
        design = np.column_stack([np.ones(n), np.cos(x @ w), np.sin(x @ w)])
        coefficients = np.linalg.lstsq(design, y, rcond=1e-10)[0]
        error = float(np.mean((design @ coefficients - y) ** 2))
        if best is None or error < best[0]:
            best = (error, np.r_[coefficients, w])
    initial = best[1]

    def residual(p):
        return fourier_predict(x, p) - y

    if best[0] < 0.1 * max(float(np.var(y)), 1e-30):
        fit = least_squares(
            residual, initial, bounds=(
                np.r_[[-np.inf, -np.inf, -np.inf], np.full(d, -max_frequency)],
                np.r_[[np.inf, np.inf, np.inf], np.full(d, max_frequency)],
            ), x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12,
            max_nfev=150,
        )
        p = fit.x
    else:
        p = initial
    w = p[3:]
    sinc = np.ones(d)
    nonzero = np.abs(w) > 1e-12
    sinc[nonzero] = 2 * np.sin(w[nonzero] / 2) / w[nonzero]
    common = np.prod(sinc)
    estimate = float(p[0] + p[1] * common * np.cos(np.sum(w) / 2)
                     + p[2] * common * np.sin(np.sum(w) / 2))
    scale = max(float(np.std(y)), 1e-15)
    simple = {
        "estimate": estimate,
        "relative_rmse": float(np.sqrt(np.mean(residual(p) ** 2)) / scale),
        "parameters": p,
        "scale": scale,
    }
    if allow_rough:
        modulated = _modulated_fit(x, y, p, simple["relative_rmse"])
        if modulated is not None:
            return modulated
    return simple


def ridge_integral(v, u):
    """Exact expectation of abs(v.X-u) for independent uniform X."""
    v = np.asarray(v, dtype=float)
    nonzero = np.flatnonzero(np.abs(v) > 1e-14)
    m = len(nonzero)
    if m == 0:
        return abs(float(u))
    b = np.abs(v[nonzero])
    lower = float(np.sum(np.minimum(v, 0)))
    volume = float(np.prod(b))
    threshold = float(u) - lower
    terms = []
    for mask in range(1 << m):
        subset = 0.0
        for j in range(m):
            if mask & (1 << j):
                subset += b[j]
        value = threshold - subset
        if value > 0:
            term = value ** (m + 1) / math.factorial(m + 1) / volume
            terms.append(-term if mask.bit_count() % 2 else term)
    moment = math.fsum(terms)
    mean = lower + float(np.sum(b)) / 2
    return float(mean - u + 2 * moment)


def gradient_candidates(x, y, max_candidates=18):
    n, d = x.shape
    neighbors = min(n - 1, max(2 * d + 2, 10))
    _, ind = cKDTree(x).query(x, k=neighbors + 1)
    gradients = []
    for i in range(n):
        dx = x[ind[i, 1:]] - x[i]
        dy = y[ind[i, 1:]] - y[i]
        gradient = np.linalg.lstsq(dx, dy, rcond=1e-8)[0]
        if np.all(np.isfinite(gradient)) and np.linalg.norm(gradient) > 1e-12:
            gradients.append(gradient)
    gradients = np.asarray(gradients)
    if len(gradients) <= d:
        return np.empty((0, d))
    _, vectors = np.linalg.eigh(gradients.T @ gradients)
    candidates = list(vectors[:, ::-1].T)
    clusters = min(8, max(2, len(gradients) // 8))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="One of the clusters is empty.*", category=UserWarning)
        centers, _ = kmeans2(gradients, clusters, minit="++", seed=123, iter=20)
    centers = centers[np.linalg.norm(centers, axis=1) > 1e-12]
    for i in range(len(centers)):
        for j in range(i):
            difference = centers[i] - centers[j]
            if np.linalg.norm(difference) > 1e-12:
                candidates.append(difference)
    unique = []
    for candidate in candidates:
        candidate = candidate / max(np.linalg.norm(candidate), 1e-15)
        if candidate[np.argmax(np.abs(candidate))] < 0:
            candidate = -candidate
        if all(abs(np.dot(candidate, old)) < 0.99995 for old in unique):
            unique.append(candidate)
        if len(unique) >= max_candidates:
            break
    return np.asarray(unique)


def _linear_fit(features, y, ridge=1e-10):
    scale = np.sqrt(np.mean(features * features, axis=0))
    scale[scale < 1e-12] = 1
    a = features / scale
    coef = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ y)
    coef /= scale
    error = float(np.mean((features @ coef - y) ** 2))
    return coef, error


def _direction_fit(x, y, direction):
    projection = x @ direction
    grid = np.quantile(projection, np.linspace(0.05, 0.95, 19))
    base = np.column_stack([np.ones(len(x)), x])

    def at(threshold):
        return _linear_fit(np.column_stack([base, np.abs(projection - threshold)]), y)

    best = None
    for threshold in grid:
        coef, error = at(threshold)
        if best is None or error < best[0]:
            best = (error, threshold, coef)
    result = minimize_scalar(
        lambda u: at(u)[1], bounds=(0.0, float(np.sum(np.abs(direction)))),
        method="bounded", options={"xatol": 1e-12},
    )
    if result.fun < best[0]:
        coef, error = at(result.x)
        best = (error, result.x, coef)
    return best


def _kink_residual(p, x, y, count):
    d = x.shape[1]
    prediction = p[0] + x @ p[1:1 + d]
    amplitudes = p[1 + d:1 + d + count]
    offset = 1 + d + count
    for j in range(count):
        raw = p[offset + j * (d + 1):offset + (j + 1) * (d + 1) - 1]
        direction = raw / max(np.linalg.norm(raw), 1e-15)
        threshold = p[offset + (j + 1) * (d + 1) - 1]
        prediction += amplitudes[j] * np.abs(x @ direction - threshold)
    return prediction - y


def _kink_jacobian(p, x, y, count):
    n, d = x.shape
    jacobian = np.zeros((n, 1 + d + count + count * (d + 1)))
    jacobian[:, 0] = 1
    jacobian[:, 1:1 + d] = x
    amplitudes = p[1 + d:1 + d + count]
    offset = 1 + d + count
    for j in range(count):
        raw = p[offset + j * (d + 1):offset + (j + 1) * (d + 1) - 1]
        norm = max(np.linalg.norm(raw), 1e-15)
        direction = raw / norm
        threshold_index = offset + (j + 1) * (d + 1) - 1
        threshold = p[threshold_index]
        projection = x @ direction
        absolute = np.abs(projection - threshold)
        sign = np.where(projection >= threshold, 1.0, -1.0)
        jacobian[:, 1 + d + j] = absolute
        derivative = (x - projection[:, None] * direction[None, :]) / norm
        start = offset + j * (d + 1)
        jacobian[:, start:start + d] = (
            amplitudes[j] * sign[:, None] * derivative)
        jacobian[:, threshold_index] = -amplitudes[j] * sign
    return jacobian


def _refine_kink(x, y, directions, thresholds):
    n, d = x.shape
    count = len(directions)
    features = [np.ones(n), x]
    for direction, threshold in zip(directions, thresholds):
        features.append(np.abs(x @ direction - threshold)[:, None])
    coefficients = _linear_fit(np.column_stack(features), y)[0]
    p = np.r_[coefficients[:1 + d], coefficients[1 + d:]]
    for direction, threshold in zip(directions, thresholds):
        p = np.r_[p, direction, threshold]
    ridge_lower = np.tile(np.r_[np.full(d, -2.0), -np.sum(np.abs(directions[0]))], count)
    ridge_upper = np.tile(np.r_[np.full(d, 2.0), np.sum(np.abs(directions[0]))], count)
    lower = np.r_[np.full(1 + d + count, -np.inf), ridge_lower]
    upper = np.r_[np.full(1 + d + count, np.inf), ridge_upper]
    fit = least_squares(
        _kink_residual, p, args=(x, y, count), bounds=(lower, upper),
        jac=_kink_jacobian, x_scale="jac", max_nfev=250,
        ftol=1e-12, xtol=1e-12, gtol=1e-12,
    )
    offset = 1 + d + count
    refined_directions = []
    refined_thresholds = []
    for j in range(count):
        raw = fit.x[offset + j * (d + 1):offset + (j + 1) * (d + 1) - 1]
        raw = raw / max(np.linalg.norm(raw), 1e-15)
        refined_directions.append(raw)
        refined_thresholds.append(fit.x[offset + (j + 1) * (d + 1) - 1])
    estimate = fit.x[0] + np.sum(fit.x[1:1 + d]) / 2
    for j in range(count):
        estimate += fit.x[1 + d + j] * ridge_integral(
            refined_directions[j], refined_thresholds[j])
    return {
        "estimate": float(estimate),
        "relative_rmse": float(np.sqrt(np.mean(fit.fun ** 2)) / max(np.std(y), 1e-15)),
        "directions": refined_directions,
        "thresholds": refined_thresholds,
        "parameters": fit.x,
    }


def kinked_predict(x, model):
    d = x.shape[1]
    p = model["parameters"]
    count = len(model["directions"])
    prediction = p[0] + x @ p[1:1 + d]
    for j, (direction, threshold) in enumerate(
            zip(model["directions"], model["thresholds"])):
        prediction += p[1 + d + j] * np.abs(x @ direction - threshold)
    return prediction


def kinked_fit(x, y, max_ridges=3):
    """Fit c+g.x+sum(a*abs(v.x-u)) by gradient-informed pursuit."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    linear_features = np.column_stack([np.ones(len(x)), x])
    linear_coefficients, linear_error = _linear_fit(linear_features, y)
    if linear_error < 1e-24 * max(float(np.var(y)), 1e-30):
        return {
            "estimate": float(linear_coefficients[0] + np.sum(linear_coefficients[1:]) / 2),
            "relative_rmse": float(np.sqrt(linear_error) / max(np.std(y), 1e-15)),
            "directions": [],
            "thresholds": [],
            "parameters": np.r_[linear_coefficients],
        }
    candidates = gradient_candidates(x, y)
    if not len(candidates):
        return None
    scored = []
    for direction in candidates:
        error, threshold, _ = _direction_fit(x, y, direction)
        scored.append((error, direction, threshold))
    scored.sort(key=lambda item: item[0])
    models = []
    for _, direction, threshold in scored[:4]:
        try:
            models.append(_refine_kink(x, y, [direction], [threshold]))
        except Exception:
            pass
    if not models:
        return None
    best = min(models, key=lambda model: model["relative_rmse"])
    if best["relative_rmse"] < 1e-10:
        return best
    for _ in range(2, max_ridges + 1):
        starts = []
        for direction in candidates[:10]:
            try:
                starts.append(_refine_kink(
                    x, y, best["directions"] + [direction],
                    best["thresholds"] + [float(np.median(x @ direction))]))
            except Exception:
                pass
        if not starts:
            break
        best = min(starts, key=lambda model: model["relative_rmse"])
        models.append(best)
        if best["relative_rmse"] < 1e-10:
            break
    return min(models, key=lambda model: model["relative_rmse"])
