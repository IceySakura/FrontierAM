#!/usr/bin/env python3
"""Budgeted structure-adaptive cubature over the JSON-lines oracle."""

import json
import math
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import qmc

from adapter import run_pcubature
from models import (
    line_fourier_fit,
    fourier_predict,
    kinked_fit,
    kinked_predict,
)


class Oracle:
    def __init__(self, dimension, budget):
        self.dimension = dimension
        self.budget = budget
        self.used = 0

    def query(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.dimension:
            raise ValueError("invalid internal point shape")
        if len(points) > self.budget - self.used:
            raise ValueError("internal budget overflow")
        values = []
        for start in range(0, len(points), 512):
            chunk = points[start:start + 512]
            self.used += len(chunk)
            message = json.dumps({
                "type": "query", "points": chunk.tolist()
            }, allow_nan=False) + "\n"
            sys.stdout.write(message)
            sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                raise ValueError("oracle closed stdin")
            answer = json.loads(line)
            if answer.get("type") != "values":
                raise ValueError("invalid oracle response")
            got = np.asarray(answer.get("values", []), dtype=float)
            if got.shape != (len(chunk),) or not np.all(np.isfinite(got)):
                raise ValueError("invalid oracle values")
            values.extend(got.tolist())
        return np.asarray(values, dtype=float)


def conditional_peaks(oracle, points, values, budget):
    """Integrate a detected separable positive function coordinate by coordinate."""
    dimension = points.shape[1]
    remaining = budget - oracle.used
    nodes_count = min(512, remaining // dimension)
    if nodes_count < 16:
        raise ValueError("insufficient peak quadrature budget")
    nodes, weights = leggauss(nodes_count)
    nodes = (nodes + 1) / 2
    weights = weights / 2
    reference = points[int(np.argmax(values))].copy()
    reference_value = float(np.max(values))
    if reference_value <= 0:
        raise ValueError("nonpositive peak reference")
    log_integral = -(dimension - 1) * math.log(reference_value)
    for j in range(dimension):
        trial = np.tile(reference, (nodes_count, 1))
        trial[:, j] = nodes
        conditional = oracle.query(trial)
        integral = float(np.dot(weights, conditional))
        if not math.isfinite(integral) or integral <= 0:
            raise ValueError("invalid conditional peak integral")
        log_integral += math.log(integral)
    if not math.isfinite(log_integral) or abs(log_integral) > 700:
        raise ValueError("peak estimate outside floating-point range")
    return math.exp(log_integral)


def separable_positive_probe(oracle, points, seed):
    """Check multiplicative rectangle identities for a positive product."""
    dimension = points.shape[1]
    rng = np.random.default_rng(seed + 1201)
    probes = []
    for i in range(dimension):
        for j in range(i + 1, dimension):
            base = points[int(rng.integers(len(points)))].copy()
            first = rng.uniform(0.05, 0.95, 2)
            second = rng.uniform(0.05, 0.95, 2)
            rectangle = np.tile(base, (4, 1))
            rectangle[0, i], rectangle[0, j] = first[0], second[0]
            rectangle[1, i], rectangle[1, j] = first[0], second[1]
            rectangle[2, i], rectangle[2, j] = first[1], second[0]
            rectangle[3, i], rectangle[3, j] = first[1], second[1]
            probes.append(rectangle)
    if not probes:
        return True
    trial = np.concatenate(probes)
    observed = oracle.query(trial)
    if np.any(observed <= 0) or not np.all(np.isfinite(observed)):
        return False
    logs = np.log(observed).reshape(-1, 4)
    interaction = logs[:, 0] + logs[:, 3] - logs[:, 1] - logs[:, 2]
    return bool(np.max(np.abs(interaction)) < 1e-6)


def run(init):
    dimension = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init.get("seed", 0))
    oracle = Oracle(dimension, budget)
    if dimension < 1 or budget < 1:
        return 0.0
    pilot_count = min(512, budget)
    sobol = qmc.Sobol(d=dimension, scramble=True, seed=seed).random(budget)
    points = sobol[:pilot_count]
    values = oracle.query(points)
    qmc_values = [values]
    qmc_count = pilot_count
    validation_values = None
    if np.std(values) <= 1e-13 * max(1.0, abs(float(np.mean(values)))):
        return float(np.mean(values))

    def get_validation():
        nonlocal validation_values, qmc_count
        if validation_values is None:
            count = min(256, budget - oracle.used)
            validation_points = sobol[qmc_count:qmc_count + count]
            validation_values = oracle.query(validation_points)
            qmc_values.append(validation_values)
            qmc_count += count
        validation_points = sobol[qmc_count - len(validation_values):qmc_count]
        return validation_points, validation_values

    # Confirm a positive product by exact multiplicative rectangle identities.
    # Conditional quadrature then integrates each coordinate independently.
    if np.all(values > 0):
        try:
            if separable_positive_probe(oracle, points, seed):
                return conditional_peaks(oracle, points, values, budget)
        except Exception:
            pass

    # Recover a periodic ridge and verify it on points not used by the fit.
    try:
        fourier = line_fourier_fit(points, values, oracle.query)
        if fourier is not None and fourier["relative_rmse"] < 1e-6:
            validation_points, observed = get_validation()
            predicted = fourier_predict(validation_points, fourier["parameters"])
            residual = observed - predicted
            validation_error = float(np.sqrt(np.mean(residual ** 2)) / fourier["scale"])
            if validation_error < 1e-4:
                estimate = fourier["estimate"] + float(np.mean(residual))
                if math.isfinite(estimate):
                    return estimate
    except Exception:
        pass

    # Recover sums of arbitrary-direction folded linear ridges.
    try:
        kinked = kinked_fit(points, values)
        if kinked is not None and kinked["relative_rmse"] < 1e-6:
            extra = min(1024, budget - oracle.used - 256)
            if extra >= 512:
                additional_points = sobol[qmc_count:qmc_count + extra]
                additional_values = oracle.query(additional_points)
                qmc_values.append(additional_values)
                qmc_count += extra
                fit_points = np.concatenate([points, additional_points])
                fit_values = np.concatenate([values, additional_values])
                refit = kinked_fit(fit_points, fit_values)
                if refit is not None and refit["relative_rmse"] < 1e-6:
                    kinked = refit
            validation_points, observed = get_validation()
            residual = observed - kinked_predict(validation_points, kinked)
            validation_error = float(np.sqrt(np.mean(residual ** 2)) / max(np.std(values), 1e-15))
            if validation_error < 1e-2:
                estimate = kinked["estimate"] + float(np.mean(residual))
                if math.isfinite(estimate):
                    return estimate
    except Exception:
        pass

    remaining = budget - oracle.used
    if remaining == 0:
        return float(np.mean(np.concatenate(qmc_values)))
    if dimension <= 5 and remaining >= 512:
        try:
            estimate, _status, errors = run_pcubature(
                oracle, dimension, remaining)
            if not errors and math.isfinite(estimate):
                return estimate
        except Exception:
            pass
        # Native points are not on the Sobol sequence. If the native result was
        # unusable, retain the independent QMC prefix rather than mixing rules.
    elif dimension > 5:
        rest = sobol[qmc_count:qmc_count + remaining]
        observed = oracle.query(rest)
        qmc_values.append(observed)
    else:
        rest = sobol[qmc_count:qmc_count + (budget - oracle.used)]
        observed = oracle.query(rest)
        qmc_values.append(observed)
    estimate = float(np.mean(np.concatenate(qmc_values)))
    return estimate if math.isfinite(estimate) else 0.0


def main():
    init = json.loads(sys.stdin.readline())
    if init.get("type") != "init":
        raise ValueError("missing init")
    estimate = float(run(init))
    if not math.isfinite(estimate):
        raise ValueError("non-finite estimate")
    sys.stdout.write(json.dumps({"type": "result", "estimate": estimate}) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
