"""Black-box projection-pursuit cubature; independent JSON Lines entry point."""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy.stats import qmc

from pursuit import pursue
from residual import posterior


def ask(points):
    out = []
    for j in range(0, len(points), 512):
        pts = points[j:j + 512]
        print(json.dumps({"type": "query", "points": pts.tolist()}, allow_nan=False), flush=True)
        response = json.loads(sys.stdin.readline())
        if response["type"] != "values" or len(response["values"]) != len(pts):
            raise ValueError("Invalid reply")
        out.extend(response["values"])
    return np.asarray(out, dtype=np.float64)


def sobol(n, d, seed):
    return qmc.Sobol(d, scramble=True, seed=seed).random_base2((n - 1).bit_length())[:n]


def gauss_grid(n, seed):
    z, w = np.polynomial.legendre.leggauss(n)
    x = np.stack(np.meshgrid(z, z), axis=-1).reshape(-1, 2)
    idx = np.random.default_rng(seed).permutation(n * n)
    return (x[idx] + 1.) * .5, .25 * np.outer(w, w).ravel()[idx]


def active(query, d, budget, seed, trial, *, extended=False, qmcpy_net=False, mode="edgesKernel"):
    from edges import trace
    from ridges import Fit, trend

    if d == 2:
        grid, weights = gauss_grid(39, seed)
    else:
        if qmcpy_net:
            import qmcpy
            net = np.asarray(qmcpy.DigitalNetB2(d, seed=seed)(budget), dtype=float)
        else:
            net = sobol(budget, d, seed)
        grid = net[:1536]
    values = query(grid)
    x = grid - .5
    mean, scale = float(values.mean()), max(float(values.std()), 1.e-15)
    y = (values - mean) / scale
    initial, path, best = pursue(x, y, seed)
    verified, remaining = trace(query, initial, mean, scale, budget - len(grid))
    if d != 2 and remaining:
        extra = net[len(grid):len(grid) + remaining]
        x = np.vstack((x, extra - .5))
        y = np.r_[y, (query(extra) - mean) / scale]
    control = 0.
    for atom, coef in verified.values():
        y -= coef * atom.column(x).ravel()
        control += coef * atom.mean()[0]

    atoms = [a for j, a in enumerate(initial.atoms) if j not in verified]
    fit = Fit(x, y, trend(x), atoms).refine(16)
    if extended:
        from pursuit import extend
        fit = extend(fit, seed)
    reg = control + fit.integral()
    direct = control + (weights @ y if d == 2 else y.mean())
    est = {"edgesOnly": direct, "edgesFit": reg}
    if extended and (trial or mode in ("edgesJoint", "edgesMod")):
        basic, joint, mod = posterior(x, fit.residual, fit.base, fit)
        est.update(edgesKernel=reg + basic, edgesJoint=reg + joint, edgesMod=reg + mod)
    elif trial or mode == "edgesKernel":
        est.update(edgesKernel=reg + posterior(x, fit.residual, fit.base))
    selected = est[mode]
    result = float(mean + scale * selected)
    if not trial:
        return result, {}, {}
    diagnostics = dict(valid=math.sqrt(path[best][0]), train=math.sqrt(fit.rss / len(x)),
                       chosen=best, confirmed=len(verified), extra=budget - len(grid) - remaining,
                       final=len(fit.atoms))
    for name in ("wave", "hinge", "jump", "local"):
        diagnostics[name] = sum(a.kind == name for a in initial.atoms)
    return result, {k: float(mean + scale * t) for k, t in est.items()}, diagnostics


def estimate(query, d, budget, seed, trial=""):
    if trial:
        variant = trial
        mode = "edgesOnly" if d == 2 else "edgesKernel"
    else:
        from parameters import CONFIG
        variant, mode = CONFIG[d]
    if variant == "E3":
        from spectral_edges import filtered_rule, tensor
        if mode == "gauss":
            nodes, weights, _, _ = tensor()
            return float(query(nodes) @ weights.ravel()), {}, {}
        return filtered_rule(query, combine=mode != "step")
    if variant in ("T2", "T3", "T4"):
        return active(query, d, budget, seed, trial, extended=variant == "T3", qmcpy_net=variant == "T4",
                      mode=mode)
    if variant != "T1":
        raise ValueError("Unknown configuration")
    grid = sobol(budget, d, seed)
    values = query(grid)
    x = grid - .5
    mean, scale = float(np.mean(values)), float(np.std(values))
    if not scale:
        return mean, {"constant": mean}, {}
    y = (values - mean) / scale
    fit, path, best = pursue(x, y, seed)
    reg = fit.integral()
    bq = reg if mode == "projection" else reg + posterior(x, fit.residual, fit.base)
    result = float(mean + scale * bq)
    if not trial:
        return result, {}, {}

    # For public ablations only. These estimates share one query transcript.
    valid, before = path[best]
    n = len(before.x)
    cv = before.integral() + np.mean(y[n:] - before.predict(x[n:]))
    estimates = {"projection": reg, "kernel": bq, "validation": cv, "qmc": 0.}
    diagnostics = dict(train=math.sqrt(fit.rss / len(y)), valid=math.sqrt(valid),
                       steps=len(path) - 1, chosen=best)
    for name in ("wave", "hinge", "jump", "local"):
        diagnostics[name] = sum(a.kind == name for a in fit.atoms)
    return result, {k: float(mean + scale * t) for k, t in estimates.items()}, diagnostics


def main():
    trial = sys.argv[2] if len(sys.argv) == 3 and sys.argv[1] == "--trial" else ""
    init = json.loads(sys.stdin.readline())
    result, estimates, diag = estimate(ask, int(init["dimension"]), int(init["budget"]),
                                       int(init["seed"]), trial)
    output = {"type": "result", "estimate": result}
    if trial:
        output.update(estimates=estimates, diagnostics=diag)
    print(json.dumps(output, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
