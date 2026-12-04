import time

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.stats import qmc

from adaptive import control_values, control_integral, calibrate_plane, validate_parallel
from folds2d import probe_profile
from kernels import polynomial_features, fit_hyper, integrate
from ridge import discover_directions, predict_surrogate
from solver import estimate_ensemble, ensemble_weights


def tv_denoise(y, strength, iterations=300):
    # ADMM uses the same tridiagonal factor at every iteration.
    n = len(y)
    rho = 12.
    band = np.zeros((2, n))
    band[0] = 1+2*rho
    band[0, [0, -1]] = 1+rho
    band[1, :-1] = -rho
    cf = cholesky_banded(band, lower=True, check_finite=False)
    g = y.copy()
    z = np.diff(g)
    dual = np.zeros(n-1)
    for _ in range(iterations):
        v = z-dual
        dt = np.r_[-v[0], v[:-1]-v[1:], v[-1]]
        g = cho_solve_banded((cf, True), y+rho*dt, check_finite=False)
        diff = np.diff(g)
        u = diff+dual
        z = np.sign(u)*np.maximum(np.abs(u)-strength/rho, 0)
        dual += diff-z
    return g, z


def step_candidates(x, y, direction, q):
    residual = y-q@(q.T@y)
    projection = (x-.5)@direction
    order = np.argsort(projection)
    r = residual[order]
    noise = np.median(np.abs(np.diff(r)))/.954
    strength = max(noise*4.5, np.std(y)*.02, 1e-7)
    _, jumps = tv_denoise(r, strength)
    threshold = max(noise*.6, np.std(y)*.18, 1e-6)
    candidates = []
    for idx in np.argsort(-np.abs(jumps))[:30]:
        if abs(jumps[idx]) < threshold:
            break
        coord = float(projection[order[idx]]+projection[order[idx+1]])/2
        point = .5+coord/np.abs(direction).sum()*np.sign(direction)
        candidates.append((coord, point, float(jumps[idx])))
    return candidates


def find_step_controls(query, x, y, directions, remaining, seed, deadline=None, trace=None):
    rng = np.random.default_rng(seed+190031)
    degree = 6 if x.shape[1] == 3 else 3
    p = polynomial_features(x, degree)
    q, _ = np.linalg.qr(p, mode="reduced")
    controls = []
    attempted = []
    initial_remaining = remaining()
    for initial in directions:
        if any(abs(initial@c[0]) > .9995 for c in controls):
            continue
        direction = initial.copy()
        calibrated = False
        failures = 0
        for _ in range(16):
            if not controls and initial_remaining-remaining() > 130:
                return controls
            minimum = 64 if calibrated else 52*x.shape[1]+12
            if remaining() < minimum or failures >= 3:
                break
            if deadline is not None and time.monotonic() > deadline:
                break
            residual = y.copy()
            for control in controls:
                residual -= control_values(x, control)
            candidates = step_candidates(x, residual, direction, q)
            chosen = None
            for coord, point, size in candidates:
                if any(abs(abs(direction@c[0])-1) < 1e-5 and
                       abs(coord+np.sign(direction@c[0])*c[1]) < 5e-4 for c in controls):
                    continue
                if any(abs(abs(direction@a[0])-1) < 1e-4 and abs(coord-a[1]) < .006
                       for a in attempted):
                    continue
                chosen = coord, point, size
                break
            if chosen is None:
                break
            coord, point, size = chosen
            attempted.append((direction.copy(), coord))
            before = remaining()

            def residual_query(points):
                value = np.asarray(query(points)).copy()
                for old in controls:
                    value -= control_values(points, old)
                return value

            profile = probe_profile(residual_query, point, direction, remaining, h=.04)
            if trace is not None:
                trace.append((coord, size, None if profile is None else profile[2],
                              before-remaining()))
            if profile is None or profile[2] != "step":
                failures += 1
                continue
            if not calibrated:
                control = calibrate_plane(residual_query, profile, direction, direction, remaining)
            else:
                control = validate_parallel(residual_query, profile, direction, direction, remaining, rng)
            if control is None:
                failures += 1
                continue
            if any(abs(abs(control[0]@old[0])-1) < 1e-7 and
                   abs(control[1]-np.sign(control[0]@old[0])*old[1]) < 1e-6 for old in controls):
                failures += 1
                continue
            controls.append(control)
            direction = control[0]
            attempted = []
            calibrated = True
            failures = 0
    return controls


def kernel_residual_estimate(x, y, xu, yu, deadline):
    split = min(1024, max(512, len(xu)//2))
    records = []
    models = []
    first_theta = None
    for kind in ("matern52", "rbf", "matern32", "radmatern52"):
        if records and time.monotonic() > deadline-3:
            break
        try:
            initial = None
            nhyper, iterations = (384, 38) if first_theta is None else (256, 26)
            if first_theta is not None:
                initial = first_theta.copy()
                initial[:x.shape[1]] += np.log({"rbf": .8, "matern32": 1.3,
                                               "radmatern52": 1.2}.get(kind, 1.))
                if kind.startswith("rad"):
                    initial[x.shape[1]] = np.log(.3)
            theta, _ = fit_hyper(xu[:nhyper], yu[:nhyper], kind, maxiter=iterations,
                                 reml=False, initial=initial,
                                 deadline=min(deadline-1.5, time.monotonic()+2))
            _, pred = integrate(xu[:split], yu[:split], theta, kind, predict=xu[split:])
        except Exception:
            continue
        if np.all(np.isfinite(pred)):
            if first_theta is None:
                first_theta = theta
            records.append(pred-yu[split:])
            models.append((theta, kind))
    if records:
        weights = ensemble_weights(np.column_stack(records))
        values, used_weights = [], []
        for idx in np.argsort(-weights):
            if weights[idx] < .04 or (values and time.monotonic() > deadline-1):
                continue
            try:
                theta, kind = models[idx]
                value = integrate(x, y, theta, kind)
                if np.isfinite(value):
                    values.append(value)
                    used_weights.append(weights[idx])
            except Exception:
                continue
        if used_weights:
            return float(np.dot(values, used_weights)/sum(used_weights))
    return float(yu.mean())


def estimate_steps(query, dimension, budget, seed, deadline=None, base=1280,
                    checkpoint=None):
    if deadline is None:
        deadline = time.monotonic()+24
    design = qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(int(np.log2(budget)))
    xs, ys, xu, yu = [], [], [], []
    used = 0

    def ask(x, uniform=False):
        nonlocal used
        if len(x)+used > budget or not np.all(np.isfinite(x)):
            raise ValueError("invalid internal query")
        x = np.clip(x, 0, 1)
        y = query(x)
        used += len(x)
        xs.append(x)
        ys.append(y)
        if uniform:
            xu.append(x)
            yu.append(y)
        return y

    xbase = design[:base]
    ybase = ask(xbase, True)
    if checkpoint is not None:
        checkpoint(float(np.mean(ybase)))
    controls = []
    trace = []
    models = None
    baseline_theta = None
    try:
        _, errors, models = discover_directions(
            xbase[:1024], ybase[:1024], seed, count=3,
            degree=6 if dimension == 3 else 3, return_models=True,
            deadline=min(deadline-9, time.monotonic()+4))
        baseline_theta, _ = fit_hyper(
            xbase[:512], ybase[:512], maxiter=40, reml=False,
            deadline=min(deadline-8, time.monotonic()+2))
        prefix_est, prediction = integrate(
            xbase[:1024], ybase[:1024], baseline_theta, predict=xbase[1024:])
        if checkpoint is not None:
            checkpoint(prefix_est)
        gp_risk = np.mean((prediction-ybase[1024:])**2)
        risks = [np.mean((predict_surrogate(xbase[1024:], m)-ybase[1024:])**2)
                 for m in models]
        if risks and min(risks) < .8*gp_risk:
            directions = models[int(np.argmin(risks))]["directions"]
            controls = find_step_controls(
                ask, xbase, ybase, directions, lambda: budget-used, seed,
                deadline=min(deadline-8, time.monotonic()+6), trace=trace)
    except Exception:
        pass
    remaining = budget-used
    if remaining:
        ask(design[base:base+remaining], True)
    x, y = np.concatenate(xs), np.concatenate(ys)
    uniform_x, uniform_y = np.concatenate(xu), np.concatenate(yu)
    estimate = float(ybase.mean())
    try:
        if controls:
            control_mean = 0.
            residual, residual_u = y.copy(), uniform_y.copy()
            for control in controls:
                control_mean += control_integral(control)
                residual -= control_values(x, control)
                residual_u -= control_values(uniform_x, control)
            estimate = control_mean+residual_u.mean()
            if checkpoint is not None:
                checkpoint(estimate)
            estimate = control_mean+kernel_residual_estimate(
                x, residual, uniform_x, residual_u, deadline)
        else:
            estimate, _ = estimate_ensemble(uniform_x, uniform_y, seed, deadline=deadline,
                                             checkpoint=checkpoint, surrogate_models=models,
                                             baseline_theta=baseline_theta)
    except Exception:
        pass
    return estimate, {"used": used, "controls": controls, "uniform_count": len(uniform_x),
                      "trace": trace}
