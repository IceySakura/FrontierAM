import math
import time
from decimal import Decimal, localcontext

import numpy as np
from scipy.linalg import null_space
from scipy.stats import qmc

from folds2d import probe_profile, spot_profile
from kernels import fit_hyper, integrate
from ridge import discover_directions


def control_values(x, control):
    normal, bias, amplitude, power = control
    s = (x-.5)@normal+bias
    return amplitude*np.where(s > 0, s**power, 0)


def control_integral(control):
    normal, bias, amplitude, power = control
    with localcontext() as ctx:
        ctx.prec = 160
        weights = [Decimal(float(abs(v))) for v in normal if abs(v) > 1e-17]
        d = len(weights)
        offset = Decimal(float(bias))-sum(weights)/2
        points = [(offset, (-1)**d)]
        for w in weights:
            points += [(v+w, -s) for v, s in points]
        total = sum(Decimal(sign)*max(v, 0)**(d+power) for v, sign in points)
        denom = Decimal(math.factorial(d+power))
        for w in weights:
            denom *= w
        return float(total*math.factorial(power)/denom)*amplitude


def tangent_anchors(location, normal):
    basis = null_space(normal[None, :])
    anchors = []
    for v in basis.T:
        lower, upper = -np.inf, np.inf
        for j in range(len(v)):
            if abs(v[j]) < 1e-12:
                continue
            limits = ((.04-location[j])/v[j], (.96-location[j])/v[j])
            lower = max(lower, min(limits))
            upper = min(upper, max(limits))
        step = upper*.72 if upper > -lower else lower*.72
        if not np.isfinite(step) or abs(step) < .02:
            return None
        anchors.append(location+step*v)
    return anchors


def calibrate_plane(query, profile, path, direction, remaining):
    location, initial_jump, kind = profile
    anchors = tangent_anchors(location, direction)
    if anchors is None:
        return None
    profiles = [profile]
    axes = [path]
    for anchor in anchors:
        if remaining() < 40:
            return None
        other = probe_profile(query, anchor, direction, remaining)
        if other is None or other[2] != kind:
            return None
        if kind == "step" and abs(other[1][0]-initial_jump[0]) > max(abs(initial_jump[0])*.08, 1e-8):
            return None
        profiles.append(other)
        axes.append(direction)
        if kind == "step" and len(profiles) == 2:
            # Affine jump surfaces contain the midpoint of two boundary points.
            if remaining() < 6:
                return None
            midpoint = (profiles[0][0]+profiles[1][0])/2
            check = spot_profile(query, midpoint, direction, kind)
            if check is None or abs(check[1][0]-initial_jump[0]) > max(abs(initial_jump[0])*.05, 1e-8):
                return None
    positions = np.array([p[0] for p in profiles])
    center = positions.mean(axis=0)
    _, singular, vt = np.linalg.svd(positions-center)
    if singular[-2] < .003:
        return None
    normal = vt[-1]
    if normal@direction < 0:
        normal = -normal
    if normal@direction < .95 or remaining() < 6:
        return None
    bias = -normal@(center-.5)
    spot = spot_profile(query, center, normal, kind)
    if spot is None:
        return None
    power = 1 if kind == "fold" else 0
    amplitudes = [p[1][power]/(normal@axis)**power for p, axis in zip(profiles, axes)]
    amplitudes.append(spot[1][power])
    amplitude = float(np.mean(amplitudes))
    if abs(amplitude) < 1e-7 or np.max(np.abs(np.array(amplitudes)-amplitude)) > abs(amplitude)*.025:
        return None
    return normal, bias, amplitude, power


def validate_parallel(query, profile, path, normal, remaining, rng):
    location, jump, kind = profile
    anchors = tangent_anchors(location, normal)
    if anchors is None or remaining() < 12:
        return None
    power = 1 if kind == "fold" else 0
    amplitude = jump[power]/(normal@path)**power
    indices = [0, len(anchors)-1]
    if len(anchors) > 2:
        indices[0] = int(rng.integers(len(anchors)-1))
    amplitudes = [amplitude]
    for idx in indices:
        spot = spot_profile(query, anchors[idx], normal, kind)
        if spot is None or abs(spot[1][power]-amplitude) > max(abs(amplitude)*.03, 1e-8):
            return None
        amplitudes.append(spot[1][power])
    return normal.copy(), -normal@(location-.5), float(np.mean(amplitudes)), power


def search_direction(query, direction, remaining, known, rng, deadline=None):
    d = len(direction)
    sign = np.where(np.abs(direction) > 1e-7, np.sign(direction), 0)
    path = sign/np.linalg.norm(sign)
    grid = np.linspace(.02, .98, 65)
    xgrid = .5+(grid-.5)[:, None]*sign
    ygrid = query(xgrid)
    controls = []
    calibrated = None
    excluded = np.zeros(len(grid)-6, dtype=bool)
    failures = 0

    def residual_query(points):
        value = np.asarray(query(points)).copy()
        for control in known+controls:
            value -= control_values(points, control)
        return value

    for _ in range(15):
        if remaining() < 80 or failures >= 4:
            break
        if deadline is not None and time.monotonic() > deadline:
            break
        r = ygrid.copy()
        for control in known+controls:
            r -= control_values(xgrid, control)
        scores = np.abs(np.diff(r, n=6))
        scores[excluded] = 0
        j = int(np.argmax(scores))
        if scores[j] < max(np.ptp(ygrid), 1.)*1e-10:
            break
        profile = probe_profile(residual_query, xgrid[j+3], path, remaining)
        if profile is None:
            excluded[max(0, j-2):j+3] = True
            failures += 1
            continue
        normal = calibrated if calibrated is not None else direction
        bias = -normal@(profile[0]-.5)
        if any(abs(abs(normal@c[0])-1) < 1e-5 and
               abs(bias-np.sign(normal@c[0])*c[1]) < 1e-5 for c in known+controls):
            excluded[max(0, j-2):j+3] = True
            failures += 1
            continue
        if calibrated is None:
            control = calibrate_plane(residual_query, profile, path, direction, remaining)
        else:
            control = validate_parallel(residual_query, profile, path, calibrated, remaining, rng)
        if control is None:
            excluded[max(0, j-2):j+3] = True
            failures += 1
            continue
        controls.append(control)
        calibrated = control[0]
        failures = 0
    return controls


def adaptive_integrate(query, dimension, budget, seed, deadline=None, base=1280):
    design = qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(int(np.log2(budget)))
    xs, ys = [], []
    used = 0

    def ask(x):
        nonlocal used
        if len(x)+used > budget or not np.all(np.isfinite(x)):
            raise ValueError("invalid internal query")
        y = query(np.clip(x, 0, 1))
        used += len(x)
        xs.append(np.clip(x, 0, 1))
        ys.append(y)
        return y

    base = min(base, len(design))
    xbase = design[:base]
    ybase = ask(xbase)
    fallback = float(np.mean(ybase))
    controls = []
    rng = np.random.default_rng(seed+70001)
    try:
        directions, errors = discover_directions(
            xbase, ybase, seed, count=3, degree=6 if dimension == 3 else 3,
            deadline=min(deadline-9, time.monotonic()+6) if deadline else None)
        if errors and errors[-1] < .35:
            for direction in directions:
                if budget-used < 200 or (deadline is not None and time.monotonic() > deadline-8):
                    break
                extra = search_direction(ask, direction, lambda: budget-used, controls, rng,
                                         deadline=deadline-8 if deadline else None)
                controls.extend(extra)
    except Exception:
        pass
    remaining = budget-used
    if remaining:
        ask(design[base:base+remaining])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    residual = y.copy()
    control_mean = 0.
    try:
        for control in controls:
            residual -= control_values(x, control)
            control_mean += control_integral(control)
        theta, _ = fit_hyper(x[:512], residual[:512], maxiter=40, reml=False,
                             deadline=deadline-1 if deadline else None)
        value = control_mean+integrate(x, residual, theta)
        if np.isfinite(value):
            fallback = float(value)
    except Exception:
        pass
    return fallback, {"used": used, "controls": controls, "points": x, "values": y}
