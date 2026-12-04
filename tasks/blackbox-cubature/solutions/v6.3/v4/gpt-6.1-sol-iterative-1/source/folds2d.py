import math
import time

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import roots_legendre

from kernels import polynomial_features


def find_candidates(x, y, weights, degree=30, count=4, deadline=None):
    n = len(x)
    z = x - .5
    p = polynomial_features(x, degree)
    sw = np.sqrt(weights * n)
    # This polynomial basis is exactly orthonormal under the tensor Gauss rule.
    q = p * np.sqrt(weights)[:, None]
    qt0 = q * sw[:, None]
    yw = y * sw
    yp = yw - q @ (q.T @ yw)
    residual = yp.copy()
    angles = np.linspace(0, np.pi, 90, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    params = np.empty((0, 3))
    for step in range(count):
        best = None
        for v in directions:
            if deadline is not None and time.monotonic() > deadline:
                return params
            proj = z @ v
            order = np.argsort(-proj)
            t = proj[order]
            rc = (residual * sw)[order]
            qt = qt0[order]
            wt = sw[order]**2
            rq = np.cumsum(rc)
            rqt = np.cumsum(rc * t)
            cq = np.cumsum(qt, axis=0)
            cqt = np.cumsum(qt * t[:, None], axis=0)
            cw = np.cumsum(wt)
            cwt = np.cumsum(wt*t)
            cwtt = np.cumsum(wt*t*t)
            corr = rqt - t * rq
            norms = cwtt - 2*t*cwt + t*t*cw
            norms -= np.sum((cqt - t[:, None]*cq)**2, axis=1)
            scores = corr*corr / np.maximum(norms, 1e-11)
            scores[:n//40] = 0
            scores[-n//40:] = 0
            j = scores.argmax()
            if best is None or scores[j] > best[0]:
                best = scores[j], np.r_[v, -t[j]]
        params = np.vstack((params, best[1]))
        cache = {}

        def objective(flat):
            a = flat.reshape(-1, 3)
            t = z @ a[:, :2].T + a[:, 2]
            h = np.maximum(t, 0) * sw[:, None]
            hp = h - q @ (q.T @ h)
            aa = hp.T @ hp
            aa.flat[::len(aa)+1] += 1e-13
            hc = np.linalg.solve(aa, hp.T @ yp)
            r = yp - hp @ hc
            loss = r @ r
            delta = (t > 0) * (hc[None, :] * (r*sw)[:, None])
            grad = -2 * np.column_stack((delta.T @ z, delta.sum(axis=0)))
            if loss < cache.get("loss", np.inf):
                cache.update(loss=loss, a=a.copy(), r=r.copy())
            return loss, grad.ravel()

        try:
            minimize(objective, params.ravel(), jac=True, method="L-BFGS-B",
                     options={"maxiter": 75, "ftol": 1e-10, "maxls": 12})
            params = cache["a"]
            residual = cache["r"]
        except np.linalg.LinAlgError:
            break
    return params


def polynomial_fit(u, y, degree=3):
    a = np.polynomial.polynomial.polyvander(u, degree)
    coef = np.linalg.lstsq(a, y, rcond=1e-12)[0]
    residual = y - a @ coef
    return coef, residual @ residual


def analyze_profile(u, y):
    y = y - y.mean()
    _, global_error = polynomial_fit(u, y, 7)
    energy = y @ y
    if global_error < max(1e-23, energy * 1e-13):
        return None
    split_best = None
    for i in range(3, len(u) - 4):
        left, el = polynomial_fit(u[:i+1], y[:i+1])
        right, er = polynomial_fit(u[i+1:], y[i+1:])
        sse = el + er
        if split_best is None or sse < split_best[0]:
            split_best = sse, i, left, right

    if split_best is None:
        return None
    sse, idx, left, right = split_best
    if sse > global_error * .03:
        return None
    c = (u[idx] + u[idx+1]) / 2
    delta = right - left
    roots = np.polynomial.polynomial.polyroots(delta)
    admissible = [r.real for r in roots if abs(r.imag) < 1e-7 and
                  u[idx] - .03 < r.real < u[idx+1] + .03]
    kind = "step"
    if admissible:
        c = min(admissible, key=lambda v: abs(v-c))
        kind = "fold"
    jump = np.array([np.polynomial.polynomial.polyval(c,
                     np.polynomial.polynomial.polyder(delta, j)) / math.factorial(j)
                     for j in range(4)])
    if kind == "fold":
        jump[0] = 0
    return {"kind": kind, "c": c, "jump": jump, "bracket": (u[idx], u[idx+1]),
            "left": left, "right": right, "offset": -float(y.mean()),
            "error": sse, "global_error": global_error}


def line_anchors(normal, bias):
    center = .5 - bias * normal
    tangent = np.array([-normal[1], normal[0]])
    lower, upper = -np.inf, np.inf
    for j in range(2):
        if abs(tangent[j]) < 1e-10:
            if not .025 < center[j] < .975:
                return None
            continue
        ends = ((.03 - center[j]) / tangent[j], (.97 - center[j]) / tangent[j])
        lower = max(lower, min(ends))
        upper = min(upper, max(ends))
    if not lower < upper:
        return None
    locs = lower + (upper - lower) * np.array([.18, .5, .82])
    return center + locs[:, None] * tangent


def probe_profile(query, center, normal, remaining, h=.04):
    h = min(h, np.min(np.minimum(center, 1-center) /
                       np.maximum(np.abs(normal), 1e-12)) * .8)
    if h < .002 or remaining() < 30:
        return None
    u = np.linspace(-1, 1, 13)
    y = query(center + (u*h)[:, None] * normal)
    mean = y.mean()
    info = analyze_profile(u, y)
    for _ in range(2):
        if info is not None:
            break
        curvature = np.abs(np.diff(y, n=2))
        j = int(np.argmax(curvature)) + 1
        if remaining() < 43 or curvature[j-1] < 1e-8:
            return None
        center = center + u[j]*h*normal
        h /= 4
        h = min(h, np.min(np.minimum(center, 1-center) /
                         np.maximum(np.abs(normal), 1e-12)) * .8)
        if h < 1e-5:
            return None
        y = query(center + (u*h)[:, None]*normal)
        mean = y.mean()
        info = analyze_profile(u, y)
    if info is None:
        return None
    c = info["c"]
    initial_jump = info["jump"].copy()
    if info["kind"] == "step":
        lo, hi = info["bracket"]
        left, right = info["left"], info["right"]
        for _ in range(26):
            if remaining() < 16:
                return None
            mid = (lo + hi) / 2
            value = query((center + h*mid*normal)[None, :])[0] - mean
            yl = np.polynomial.polynomial.polyval(mid, left)
            yr = np.polynomial.polynomial.polyval(mid, right)
            if abs(value - yl) < abs(value - yr):
                lo = mid
            else:
                hi = mid
        c = (lo + hi) / 2
    center2 = center + c*h*normal
    h2 = h / 24
    if remaining() < 13:
        return None
    y2 = query(center2 + (u*h2)[:, None] * normal)
    pl, _ = polynomial_fit(u[u < -1e-5], y2[u < -1e-5], 5)
    pr, _ = polynomial_fit(u[u > 1e-5], y2[u > 1e-5], 5)
    delta = pr - pl
    refined_c = 0.
    if info["kind"] == "fold":
        roots = np.polynomial.polynomial.polyroots(delta)
        admissible = [r.real for r in roots if abs(r.imag) < 1e-5 and abs(r.real) < .5]
        if not admissible:
            return None
        refined_c = min(admissible, key=abs)
    jump = np.array([np.polynomial.polynomial.polyval(refined_c,
                     np.polynomial.polynomial.polyder(delta, j)) / math.factorial(j)
                     for j in range(4)]) / h2**np.arange(4)
    if info["kind"] == "fold":
        old = initial_jump[1] / h
        new = jump[1]
        if abs(old) < 1e-6 or not .65 < abs(new / old) < 1.5:
            return None
        location = center2 + refined_c*h2*normal
        jump[0] = 0
    else:
        old = initial_jump[0]
        new = jump[0]
        if abs(old) < 1e-7 or not .7 < abs(new / old) < 1.4:
            return None
        location = center2
    for j in range(1 if info["kind"] == "step" else 2, 4):
        old = initial_jump[j] / h**j
        if abs(jump[j]-old) > .25*max(abs(jump[j]), abs(old), 1e-8):
            jump[j] = 0
    return location, jump, info["kind"]


def learn_boundary(query, parameter, remaining):
    normal = parameter[:2]
    norm = np.linalg.norm(normal)
    if norm < 1e-10:
        return None
    normal = normal / norm
    bias = parameter[2] / norm
    anchors = line_anchors(normal, bias)
    if anchors is None:
        return None
    profiles = []
    for anchor in anchors[[0, 2]]:
        profile = probe_profile(query, anchor, normal, remaining)
        if profile is None:
            return None
        profiles.append(profile)
    if len(set(p[2] for p in profiles)) > 1:
        return None
    locations = np.array([p[0] for p in profiles])
    center = locations.mean(axis=0)
    _, _, vt = np.linalg.svd(locations - center)
    n = vt[-1]
    if n @ normal < 0:
        n = -n
    b = -n @ (center - .5)
    tangent = np.array([-n[1], n[0]])
    if remaining() < 13:
        return None
    kind = profiles[0][2]
    h = .001 if kind == "fold" else 2e-7
    u = np.linspace(-1, 1, 13)
    yy = query(center + (u*h)[:, None]*n)
    pl, _ = polynomial_fit(u[u < -1e-5], yy[u < -1e-5], 5)
    pr, _ = polynomial_fit(u[u > 1e-5], yy[u > 1e-5], 5)
    delta = pr-pl
    c = 0.
    if kind == "fold":
        roots = np.polynomial.polynomial.polyroots(delta)
        possible = [r.real for r in roots if abs(r.imag) < 1e-6 and abs(r.real*h) < 2e-7]
        if not possible:
            return None
        c = min(possible, key=abs)
    jump = np.array([np.polynomial.polynomial.polyval(c,
                     np.polynomial.polynomial.polyder(delta, j)) / math.factorial(j)
                     for j in range(4)]) / h**np.arange(4)
    jmain = 1 if kind == "fold" else 0
    expected = np.mean([p[1][jmain] for p in profiles]) / (n@normal)**jmain
    if abs(jump[jmain]-expected) > max(abs(expected)*.05, 1e-7):
        return None
    if kind == "fold":
        jump[0] = 0
    else:
        jump[1:] = 0
    profiles.append((center + c*h*n, jump, kind))
    locations = np.array([p[0] for p in profiles])
    coords = (locations - center) @ tangent
    jumps = np.array([p[1] for p in profiles])
    jumps[:2] /= (n @ normal)**np.arange(4)[None, :]
    if profiles[0][2] == "fold":
        jumps[:, 0] = 0
    coefs = np.zeros((4, 3))
    for j in range(4):
        if j >= 2 and np.count_nonzero(jumps[:, j]) < len(jumps):
            continue
        avg = jumps[:, j].mean()
        if np.max(np.abs(jumps[:, j] - avg)) < max(abs(avg)*.003, 1e-8):
            coefs[j, 0] = avg
        else:
            coefs[j] = np.polynomial.polynomial.polyfit(coords, jumps[:, j], 2)
    return n, b, center, tangent, coefs


def evaluate_boundary(x, boundary):
    normal, bias, center, tangent, coefs = boundary
    t = (x - .5) @ normal + bias
    s = (x - center) @ tangent
    value = np.zeros(len(x))
    positive = t > 0
    for j in range(4):
        a = np.polynomial.polynomial.polyval(s, coefs[j])
        value += a * np.where(positive, t**j, 0)
    return value


def spot_profile(query, center, normal, kind):
    h = 2e-6 if kind == "fold" else 4e-8
    h = min(h, np.min(np.minimum(center, 1-center) /
                      np.maximum(np.abs(normal), 1e-12)) * .25)
    if h < 1e-8:
        return None
    u = np.array([-3., -2., -1., 1., 2., 3.])
    yy = query(center + (u*h)[:, None]*normal)
    pl, _ = polynomial_fit(u[:3], yy[:3], 2)
    pr, _ = polynomial_fit(u[3:], yy[3:], 2)
    delta = pr-pl
    c = 0.
    if kind == "fold":
        roots = np.polynomial.polynomial.polyroots(delta)
        possible = [r.real for r in roots if abs(r.imag) < 1e-5 and
                    abs(r.real*h) < 2e-7 and abs(r.real) < .5]
        if not possible:
            return None
        c = min(possible, key=abs)
    jump = np.array([np.polynomial.polynomial.polyval(c,
                     np.polynomial.polynomial.polyder(delta, j)) / math.factorial(j)
                     for j in range(4)]) / h**np.arange(4)
    if kind == "fold":
        jump[0] = 0
        jump[2:] = 0
    else:
        jump[1:] = 0
    return center+c*h*normal, jump, kind


def finish_parallel(query, normal, profile, remaining):
    location, jump, kind = profile
    bias = -normal@(location-.5)
    anchors = line_anchors(normal, bias)
    if anchors is None or remaining() < 12:
        return None
    profiles = [profile]
    primary = 1 if kind == "fold" else 0
    for anchor in anchors[[0, 2]]:
        spot = spot_profile(query, anchor, normal, kind)
        if spot is None or abs(spot[1][primary]-jump[primary]) > max(abs(jump[primary])*.03, 1e-7):
            return None
        profiles.append(spot)
    locations = np.array([p[0] for p in profiles])
    center = locations.mean(axis=0)
    tangent = np.array([-normal[1], normal[0]])
    coords = (locations-center)@tangent
    amplitudes = np.array([p[1][primary] for p in profiles])
    coefs = np.zeros((4, 3))
    average = amplitudes.mean()
    if np.max(np.abs(amplitudes-average)) < max(abs(average)*.003, 1e-8):
        coefs[primary, 0] = average
    else:
        coefs[primary] = np.polynomial.polynomial.polyfit(coords, amplitudes, 2)
    return normal.copy(), bias, center, tangent, coefs


def learn_parallel(query, normal, bias, remaining):
    anchors = line_anchors(normal, bias)
    if anchors is None:
        return None
    profile = probe_profile(query, anchors[1], normal, remaining)
    if profile is None:
        return None
    return finish_parallel(query, normal, profile, remaining)


def parallel_boundaries(query, normal, remaining, known, deadline=None, max_failures=4):
    sign = np.where(np.abs(normal) > 1e-8, np.sign(normal), 0)
    path = sign / np.linalg.norm(sign)
    tgrid = np.linspace(.01, .99, 81)
    xgrid = .5 + (tgrid-.5)[:, None]*sign
    ygrid = query(xgrid)
    results = []
    excluded = np.zeros(len(xgrid)-6, dtype=bool)
    failures = 0

    def residual_query(points):
        value = np.asarray(query(points)).copy()
        for boundary in known+results:
            value -= evaluate_boundary(points, boundary)
        return value

    for _ in range(18):
        if remaining() < 40 or failures >= max_failures:
            break
        if deadline is not None and time.monotonic() > deadline:
            break
        residual = ygrid.copy()
        for boundary in known + results:
            residual -= evaluate_boundary(xgrid, boundary)
        score = np.abs(np.diff(residual, n=6))
        score[excluded] = 0
        idx = int(np.argmax(score))
        if score[idx] < max(np.ptp(ygrid), 1.)*1e-11:
            break
        center = xgrid[idx+3]
        profile = probe_profile(residual_query, center, path, remaining)
        if profile is None:
            excluded[max(0, idx-2):idx+3] = True
            failures += 1
            continue
        location, jump, kind = profile
        bias = -normal @ (location-.5)
        if any(abs(abs(normal@b[0])-1) < 1e-7 and
               abs(bias-np.sign(normal@b[0])*b[1]) < 1e-6 for b in known+results):
            excluded[max(0, idx-1):idx+2] = True
            failures += 1
            continue
        jump = jump / (normal@path)**np.arange(4)
        boundary = finish_parallel(residual_query, normal, (location, jump, kind), remaining)
        if boundary is None:
            excluded[max(0, idx-2):idx+3] = True
            failures += 1
            continue
        results.append(boundary)
        failures = 0
    return results


def boundary_integral(boundary):
    normal, bias, center, tangent, coefs = boundary
    poly = [np.array([0., 0.]), np.array([1., 0.]),
            np.array([1., 1.]), np.array([0., 1.])]
    clipped = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        da = (a - .5) @ normal + bias
        db = (b - .5) @ normal + bias
        if da >= 0:
            clipped.append(a)
        if (da >= 0) != (db >= 0):
            clipped.append(a + da/(da-db)*(b-a))
    if len(clipped) < 3:
        return 0.
    v, w = roots_legendre(7)
    u, vv = np.meshgrid((v+1)/2, (v+1)/2, indexing="ij")
    ww = np.outer(w/2, w/2).ravel()
    u, vv = u.ravel(), vv.ravel()
    total = 0.
    a = clipped[0]
    for b, c in zip(clipped[1:-1], clipped[2:]):
        x = a + u[:, None]*(b-a) + ((1-u)*vv)[:, None]*(c-a)
        jac = abs(np.linalg.det(np.column_stack((b-a, c-a))))
        total += jac * np.dot(ww*(1-u), evaluate_boundary(x, boundary))
    return total


def integrate_2d(query, budget, deadline=None, debug=False, n=36, count=8, degree=30,
                 clustered=True, checkpoint=None, efficient=False):
    n = n if budget >= 2048 else max(4, int(np.sqrt(budget * .63)))
    v, w = roots_legendre(n)
    grids = np.meshgrid((v+1)/2, (v+1)/2, indexing="ij")
    x = np.column_stack([g.ravel() for g in grids])
    weights = np.outer(w/2, w/2).ravel()
    used = 0

    def ask(points):
        nonlocal used
        if used+len(points) > budget or not np.all(np.isfinite(points)):
            raise ValueError("invalid internal query")
        used += len(points)
        return query(np.clip(points, 0, 1))

    y = ask(x)
    estimate = weights @ y
    if checkpoint is not None:
        checkpoint(estimate)
    p = np.array([np.polynomial.legendre.legval(v, [0]*k + [1]) * np.sqrt(2*k+1)
                  for k in range(n)]).T
    def spectrum_of(values):
        return p.T@((w[:, None]*values.reshape(n, n)*w[None, :])/4)@p

    def smooth_spectrum(values, spec):
        t = np.linalg.norm(spec[-7:, :])+np.linalg.norm(spec[:, -7:])
        shoulder = np.linalg.norm(spec[-14:-7, :])+np.linalg.norm(spec[:, -14:-7])
        scale = max(np.std(values), 1e-12)
        floor = np.finfo(float).eps*max(np.max(np.abs(values)), 1e-12)*256
        return t < max(scale*2e-10, floor) or (
            t < scale*1e-4 and t < shoulder*.02)

    spectrum = spectrum_of(y)
    tail = np.linalg.norm(spectrum[-7:, :]) + np.linalg.norm(spectrum[:, -7:])
    if (smooth_spectrum(y, spectrum) if efficient else tail < max(np.std(y), 1.)*2e-10):
        return estimate, {"used": used, "tail": tail, "boundaries": []}
    boundaries = []
    candidates = []
    rounds = (3 if efficient else 2) if clustered else 1
    for round_idx in range(rounds):
        search_y = y.copy()
        for boundary in boundaries:
            search_y -= evaluate_boundary(x, boundary)
        if efficient and round_idx and smooth_spectrum(search_y, spectrum_of(search_y)):
            break
        try:
            current_degree = min(degree, 18) if efficient and round_idx else degree
            proposed = find_candidates(x, search_y, weights, degree=min(current_degree, n-3),
                                       count=3 if clustered else count, deadline=deadline)
        except Exception:
            break
        candidates.extend(proposed)
        for candidate in proposed:
            norm = np.linalg.norm(candidate[:2])
            reused = None
            if efficient and norm > 1e-10:
                for old in boundaries:
                    dot = old[0]@(candidate[:2]/norm)
                    if abs(dot) > .9998:
                        reused = old[0]
                        break
            if budget-used < (40 if reused is not None else 65) or (
                deadline is not None and time.monotonic() > deadline
            ):
                break
            try:
                def residual_query(points):
                    value = np.asarray(ask(points)).copy()
                    for other in boundaries:
                        value -= evaluate_boundary(points, other)
                    return value
                if reused is not None:
                    boundary = learn_parallel(residual_query, reused,
                                               candidate[2]/norm*np.sign(
                                                   reused@(candidate[:2]/norm)),
                                               lambda: budget-used)
                else:
                    boundary = learn_boundary(residual_query, candidate, lambda: budget-used)
            except Exception:
                continue
            if boundary is None:
                continue
            if any(abs(abs(boundary[0] @ other[0])-1) < 1e-7 and
                   abs(boundary[1] - np.sign(boundary[0] @ other[0])*other[1]) < 1e-6
                   for other in boundaries):
                continue
            correction = boundary_integral(boundary) - weights @ evaluate_boundary(x, boundary)
            if abs(correction) < max(np.ptp(y), 1.) * .02:
                estimate += correction
                boundaries.append(boundary)
                if checkpoint is not None:
                    checkpoint(estimate)
                parallel = not efficient
                if efficient:
                    for other in proposed:
                        norm = np.linalg.norm(other[:2])
                        if norm < 1e-10:
                            continue
                        dot = boundary[0]@(other[:2]/norm)
                        if abs(dot) > .995 and abs(boundary[1]-np.sign(dot)*other[2]/norm) > .03:
                            parallel = True
                            break
                did_cluster = clustered and parallel and budget-used > 160
                if did_cluster:
                    try:
                        extra = parallel_boundaries(ask, boundary[0], lambda: budget-used,
                                                    boundaries, deadline=deadline,
                                                    max_failures=2 if efficient else 4)
                    except Exception:
                        extra = []
                    for other in extra:
                        correction = boundary_integral(other) - weights @ evaluate_boundary(x, other)
                        if abs(correction) < max(np.ptp(y), 1.)*.02:
                            estimate += correction
                            boundaries.append(other)
                            if checkpoint is not None:
                                checkpoint(estimate)
                if clustered and (did_cluster or not efficient):
                    break
        if budget-used < 100:
            break
    return estimate, {"used": used, "tail": tail, "boundaries": boundaries,
                      "candidates": candidates}
