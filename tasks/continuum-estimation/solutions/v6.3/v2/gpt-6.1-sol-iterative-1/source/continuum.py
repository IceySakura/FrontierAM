"""Continuum extrapolation by a mixture of asymptotic Gaussian series."""

import json
import math
import os
import sys
import ctypes
import time

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln

USE_REGRESSION = False
USE_SPARSE = True
USE_RATIONAL = False
USE_EXACT = True
USE_GEOMETRIC = True
USE_CANONICAL = False
USE_PADE = False
PADE_FACTOR = 1.0
DOMINANCE_ALPHA = 2.0
USE_STRUCTURED = True
USE_LOG2 = True
USE_HIGH_ORDER = True
CANONICAL_FACTOR = 1.0
SPARSE_FACTOR = 1.0
LOG_MODEL_FACTOR = 1.0
GEOMETRIC_MODEL_FACTOR = 1.0
DECISION = "base"
CLIPPED_DECISION = True

FAMILIES = {
    "poly": 0, "log": 1, "mixed": 2, "mixed1": 3, "leadlog": 4,
    "mixedlog": 5, "reg1": 6, "reg2": 7, "reglog": 8, "regmix": 9,
    "rat1": 10, "rat2": 11, "rat4": 12,
    "series": 13, "alternating": 14, "mixed4": 15, "mixed12": 16,
    "log2": 17, "log3": 18,
}
POINTER = ctypes.POINTER(ctypes.c_double)


def family_parameters(family):
    if family.startswith("geo_"):
        return family[4:], 0.0
    return family, .5


try:
    NATIVE = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "native.so"))
    NATIVE.continuum_evidence.argtypes = [
        ctypes.c_int, POINTER, POINTER, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
    ]
    NATIVE.continuum_evidence.restype = ctypes.c_double
    NATIVE.continuum_batch.argtypes = [
        ctypes.c_int, POINTER, POINTER, ctypes.c_double, ctypes.c_int,
        POINTER, POINTER, ctypes.c_double, ctypes.c_int, ctypes.c_double,
        POINTER, POINTER, POINTER,
    ]
    NATIVE.continuum_batch.restype = None
    NATIVE.continuum_sparse.argtypes = [
        ctypes.c_int, POINTER, POINTER, ctypes.c_double, POINTER,
    ]
    NATIVE.continuum_sparse.restype = ctypes.c_int
    NATIVE.continuum_sparse_dominant.argtypes = [
        ctypes.c_int, POINTER, POINTER, ctypes.c_double, ctypes.c_double, POINTER,
    ]
    NATIVE.continuum_sparse_dominant.restype = ctypes.c_int
    NATIVE.continuum_exact.argtypes = [
        ctypes.c_int, POINTER, POINTER, ctypes.c_double, POINTER,
    ]
    NATIVE.continuum_exact.restype = ctypes.c_int
    NATIVE.continuum_canonical.argtypes = [
        ctypes.c_int, POINTER, POINTER, ctypes.c_double, POINTER,
    ]
    NATIVE.continuum_canonical.restype = ctypes.c_int
    NATIVE.continuum_pade.argtypes = [
        ctypes.c_int, POINTER, POINTER, ctypes.c_double, POINTER,
    ]
    NATIVE.continuum_pade.restype = ctypes.c_int
except (OSError, AttributeError):
    NATIVE = None


class Series:
    def __init__(self, x, y, noise):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.xptr = self.x.ctypes.data_as(POINTER)
        self.yptr = self.y.ctypes.data_as(POINTER)
        self.n = len(x)
        self.d = len(x) - 1
        self.logx = np.log(x)
        self.noise = noise
        eye = np.eye(self.n)
        self.eye = eye
        self.noisediff = noise * (eye[1:] - eye[0])
        self.deadline = time.monotonic() + 35.0

    def expired(self):
        return time.monotonic() >= self.deadline

    def evaluate(self, p, step, r, family="poly"):
        p, r = np.broadcast_arrays(np.atleast_1d(p), np.atleast_1d(r))
        p = np.ascontiguousarray(p.ravel(), dtype=np.float64)
        r = np.ascontiguousarray(r.ravel(), dtype=np.float64)
        base_family, alpha = family_parameters(family)
        if NATIVE is not None:
            result = np.empty((3, len(p)))
            NATIVE.continuum_batch(
                self.n, self.xptr, self.yptr, self.noise, len(p),
                p.ctypes.data_as(POINTER), r.ctypes.data_as(POINTER), step,
                FAMILIES[base_family], alpha,
                result[0].ctypes.data_as(POINTER),
                result[1].ctypes.data_as(POINTER),
                result[2].ctypes.data_as(POINTER))
            return result
        family = base_family
        j = np.arange(16)
        tail_power = None
        tail_degree = None
        if family in ("series", "alternating"):
            degree = (np.r_[0, 1, 2 + 2 * np.arange(14)] if family == "series"
                      else np.r_[0, 1 + 2 * np.arange(15)])
            f = np.exp((p[:, None, None] + step * degree[None, None, :])
                       * self.logx[None, :, None])
        elif family == "mixed12":
            degree = np.r_[0, np.arange(17)]
            fixed = np.exp(np.r_[1, 2 * np.arange(1, 17)][None, :] * self.logx[:, None])
            f = np.concatenate(
                (np.exp(p[:, None, None] * self.logx[None, :, None]),
                 np.broadcast_to(fixed, (len(p), *fixed.shape))), axis=2)
        elif family.startswith("rat"):
            degree = j
            powers = int(family[3:]) + step * j
            f = np.broadcast_to(
                np.exp(powers[None, :] * self.logx[:, None]),
                (len(p), self.n, len(j))).copy()
            f /= 1 + np.expm1(p[:, None, None]) * self.x[None, :, None] ** step
        elif family in ("reg1", "reg2", "reglog", "regmix"):
            if family == "reglog":
                degree = np.array([0, 0])
                f = np.exp(p[:, None, None] * self.logx[None, :, None])
                f = np.concatenate((f, f * self.logx[None, :, None]), axis=2)
                tail_power = p + step
                tail_degree = 1
            elif family == "regmix":
                degree = np.array([0, 0])
                f = np.exp(p[:, None, None] * self.logx[None, :, None])
                f = np.concatenate(
                    (f, np.broadcast_to(self.x[:, None] ** 2, (len(p), self.n, 1))), axis=2)
                tail_power = np.full_like(p, 4)
                tail_degree = 1
            else:
                k = 1 if family == "reg1" else 2
                degree = np.arange(k)
                f = np.exp((p[:, None, None] + step * degree[None, None, :])
                           * self.logx[None, :, None])
                tail_power = p + k * step
                tail_degree = k
        elif family in ("log", "log2", "log3"):
            count = {"log": 2, "log2": 3, "log3": 4}[family]
            degree = j // count
            powers = p[:, None] + step * degree
            f = np.exp(powers[:, None, :] * self.logx[None, :, None])
            f *= self.logx[None, :, None] ** (j % count)[None, None, :]
        elif family == "leadlog":
            degree = np.r_[0, j[:-1]]
            powers = p[:, None] + step * degree
            f = np.exp(powers[:, None, :] * self.logx[None, :, None])
            f[:, :, 1] *= self.logx
        elif family in ("mixed", "mixed1", "mixedlog", "mixed4"):
            fixed_step = 1 if family == "mixed1" else 2
            degree = np.r_[0, j]
            start = 4 if family == "mixed4" else fixed_step
            fixed = np.exp((start + fixed_step * j)[None, :] * self.logx[:, None])
            f = np.concatenate(
                (np.exp(p[:, None, None] * self.logx[None, :, None]),
                 np.broadcast_to(fixed, (len(p), *fixed.shape))), axis=2)
            if family == "mixedlog":
                f = np.concatenate(
                    (f[:, :, :1], f[:, :, :1] * self.logx[None, :, None], f[:, :, 1:]), axis=2)
                degree = np.r_[0, degree]
        else:
            degree = j
            powers = p[:, None] + step * j
            f = np.exp(powers[:, None, :] * self.logx[None, :, None])
        weight = np.exp(
            degree[None, :] * np.log(r[:, None]) - alpha * gammaln(degree + 1)[None, :])
        f *= weight[:, None, :]
        if tail_power is not None:
            tail = np.exp(
                tail_power[:, None] * self.logx[None, :]
                + tail_degree * np.log(r[:, None]) - alpha * gammaln(tail_degree + 1))
            f = np.concatenate((f, tail[:, :, None] * self.eye[None, :, :]), axis=2)
        a = np.concatenate(
            (f[:, 1:] - f[:, :1],
             np.broadcast_to(self.noisediff, (len(p), *self.noisediff.shape))),
            axis=2)
        u, singular, vt = np.linalg.svd(a, full_matrices=False)
        singular = np.maximum(singular, 1e-100)
        data = self.y[1:] - self.y[0]
        z = np.einsum("mij,i->mj", u, data) / singular
        q = np.maximum(np.sum(z * z, axis=1), 1e-300)
        loge = -np.log(singular).sum(axis=1) - .5 * self.d * np.log(q)
        v = np.concatenate(
            (f[:, 0], np.broadcast_to(self.noise * self.eye[0], (len(p), self.n))),
            axis=1)
        proj = np.einsum("mk,mjk->mj", v, vt)
        pred = self.y[0] - np.sum(proj * z, axis=1)
        resid = v - np.einsum("mj,mjk->mk", proj, vt)
        scale = np.sqrt(np.sum(resid * resid, axis=1) * q / self.d)
        return loge, pred, scale

    def scalar(self, p, step, r, family):
        if NATIVE is not None:
            base_family, alpha = family_parameters(family)
            return NATIVE.continuum_evidence(
                self.n, self.xptr, self.yptr, self.noise, p, step, r,
                FAMILIES[base_family], alpha)
        return float(self.evaluate(p, step, r, family)[0][0])

    def continuous(self, family, step, r, prior):
        rational = family.startswith("rat")
        grid = np.linspace(-2.3, 3.5, 100) if rational else np.linspace(.06, 6.5, 100)
        def logprior(p):
            if rational:
                sd = 1.25
                norm = .5 * (math.erf(grid[-1] / (sd * math.sqrt(2)))
                             - math.erf(grid[0] / (sd * math.sqrt(2))))
                return -.5 * (p / sd) ** 2 - math.log(sd * math.sqrt(2 * math.pi) * norm)
            return -math.log(grid[-1] - grid[0])
        def evidence(p):
            return self.scalar(p, step, r, family) + logprior(p)
        loge, _, _ = self.evaluate(grid, step, r, family)
        loge = loge + logprior(grid)
        points = list(grid)
        maxima = []
        for i in range(1, len(grid) - 1):
            if loge[i] > loge[i - 1] and loge[i] >= loge[i + 1]:
                maxima.append(i)
        maxima.sort(key=lambda i: loge[i], reverse=True)
        maxima = maxima[:8]
        for i in maxima:
            if self.expired():
                break
            lo, hi = grid[i - 1], grid[i + 1]
            opt = minimize_scalar(
                lambda p: -evidence(p),
                bounds=(lo, hi), method="bounded",
                options={"xatol": 2e-11, "maxiter": 60})
            p = float(opt.x)
            peak = -float(opt.fun)
            for direction in (-1, 1):
                edge = grid[0] if direction < 0 else grid[-1]
                maxdist = abs(edge - p)
                if maxdist <= 0:
                    continue
                def drop(d):
                    return evidence(p + direction * d) - peak + 1
                distance = min(.025, maxdist)
                while drop(distance) > 0 and distance < maxdist:
                    distance = min(distance * 2, maxdist)
                if drop(distance) < 0:
                    try:
                        width = brentq(drop, 0, distance, xtol=2e-13)
                    except (ValueError, RuntimeError):
                        width = distance
                else:
                    width = distance
                width = max(width, 2e-10)
                for factor in (.125, .25, .5, .75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64):
                    distance = width * factor
                    if distance < maxdist:
                        points.append(p + direction * distance)
                    else:
                        break
            points.append(p)
        points = np.array(sorted(set(points)))
        widths = np.r_[points[1] - points[0], points[2:] - points[:-2],
                       points[-1] - points[-2]] / 2
        e, z, s = self.evaluate(points, step, r, family)
        e += np.log(np.maximum(widths, 1e-300)) + math.log(prior) + logprior(points)
        return e, z, s, points


def build_models(x, y, noise=1e-14):
    series = Series(x, y, noise)
    rgrid = np.geomspace(.025, 3, 13)
    models = []
    names = []
    fixed = [
        (1., 1., .30), (2., 1., .20), (2., 2., .20),
        (4., 1., .12), (4., 2., .03), (.5, 1., .02),
        (3., 1., .02), (1., 2., .03), (1.5, 1., .01), (2.5, 1., .01),
    ]
    for p, step, prior in fixed:
        e, z, s = series.evaluate(p, step, rgrid)
        models.append((e + math.log(prior / len(rgrid)), z, s))
        names.extend([("poly", p, step, r) for r in rgrid])
    for p in (.5, 1., 1.5, 2., 2.5, 3., 4.):
        e, z, s = series.evaluate(p, 1., rgrid, "log")
        models.append((e + math.log(.008 / len(rgrid)), z, s))
        names.extend([("log", p, 1., r) for r in rgrid])
    for family, pp, step, prior in ([
        ("reg1", (1., 2., 4.), 1., .012),
        ("reg2", (1., 2., 4.), 1., .018),
        ("reg2", (2., 4.), 2., .012),
        ("reglog", (.5, 1., 1.5, 2., 2.5, 3., 4.), 1., .008),
        ("mixed", (1.,), 2., .025),
    ] if USE_REGRESSION else []):
        for p in pp:
            e, z, s = series.evaluate(p, step, rgrid, family)
            models.append((e + math.log(prior / len(rgrid)), z, s))
            names.extend([(family, p, step, r) for r in rgrid])
    continuous = [
        ("poly", 1., .12), ("poly", 2., .06),
        ("log", 1., .035), ("mixed", 2., .05),
        ("poly", .5, .04), ("poly", 3., .03),
        ("mixed1", 1., .05), ("leadlog", 1., .025), ("mixedlog", 2., .02),
    ]
    if USE_REGRESSION:
        continuous.extend([
            ("reg1", 1., .025), ("reg2", 1., .04),
            ("reglog", 1., .035), ("regmix", 2., .02),
        ])
    for family, step, prior in continuous:
        for r in rgrid:
            if series.expired():
                break
            e, z, s, p = series.continuous(family, step, r, prior / len(rgrid))
            models.append((e, z, s))
            names.extend([(family, pp, step, r) for pp in p])
    if USE_RATIONAL and not series.expired():
        extra, extra_names = build_rational(series)
        models.extend(extra)
        names.extend(extra_names)
    if USE_GEOMETRIC and not series.expired():
        extra, extra_names = build_geometric(series)
        models.extend(extra)
        names.extend(extra_names)
    if USE_STRUCTURED and not series.expired():
        extra, extra_names = build_structured(series)
        models.extend(extra)
        names.extend(extra_names)
    if USE_LOG2 and not series.expired():
        extra, extra_names = build_log2(series)
        models.extend(extra)
        names.extend(extra_names)
    if USE_HIGH_ORDER and not series.expired():
        extra, extra_names = build_high_order(series)
        models.extend(extra)
        names.extend(extra_names)
    if USE_SPARSE and NATIVE is not None and not series.expired():
        sparse = np.empty((30, 6))
        count = NATIVE.continuum_sparse_dominant(
            series.n, series.xptr, series.yptr, noise, DOMINANCE_ALPHA, sparse.ctypes.data_as(POINTER))
        sparse = sparse[:count]
        if count:
            models.append((sparse[:, 0] + math.log(SPARSE_FACTOR), sparse[:, 1], sparse[:, 2]))
            names.extend([("sparse" + str(int(row[5])), row[3], row[4] - row[3], 0)
                          for row in sparse])
    if USE_EXACT and NATIVE is not None and not series.expired():
        exact = np.empty((30, 6))
        count = NATIVE.continuum_exact(
            series.n, series.xptr, series.yptr, noise, exact.ctypes.data_as(POINTER))
        exact = exact[:count]
        if count:
            models.append((exact[:, 0], exact[:, 1], exact[:, 2]))
            names.extend([("exact" + str(int(row[5])), row[3], row[4] - row[3], 0)
                          for row in exact])
    if USE_CANONICAL and NATIVE is not None and not series.expired():
        canonical = np.empty((40, 6))
        count = NATIVE.continuum_canonical(
            series.n, series.xptr, series.yptr, noise, canonical.ctypes.data_as(POINTER))
        canonical = canonical[:count]
        if count:
            models.append((canonical[:, 0] + math.log(CANONICAL_FACTOR),
                           canonical[:, 1], canonical[:, 2]))
            names.extend([("canonical" + str(series.n) + "_" + str(int(row[5])),
                           row[3], row[4], 0) for row in canonical])
    if USE_PADE and NATIVE is not None and not series.expired():
        pade = np.empty((48, 6))
        count = NATIVE.continuum_pade(
            series.n, series.xptr, series.yptr, noise, pade.ctypes.data_as(POINTER))
        pade = pade[:count]
        if count:
            models.append((pade[:, 0] + math.log(PADE_FACTOR), pade[:, 1], pade[:, 2]))
            names.extend([("pade" + str(series.n) + "_" + str(int(row[5])),
                           row[3], row[4], 0) for row in pade])
    logs = np.concatenate([v[0] for v in models])
    zs = np.concatenate([v[1] for v in models])
    scales = np.concatenate([v[2] for v in models])
    if LOG_MODEL_FACTOR != 1:
        logarithmic = np.fromiter(
            (name[0] in ("log", "geo_log", "leadlog", "mixedlog", "log2", "log3", "exact7")
             for name in names), dtype=bool, count=len(names))
        logs[logarithmic] += math.log(LOG_MODEL_FACTOR)
    if GEOMETRIC_MODEL_FACTOR != 1:
        geometric = np.fromiter(
            (name[0].startswith(("geo_", "high_geo_")) for name in names),
            dtype=bool, count=len(names))
        logs[geometric] += math.log(GEOMETRIC_MODEL_FACTOR)
    return logs, zs, scales, names


def build_rational(series):
    models, names = [], []
    rgrid = np.geomspace(.025, 3, 13)
    for family, step, prior in [
        ("rat1", 1., .08), ("rat2", 1., .06), ("rat2", 2., .06),
        ("rat4", 1., .04), ("rat4", 2., .02),
    ]:
        for r in rgrid:
            if series.expired():
                break
            e, z, s, p = series.continuous(family, step, r, prior / len(rgrid))
            models.append((e, z, s))
            names.extend([(family, pp, step, r) for pp in p])
    return models, names


def build_geometric(series):
    models, names = [], []
    rgrid = np.geomspace(.015, 1.05, 15)
    fixed = [
        (1., 1., .30), (2., 1., .20), (2., 2., .20),
        (4., 1., .12), (4., 2., .03), (.5, 1., .02),
        (3., 1., .02), (1., 2., .03), (1.5, 1., .01), (2.5, 1., .01),
    ]
    for p, step, prior in fixed:
        e, z, s = series.evaluate(p, step, rgrid, "geo_poly")
        models.append((e + math.log(prior * .5 / len(rgrid)), z, s))
        names.extend([("geo_poly", p, step, r) for r in rgrid])
    for p in (.5, 1., 1.5, 2., 2.5, 3., 4.):
        e, z, s = series.evaluate(p, 1., rgrid, "geo_log")
        models.append((e + math.log(.004 / len(rgrid)), z, s))
        names.extend([("geo_log", p, 1., r) for r in rgrid])
    for family, step, prior in [
        ("geo_poly", 1., .06), ("geo_poly", 2., .03),
        ("geo_log", 1., .0175), ("geo_mixed", 2., .025),
    ]:
        for r in rgrid:
            if series.expired():
                break
            e, z, s, p = series.continuous(family, step, r, prior / len(rgrid))
            models.append((e, z, s))
            names.extend([(family, pp, step, r) for pp in p])
    return models, names


def build_structured(series):
    models, names = [], []
    rgrid = np.geomspace(.008, 2.5, 13)
    for family, p, step, prior in [
        ("series", 1., 1., .02), ("series", 2., 1., .01),
        ("alternating", 1., 1., .008), ("alternating", 2., 1., .008),
        ("mixed", 1., 2., .02),
    ]:
        e, z, s = series.evaluate(p, step, rgrid, family)
        models.append((e + math.log(prior / len(rgrid)), z, s))
        names.extend([(family, p, step, r) for r in rgrid])
    for family, step, prior in [
        ("series", 1., .04), ("alternating", 1., .02),
        ("mixed4", 2., .04), ("mixed12", 1., .02),
    ]:
        for r in rgrid:
            if series.expired():
                break
            e, z, s, p = series.continuous(family, step, r, prior / len(rgrid))
            models.append((e, z, s))
            names.extend([(family, pp, step, r) for pp in p])
    return models, names


def build_log2(series):
    models, names = [], []
    rgrid = np.geomspace(.025, 3, 11)
    for p in (.5, 1., 1.5, 2., 2.5, 3., 4.):
        e, z, s = series.evaluate(p, 1., rgrid, "log2")
        models.append((e + math.log(.0015 / len(rgrid)), z, s))
        names.extend([("log2", p, 1., r) for r in rgrid])
    for p in (1., 2., 4.):
        e, z, s = series.evaluate(p, 1., rgrid, "log3")
        models.append((e + math.log(.0003 / len(rgrid)), z, s))
        names.extend([("log3", p, 1., r) for r in rgrid])
    for r in rgrid:
        if series.expired():
            break
        e, z, s, p = series.continuous("log2", 1., r, .015 / len(rgrid))
        models.append((e, z, s))
        names.extend([("log2", pp, 1., r) for pp in p])
    return models, names


def build_high_order(series):
    models, names = [], []
    rgrid = np.geomspace(.025, 3, 13)
    for p, step, prior in [
        (5., 1., .004), (6., 1., .004), (6., 2., .006),
        (8., 1., .002), (8., 2., .003),
    ]:
        for family, factor in (("poly", 1.), ("geo_poly", .5)):
            e, z, s = series.evaluate(p, step, rgrid, family)
            models.append((e + math.log(prior * factor / len(rgrid)), z, s))
            names.extend([("high_" + family, p, step, r) for r in rgrid])
    return models, names


def combine_models(logs, zs, scales, names=None, noise=1e-14, details=False, loss_unit=None):
    valid = np.isfinite(logs) & np.isfinite(zs) & np.isfinite(scales) & (np.abs(zs) < 1e5)
    logs = np.where(valid, logs, -1e300)
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    scales = np.maximum(scales * .5, noise)
    keep = weights > weights.max() * 1e-9
    ww, zz, ss = weights[keep], zs[keep], scales[keep]
    order = np.argsort(zz)
    median = zz[order[np.searchsorted(np.cumsum(ww[order]) / ww.sum(), .5)]]
    choices = np.r_[zs[np.argsort(weights)[-60:]], median]
    # Integrated log-distance, using Cauchy approximations to the conditional
    # Student distributions, avoids averaging distinct plausible limits.
    costs = .5 * np.log((choices[:, None] - zz[None, :]) ** 2 + ss[None, :] ** 2)
    if CLIPPED_DECISION and loss_unit is not None and math.isfinite(loss_unit) and loss_unit > 0:
        costs = np.clip(costs - math.log(loss_unit), math.log(1e-12), 0)
    objectives = costs @ ww
    if CLIPPED_DECISION:
        tied = np.flatnonzero(objectives <= objectives.min() + 1e-12)
        selected = tied[np.argmin(np.abs(choices[tied] - median))]
    else:
        selected = np.argmin(objectives)
    pred = float(choices[selected])
    if DECISION == "median":
        pred = float(median)
    if details:
        print("models", len(weights), "selection", pred, file=sys.stderr)
        for i in np.argsort(weights)[-15:][::-1]:
            print("w%.4g z%.12g s%.3g %s" % (weights[i], zs[i], scales[i], names[i]), file=sys.stderr)
        for family in ("poly", "log", "mixed"):
            prob = sum(w for w, name in zip(weights, names) if name[0] == family)
            print(family, prob, file=sys.stderr)
    return pred


def estimate_normalized(x, y, noise=1e-14, details=False, loss_unit=None):
    logs, zs, scales, names = build_models(x, y, noise)
    return combine_models(logs, zs, scales, names, noise, details, loss_unit)


def estimate(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    center = float(y[0])
    magnitude = max(1., float(np.max(np.abs(y))))
    scale = float(np.max(np.abs(y - center)))
    if scale <= 2e-15 * magnitude:
        return center
    noise = max(1e-14, 4e-16 * magnitude / scale)
    normalized_x = x / x[-1]
    if np.any(normalized_x <= 0):
        return center
    normalized_y = (y - center) / scale
    pred = estimate_normalized(
        normalized_x, normalized_y, noise, loss_unit=max(1., abs(center)) / scale)
    value = center + scale * pred
    if not math.isfinite(value):
        return center
    return float(value)


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json"
    out = sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json"
    with open(inp, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    try:
        value = estimate(data["x"], data["y"])
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        value = float(data["y"][int(np.argmin(data["x"]))])
    if not math.isfinite(value):
        value = 0.0
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"estimate": value}, handle, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
