import time

STARTED = time.monotonic()

import json
import os
import sys
import threading

import numpy as np

from gp import AnovaModel, RadialModel
from tensor import gauss_integrate
from timing import set_deadline
from metric import MetricModel
from nodes import make_points


ENSEMBLE_8D = True
LINEAR_CUBATURE = True
ANOVA_LINEAR_MEAN = True
BROAD_RELEVANCE = False
STABLE_ANOVA = True
REFINE_RELEVANCE = True


def safe_mean(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return 0.0
    scale = float(np.max(np.abs(a)))
    if scale == 0:
        return 0.0
    return float(scale * np.clip(np.mean(a / scale), -1.0, 1.0))


def posterior_integral(model, x, y):
    if LINEAR_CUBATURE:
        return model.integrate_poly(x, y, degree=1)
    return model.integrate(x, y)


def refine_relevance(model, x, y, started, loss=None):
    d = x.shape[1]
    if (not REFINE_RELEVANCE or model.nll >= -600 or time.monotonic() >= started + 15
            or not np.any(model.theta[d:2 * d] <= -7.9)):
        return loss
    if loss is None:
        loss = model.validation_loss(x, y)
    if time.monotonic() >= started + 15:
        return loss
    theta, nll = model.theta.copy(), model.nll
    old_wide = model.wide_bounds
    try:
        model.wide_bounds = True
        model.fit(x, y, ntrain=min(512, len(x)), maxiter=10, start=theta)
        candidate_loss = model.validation_loss(x, y)
        if (np.isfinite(candidate_loss) and candidate_loss <= 1.02 * loss
                and model.nll <= nll + 1e-6):
            return candidate_loss
    except Exception:
        pass
    model.theta, model.nll, model.wide_bounds = theta, nll, old_wide
    return loss


class Protocol:
    def __init__(self, init):
        self.budget = int(init["budget"])
        self.used = 0
        self.values = []
        self.lock = threading.Lock()
        self.finished = threading.Event()

    def finish(self, estimate):
        with self.lock:
            if self.finished.is_set():
                return
            if not np.isfinite(estimate):
                estimate = safe_mean(self.values)
            print(json.dumps({"type": "result", "estimate": float(estimate)}, separators=(",", ":")), flush=True)
            self.finished.set()

    def watchdog(self):
        if not self.finished.wait(max(0, STARTED + 26.0 - time.monotonic())):
            self.finish(safe_mean(self.values))
            os._exit(0)

    def query(self, x):
        result = []
        if self.used + len(x) > self.budget:
            raise ValueError("query budget exhausted")
        for start in range(0, len(x), 512):
            part = np.asarray(x[start:start + 512])
            with self.lock:
                if self.finished.is_set():
                    raise RuntimeError("calculation finished")
                print(json.dumps({"type": "query", "points": part.tolist()}, separators=(",", ":")), flush=True)
            answer = json.loads(sys.stdin.readline())
            vals = answer["values"]
            self.used += len(part)
            self.values.extend(vals)
            result.extend(vals)
        return np.asarray(result, dtype=float)


def main():
    started = time.monotonic()
    set_deadline(started + 16.0)
    init = json.loads(sys.stdin.readline())
    protocol = Protocol(init)
    threading.Thread(target=protocol.watchdog, daemon=True).start()
    d, n = int(init["dimension"]), int(init["budget"])
    try:
        if d == 2:
            estimate = gauss_integrate(protocol.query, d, n)
        else:
            x = make_points(d, n, int(init["seed"]), "sobol")
            y = protocol.query(x)
            if not np.all(np.isfinite(y)):
                raise ValueError("non-finite function value")
            scale = float(np.max(np.abs(y)))
            if scale == 0 or np.ptp(y / scale) < 8 * np.finfo(float).eps:
                protocol.finish(safe_mean(y))
                return
            multiplier = scale if scale > 1e6 or scale < 1e-6 else 1.0
            y = y / multiplier
            if d >= 8:
                model = AnovaModel("m52")
                model.linear_fit = ANOVA_LINEAR_MEAN
                model.wide_bounds = BROAD_RELEVANCE
                model.stable_assembly = STABLE_ANOVA
                model.fit(x, y, ntrain=min(512, n), maxiter=45)
                if ENSEMBLE_8D and model.nll < -600 and time.monotonic() < started + 10:
                    try:
                        smooth = AnovaModel("rbf")
                        smooth.linear_fit = ANOVA_LINEAR_MEAN
                        smooth.wide_bounds = BROAD_RELEVANCE
                        smooth.stable_assembly = STABLE_ANOVA
                        smooth.fit(x, y, ntrain=min(512, n), maxiter=40)
                        losses = np.array([model.validation_loss(x, y), smooth.validation_loss(x, y)])
                        if not np.all(np.isfinite(losses)):
                            raise ValueError("invalid validation loss")
                        models = [model, smooth]
                        best = int(np.argmin(losses))
                        losses[best] = refine_relevance(models[best], x, y, started, losses[best])
                        best = int(np.argmin(losses))
                        if losses[best] > 0.03 * max(float(np.var(y)), 1e-24):
                            _, estimate, _, _ = models[best].integrate_cv(x, y)
                        else:
                            ratios = losses / max(float(np.min(losses)), 1e-30)
                            weights = np.exp(-(ratios - 1) / 0.2)
                            estimates = [posterior_integral(models[j], x, y) if weights[j] > 1e-4 else 0.0
                                         for j in range(2)]
                            if not np.all(np.isfinite(estimates)):
                                raise ValueError("invalid model estimate")
                            weights[weights <= 1e-4] = 0
                            estimate = float(np.average(estimates, weights=weights))
                    except Exception:
                        full, corrected, mse, _ = model.integrate_cv(x, y)
                        estimate = (corrected if mse > 0.03 * max(float(np.var(y)), 1e-24)
                                    else (posterior_integral(model, x, y) if LINEAR_CUBATURE else full))
                else:
                    refine_relevance(model, x, y, started)
                    full, corrected, mse, _ = model.integrate_cv(x, y)
                    estimate = (corrected if mse > 0.03 * max(float(np.var(y)), 1e-24)
                                else (posterior_integral(model, x, y) if LINEAR_CUBATURE else full))
            else:
                model = RadialModel().fit(x, y, ntrain=min(512, n), maxiter=45)
                chosen = None
                if model.nll > -1.6 * min(512, n) and time.monotonic() < started + 10:
                    initial = np.r_[-model.theta[:d], np.zeros(d * (d - 1) // 2), model.theta[d]]
                    metric = MetricModel().fit(x, y, ntrain=min(512, n), maxiter=60, start=initial)
                    if metric.nll < model.nll - max(20, 2 * d * (d - 1)):
                        chosen = metric
                if chosen is not None:
                    estimate, _ = chosen.integrate(x, y, power=16, order=48)
                else:
                    estimate = posterior_integral(model, x, y)
            estimate *= multiplier
        if not np.isfinite(estimate):
            raise ValueError("non-finite integral")
    except Exception:
        estimate = safe_mean(protocol.values)
    protocol.finish(estimate)


if __name__ == "__main__":
    main()
