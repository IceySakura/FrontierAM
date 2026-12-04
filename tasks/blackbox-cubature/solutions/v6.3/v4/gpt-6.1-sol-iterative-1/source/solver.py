import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from free_spline import fit_free, predict_free, integrate_free
from kernels import fit_hyper, integrate
from projected import fit_projected, integrate_projected
from ridge import discover_directions, predict_surrogate, integrate_surrogate


def ensemble_weights(errors):
    cov = errors.T@errors/len(errors)
    cov /= max(float(np.trace(cov)/len(cov)), 1e-30)
    cov += np.eye(len(cov))*.015
    result = minimize(lambda w: (float(w@cov@w), 2*cov@w),
                      np.full(len(cov), 1/len(cov)), jac=True, method="SLSQP",
                      bounds=[(0., 1.)]*len(cov),
                      constraints=[{"type": "eq", "fun": lambda w: w.sum()-1,
                                    "jac": lambda w: np.ones(len(w))}],
                      options={"maxiter": 60, "ftol": 1e-9})
    weights = np.maximum(result.x, 0)
    return weights/weights.sum()


def estimate_ensemble(x, y, seed, deadline=None, nonlinear=True, projection=False,
                       checkpoint=None, keep_ppr=False, surrogate_models=None,
                       baseline_theta=None):
    start = time.monotonic()
    if deadline is None:
        deadline = start+24
    n = len(x)
    split = 1024 if n >= 1536 else n//2
    train, val = x[:split], x[split:]
    yt, yv = y[:split], y[split:]
    fallback = float(np.mean(y))
    records = []
    estimates = {}

    def add_gp(kind, nhyper=384, maxiter=38):
        if kind == "matern52" and baseline_theta is not None:
            theta = baseline_theta
        else:
            initial = None
            base = next((r["theta"] for r in records if r["name"] == "matern52"), None)
            if base is not None and kind != "matern52":
                initial = base.copy()
                factor = {"rbf": .8, "matern32": 1.3, "radmatern52": 1.2}.get(kind, 1.)
                initial[:x.shape[1]] += np.log(factor)
                if kind.startswith("rad"):
                    initial[x.shape[1]] = np.log(.3)
            theta, _ = fit_hyper(x[:nhyper], y[:nhyper], kind, maxiter=maxiter,
                                 reml=False, initial=initial,
                                 deadline=min(deadline-7, time.monotonic()+2.8))
        _, pred = integrate(train, yt, theta, kind, predict=val)
        if not np.all(np.isfinite(pred)):
            return
        records.append({"name": kind, "type": "gp", "theta": theta, "pred": pred})
        if kind == "matern52":
            estimates[kind] = float(integrate(x, y, theta, kind))

    try:
        add_gp("matern52", 512, 45)
        if estimates and np.isfinite(estimates["matern52"]):
            fallback = estimates["matern52"]
            if checkpoint is not None:
                checkpoint(fallback)
    except Exception:
        pass
    kinds = ("rbf", "radmatern52", "matern32", "matern72") if projection else (
        "rbf", "radmatern52", "matern32")
    for kind in kinds:
        if time.monotonic() > deadline-12:
            break
        try:
            add_gp(kind, 256, 26)
        except Exception:
            pass
    models = []
    ppr_record = None
    if nonlinear and time.monotonic() < deadline-9:
        try:
            degree = 6 if x.shape[1] == 3 else 3
            if surrogate_models is not None and split == 1024:
                models = surrogate_models
            else:
                _, _, models = discover_directions(
                    train, yt, seed, count=3, degree=degree, return_models=True,
                    deadline=min(deadline-7, time.monotonic()+3.5))
            if models:
                predictions = [predict_surrogate(val, m) for m in models]
                risks = [np.mean((p-yv)**2) for p in predictions]
                idx = int(np.argmin(risks))
                ppr_record = {"name": "ppr", "type": "ppr", "model": models[idx],
                              "pred": predictions[idx]}
                if keep_ppr:
                    records.append(ppr_record)
        except Exception:
            models = []
    best_gp_risk = min([np.mean((r["pred"]-yv)**2) for r in records if r["type"] == "gp"] or [np.var(y)])
    if models and projection and time.monotonic() < deadline-7:
        try:
            model0 = models[-1]
            risk = np.mean((predict_surrogate(val, model0)-yv)**2)
            if risk < best_gp_risk*2:
                residual = yt-predict_surrogate(train, model0)
                nh = min(512, split)
                base_theta, _ = fit_hyper(train[:nh], residual[:nh], maxiter=35, reml=False,
                                          deadline=min(deadline-5, time.monotonic()+2))
                w = model0["directions"]
                u = (train-.5)@w.T/np.abs(w).sum(axis=1)[None, :]+.5
                spline = BSpline(model0["knots"], np.eye(model0["nbasis"]), 3)
                width = model0["nbasis"]
                variances = [np.var(spline(u[:, j])@model0["hc"][j*width:(j+1)*width])
                             for j in range(len(w))]
                amps = np.array(variances)/max(np.var(residual), 1e-15)
                pm = fit_projected(train[:nh], yt[:nh], base_theta, w,
                                    maxiter=65, initial_amplitudes=amps,
                                    deadline=min(deadline-4, time.monotonic()+4))
                _, pred = integrate_projected(train, yt, pm, predict=val)
                if np.all(np.isfinite(pred)):
                    records.append({"name": "projected", "type": "projected",
                                    "model": pm, "pred": pred})
        except Exception:
            pass
    if ppr_record is not None and time.monotonic() < deadline-5:
        try:
            risk = np.mean((ppr_record["pred"]-yv)**2)
            if risk < best_gp_risk*.65:
                fm = fit_free(train, yt, ppr_record["model"]["directions"],
                               degree=ppr_record["model"]["degree"], nknots=12, maxiter=40,
                               deadline=min(deadline-3, time.monotonic()+4))
                if fm:
                    predictions = [predict_free(val, m) for m in fm]
                    risks = [np.mean((p-yv)**2) for p in predictions]
                    idx = int(np.argmin(risks))
                    if np.all(np.isfinite(predictions[idx])):
                        records.append({"name": "free", "type": "free",
                                        "model": fm[idx], "pred": predictions[idx]})
        except Exception:
            pass
    if not records:
        return fallback, {"models": [], "seconds": time.monotonic()-start}
    errors = np.column_stack([r["pred"]-yv for r in records])
    weights = ensemble_weights(errors)
    order = np.argsort(-weights)
    for idx in order:
        record = records[idx]
        name = record["name"]
        if name in estimates or weights[idx] < .05:
            continue
        if time.monotonic() > deadline-1.3:
            continue
        try:
            if record["type"] == "gp":
                estimate = integrate(x, y, record["theta"], name)
            elif record["type"] == "projected":
                estimate = integrate_projected(x, y, record["model"])
            else:
                model = record["model"]
                if record["type"] == "ppr":
                    if keep_ppr and time.monotonic() < deadline-4:
                        _, _, refit = discover_directions(
                            x, y, seed, degree=model["degree"], initial=model["directions"],
                            return_models=True, deadline=min(deadline-2, time.monotonic()+1.5))
                        if refit:
                            model = refit[-1]
                    residual = y-predict_surrogate(x, model)
                    estimate = integrate_surrogate(model)
                else:
                    residual = y-predict_free(x, model)
                    estimate = integrate_free(model)
                theta, _ = fit_hyper(x[split:split+384], residual[split:split+384],
                                     maxiter=35, reml=False,
                                     deadline=min(deadline-1, time.monotonic()+1.5))
                estimate += integrate(x, residual, theta)
            if np.isfinite(estimate) and abs(estimate-y.mean()) < max(6*np.std(y), 1e-5):
                estimates[name] = float(estimate)
        except Exception:
            pass
    valid = np.array([r["name"] in estimates for r in records])
    weights *= valid
    if weights.sum() > 0:
        weights /= weights.sum()
        value = sum(w*estimates.get(r["name"], 0.) for w, r in zip(weights, records))
        if np.isfinite(value):
            fallback = float(value)
    return fallback, {"models": [(r["name"], float(w), float(np.mean((r["pred"]-yv)**2)**.5))
                                 for r, w in zip(records, weights)],
                      "estimates": estimates, "seconds": time.monotonic()-start}
