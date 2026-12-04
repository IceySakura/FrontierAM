"""Budgeted black-box cubature on the unit cube."""

import json
import math
import signal
import sys
import time

import numpy as np
from scipy.stats import qmc

from amplitude import improve as improve_amplitudes
from edges import contribution, coordinate_splits, highdim_scout
from kernel import integrate as kernel_integrate
from kinks import highdim_hinges
from localpeak import detect as detect_peak, learn as fit_peak
from plane import integrate as plane_integrate
from profiles import from_scout
from spectral import curvature_samples, eigensystem, gradient_samples


class Oracle:
    def __init__(self, d, budget):
        self.d = d
        self.left = budget
        self.sum = 0.0
        self.count = 0
        self.saved = None
        self.deadline = time.monotonic()+24.

    def arm(self):
        dt = self.deadline-time.monotonic()
        if dt<=0:
            raise TimeoutError("cubature time limit approaching")
        signal.setitimer(signal.ITIMER_REAL,dt)

    def __call__(self, x):
        x = np.ascontiguousarray(x, dtype=float).reshape(-1, self.d)
        if len(x) > self.left or not np.isfinite(x).all():
            raise ValueError("invalid cubature query")
        x = np.clip(x, 0.0, 1.0)
        out = np.empty(len(x))
        for i in range(0, len(x), 512):
            p = x[i:i + 512]
            # Never interrupt a JSON exchange halfway through a line or
            # while the evaluator has an outstanding reply to deliver.
            signal.setitimer(signal.ITIMER_REAL,0)
            if time.monotonic() >= self.deadline:
                raise TimeoutError("cubature time limit approaching")
            print(json.dumps({"type": "query", "points": p.tolist()}, separators=(",", ":")), flush=True)
            reply = json.loads(sys.stdin.readline())
            if reply["type"] != "values" or len(reply["values"]) != len(p):
                raise ValueError("invalid oracle reply")
            v = np.asarray(reply["values"], dtype=float)
            out[i:i + len(p)] = v
            good = v[np.isfinite(v)]
            self.count += len(good)
            self.sum += float(good.sum())
            self.left -= len(p)
            self.arm()
        return out

    def fallback(self):
        if self.saved is not None:
            return self.saved
        return self.sum / self.count if self.count else 0.0

    def save(self, value):
        if math.isfinite(float(value)):
            self.saved = float(value)


def sobol(d, n, seed):
    return qmc.Sobol(d, scramble=True, seed=seed).random_base2((n - 1).bit_length())[:n]


def high_dim(oracle, d, budget, seed):
    spectrum = None
    jets = None
    if budget >= 1600:
        xp, yp, models = highdim_scout(oracle, d, np.random.default_rng(seed))
        models = improve_amplitudes(oracle, models, d, seed)
        models.extend(highdim_hinges(oracle,xp,yp,models,seed))
        if oracle.left >= 1165 and len(xp)>=11:
            centers = xp[5::11][:max(12,2*d)]
            base = yp[5::11][:len(centers)]
            def correction(p):
                return contribution(models,p)
            g = gradient_samples(oracle,centers,base-correction(centers),correction=correction)
            spectrum = eigensystem(g)
            hess = None
            if d >= 5 and oracle.left >= (1480 if d==5 else 1640):
                i = np.arange(0,len(g),2)[:(6 if d==8 else 7)]
                hess = curvature_samples(oracle,centers[i],base[i]-correction(centers[i]),g[i],correction)
            jets = centers,g,hess
    else:
        xp, yp, models = np.empty((0, d)), np.empty(0), []
    cuts = coordinate_splits(models,d)
    profiles = from_scout(xp,yp-contribution(models,xp),d) if d>=5 and not any(len(c)>2 for c in cuts) else None
    candidates = sobol(d, oracle.left, seed)
    trend = None
    xlocal = np.empty((0,d))
    ylocal = np.empty(0)
    if d==3 and oracle.left>=1340:
        first = candidates[:928]
        v = oracle(first)
        f0 = lambda p: contribution(models,p)
        box = detect_peak(oracle,first,v-f0(first),f0)
        if box is not None:
            nloc = min(302,max(82,oracle.left*3//5))
            xlocal = box[0]+(box[1]-box[0])*sobol(d,nloc,seed ^ 0x6139f1)
            ylocal = oracle(xlocal)
            trend = fit_peak(first,v-f0(first),xlocal,ylocal-f0(xlocal),box)
        tail = candidates[len(first):len(first)+oracle.left]
        x = np.r_[first,tail]
        y = np.r_[v,oracle(tail)]
    else:
        x = candidates
        y = oracle(x)
    oracle.save(np.mean(y))
    if len(y) < 80:
        return float(np.mean(y))
    n = len(x)
    x = np.r_[x, xp, xlocal]
    y = np.r_[y, yp, ylocal] - contribution(models, x)
    shift = sum(m.integral() for m in models)
    if trend is not None:
        y -= trend.evaluate(x)
        shift += trend.integral()
        spectrum,jets = None,None
    oracle.save(np.mean(y[:n])+shift)
    return kernel_integrate(x,y,cuts,n,spectrum,jets=jets,profiles=profiles)+shift


def stop_waiting(signum, frame):
    raise TimeoutError("cubature time limit approaching")


def main():
    init = json.loads(sys.stdin.readline())
    d = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init["seed"])
    oracle = Oracle(d, budget)
    signal.signal(signal.SIGALRM,stop_waiting)
    try:
        oracle.arm()
        if budget <= 0:
            value = 0.0
        elif d == 2:
            value = plane_integrate(oracle, budget, seed)
        else:
            value = high_dim(oracle, d, budget, seed)
        value = float(value)
        if not math.isfinite(value):
            value = oracle.fallback()
    except Exception:
        value = oracle.fallback()
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    if not math.isfinite(value):
        value = 0.0
    print(json.dumps({"type": "result", "estimate": value}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
