import heapq
import json
import math
import signal
import sys
import time
import warnings

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre
from scipy.stats import qmc

import numerics
from numerics import Deadline, blend, design, gp_fit, indices, optimize_gp, regress
from regression import Fourier, Projection

warnings.filterwarnings("ignore")
best_estimate = 0.0


def alarm_handler(signum, frame):
    raise Deadline()


class Oracle:
    def __init__(self, init):
        self.dimension = int(init["dimension"])
        self.budget = int(init["budget"])
        self.used = 0
        self.values = []

    def __call__(self, points):
        global best_estimate
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.dimension:
            raise ValueError("invalid internal point shape")
        if len(points)+self.used > self.budget:
            raise ValueError("internal budget overrun")
        out = []
        for lo in range(0, len(points), 512):
            batch = np.clip(points[lo:lo+512], 0., 1.)
            print(json.dumps({"type": "query", "points": batch.tolist()},
                             separators=(",", ":")), flush=True)
            message = json.loads(sys.stdin.readline())
            value = np.asarray(message["values"], dtype=float)
            if len(value) != len(batch) or not np.all(np.isfinite(value)):
                raise ValueError("invalid function response")
            self.used += len(batch)
            self.values.extend(value.tolist())
            out.append(value)
            if self.used == len(batch):
                best_estimate = float(np.mean(value))
        return np.concatenate(out) if out else np.empty(0)


def low_dimension(oracle):
    global best_estimate
    n = int(math.sqrt(oracle.budget))
    z, w = roots_legendre(n)
    points = np.array(np.meshgrid((z+1)/2, (z+1)/2, indexing="ij")).reshape(2, -1).T
    weights = (w[:, None]*w[None, :]/4).ravel()
    pilot_n = min(17, n)
    ix = np.rint(np.linspace(0, n-1, pilot_n)).astype(int)
    which = (ix[:, None]*n+ix[None, :]).ravel()
    values = np.empty(n*n)
    values[which] = oracle(points[which])
    v = legvander(z[ix], pilot_n-1)*np.sqrt(2*np.arange(pilot_n)+1)[None, :]
    inv = np.linalg.inv(v)
    coeff = inv@values[which].reshape(pilot_n, pilot_n)@inv.T
    best_estimate = float(coeff[0, 0])
    std = float(np.sqrt(max(np.sum(coeff*coeff)-coeff[0, 0]**2, 0.)))
    adaptive = False
    if pilot_n == 17 and std > 1e-12*max(1., abs(coeff[0, 0])):
        middle = np.linalg.norm(coeff[12:])+np.linalg.norm(coeff[:, 12:])
        tail = np.linalg.norm(coeff[15:])+np.linalg.norm(coeff[:, 15:])
        adaptive = tail > .25*middle and middle < .12*std and tail > 1e-11*std
    if not adaptive:
        mask = np.ones(n*n, dtype=bool)
        mask[which] = False
        values[mask] = oracle(points[mask])
        best_estimate = float(weights@values)
        return

    # Embedded tensor rules choose both the next box and its split direction.
    xp = np.array([0., .434243749346802558, .774596669241483377, .960491268708020283])
    wp = np.array([.450916538658474142, .401397414775962223,
                   .268488089868333441, .104656226026467265])
    nodes = np.r_[-xp[:0:-1], xp]
    wk = np.r_[wp[:0:-1], wp]/2
    wg = np.array([0., 5/9, 0., 8/9, 0., 5/9, 0.])/2
    grid = np.array(np.meshgrid(nodes, nodes, indexing="ij")).reshape(2, -1).T
    wh = np.outer(wk, wk).ravel()
    wl = np.array([np.outer(wg, wk).ravel(), np.outer(wk, wg).ravel()])
    heap = []
    counter = 0

    def cell(lo, hi):
        nonlocal counter
        pts = (lo+hi)/2+grid*(hi-lo)/2
        y = oracle(pts)
        volume = np.prod(hi-lo)
        value = float(wh@y*volume)
        errors = np.abs(value-wl@y*volume)
        entry = (-float(errors.sum()), counter, lo, hi, value, int(np.argmax(errors)))
        counter += 1
        return entry

    first = cell(np.zeros(2), np.ones(2))
    heapq.heappush(heap, first)
    total = first[4]
    best_estimate = total
    while oracle.used+98 <= oracle.budget:
        _, _, lo, hi, value, axis = heapq.heappop(heap)
        middle = (lo[axis]+hi[axis])/2
        top = hi.copy()
        top[axis] = middle
        bottom = lo.copy()
        bottom[axis] = middle
        left, right = cell(lo, top), cell(bottom, hi)
        total += left[4]+right[4]-value
        heapq.heappush(heap, left)
        heapq.heappush(heap, right)
        best_estimate = float(total)


def high_dimension(oracle, seed):
    global best_estimate
    d, n = oracle.dimension, oracle.budget
    power = int(math.ceil(math.log2(max(n, 1))))
    x = qmc.Sobol(d, scramble=True, seed=seed % (2**32)).random_base2(power)[:n]
    y = oracle(x)
    best_estimate = float(np.mean(y))
    if n < 64 or np.std(y) < 1e-13*max(1., abs(best_estimate)):
        return
    nt = min(1536, 3*n//4)
    xt, yt, xv, yv = x[:nt], y[:nt], x[nt:], y[nt:]
    estimates, errors = [], []
    labels = []

    def add(label, estimate, error):
        global best_estimate
        if not np.isfinite(estimate) or not np.all(np.isfinite(error)):
            return
        if abs(estimate-y.mean()) > 4*max(float(y.std()), 1e-12):
            return
        estimates.append(float(estimate))
        errors.append(error)
        labels.append(label)
        best_estimate, _ = blend(estimates, errors)

    polynomial = None
    polynomial_error = float("inf")
    for degree in (2, 3, 4, 5, 6, 7):
        idx = indices(d, degree)
        if len(idx) > min(650, nt//2):
            break
        aa = design(x, idx)
        c = regress(aa[:nt], yt, 0.)
        error = aa[nt:]@c-yv
        cv = float(np.mean(error*error))
        if cv < polynomial_error:
            c = regress(aa, y, 0.)
            polynomial = (float(c[0]), error)
            polynomial_error = cv
        if cv < (3e-13*max(1., abs(float(y.mean())), float(y.std())))**2:
            best_estimate = polynomial[0]
            return
    if polynomial is not None:
        add("polynomial", *polynomial)
    for kind in ("rbf", "m52", "m32"):
        try:
            numerics.check_time()
            nh = min(384, nt)
            ls, noise = optimize_gp(xt[:nh], yt[:nh], kind)
            _, predict = gp_fit(xt, yt, ls, noise, kind)
            error = predict(xv)-yv
            estimate, _ = gp_fit(x, y, ls, noise, kind)
            add(kind, estimate, error)
        except Deadline:
            raise
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue

    for label, model in (("fourier", Fourier(16)), ("projection", Projection(7))):
        try:
            numerics.check_time()
            model.fit(xt, yt, xv, yv)
            if label == "projection":
                model.adapt_degree(xt, yt, xv, yv)
            error = model.predict(xv)-yv
            model.refit(x, y)
            add(label, model.integral(), error)
        except Deadline:
            raise
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue


def main():
    global best_estimate
    start = time.monotonic()
    signal.signal(signal.SIGALRM, alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, 27.)
    numerics.END_TIME = start+25.
    oracle = None
    try:
        init = json.loads(sys.stdin.readline())
        oracle = Oracle(init)
        if oracle.dimension == 2 and oracle.budget >= 100:
            low_dimension(oracle)
        else:
            high_dimension(oracle, int(init.get("seed", 0)))
    except Deadline:
        pass
    except Exception as exc:
        print("numerical fallback: "+type(exc).__name__, file=sys.stderr)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
    if not math.isfinite(best_estimate):
        best_estimate = float(np.mean(oracle.values)) if oracle and oracle.values else 0.
    if not math.isfinite(best_estimate):
        best_estimate = 0.
    print(json.dumps({"type": "result", "estimate": best_estimate},
                     separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
