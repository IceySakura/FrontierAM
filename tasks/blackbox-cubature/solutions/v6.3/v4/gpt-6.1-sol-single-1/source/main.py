import json
import math
import signal
import sys
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import qmc
from features import indices, features
from kernels import global_kernel, kriging
from solver import solve


class Deadline(Exception):
    pass


def prefer_tensor(x, values):
    scale = float(np.std(values))
    if scale < 1e-14*max(1.0, abs(float(np.mean(values)))):
        return True
    y = (values-np.mean(values))/scale
    for degree in [3, 5, 7, 8]:
        a = features(x, indices(3, degree))
        q, r = np.linalg.qr(a, mode="reduced")
        if np.min(np.abs(np.diag(r))) < 1e-7*np.max(np.abs(np.diag(r))):
            continue
        residual = y-q@(q.T@y)
        leverage = np.sum(q*q, axis=1)
        error = np.sqrt(np.mean((residual/np.maximum(0.01, 1-leverage))**2))
        if error < 1e-8:
            return True
    p = features(x, indices(3, 2))
    for ell in [0.5, 1.0]:
        try:
            k = global_kernel(x, x, ell)
            k.flat[::len(x)+1] += 1e-11
            pred = kriging(k, p, y, 128, full=False)
            if np.sqrt(np.mean((pred-y[128:])**2)) < 1e-6:
                return True
        except (np.linalg.LinAlgError, ValueError):
            pass
    return False


def tensor(d, order):
    z, w = leggauss(order)
    z, w = (z+1)/2, w/2
    x = np.column_stack([a.ravel() for a in np.meshgrid(*([z]*d), indexing="ij")])
    ww = np.prod(np.stack(np.meshgrid(*([w]*d), indexing="ij")), axis=0).ravel()
    return x, ww


def main():
    line = sys.stdin.readline()
    if not line:
        return
    init = json.loads(line)
    d = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init["seed"]) % (2**32)
    best = [0.0]
    deadline = time.monotonic()+25.0

    def update(value):
        if math.isfinite(float(value)):
            best[0] = float(value)

    def timeout(signum, frame):
        raise Deadline()

    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 25.0)
    values = []

    def query(points):
        out = []
        for start in range(0, len(points), 512):
            batch = points[start:start+512]
            print(json.dumps({"type": "query", "points": batch.tolist()},
                             separators=(",", ":")), flush=True)
            reply = json.loads(sys.stdin.readline())
            out.extend(reply["values"])
            values.extend(reply["values"])
            update(np.mean(values))
        return np.asarray(out, dtype=float)

    try:
        if d == 2:
            order = max(1, math.isqrt(budget))
            x, weights = tensor(d, order)
            update(np.dot(weights, query(x)))
        else:
            power = max(0, budget.bit_length()-1)
            x = qmc.Sobol(d, scramble=True, seed=seed).random_base2(power)
            if d == 3 and budget >= 1984:
                pilot = query(x[:256])
                if prefer_tensor(x[:256], pilot):
                    gx, gw = tensor(d, 12)
                    update(np.dot(gw, query(gx)))
                else:
                    rest = query(x[256:])
                    y = np.concatenate((pilot, rest))
                    update(solve(x, y, update, deadline))
            else:
                y = query(x)
                update(solve(x, y, update, deadline))
    except Exception:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({"type": "result", "estimate": best[0]},
                     separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
