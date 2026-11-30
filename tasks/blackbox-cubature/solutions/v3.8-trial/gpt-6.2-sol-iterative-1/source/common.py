"""Quadrature, linear algebra, and the point-query client."""

import json
import math
import os
import signal
import sys
import time
import warnings

_START = time.monotonic()

import numpy as np
from scipy import linalg
from scipy.special import expit, ndtr, ndtri
from scipy.stats import qmc

from design import grouped


def log(*args):
    if os.environ.get("CUBATURE_DEBUG") == "1":
        print(*args, file=sys.stderr, flush=True)


class TimeToReturn(RuntimeError):
    pass


class Session:
    def __init__(self):
        init = json.loads(sys.stdin.readline())
        self.d = int(init["dimension"])
        self.budget = int(init["budget"])
        self.batch = min(4096, int(init["max_batch"]))
        self.used = 0
        limit = float(init["time_limit_s"])
        self.deadline = _START + limit - 1.3
        self.in_query = False
        self.expired = False
        self.rng = np.random.default_rng(np.random.SeedSequence([int(init["seed"]), 71841]))
        self.screen_rng = np.random.default_rng(np.random.SeedSequence([int(init["seed"]), 28333]))
        self.audit_rng = np.random.default_rng(np.random.SeedSequence([int(init["seed"]), 65071]))
        self.backup = None
        self.audit_data = None
        self.rare_seen = False

    def arm_deadline(self):
        def stop(_signum,_frame):
            self.expired=True
            if not self.in_query:
                raise TimeToReturn("wall-clock margin reached")
        signal.signal(signal.SIGALRM,stop)
        signal.setitimer(signal.ITIMER_REAL,max(.02,self.deadline-time.monotonic()))

    def stop_deadline(self):
        signal.setitimer(signal.ITIMER_REAL,0.)

    @property
    def remaining(self):
        return self.budget - self.used

    @property
    def seconds_left(self):
        return self.deadline - time.monotonic()

    def query(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != self.d or len(x) > self.remaining or not np.isfinite(x).all():
            raise ValueError("invalid query shape, size or coordinate")
        out = np.empty(len(x))
        for i in range(0,len(x),self.batch):
            if self.expired:
                raise TimeToReturn("wall-clock margin reached")
            self.in_query = True
            try:
                j = min(i+self.batch,len(x))
                pts = np.clip(x[i:j],-40,40)
                sys.stdout.write(json.dumps({"type":"query","points":pts.tolist()},
                                            separators=(",",":"),allow_nan=False)+"\n")
                sys.stdout.flush()
                reply = json.loads(sys.stdin.readline())
                self.used += j-i
                a = np.asarray(reply["values"],dtype=float)
                if a.shape != (j-i,) or not np.isfinite(a).all():
                    raise ValueError("invalid value response")
                out[i:j] = a
                if self.backup is None and len(a):
                    self.backup=float(np.mean(a))
            finally:
                self.in_query = False
        return out

    def result(self, value):
        if not math.isfinite(value):
            if self.backup is None or not math.isfinite(self.backup):
                raise ValueError("nonfinite estimate")
            value = self.backup
        print(json.dumps({"type": "result", "estimate": float(value)}, allow_nan=False), flush=True)


def sobol(rng, n, d):
    if d == 0:
        return np.empty((n, 0))
    q = qmc.Sobol(d, scramble=True, bits=42, rng=rng)
    if n & (n-1) == 0 and n:
        return q.random_base2(n.bit_length()-1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The balance properties")
        return q.random(n)


def gaussian(u):
    return ndtri(np.clip(u, 2.0**-43, 1 - 2.0**-43))


def normal_band(u,lo,hi,alpha=.24):
    """Sample a mixture of the full normal and its restriction to a band."""
    a,b = ndtr(lo),ndtr(hi)
    mass = np.maximum(1.e-12,b-a)
    left,right = alpha*a,alpha*b+1-alpha
    density = alpha+(1-alpha)/mass
    inside = (u>=left)&(u<right)
    mapped = np.where(inside,a+(u-left)/density,
                      np.where(u<left,u/alpha,(u-(1-alpha))/alpha))
    return gaussian(mapped),1/np.where(inside,density,alpha)


def normal(rng, n, d):
    return gaussian(sobol(rng, n, d))


def main_net(rng,n,d):
    return sobol(rng,n,d)


def unit(x, axis=-1):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1.e-30)


def rotation_from_first(v):
    v = unit(np.array(v))
    w = v.copy()
    w[0] += np.copysign(1., v[0])
    w = unit(w)
    r = np.eye(len(v)) - 2 * np.outer(w, w)
    if np.dot(r[:, 0], v) < 0:
        r[:, 0] *= -1
    return r


def basis(g, first=None, weight=None):
    g = np.asarray(g)
    if g.size == 0:
        return rotation_from_first(first) if first is not None else np.eye(g.shape[-1])
    if weight is not None:
        g = g * np.sqrt(np.maximum(weight, 0))[:, None]
    if first is None or np.linalg.norm(first) <= 1.e-13:
        return linalg.eigh(g.T @ g, check_finite=False)[1][:, ::-1]
    v = rotation_from_first(first)
    a = g @ v[:, 1:]
    v[:, 1:] = v[:, 1:] @ linalg.eigh(a.T @ a, check_finite=False)[1][:, ::-1]
    return v


def gradient(s, x, y=None, h=0.025, directions=None):
    if directions is None:
        directions = np.eye(s.d)
    m = len(directions)
    if y is None:
        y = s.query(x)
    hp = x[:, None, :] + h * directions[None, :, :]
    g = (s.query(hp.reshape(-1, s.d)).reshape(-1, m) - y[:, None]) / h
    return g


def ridge(a, y, penalty=0.02, mean=False):
    if len(y) == 0:
        return np.zeros(a.shape[1])
    ident = np.broadcast_to(penalty, (a.shape[1],)) * len(y)
    if a.shape[1] > len(y) * 1.4 and np.all(ident == ident[0]) and ident[0] > 0:
        k = a @ a.T
        k.flat[::len(y)+1] += ident[0]
        return a.T @ linalg.solve(k, y, assume_a="pos", check_finite=False)
    k = a.T @ a
    k.flat[::a.shape[1]+1] += ident
    return linalg.solve(k, a.T @ y, assume_a="pos", check_finite=False)


def logistic(a, y, lam=.002, weights=None, rounds=15):
    a = np.asarray(a)
    y = np.asarray(y, dtype=float)
    d = a.shape[1]
    lam = np.broadcast_to(lam, (d,)) * len(y)
    if weights is None:
        weights = np.ones(len(y))
    c = np.zeros(d)
    for _ in range(rounds):
        p = expit(a @ c)
        w = np.maximum(p * (1-p), 5.e-6) * weights
        h = a.T @ (w[:, None] * a)
        h.flat[::d+1] += lam
        dc = linalg.solve(h, a.T @ ((y-p)*weights) - lam*c, assume_a="pos", check_finite=False)
        c += dc / max(1., np.linalg.norm(dc) / 7.)
        if np.linalg.norm(dc) < 1.e-6:
            break
    return c


def boundary_normals(s, a, direction, label, width=.035, it=7, levels=None):
    """Implicit derivatives from parallel root differences in a random frame."""
    d = s.d
    basis, _ = linalg.qr(s.rng.normal(size=(d, d)))
    a = np.asarray(a)
    tbase = np.broadcast_to(direction, a.shape)
    delta = width * np.sqrt(d)
    off = (5.5 if levels is not None else 3.4) * width
    c = a[:, None, :] + delta * basis[None, :, :]
    step = tbase[:, None, :]
    lo = np.full(c.shape[:2], -off)
    hi = -lo
    if levels is None:
        pos0 = label((a - off*direction), s.query(a - off*direction))
    else:
        pos0 = np.ones(len(a),dtype=bool)
    for _ in range(it):
        mi = .5 * (lo + hi)
        x = (c + mi[:, :, None] * step).reshape(-1, d)
        y = s.query(x)
        yy = label(x,y).reshape(mi.shape) if levels is None else y.reshape(mi.shape)>levels[:,None]
        left = yy == pos0[:, None]
        lo[left], hi[~left] = mi[left], mi[~left]
    coord = -(.5 * (lo + hi)) / delta
    g = coord @ basis
    # The unperturbed line fixes the derivative scale in its own direction.
    den = np.sum(g*tbase, axis=1)
    g += (1 - den)[:, None] * tbase
    satur = np.mean(np.abs(coord) > (.95 * off / delta), axis=1)
    return g, satur


class Quadratic:
    """Hermite control; its target expectation is the fitted intercept."""
    def __init__(self, x, y, lam=0.01, bound=None, full=True):
        self.center = float(np.mean(y))
        d = x.shape[1]
        self.tr = np.triu_indices(d, 1)
        self.full = full
        self.bound = bound
        self.d = d
        a = self.features(x)
        self.coeff = ridge(a, y - self.center, lam)
        self.center = float(np.mean(y - a @ self.coeff))

    def features(self, x):
        lin = x
        sq = ((x*x-1) * (0.5**0.5))
        if self.full:
            return np.column_stack((lin, sq, x[:, self.tr[0]] * x[:, self.tr[1]]))
        return np.column_stack((lin, sq))

    def __call__(self, x):
        c, d = self.coeff, self.d
        out = self.center + x @ c[:d] + (0.5**0.5) * (x*x - 1) @ c[d:2*d]
        if self.full:
            h = np.zeros((d, d))
            h[self.tr] = c[2*d:]
            out += np.sum((x @ h) * x, axis=1)
        if self.bound is not None:
            out = np.clip(out, self.bound[0], self.bound[1])
        return out


def block_average(s,integrand,dimension,n,anti=False,exponent=1.):
    """Use dyadic blocks; each summand's Gaussian/uniform marginal is unchanged."""
    value, mass, done = 0.,0.,0
    while n > 0:
        m = 1 << (n.bit_length()-1)
        if m > 8192:
            m = 8192
        k = m//2 if anti and m>=2 else m
        u = main_net(s.rng,k,dimension)
        if anti and m >= 2:
            u = np.concatenate((u, 1 - u))
        yy = np.asarray(integrand(u))
        w = m**exponent
        value += w*float(yy.mean())
        mass += w
        done += m
        n -= m
        if s.seconds_left < 3 and done >= 256:
            break
    return value/mass if done else float("nan")


def nominal(s, v, model=None, mean=None, anti=False, n=None):
    d = s.d
    n = s.remaining if n is None else min(s.remaining, n)
    if n <= 0:
        return s.backup
    if model is not None and mean is None:
        mean = model.center

    def run(u):
        z = gaussian(u) @ v.T
        y = s.query(z)
        if model is not None:
            y = y - model(z) + mean
        s.backup = float(y.mean())
        return y

    return block_average(s,run,d,n,anti=anti)


def solve_brackets(s, a, b, ya, yb, label, it=12):
    """Refine parallel brackets; the a endpoint must be in the positive phase."""
    for _ in range(it):
        c = 0.5 * (a + b)
        yc = s.query(c)
        good = label(c, yc)
        a[good], ya[good] = c[good], yc[good]
        b[~good], yb[~good] = c[~good], yc[~good]
    return 0.5 * (a + b), a, b, ya, yb
