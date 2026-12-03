#!/usr/bin/env python3
"""Oracle-budgeted submodular minimization."""
from __future__ import annotations

import base64
import json
import os
import sys
import time

START = time.monotonic()

import numpy as np


class OracleDeadline(Exception):
    """The soft deadline is too close for another request."""


class Oracle:
    def __init__(self, init: dict, start: float):
        self.n = int(init["n"])
        self.budget = int(init["budget"])
        self.rng = np.random.default_rng(31337 + self.n * 17 + self.budget * 97)
        self.used = 0
        self.start = start
        self.limit = float(init.get("time_limit_s", 30))
        self.width = (self.n + 7) // 8
        self.bits = [1 << i for i in range(self.n)]
        self.full = (1 << self.n) - 1
        self.cache = {0: 0.0, self.full: 0.0}
        self.best = 0
        self.value = 0.0
        self.latency = 0.0

    def remaining(self):
        return self.budget - self.used

    def query(self, sets):
        sets = list(sets)
        missing = list(dict.fromkeys(s for s in sets if s not in self.cache))
        if len(missing) > self.remaining():
            missing = missing[:self.remaining()]
        for begin in range(0, len(missing), 256):
            part = missing[begin:begin + 256]
            elapsed = time.monotonic() - self.start
            if elapsed + max(0.7, 1.8 * self.latency * len(part)) >= self.limit:
                raise OracleDeadline
            self.used += len(part)
            msg = {"op": "eval_bits", "count": len(part), "bits_b64": base64.b64encode(
                b"".join(s.to_bytes(self.width, "little") for s in part)
            ).decode("ascii")}
            start = time.monotonic()
            print(json.dumps(msg, separators=(",", ":")), flush=True)
            values = json.loads(sys.stdin.readline())["values"]
            dt = (time.monotonic() - start) / len(part)
            self.latency = dt if self.latency == 0 else 0.8 * self.latency + 0.2 * dt
            for s, v in zip(part, values, strict=True):
                self.cache[s] = v
                if v < self.value:
                    self.value, self.best = v, s
        return np.array([self.cache.get(s, np.nan) for s in sets])

    def mask(self, s):
        return np.array([bool(s & b) for b in self.bits])

    def from_mask(self, x):
        return sum(self.bits[i] for i in np.flatnonzero(x))

    def star(self, s):
        vals = self.query([s] + [s ^ b for b in self.bits])
        return (vals[1:] - vals[0]) * np.where(self.mask(s), -1, 1)

    def result(self):
        print(json.dumps({"op": "result", "subset": [i for i, b in enumerate(self.bits)
                                                    if b & self.best]}), flush=True)


def debug(*args):
    if os.environ.get("SFM_DEBUG"):
        print(*args, file=sys.stderr, flush=True)


class Search:
    report = staticmethod(debug)

    def __init__(self, o: Oracle):
        self.o, self.n = o, o.n
        self.rng = np.random.default_rng(65537 + o.n * 123 + o.budget * 17)
        self.frames = {}
        self.scanned = set()
        self.low = self.high = None
        self.symmetric = self.quadratic = False

    def set_endpoints(self, low, high):
        self.low, self.high = low, high
        self.width = self.low - self.high
        scale = max(1e-15, float(np.nanmax(np.abs(self.width))))
        self.width = np.maximum(self.width, 1e-12 * scale)
        self.mid = 0.5 * (self.low + self.high)
        self.base_scores = [self.mid / self.width ** p for p in (0.48, 1, 0, 0.75)]

    def endpoints(self):
        if self.high is None:
            self.high = -self.o.query(self.o.full ^ b for b in self.o.bits)
        self.set_endpoints(self.o.query(self.o.bits), self.high)

    def frame(self, s):
        if s not in self.frames:
            g = self.o.star(s)
            self.frames[s] = g
        return self.frames[s]

    def scan(self, scores, grid=12, lo=0.08, hi=0.92, extra=()):
        o, n = self.o, self.n
        sets = []
        for v in scores:
            order = tuple(np.argsort(v, kind="stable"))
            if order in self.scanned:
                continue
            self.scanned.add(order)
            prefixes = [0]
            for j in order:
                prefixes.append(prefixes[-1] | o.bits[j])
            counts = {int(round(p * n)) for p in np.linspace(lo, hi, grid)}
            k = np.count_nonzero(v < 0.)
            counts.update(k + h for h in extra)
            counts.add(k)
            sets += [prefixes[j] for j in sorted(counts) if 0 < j < n]
        o.query(sets)

    def best_interior(self, minsize=0.09):
        o = self.o
        p = int(minsize * self.n)
        opts = (s for s in o.cache if p <= s.bit_count() <= self.n - p)
        return min(opts, key=o.cache.__getitem__, default=o.best)

    def test_structure(self):
        o, n = self.o, self.n
        masks = [self.rng.random(n) < p for p in (0.31, 0.49, 0.63)]
        sets = [o.from_mask(x) for x in masks]
        val = o.query(sets + [o.full ^ s for s in sets])
        residual = (val[:3] - val[3:]) - 2 * (np.array(masks) @ self.mid)
        self.symmetric = bool(np.max(np.abs(residual)) < 1e-8 * sum(self.width))
        debug("complement-linear", self.symmetric, "scale quantiles",
              np.round(np.quantile(self.width, [0, .1, .5, .9, 1]), 3))

    def polish(self, q):
        """Greedy coordinate descent, ordered by recent contextual gains."""
        o = self.o
        to = min(o.budget, o.used + q)
        s = o.best
        if s in (0, o.full):
            return
        prev = dict(self.frames)
        n = self.n
        seen_at = [-1] * n
        for cycle in range(4):
            if o.used >= to:
                break
            if prev:
                near = min(prev, key=lambda a: (a ^ s).bit_count())
                g = prev[near]
            else:
                g = self.mid
            signs = np.where(o.mask(s), -1, 1)
            order = np.argsort(signs * g + 1e-9 * self.rng.standard_normal(n), kind="stable")
            changed = False
            for i in order:
                if o.used >= to:
                    break
                if seen_at[i] == s:
                    continue
                v = o.query([s ^ o.bits[i]])[0]
                if not np.isfinite(v):
                    return
                seen_at[i] = s
                if v < o.cache[s] - 2e-13 * max(1, abs(o.cache[s])):
                    s ^= o.bits[i]
                    changed = True
                    seen_at[i] = s
            if not changed:
                break
        debug("polish", o.used, o.value)

    def run(self):
        from interior import interior_route
        from repair import finish

        interior_route(self)
        finish(self)


def main():
    line = sys.stdin.readline()
    if not line:
        return
    o = Oracle(json.loads(line), START)
    try:
        if o.n >= 16 and o.budget >= 3 * o.n:
            Search(o).run()
        else:
            o.query(o.bits)
    except (OracleDeadline, np.linalg.LinAlgError) as e:
        debug(type(e).__name__)
    o.result()


if __name__ == "__main__":
    main()
