"""Anytime implementation of THEORY.md; algebra is rational on oracle replies."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from oracle import BudgetEnd, Oracle


def best(items):
    return min(items, key=lambda pair: (pair[1], pair[0]))


def repeat_steps(x, rate, order, remaining):
    # Before the first clipping or adjacent-order event the same queried
    # prefixes give the same update. The next iterate rechecks the order.
    event = None

    def record(t):
        nonlocal event
        if event is None or t < event:
            event = t

    for i, v in enumerate(rate):
        if v > 0:
            record((1 - x[i]) / v)
        elif v < 0:
            record(x[i] / -v)
    for i, j in zip(order, order[1:]):
        v = rate[j] - rate[i]
        if v > 0:
            record((x[i] - x[j]) / v)
    if event is None:
        return remaining
    if isinstance(event, Fraction):
        ceil = (event.numerator + event.denominator - 1) // event.denominator
    else:
        ceil = int(event)
    return min(remaining, max(1, ceil))


def mix_support(y, g, ones, free):
    """Line search for the best affine lower bound over the current face."""
    d = [u-v for u,v in zip(g,y)]
    slope = sum(d[i] for i in ones)
    events = []
    for i in free:
        if y[i] < 0 or (y[i] == 0 and d[i] < 0):
            slope += d[i]
        if d[i]:
            t = -y[i]/d[i]
            if 0 < t < 1:
                events.append((t, abs(d[i])))
    t = Fraction(0)
    if slope > 0:
        t = Fraction(1)
        for point, loss in sorted(events):
            slope -= loss
            if slope <= 0:
                t = point
                break
    return [v+t*d0 for v,d0 in zip(y,d)]


class SplitSolver:
    def __init__(self, o, kappa):
        self.o = o
        self.kappa = kappa
        val = o.query([0, o.full, 1, o.full ^ 1])
        s = (Fraction(val[2]) + Fraction(val[3]) - Fraction(val[0]) - Fraction(val[1])) / (o.n - 1)
        if s <= 0:
            raise BudgetEnd
        self.a = s / (4 * kappa)
        self.H = kappa * s
        self.K = 4 * kappa * kappa
        self.C = 5 * self.K + 3
        self.J = 128 * self.C * o.n.bit_length()
        self.steps = self.K**2 * self.J**4
        if o.budget < self.steps:
            o.stop = min(o.stop, time.monotonic() + 4.0)

    def hvals(self, fixed, local_sets, t):
        vals = self.o.query([fixed | S for S in local_sets])
        return [Fraction(v) + self.a * (S.bit_count() - t)**2
                for S, v in zip(local_sets, vals)]

    def approx(self, fixed, bits, whole, t, delta, eta):
        m = len(bits)
        vals = self.hvals(fixed, [0, whole, *bits, *[whole ^ bit for bit in bits]], t)
        h0, hm = vals[:2]
        u = [v - h0 for v in vals[2:m + 2]]
        l = [hm - v for v in vals[m + 2:]]
        face = [1 if upper <= 0 else 0 if lower >= 0 else -1
                for lower, upper in zip(l, u)]
        free = [i for i, f in enumerate(face) if f == -1]
        ones = [i for i, f in enumerate(face) if f == 1]
        x = [-lower / (upper - lower) if f == -1 else Fraction(f)
             for f, lower, upper in zip(face, l, u)]
        incumbent = min((0, h0), (whole, hm), key=lambda pair: (pair[1], pair[0]))
        remaining = self.steps
        warm = 4
        dual, direction = None, None
        while remaining or warm:
            if time.monotonic() >= self.o.stop:
                raise BudgetEnd
            order = sorted(range(m), key=lambda i: (-x[i], i))
            chain = [0]
            for i in order:
                chain.append(chain[-1] | bits[i])
            vv = self.hvals(fixed, chain, t)
            incumbent = best([incumbent, best(zip(chain, vv))])
            g = [0] * m
            for i, v, w in zip(order, vv, vv[1:]):
                g[i] = w - v
            lb = h0 + sum(g[i] for i in ones) + sum(min(0, g[i]) for i in free)
            if warm:
                dual = g if dual is None else mix_support(dual, g, ones, free)
                lb = max(lb, h0 + sum(dual[i] for i in ones) +
                         sum(min(0, dual[i]) for i in free))
            if incumbent[1] <= lb + delta:
                break
            if warm:
                warm -= 1
                if warm == 3:
                    direction = g
                    P = incumbent[0]
                    trial = [i for i in reversed(order) if P & bits[i]]
                    trial += [i for i in reversed(order) if not P & bits[i]]
                    for j, i in enumerate(trial):
                        if face[i] == -1:
                            x[i] = Fraction(m-j,m+1)
                else:
                    if warm == 2:
                        direction = [(v+w)/2 for v,w in zip(direction,g)]
                    else:
                        d = [v-w for v,w in zip(g,direction)]
                        g2 = sum(d[i]**2 for i in free)
                        if g2:
                            step = min(Fraction(1), max(Fraction(0),
                                       -sum(direction[i]*d[i] for i in free)/g2))
                            direction = [v+step*d0 for v,d0 in zip(direction,d)]
                    size = max((abs(direction[i]) for i in free), default=Fraction(0))
                    if size:
                        for i in free:
                            x[i] = Fraction(1,2) - direction[i]/(2*size)
                continue
            rate = [0] * m
            for i in free:
                v = -eta * g[i]
                if not ((x[i] <= 0 and v < 0) or (x[i] >= 1 and v > 0)):
                    rate[i] = v
            steps = repeat_steps(x, rate, order, remaining)
            remaining -= steps
            for i in free:
                x[i] = min(1, max(0, x[i] + steps * rate[i]))
        return incumbent[0]

    def bound(self, fixed, bits, P, t, r, upper):
        toggles = [b for b in bits if (not bool(b & P)) == upper]
        vals = self.hvals(fixed, [P, *[P ^ b for b in toggles]], t)
        theta = (5 * self.H + 2 * self.a) * r
        return P ^ sum(b for b, v in zip(toggles, vals[1:]) if v - vals[0] <= theta)

    def solve(self, fixed, bits):
        m = len(bits)
        whole = sum(bits)
        if m <= 8:
            masks = [fixed]
            for b in bits:
                masks += [S | b for S in masks]
            return best(zip(masks, self.o.query(masks)))
        r = Fraction(m, self.J)
        delta = self.a * r * r
        eta = delta / (self.H**2 * m**3)

        def approx(t):
            return self.approx(fixed, bits, whole, Fraction(t), delta, eta)

        def lower(t, P):
            U = self.bound(fixed, bits, P, t, r, True)
            return fixed, tuple(b for b in bits if b & U)

        def upper(t, P):
            D = self.bound(fixed, bits, P, t, r, False)
            return fixed | D, tuple(b for b in bits if not (b & D))

        P = approx(0)
        p = P.bit_count()
        if 3 * p >= m:
            children = [upper(0, P)]
        else:
            Q = approx(m)
            if 3 * Q.bit_count() <= 2 * m:
                children = [lower(m, Q)]
            else:
                lo, hi = Fraction(0), Fraction(m)
                while hi - lo > r:
                    t = (lo + hi) / 2
                    W = approx(t)
                    s = 3 * W.bit_count()
                    if m <= s <= 2 * m:
                        lo = hi = t
                        P = Q = W
                        break
                    if s < m:
                        lo, P = t, W
                    else:
                        hi, Q = t, W
                children = [lower(lo, P), upper(hi, Q)]
        # Under the promise this guard is never hit. It prevents a loop on
        # an out-of-class input or an oracle rounded enough to break the promise.
        if any(len(child_bits) >= m for _, child_bits in children):
            raise BudgetEnd
        return best(self.solve(A, R) for A, R in children)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kappa", type=int, default=4096)
    args = parser.parse_args()
    if args.kappa < 1:
        parser.error("--kappa is a positive integer")
    line = sys.stdin.readline()
    if not line:
        return
    o = Oracle(json.loads(line), balanced=False)
    try:
        if o.n < 2:
            o.query([0, o.full], partial=True)
        elif o.n <= 8:
            o.query(range(o.full + 1), partial=True)
        else:
            S, _ = SplitSolver(o, args.kappa).solve(0, o.bits)
            o.best = S
    except BudgetEnd:
        pass
    o.output()


if __name__ == "__main__":
    main()
