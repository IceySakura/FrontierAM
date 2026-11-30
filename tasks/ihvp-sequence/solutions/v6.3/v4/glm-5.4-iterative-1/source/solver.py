"""Online SPD sequence solver using rank-one recycled deflation."""

import time

import numpy as np


class Solver:
    def __init__(self, dimension, seed, options):
        self.d = int(dimension)
        self.rng = np.random.default_rng(seed)
        self.options = dict(options or {})
        self.previous = None
        self.basis = None
        self.start = None
        self.total_hvp = 0

    def _apply(self, r):
        if self.basis is None:
            return r.copy()
        coefficient = np.dot(self.basis, r)
        z = 0.02 * r
        z += (0.98 * coefficient) * self.basis
        return z

    def solve(self, hvp, b, context):
        if self.start is None:
            self.start = time.monotonic()
        b = np.asarray(b, dtype=np.float64)
        step = int(context.get("step", 0))
        steps = int(context.get("steps", 50))
        deadline = min(float(context.get("deadline", self.start + 28.0)),
                       self.start + 28.0)
        remaining_steps = max(1, steps - step)
        remaining_time = max(0.0, deadline - time.monotonic())
        stop_time = min(deadline, time.monotonic() + remaining_time / remaining_steps)
        cold_start = step == 0

        if self.previous is None:
            x = np.zeros_like(b)
            r = b.copy()
        else:
            x = self.previous.copy()
            hx = np.asarray(hvp(x), dtype=np.float64)
            self.total_hvp += 1
            r = b - hx
            # This is the initial energy difference relative to x=0, up to
            # the common reference-solution energy.
            warm_difference = -np.dot(x, b + r)
            if not np.isfinite(warm_difference) or warm_difference > 0.0:
                x.fill(0.0)
                r = b.copy()
                self.basis = None
                cold_start = True

        if cold_start:
            remaining_time = max(0.0, deadline - time.monotonic())
            log_kappa = float(np.log(max(1.0, float(context.get("L", 1.0)) /
                                           max(float(context.get("mu", 1.0)), 1e-300))))
            weight = float(np.clip(2.0 + 0.75 * (log_kappa / np.log(10.0) - 5.5),
                                   2.0, 3.5))
            stop_time = min(deadline, time.monotonic() +
                            remaining_time * weight / (weight + remaining_steps - 1))

        z = self._apply(r)
        p = z
        rz = np.dot(r, z)
        rr = np.dot(r, r)
        bnorm2 = np.dot(b, b)
        target = max(1e-300, bnorm2 * 1e-12)
        iterations = 0

        while iterations < 1000 and rr > target and time.monotonic() < stop_time:
            hp = np.asarray(hvp(p), dtype=np.float64)
            self.total_hvp += 1
            php = np.dot(p, hp)
            if not np.isfinite(php) or php <= 0.0 or not np.isfinite(rz) or rz <= 0.0:
                p = r.copy()
                hp = np.asarray(hvp(p), dtype=np.float64)
                self.total_hvp += 1
                php = np.dot(p, hp)
                rz = rr
            if not np.isfinite(php) or php <= 0.0:
                break
            alpha = rz / php
            x += alpha * p
            r -= alpha * hp
            z = self._apply(r)
            rr_new = np.dot(r, r)
            rz_new = np.dot(r, z)
            if not np.isfinite(rr_new) or not np.isfinite(rz_new) or rr_new <= 0.0:
                break
            beta = rz_new / rz
            rz = rz_new
            rr = rr_new
            p = z + beta * p
            iterations += 1

        if iterations > 0:
            last_direction = p
        if iterations > 0:
            norm2 = np.dot(last_direction, last_direction)
            if np.isfinite(norm2) and norm2 > 0.0:
                self.basis = last_direction / np.sqrt(norm2)
            else:
                self.basis = None

        if np.isfinite(x).all():
            estimate = x
            self.previous = x.copy()
        elif self.previous is not None and np.isfinite(self.previous).all():
            estimate = self.previous.copy()
        else:
            estimate = np.zeros_like(b)
            self.previous = estimate.copy()
        return estimate, {"iterations": iterations, "hvp": self.total_hvp}


def make_solver(dimension, seed, options):
    return Solver(dimension, seed, options)
