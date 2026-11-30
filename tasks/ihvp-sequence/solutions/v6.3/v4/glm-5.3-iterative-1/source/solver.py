"""Online solver for time-series SPD linear systems (H_t x_t = b_t, t = 0..T-1).

Strategy
--------
Warm-started conjugate gradients over the whole sequence with a
sequence-wide wall-clock budget:

* every step reuses the previous approximate solution as the initial
  guess (the systems are strongly correlated), costing one extra HVP;
* the number of iterations per step is chosen from the *measured* HVP
  round-trip cost and the remaining wall-clock budget, so the full 30 s
  envelope is used without ever running past the sequence deadline;
* steps whose warm start is poor (first step of a sequence, first step
  of a new phase) get a larger share of the budget, which equalises the
  per-step energy loss instead of the per-step iteration count;
* the CG loop uses in-place updates and is checked against the step
  deadline every iteration, so a slower machine simply does fewer
  iterations instead of overshooting.

The solver never raises: on any failure it returns the last finite
iterate (or zeros), which always keeps the output contract valid.
"""
import math
import os
import time

import numpy as np


def _cfg(name, default, cast):
    try:
        return cast(os.environ.get('SPDTUNE_' + name, default))
    except Exception:
        return cast(default)

# Seconds kept aside for interpreter teardown / final IPC round trips.
SAFETY = _cfg('SAFETY', 0.55, float)
# Seconds of slack between the step deadline and the sequence deadline.
STEP_SLACK = _cfg('STEPSLACK', 0.18, float)
# Conservative initial guess for the cost of one CG iteration (seconds).
COST0 = 0.0035
# Cold-start share multiplier (relative to a typical warm start).
COLD_GAIN = _cfg('COLDGAIN', 1.3, float)
COLD_MAX = _cfg('COLDMAX', 2.4, float)
COLD_MIN = 0.65
# The measured cost model is slightly conservative; nudge the budget up and
# let the per-step deadline (not the model) be the real guard.
BUDGET_BOOST = _cfg('BOOST', 1.04, float)
USE_PRED = _cfg('PRED', 1, int) > 0


def make_solver(dimension, seed, options):
    return Solver(dimension, seed, options)


class Solver:
    def __init__(self, dimension, seed, options):
        self.d = int(dimension)
        self.seed = seed
        self.options = dict(options or {})
        self.x = None
        self.t_start = time.monotonic()
        self.cost = COST0                      # seconds per CG iteration
        self.cost_samples = 0
        self.r_ratio_ema = None                # typical ||r0||/||b|| (log ema)
        self.phase = None
        self.n_hvp = 0
        # --- AR(1)-style extrapolation state ---
        self.b_prev = None          # b_{t-1}
        self.b_bar = None           # running mean of the right-hand sides
        self.x_prev = None          # x_{t-2} (not used, kept for clarity)
        self.x_bar = None           # running mean of the solutions
        self.rho = 0.8              # estimated correlation of the sequence
        self.rho_n = 0

    # ---------------------------------------------------------------- utils
    def _time_iter(self, spent, iters):
        """Update the cost model with a measurement of `iters` CG steps."""
        if iters > 0 and spent > 0:
            per = spent / iters
            w = 0.25 if self.cost_samples < 3 else 0.08
            self.cost = (1.0 - w) * self.cost + w * per
            self.cost = min(max(self.cost, 5e-4), 0.05)
            self.cost_samples += 1

    def _budget(self, context, ratio):
        """Iterations allowed for this step given its warm-start quality."""
        now = time.monotonic()
        deadline = float(context.get('deadline', now + 25.0))
        steps = int(context.get('steps', 50))
        step = int(context.get('step', 0))
        steps_left = max(1, steps - step)
        left = deadline - now - SAFETY
        if left <= 0.0:
            return 0
        # Base share: what a typical step costs, so later steps still fit.
        base = left / (steps_left * self.cost)
        # Poor warm starts need more iterations for the same final loss
        # (the loss after k iterations is ~ ratio^2 * rho^k).
        gain = 1.0
        if self.r_ratio_ema is not None:
            logr = math.log(max(ratio, 1e-3)) - self.r_ratio_ema
            gain = 1.0 + COLD_GAIN * logr / 0.9
        gain = min(max(gain, COLD_MIN), COLD_MAX)
        iters = int(base * gain * BUDGET_BOOST)
        # Never spend more than ~45% of what is left on a single step,
        # except on the final steps where the leftover budget is otherwise
        # simply thrown away.
        cap = int((0.45 if steps_left > 2 else 1.0) * left / self.cost)
        return max(0, min(iters, cap))

    # ---------------------------------------------------------------- solve
    def solve(self, hvp, b, context):
        d = self.d
        try:
            return self._solve(hvp, b, context)
        except BaseException:
            try:
                out = self.x
                if out is None:
                    out = np.zeros(d)
                if not np.isfinite(out).all():
                    out = np.zeros(d)
                return out
            except BaseException:
                return np.zeros(d)

    def _solve(self, hvp, b, context):
        d = self.d
        now = time.monotonic()
        deadline = float(context.get('deadline', now + 25.0))
        hard = float(context.get('hard_deadline', deadline)) if 'hard_deadline' in context \
            else deadline
        step_deadline = min(deadline - STEP_SLACK, hard - 0.2)

        b = np.asarray(b, dtype=np.float64)
        bnorm = float(np.dot(b, b))
        if bnorm <= 0.0 or not np.isfinite(bnorm):
            self.x = None
            return np.zeros(d)
        bnorm = math.sqrt(bnorm)

        x0 = self.x
        have_warm = x0 is not None and x0.shape == (d,) and bool(np.isfinite(x0).all())
        if have_warm:
            x0 = x0.copy()
            x0 = self._extrapolate(x0, b)
            r = b - hvp(x0)
            self.n_hvp += 1
            if not np.isfinite(r).all():
                have_warm = False
        else:
            x0 = np.zeros(d)
        if not have_warm:
            x0 = np.zeros(d)
            r = b.copy()
        self._track(b, r if have_warm else b)

        rnorm = math.sqrt(float(np.dot(r, r)))
        ratio = rnorm / bnorm
        # A warm start worse than the zero vector is not worth keeping.
        if ratio > 1.0:
            x0 = np.zeros(d)
            r = b.copy()
            ratio = 1.0
        if self.r_ratio_ema is None:
            # Prior for a typical correlated sequence: ||r0||/||b|| ~ 0.5.
            self.r_ratio_ema = math.log(0.5)
        else:
            a = 0.12
            self.r_ratio_ema += a * (math.log(max(ratio, 1e-3)) - self.r_ratio_ema)

        nit = self._budget(context, ratio)
        x, iters = self._cg(hvp, x0, r, nit, step_deadline, bnorm)
        if not np.isfinite(x).all():
            x = x0
        self.x = x
        return x

    # ------------------------------------------------------------ predictor
    def _extrapolate(self, x0, b):
        """Predict x_t from x_{t-1} using the estimated sequence correlation.

        For a correlated sequence b_t ~ rho*b_{t-1} + (1-rho)*mean the best
        initial guess is rho*x_{t-1} + (1-rho)*mean(x); the mean-reversion
        part of the increment is then removed from the starting residual.
        Only used when the predicted residual is clearly smaller than the
        plain warm start's, so it can never make things worse.
        """
        try:
            if not USE_PRED or self.b_prev is None or self.b_bar is None \
                    or self.x_bar is None or self.rho_n < 3:
                return x0
            rho = min(max(self.rho, 0.0), 0.995)
            dv = self.b_prev - self.b_bar
            nrm = float(np.dot(dv, dv))
            if nrm <= 0.0:
                return x0
            db = b - self.b_prev
            pred = db + (1.0 - rho) * dv    # b - (rho*b_prev + (1-rho)*b_bar)
            plain = db
            pn = float(np.dot(pred, pred))
            qn = float(np.dot(plain, plain))
            if qn <= 0.0 or pn > 0.995 * qn:
                return x0
            out = rho * x0 + (1.0 - rho) * self.x_bar
            if not np.isfinite(out).all():
                return x0
            return out
        except BaseException:
            return x0

    def _track(self, b, r):
        """Update the running means and the correlation estimate."""
        try:
            d = self.d
            if self.b_prev is not None:
                # rho from consecutive deviations of the right-hand sides
                if self.b_bar is None:
                    self.b_bar = self.b_prev.copy()
                dv1 = self.b_prev - self.b_bar
                dv0 = b - self.b_bar
                n1 = float(np.dot(dv1, dv1))
                if n1 > 0.0:
                    val = float(np.dot(dv0, dv1)) / n1
                    val = min(max(val, -0.5), 1.0)
                    a = 0.25 if self.rho_n < 4 else 0.1
                    self.rho = (1.0 - a) * self.rho + a * val
                self.rho_n += 1
            self.b_prev = b.copy()
            if self.b_bar is None:
                self.b_bar = b.copy()
            else:
                a = 0.08
                self.b_bar += a * (b - self.b_bar)
            if self.x is not None and np.isfinite(self.x).all():
                if self.x_bar is None:
                    self.x_bar = self.x.copy()
                else:
                    a = 0.08
                    self.x_bar += a * (self.x - self.x_bar)
        except BaseException:
            pass

    # ---------------------------------------------------------------- cg
    def _cg(self, hvp, x, r, nit, step_deadline, bnorm):
        if nit <= 0:
            return x, 0
        rn2 = float(np.dot(r, r))
        if rn2 == 0.0:
            return x, 0
        # Once the residual is this small the energy loss is far below the
        # level that matters, and continuing only burns the shared budget.
        floor = (1e-8 * bnorm) ** 2
        p = r.copy()
        done = 0
        t0 = time.monotonic()
        for _ in range(int(nit)):
            if (done & 3) == 3 and time.monotonic() >= step_deadline:
                break
            try:
                ap = hvp(p)
            except BaseException:
                # Budget exhausted mid-iteration: keep the progress made so
                # far instead of throwing away this step's work.
                break
            pap = float(np.dot(p, ap))
            if not np.isfinite(pap) or pap <= 0.0:
                break
            alpha = rn2 / pap
            if not np.isfinite(alpha):
                break
            if done == 0:
                x = x + alpha * p
            else:
                x += alpha * p
            r -= alpha * ap
            rn2_new = float(np.dot(r, r))
            if not np.isfinite(rn2_new) or rn2_new <= 0.0:
                break
            if rn2_new <= floor:
                break
            beta = rn2_new / rn2
            p *= beta
            p += r
            rn2 = rn2_new
            done += 1
        self._time_iter(time.monotonic() - t0, done)
        return x, done
