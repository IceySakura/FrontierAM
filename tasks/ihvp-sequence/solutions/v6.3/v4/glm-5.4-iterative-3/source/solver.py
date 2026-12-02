"""Online solver for sequences of SPD linear systems given via an HVP oracle.

Strategy (per sequence):
  * Warm start each step from the previous solution(s).  The previous iterate x_{t-1}
    is rescaled by the energy-optimal scalar s = (x_{t-1} . b_t) / (x_{t-1} . H x_{t-1}),
    so the start minimises the H-norm error over the line {s x_{t-1}}.  When the right
    sides have a short memory (mean reversion) a small least-squares fit of b_t on the
    last few right-hand sides gives a multi-lag predictor; it is used only when it
    predicts b_t clearly better than the one-lag model.
  * Conjugate gradients on the residual, iteration count driven by the remaining
    wall-clock budget.  Cold steps (step 0, phase changes) get a larger share: their
    error is inherited by all later steps of the phase, and for very ill-conditioned
    systems (kappa = L/mu large) the cold error stays above the warm steady state for
    many iterations, so the share grows with log10(kappa).
  * All oracle access is guarded: if the budget runs out mid-iteration the current
    iterate is returned.  No state survives across sequences.
"""
import os
import sys
import time
import numpy as np


def make_solver(dimension, seed, options):
    return Solver(dimension, seed, options)


class Solver:
    def __init__(self, dimension, seed, options):
        self.d = int(dimension)
        self.options = dict(options or {})
        self.verbose = bool(self.options.get("verbose") or os.environ.get("SOLVER_VERBOSE"))
        self.lags = int(self.options.get("lags", 6))
        self.margin = float(self.options.get("margin", 0.25))
        self.kappa_slope = float(self.options.get("kappa_slope", 2.0))
        self.cold_weight_max = float(self.options.get("cold_weight_max", 7.0))
        self.cold_weight0 = float(self.options.get("cold_weight0", 2.5))
        # history of (b, x, Hx) triples, most recent last
        self.hist = []
        self.step_count = 0

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _log(msg):
        print(msg, file=sys.stderr, flush=True)

    def _budget_for_step(self, context, now):
        deadline = float(context.get("deadline", context.get("sequence_deadline", 0.0)))
        remaining = deadline - now
        steps_left = int(context.get("steps", 50)) - int(context.get("step", 0))
        steps_left = max(steps_left, 1)
        avail = max(remaining - self.margin, 0.0)
        step = int(context.get("step", 0))
        cold = bool(context.get("phase_changed")) or step == 0
        if cold:
            kappa = float(context.get("L", 1e5)) / max(float(context.get("mu")), 1e-300)
            # very ill-conditioned systems: cold seeds stay above the warm steady state for
            # many steps, so a cold step deserves a much larger share of the budget
            w0 = self.cold_weight0 + self.kappa_slope * max(0.0, np.log10(max(kappa, 1.0)) - 5.0)
            w0 = float(min(max(w0, self.cold_weight0), self.cold_weight_max))
        else:
            w0 = 1.0
        return avail * w0 / (w0 + (steps_left - 1))

    # ------------------------------------------------------------------ predictor
    def _predict(self, b):
        """Return (x0, Hx0, info) for the warm start, or (None, None, info) if cold."""
        H = self.hist
        if not H:
            return None, None, {"mode": "cold"}
        b_prev, x_prev, Hx_prev = H[-1]
        denom = float(x_prev @ Hx_prev)
        if not (denom > 0 and np.isfinite(denom)):
            return None, None, {"mode": "cold"}
        s = float(x_prev @ b) / denom          # energy-optimal scaling of x_prev
        x0 = s * x_prev
        Hx0 = s * Hx_prev
        info = {"mode": "lag1", "s": s}
        if self.lags > 1 and len(H) >= 2:
            k = min(self.lags, len(H))
            B = np.column_stack([H[-1 - i][0] for i in range(k)])    # d x k, newest first
            G = B.T @ B
            g = B.T @ b
            try:
                c = np.linalg.solve(G + 1e-12 * np.trace(G) / k * np.eye(k), g)
            except np.linalg.LinAlgError:
                c = None
            if c is not None and np.all(np.isfinite(c)):
                res_multi = float(b @ b) - float(c @ g)
                sb = float(b @ b_prev) / float(b_prev @ b_prev)
                res_one = float(b @ b) - sb * float(b @ b_prev)
                # inherited error grows with sum |c|; accept only a clear win
                if res_multi < 0.85 * res_one and np.abs(c).sum() < 1.3:
                    x0 = np.zeros_like(x0); Hx0 = np.zeros_like(Hx0)
                    for i in range(k):
                        x0 += c[i] * H[-1 - i][1]
                        Hx0 += c[i] * H[-1 - i][2]
                    info = {"mode": f"lag{k}", "c": [round(float(v), 3) for v in c]}
        return x0, Hx0, info

    # ------------------------------------------------------------------ CG
    def _cg(self, hvp, b, x, Hx, budget):
        r = b - Hx
        p = r.copy()
        rr = float(r @ r)
        bn2 = float(b @ b)
        end = time.monotonic() + budget
        it = 0
        tiny = bn2 * 1e-26
        while it < 100000:
            if rr <= tiny or time.monotonic() >= end:
                break
            try:
                Hp = hvp(p)
            except Exception:
                break
            pHp = float(p @ Hp)
            if not np.isfinite(pHp) or pHp <= 0.0:
                break
            a = rr / pHp
            x += a * p
            Hx += a * Hp
            r -= a * Hp
            rr_new = float(r @ r)
            if not np.isfinite(rr_new):
                break
            p = r + (rr_new / rr) * p
            rr = rr_new
            it += 1
        return x, Hx, r, it

    # ------------------------------------------------------------------ solve
    def solve(self, hvp, b, context):
        try:
            x, diag = self._solve(hvp, b, context)
        except Exception as exc:            # never let an exception escape: it would
            x = np.zeros(self.d)            # invalidate the whole sequence
            diag = {"error": f"{type(exc).__name__}: {exc}"}
            if self.verbose:
                self._log(f"[solve exception] {diag['error']}")
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.d or not np.all(np.isfinite(x)):
            x = np.nan_to_num(np.zeros(self.d) if x.shape[0] != self.d else x, nan=0.0, posinf=0.0, neginf=0.0)
        return x, diag

    def _solve(self, hvp, b, context):
        t0 = time.monotonic()
        d = self.d
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if b.shape[0] != d:
            b = np.zeros(d) if b.shape[0] < d else b[:d]
        if not np.all(np.isfinite(b)):
            b = np.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
        step = int(context.get("step", self.step_count))
        self.step_count = step + 1
        phase_changed = bool(context.get("phase_changed"))
        if phase_changed and step > 0:
            self.hist = []          # different operator / right-hand-side regime
        budget = self._budget_for_step(context, t0)

        x0, Hx0, info = self._predict(b)
        if x0 is None:
            x0 = np.zeros(d); Hx0 = np.zeros(d)
        x, Hx, r, it = self._cg(hvp, b, x0, Hx0, budget)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x); Hx = np.nan_to_num(Hx)
        self.hist.append((b, x, Hx))
        if len(self.hist) > self.lags:
            self.hist.pop(0)
        if self.verbose:
            self._log(f"[t={step:2d} {info['mode']:5s} it={it:4d} sec={time.monotonic() - t0:.3f} budget={budget:.3f}]")
        return x, {"iters": int(it), "mode": info.get("mode"), "sec": round(time.monotonic() - t0, 4)}
