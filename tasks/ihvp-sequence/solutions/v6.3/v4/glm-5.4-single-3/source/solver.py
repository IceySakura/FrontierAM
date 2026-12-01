"""Online SPD sequence solver: warm-started CG with sequence-wide time budgeting.

State kept across steps: previous solution (warm start), timing model of HVP cost.
"""
import math
import time
import numpy as np


class Budget:
    __slots__ = ('deadline', 'reserve')

    def __init__(self, deadline, reserve):
        self.deadline = deadline
        self.reserve = reserve

    def remaining(self):
        return self.deadline - time.monotonic() - self.reserve


class Solver:
    def __init__(self, dimension, seed, options):
        self.d = int(dimension)
        self.rng = np.random.default_rng(seed)
        self.options = options or {}
        self.x_prev = None
        self.b_prev = None
        self.budget = None
        self.steps = None
        self.total_iters = 0
        self.total_hvps = 0
        self.t_create = time.monotonic()
        self.hvp_ms_ema = None

    # ------------------------------------------------------------------
    def _cg(self, hvp, b, x0, t_stop, max_iters, min_iters=1):
        """CG from gamma*x0 (energy-optimal scaling) until wall time t_stop. Returns x, iters, relres, gamma."""
        d = self.d
        gamma = 1.0
        if x0 is None:
            x = np.zeros(d)
            r = b.copy()
        else:
            Hx = np.asarray(hvp(x0), dtype=np.float64)
            self.total_hvps += 1
            # gamma minimises (g*x0 - x*)^T H (g*x0 - x*)  =>  gamma = (b.x0)/(x0.H.x0)
            A = float(x0 @ Hx)
            B = float(b @ x0)
            if A > 0.0 and math.isfinite(A) and math.isfinite(B):
                gamma = max(min(B / A, 2.0), 0.0)
            x = gamma * x0
            r = b - gamma * Hx
        p = r.copy()
        rz = float(r @ r)
        bb = float(b @ b)
        stop_tol = 1e-24 * bb
        it = 0
        while it < max_iters:
            t0 = time.perf_counter()
            Hp = np.asarray(hvp(p), dtype=np.float64)
            self.total_hvps += 1
            dt = time.perf_counter() - t0
            self.hvp_ms_ema = dt if self.hvp_ms_ema is None else 0.9 * self.hvp_ms_ema + 0.1 * dt
            pHp = float(p @ Hp)
            if not (pHp > 0.0) or not math.isfinite(pHp):
                break
            alpha = rz / pHp
            x += alpha * p
            r -= alpha * Hp
            self._x_cur = x
            rz_new = float(r @ r)
            it += 1
            if rz_new <= stop_tol or not math.isfinite(rz_new):
                break
            beta = rz_new / rz
            rz = rz_new
            p *= beta
            p += r
            if it >= min_iters and time.monotonic() >= t_stop:
                break
        return x, it, math.sqrt(max(rz, 0.0) / bb) if bb > 0 else 0.0, gamma

    # ------------------------------------------------------------------
    def solve(self, hvp, b, context):
        t_step = time.monotonic()
        d = self.d
        step = int(context['step'])
        steps = int(context['steps'])
        b = np.asarray(b, dtype=np.float64)
        deadline = float(context.get('sequence_deadline', context.get('deadline', t_step + 25.0)))
        if self.budget is None or self.steps != steps:
            # reserve covers process teardown, final IPC and per-step overheads
            self.budget = Budget(deadline, reserve=0.45)
            self.steps = steps
        remaining = self.budget.remaining()
        steps_left = steps - step
        # time allocation: equal split of what is left, but let the last step use everything
        if steps_left > 1:
            tau = remaining / steps_left
        else:
            tau = remaining
        tau = max(tau, 0.0)
        t_stop = time.monotonic() + tau

        # ---- warm start: energy-optimal scaling of previous solution ----
        x0 = None
        warm = False
        gamma = 1.0
        self._x_cur = np.zeros(d)
        if self.x_prev is not None and np.isfinite(self.x_prev).all():
            bn = float(b @ b)
            if self.b_prev is not None and bn > 0:
                pb = float(self.b_prev @ self.b_prev)
                corr = float(b @ self.b_prev) / math.sqrt(bn * pb) if pb > 0 else 0.0
            else:
                corr = 1.0
            if corr > 0.3:
                x0 = self.x_prev
                warm = True
        max_iters = 100000
        self._x_cur = (gamma * x0) if warm else np.zeros(d)
        try:
            x, it, relres, gamma = self._cg(hvp, b, x0, t_stop, max_iters)
        except Exception:
            # budget exhausted mid-iteration: fall back to the best iterate reached so far
            x = self._x_cur
            it = -1
            relres = float('nan')
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        self.x_prev = x
        self.b_prev = b
        self.total_iters += it
        diag = {'step': step, 'iters': it, 'warm': warm, 'gamma': gamma, 'relres': relres,
                'tau': tau, 'step_sec': time.monotonic() - t_step,
                'remaining': self.budget.remaining(), 'hvp_ms': self.hvp_ms_ema}
        return x, diag


def make_solver(dimension, seed, options):
    return Solver(dimension, seed, options)
