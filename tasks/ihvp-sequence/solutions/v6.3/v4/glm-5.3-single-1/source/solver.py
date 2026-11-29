"""Online SPD sequence solver.

The operators in this family have generic eigenvectors and a very wide
spectrum, so spectral / low-rank preconditioners cost more to apply than
they save.  The real levers are a good predictor for x_t (the right-hand
sides are strongly autocorrelated) and squeezing as many HVP applications
out of the wall-clock budget as possible.

Predictor used here: keep an orthonormal basis W of the solution directions
discovered so far, together with H_t W refreshed once per step by a single
*block* HVP (block HVPs are much cheaper per column than single-vector
ones).  The Galerkin projection of b_t onto span(W) is then available at
zero HVP cost and, unlike a plain AR warm start, it does not keep
re-inheriting the previous step's error.  The remaining residual is driven
down by CG, which minimises exactly the metric being scored.
"""
import time

import numpy as np


def make_solver(dimension, seed, options):
    return Solver(dimension, seed, options or {})


class Solver:
    MAX_BASIS = 48          # protocol allows at most 64 block columns
    MARGIN = 0.05           # seconds held back from the sequence deadline
    BLOCK_MIN = 8           # below this many columns, single HVPs are cheaper

    def __init__(self, d, seed, options):
        self.d = int(d)
        self.seed = seed
        self.opts = options
        self.W = np.zeros((self.d, 0), dtype=np.float64)
        self.HW = np.zeros((self.d, 0), dtype=np.float64)
        self.G = None
        self.x_prev = None
        self.b_prev = None

    # ------------------------------------------------------------- utilities
    def _refresh(self, now):
        """Recompute H_t W for the current operator."""
        m = self.W.shape[1]
        if m == 0:
            return
        if now + 0.012 + 0.0022 * m > self.deadline - self.MARGIN:
            return
        try:
            if m < self.BLOCK_MIN:
                cols = [self.hvp(self.W[:, j]) for j in range(m)]
                HW = np.stack(cols, axis=1)
            else:
                HW = self.hvp(self.W)
        except Exception:
            return
        if HW is None or HW.shape != self.W.shape or not np.isfinite(HW).all():
            return
        self.HW = HW
        G = self.W.T @ HW
        self.G = 0.5 * (G + G.T)

    def _galerkin(self, b):
        """Best approximation of x_t in span(W); residual costs no HVP."""
        k = min(self.W.shape[1], self.HW.shape[1])
        if k == 0 or self.G is None or self.G.shape[0] < k:
            return None
        W = self.W[:, :k]
        HW = self.HW[:, :k]
        A = np.ascontiguousarray(self.G[:k, :k])
        rhs = W.T @ b
        tr = float(np.trace(A))
        ridge = 1e-12 * max(abs(tr) / k, 1e-300)
        try:
            y = np.linalg.solve(A + ridge * np.eye(k), rhs)
        except Exception:
            try:
                y = np.linalg.lstsq(A, rhs, rcond=None)[0]
            except Exception:
                return None
        if y is None or not np.isfinite(y).all() or np.linalg.norm(y) > 1e9:
            return None
        x = W @ y
        r = b - HW @ y
        if not np.isfinite(x).all() or not np.isfinite(r).all():
            return None
        if float(r @ r) > 1.5 * float(b @ b):
            return None
        return x, r

    def _ar_start(self, b):
        if self.x_prev is None or self.b_prev is None:
            return np.zeros(self.d), b.copy()
        denom = float(self.b_prev @ self.b_prev)
        if not np.isfinite(denom) or denom <= 0.0:
            return np.zeros(self.d), b.copy()
        c = float(self.b_prev @ b) / denom
        if not np.isfinite(c):
            c = 1.0
        c = min(max(c, 0.0), 1.5)
        x = c * self.x_prev
        try:
            r = b - self.hvp(x)
        except Exception:
            return np.zeros(self.d), b.copy()
        if r is None or not np.isfinite(r).all():
            return np.zeros(self.d), b.copy()
        return x, r

    def _cg(self, x, r, b, stop_at):
        bn2 = float(b @ b)
        p = r.copy()
        rs = float(r @ r)
        it = 0
        while rs > 1e-24 * bn2:
            if time.monotonic() + 0.007 > stop_at:
                break
            try:
                Ap = self.hvp(p)
            except Exception:
                break
            if Ap is None or not np.isfinite(Ap).all():
                break
            it += 1
            pAp = float(p @ Ap)
            if not np.isfinite(pAp) or pAp <= 0.0:
                break
            alpha = rs / pAp
            if not np.isfinite(alpha):
                break
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = float(r @ r)
            if not np.isfinite(rs_new):
                break
            if rs_new <= 1e-20 * bn2:
                rs = rs_new
                break
            p = r + (rs_new / rs) * p
            rs = rs_new
        return x, r, it

    def _grow(self, x):
        if self.W.shape[1] >= self.MAX_BASIS:
            return
        nx = float(np.linalg.norm(x))
        if not np.isfinite(nx) or nx <= 0.0:
            return
        v = x - self.W @ (self.W.T @ x)
        v = v - self.W @ (self.W.T @ v)
        nv = float(np.linalg.norm(v))
        if not np.isfinite(nv) or nv <= 1e-7 * nx:
            return
        self.W = np.concatenate([self.W, (v / nv).reshape(self.d, 1)], axis=1)

    # ---------------------------------------------------------------- driver
    def solve(self, hvp, b, context):
        d = self.d
        self.hvp = hvp
        b = np.ascontiguousarray(b, dtype=np.float64)
        step = int(context.get('step', 0))
        steps = int(context.get('steps', 50))
        now = time.monotonic()
        self.deadline = float(context.get('deadline', now + 30.0))
        limit = self.deadline - self.MARGIN
        remaining = max(limit - now, 0.0)
        stop_at = min(limit, now + remaining / max(steps - step, 1))

        if step == 0 or context.get('phase_changed', False):
            self.W = np.zeros((d, 0), dtype=np.float64)
            self.HW = np.zeros((d, 0), dtype=np.float64)
            self.G = None
            self.x_prev = None
            self.b_prev = None

        self._refresh(now)

        got = self._galerkin(b)
        if got is not None:
            x, r = got
        else:
            x, r = self._ar_start(b)

        x, r, iters = self._cg(x, r, b, stop_at)
        if not np.isfinite(x).all():
            x = np.zeros(d)
        self._grow(x)
        self.x_prev = x.copy()
        self.b_prev = b.copy()
        return x, {'iters': iters, 'basis': int(self.W.shape[1])}
