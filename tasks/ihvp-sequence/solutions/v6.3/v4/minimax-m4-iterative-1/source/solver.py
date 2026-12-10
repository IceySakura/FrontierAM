"""Online solver for sequences of SPD systems H_t x_t = b_t (d = 16384, T = 50).

Design (all of it measured on the provided samples / on a local simulator that
reproduces their statistics):

*   The loss is the H^-1-norm of the residual relative to b^T H^-1 b, i.e. it is
    dominated by the *low* end of a very wide spectrum (mu ~ 0.5, L ~ 1e5-1e7).
    Plain Krylov methods therefore converge at the Chebyshev rate
    exp(-2m/sqrt(kappa)); with ~170 HVP per system there is no way to build a
    low-end deflation space explicitly (a Krylov space of dimension 2400 still
    captures only ~12% of the H^-1 weight).
*   Along a sequence the eigenbasis is essentially fixed and only the
    eigenvalues drift (~1% per step); inside a phase the right-hand sides form
    an AR(1) process (cos ~ 0.9-0.97) and at a phase change both H and b jump.
*   Hence each step is: a Galerkin projection onto the span of the previous
    iterates (the best initial guess available), CG on the projected residual,
    and a closing Galerkin correction.  The iterates - and intermediate
    snapshots of the CG iterates - are by far the richest source of information
    about the low end of H (they are H^-1-weighted combinations of the low
    eigenvectors), and their H-images come for free from the CG bookkeeping
    (H x = b - r), so this recycling costs no HVP at all.  The Gram matrix of
    the recycled vectors is maintained incrementally, so the space only costs a
    few small dense factorisations per step.
*   Time is the binding constraint: every step gets a budget derived from the
    sequence deadline; cold steps (first step, phase changes) get a larger share
    because their initial loss is ~5x larger, which equalises the marginal loss
    reduction per HVP.
"""
from __future__ import annotations
import time
import numpy as np

try:                                            # BLAS level-1 for the CG loop
    from scipy.linalg.blas import daxpy as _daxpy, dscal as _dscal
except Exception:                               # pragma: no cover
    _daxpy = _dscal = None


def _now():
    return time.monotonic()


class Solver:
    def __init__(self, dimension, seed, options):
        self.d = int(dimension)
        o = dict(options or {})
        self.pool = int(o.get("pool", 120))            # recycled vectors
        self.snap_every = max(1, int(o.get("snap_every", 60)))  # CG snapshots per step
        self.use_recycle = bool(o.get("use_recycle", True))
        self.cold_factor = float(o.get("cold_factor", 2.5))
        self.margin = float(o.get("margin", 0.5))
        self.verbose = bool(o.get("verbose", False))
        self.clear_on_phase = bool(o.get("clear_on_phase", True))
        self.mu = 0.0
        self.L = 1.0
        self.eguard = float(o.get("eguard", 4.0))     # energy bound factor (inf = off)
        self.debug = bool(o.get("debug", False))

        P = max(2, self.pool)
        self.Vbuf = np.zeros((self.d, P))            # recycled vectors
        self.HVbuf = np.zeros((self.d, P))           # their H-images
        self.G = np.zeros((P, P))                    # <v_i, v_j>
        self.M = np.zeros((P, P))                    # <v_i, H v_j>
        self.nfilled = 0
        self.head = 0
        self.x = None

    # -------------------------------------------------------------- recycling
    def _add(self, v, hv):
        """Add one vector (with its H-image) to the recycled pool."""
        if not (np.isfinite(v).all() and np.isfinite(hv).all()):
            return
        n = self.nfilled
        h = self.head
        self.Vbuf[:, h] = v
        self.HVbuf[:, h] = hv
        if n > 0:
            V = self.Vbuf[:, :n]
            g = V.T @ v
            self.G[:n, h] = g
            self.G[h, :n] = g
            self.M[:n, h] = V.T @ hv            # <v_i, H v_h>
            self.M[h, :n] = self.HVbuf[:, :n].T @ v   # <v_h, H v_i>
        self.G[h, h] = float(v @ v)
        self.M[h, h] = float(v @ hv)
        self.head = (h + 1) % self.pool
        if self.nfilled < self.pool:
            self.nfilled += 1

    def _space(self):
        """Galerkin space of the recycled vectors, in factored form."""
        n = self.nfilled
        if n < 2:
            return None
        G = self.G[:n, :n]
        M = self.M[:n, :n]
        if not (np.isfinite(G).all() and np.isfinite(M).all()):
            return None
        tr = float(np.trace(G))
        if not (tr > 0):
            return None
        try:
            R = np.linalg.cholesky(G + (1e-13 * tr / n) * np.eye(n)).T     # V = Q R
            Rinv = np.linalg.inv(R)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(Rinv).all():
            return None
        T = Rinv.T @ (M @ Rinv)                 # Q^T H Q
        T = 0.5 * (T + T.T)
        if not np.isfinite(T).all():
            return None
        try:
            ev, S = np.linalg.eigh(T)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(ev).all() or ev[-1] <= 0:
            return None
        lo = max(1e-10 * ev[-1], 0.25 * self.mu)      # Ritz values live in [mu, L]
        inv = np.where(ev > lo, 1.0 / np.maximum(ev, 1e-300), 0.0)
        Tinv = (S * inv) @ S.T
        if not np.isfinite(Tinv).all():
            return None
        return n, Rinv, Tinv, T

    def _correct(self, space, r):
        """Galerkin correction (Q T^-1 Q^T r, H Q T^-1 Q^T r) without forming Q.

        The correction is a projection of H^-1 r onto the recycled space, so its
        H-energy g^T H g can never exceed the error energy r^T H^-1 r <= |r|^2/mu.
        A stale/ill-conditioned space can violate that, in which case the
        correction is damped back onto the admissible ball.
        """
        n, Rinv, Tinv, T = space
        V = self.Vbuf[:, :n]
        HV = self.HVbuf[:, :n]
        c = Rinv.T @ (V.T @ r)
        y = Rinv @ (Tinv @ c)
        energy = float(y @ (self.M[:n, :n] @ y))       # g^T H g = y^T (V^T H V) y
        if not np.isfinite(energy):
            raise FloatingPointError("non-finite Galerkin energy")
        bound = self.eguard * float(r @ r) / self.mu if self.mu > 0 else np.inf
        if self.debug:
            print(f"[g] energy={energy:.4g} bound={bound:.4g} ratio={energy/max(bound,1e-300):.3g}", flush=True)
        if energy < 0:
            raise FloatingPointError("negative Galerkin energy")
        if energy > bound:
            y = y * np.sqrt(bound / energy)
        return V @ y, HV @ y

    # ------------------------------------------------------------------ solve
    def solve(self, hvp, b, context):
        d = self.d
        step = int(context.get("step", 0))
        steps_total = int(context.get("steps", 50))
        steps_left = max(1, steps_total - step)
        now = _now()
        hard = float(context.get("deadline", now + 25.0))
        cold = bool(context.get("phase_changed", step == 0)) or self.x is None
        self.mu = float(context.get("mu", 0.0) or 0.0)
        self.L = float(context.get("L", 1.0) or 1.0)
        remaining = max(0.0, hard - self.margin - now)
        budget = remaining / steps_left * (self.cold_factor if cold else 1.0)
        if step == steps_total - 1:
            budget = remaining
        deadline = now + budget
        try:
            if cold and step > 0 and self.clear_on_phase:
                # the previous phase's iterates carry the old spectrum: start clean
                self.nfilled = 0
                self.head = 0
            return self._solve(hvp, b, cold, deadline, step)
        except Exception as exc:                       # never fail a step
            if self.verbose:
                print(f"[s] exception {type(exc).__name__}: {exc}", flush=True)
            x = self.x if self.x is not None else np.zeros(d)
            return x if np.isfinite(x).all() else np.zeros(d)

    def _solve(self, hvp, b, cold, deadline, step):
        d = self.d
        try:
            space = self._space() if self.use_recycle else None
        except Exception:
            space = None

        # ---- initial guess: Galerkin projection onto the recycled space
        #      (falls back to the plain warm start while the pool is too small)
        if space is not None:
            try:
                g, hg = self._correct(space, b)
                x = g
                r = b - hg
                if not (np.isfinite(x).all() and np.isfinite(r).all()):
                    raise FloatingPointError("non-finite projection")
            except Exception:
                x = np.zeros(d)
                r = b.copy()
                space = None
        elif cold or self.x is None:
            x = np.zeros(d)
            r = b.copy()
        else:
            x = self.x.copy()
            r = b - hvp(x)

        # ---- CG on the projected residual (partial progress is kept if the
        #      oracle deadline fires in the middle of the loop); intermediate
        #      iterates are recycled as snapshots
        yv = np.zeros(d)
        rs = float(r @ r)
        it = 0
        snaps = []
        hsnaps = []
        if rs > 0 and np.isfinite(rs):
            p = r.copy()
            try:
                while _now() < deadline:
                    Ap = hvp(p)
                    pAp = float(p @ Ap)
                    if not np.isfinite(pAp) or pAp <= 0:
                        break
                    al = rs / pAp
                    if _daxpy is not None:
                        _daxpy(p, yv, a=al)
                        _daxpy(Ap, r, a=-al)
                    else:
                        yv += al * p
                        r -= al * Ap
                    rs_new = float(r @ r)
                    it += 1
                    if self.use_recycle and it % self.snap_every == 0:
                        snaps.append((x + yv).copy())
                        hsnaps.append((b - r).copy())
                    if rs_new <= 1e-26 * rs:
                        break
                    beta = rs_new / rs
                    if _dscal is not None:
                        _dscal(beta, p)
                        _daxpy(r, p, a=1.0)
                    else:
                        p = r + beta * p
                    rs = rs_new
            except Exception:
                pass
        x = x + yv

        # ---- closing Galerkin correction (the CG residual is exact, so no
        #      extra HVP is needed)
        if space is not None:
            try:
                g, hg = self._correct(space, r)
                if np.isfinite(g).all() and np.isfinite(hg).all():
                    x = x + g
                    r = r - hg
            except Exception:
                pass
        if not np.isfinite(x).all():
            x = np.zeros(d)
            r = b.copy()

        # ---- recycle the CG snapshots and the final iterate (with the
        #      H-images b - r, which the CG recurrences give for free)
        if self.use_recycle:
            try:
                for v, hv in zip(snaps, hsnaps):
                    self._add(v, hv)
                if np.isfinite(r).all() and float(x @ x) > 0:
                    self._add(x, b - r)
            except Exception:
                pass
        self.x = x
        return x


def make_solver(dimension, seed, options):
    return Solver(dimension, seed, options)
