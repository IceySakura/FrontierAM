"""Krylov solvers with subspace recycling for a sequence of symmetric positive definite systems.

Written from the papers named in references/r3/SELECTION.md, without looking at any model submission:

  dcg      Saad, Yeung, Erhel & Guyomarc'h, SISC 21(5) 2000: deflated conjugate gradients. A recycle space U is
           carried between systems; for the current operator the method forms W = A U and G = U'A U, starts from the
           Galerkin solution in range(U) so that U'r = 0, and A-orthogonalises every search direction against U. The
           space is refreshed from the harmonic Ritz vectors of the Krylov space just built, as in Parks,
           de Sturler, Mackey, Johnson & Maiti, SISC 28(5) 2006.
  gcrodr   Parks et al. (2006): restarted minimum residual iteration with harmonic Ritz recycling. This is
           specialised to SPD matrices so both recyclers can use the same symmetric projected eigenproblem.
  nystrom  Frangella, Tropp & Udell (2023): approximate H - mu I before preconditioning H.
  lbfgs    Morales & Nocedal (2000): refresh the previous step's secants, then fix them throughout this PCG solve.

Work is counted in Hessian-vector products, never in wall clock: a sequence gets `mean_hvps` x steps products, each
step may spend the remaining products divided by the remaining steps, and products saved by early convergence pass to
later steps. The anchor is therefore reproducible on any machine (results/BASELINE_POLICY.md rule 2); the sequence
deadline is only a guard against a pathological run.
"""

import time

import numpy as np


class BudgetExceeded(Exception):
    """Raised inside a solve when the step's share of Hessian-vector products is gone."""


class _Counter:
    """The step's allowance of Hessian-vector products, with the sequence deadline as a backstop."""

    def __init__(self, hvp, allowance: int, deadline: float, margin: float = 0.05):
        self._hvp, self.left, self.used = hvp, int(allowance), 0
        self.deadline, self.margin = float(deadline), margin
        self.guard_hit = False

    def __call__(self, v: np.ndarray) -> np.ndarray:
        cost = 1 if v.ndim == 1 else v.shape[1]
        if cost > self.left or not self.available:
            raise BudgetExceeded('step allowance')
        if cost > 64:
            return np.column_stack([self(v[:, i:i + 64]) for i in range(0, cost, 64)])
        result = np.asarray(self._hvp(v), dtype=np.float64)
        self.left -= cost
        self.used += cost
        return result

    @property
    def available(self) -> bool:
        if self.left and time.monotonic() >= self.deadline - self.margin:
            self.guard_hit = True
        return self.left > 0 and not self.guard_hit


def _whiten(gram):
    """Return a thin Z with Z' gram Z = I on the resolved positive eigenspace."""
    eig, vec = np.linalg.eigh((gram + gram.T) * 0.5)
    keep = eig > np.finfo(float).eps * len(eig) * max(0.0, eig[-1])
    return vec[:, keep] / np.sqrt(eig[keep])


def _harmonic(v, av, rank):
    """Smallest harmonic Ritz values: (AV)'AV y = theta V'AV y, H symmetric positive definite.

    Whiten the left Gramian before eigh. Its inverse times the right Gramian is NOT symmetric.
    Return a pair U, C = A U with orthonormal C so restarts require no extra products.
    """
    z = _whiten(av.T @ av)
    if z.shape[1] == 0:
        return v[:, :0], av[:, :0]
    reduced = z.T @ (v.T @ av) @ z
    _, vec = np.linalg.eigh((reduced + reduced.T) * 0.5)
    weights = z @ vec[:, ::-1][:, :rank]
    return v @ weights, av @ weights


class _Recycler:
    """Keep only directions between systems; their images belong to the previous operator."""

    def __init__(self, rank: int, update: str):
        self.rank, self.update, self.u = int(rank), update, None
        self.used_rank = 0
        self.refreshed = False

    def wanted(self, context: dict) -> bool:
        return self.update == 'step' or bool(context.get('phase_changed')) or self.u is None

    def build(self, hvp, d, *, minres=False):
        self.refreshed = False
        self.used_rank = 0
        width = min(self.u.shape[1], hvp.left // 2) if self.u is not None else 0
        if not width:
            empty = np.empty((d, 0))
            return empty, empty
        u = self.u[:, :width]
        au = hvp(u)
        # DCG needs U'AU = I; GCRO-DR needs (AU)'AU = I instead.
        z = _whiten((au if minres else u).T @ au)
        self.used_rank = z.shape[1]
        return u @ z, au @ z

    def refresh(self, v, av):
        u, c = _harmonic(v, av, self.rank)
        self.u = np.linalg.qr(u, mode='reduced')[0] if u.shape[1] else None
        self.refreshed = True
        return u, c


def _deflated_cg(hvp, x, r, target, recycler, context):
    """Galerkin coarse correction followed by CG in the A-orthogonal complement of U."""
    u, au = recycler.build(hvp, len(x))
    coarse = u.T @ r
    x += u @ coarse
    r -= au @ coarse
    refresh = recycler.wanted(context)
    basis, images = [u], [au]

    def project(v):
        return v - u @ (au.T @ v)

    def collect(p, ap):
        if len(basis) <= max(64, recycler.rank):
            norm = np.linalg.norm(p)
            basis.append(p / norm)
            images.append(ap / norm)

    x = _pcg(hvp, x, r, target, project, collect if refresh else None)
    if refresh and len(basis) > 1:
        recycler.refresh(np.column_stack(basis), np.column_stack(images))
    return x


def _gcrodr(hvp, x, r, target, recycler, restart):
    """Restarted GCRO-DR. For C = AU, Arnoldi uses (I-CC')A; the corresponding direction is v-U(C'Av)."""
    u, c = recycler.build(hvp, len(x), minres=True)
    while hvp.available:
        correction = c.T @ r
        x += u @ correction
        r -= c @ correction
        beta = np.linalg.norm(r)
        if beta <= target:
            break
        m = min(restart, hvp.left)
        v = np.empty((len(x), m + 1), order='F')
        v[:, 0] = r / beta
        h = np.zeros((m + 1, m))
        coupling = np.empty((c.shape[1], m))
        for j in range(m):
            w = hvp(v[:, j])
            coupling[:, j] = c.T @ w
            w = w - c @ coupling[:, j]
            q = v[:, :j + 1]
            for _ in range(2):
                coeff = q.T @ w
                h[:j + 1, j] += coeff
                w -= q @ coeff
            h[j + 1, j] = np.linalg.norm(w)
            if h[j + 1, j] <= np.finfo(float).eps * np.linalg.norm(h[:j + 1, j]):
                m = j + 1
                v[:, m] = 0
                break
            v[:, j + 1] = w / h[j + 1, j]
        rhs = np.zeros(m + 1)
        rhs[0] = beta
        h = h[:m + 1, :m]
        y = np.linalg.lstsq(h, rhs, rcond=None)[0]
        directions = v[:, :m] - u @ coupling[:, :m]
        images = v[:, :m + 1] @ h
        x += directions @ y
        r -= images @ y
        u, c = recycler.refresh(np.column_stack((u, directions)), np.column_stack((c, images)))
    return x


def _nystrom(hvp, d, rank, mu, upper, rng):
    """Grow the PSD sketch without recomputing earlier columns. Count all norm-estimation probes."""
    remaining = hvp.left // 2
    cap = min(rank, remaining, d)
    if cap == 0:
        return None, 0
    omega = np.linalg.qr(rng.standard_normal((d, cap)), mode='reduced')[0]
    sketch = np.empty_like(omega)
    previous, size = 0, min(8, cap)
    while True:
        block = omega[:, previous:size]
        sketch[:, previous:size] = hvp(block) - mu * block
        remaining -= size - previous
        q, y = omega[:, :size], sketch[:, :size]
        shift = np.sqrt(d) * np.finfo(float).eps * upper
        shifted = y + shift * q
        gram = q.T @ shifted
        factor = np.linalg.cholesky((gram + gram.T) * 0.5)
        u, singular, _ = np.linalg.svd(np.linalg.solve(factor, shifted.T).T, full_matrices=False)
        values = np.maximum(singular**2 - shift, 0.0)
        if size == cap or remaining <= 2:
            break
        probe = rng.standard_normal(d)
        for _ in range(2):
            probe /= np.linalg.norm(probe)
            probe = hvp(probe) - mu * probe - u @ (values * (u.T @ probe))
            remaining -= 1
            error = np.linalg.norm(probe)
            if error == 0:
                break
        if error <= mu:
            break
        previous, size = size, min(cap, size * 2, size + remaining)
    gains = (values[-1] + mu) / (values + mu) - 1

    def apply(vec):
        return vec + u @ (gains * (u.T @ vec))

    return apply, size


class _LimitedMemory:
    """Keep directions, not stale images. New directions affect only the next linear system."""

    def __init__(self, memory: int):
        self.memory, self.history, self.pairs = int(memory), [], []

    def observe(self, p, ap):
        self.history.append(p / np.linalg.norm(p))
        del self.history[:-self.memory]

    def rebuild(self, hvp, mu, upper):
        width = min(len(self.history), hvp.left // 2)
        self.pairs = []
        if width:
            directions = np.column_stack(self.history[-width:])
            images = hvp(directions)
            for s, y in zip(directions.T, images.T):
                curvature = float(s @ y)
                if curvature > np.finfo(float).eps * np.linalg.norm(y):
                    self.pairs.append((s, y, curvature))
        self.history.clear()
        if self.pairs:
            _, y, curvature = self.pairs[-1]
            self.scale = np.clip(curvature / (y @ y), 1 / upper, 1 / mu)

    def apply(self, vec: np.ndarray) -> np.ndarray:
        if not self.pairs:
            return vec
        q, alphas = np.array(vec, dtype=np.float64, copy=True), []
        for s, y, curvature in reversed(self.pairs):
            alpha = float(s @ q) / curvature
            alphas.append((alpha, s, y, curvature))
            q = q - alpha * y
        q *= self.scale
        for alpha, s, y, curvature in reversed(alphas):
            q = q + s * (alpha - float(y @ q) / curvature)
        return q


def _pcg(hvp, x, r, target, apply, collect=None):
    """PCG with a fixed preconditioner and a separate next-system collector."""
    p, rz = None, 0.0
    while float(r @ r) > target**2 and hvp.available:
        z = apply(r) if apply is not None else r
        new = float(r @ z)
        if not np.isfinite(new) or new <= 0:
            break
        p = z.copy() if p is None else z + (new / rz) * p
        rz = new
        ap = hvp(p)
        curvature = float(p @ ap)
        if not np.isfinite(curvature) or curvature <= 0:
            break
        alpha = rz / curvature
        if collect is not None:
            collect(p, ap)
        x += alpha * p
        r -= alpha * ap
    return x


class Solver:
    """One sequence: keeps the recycle space or the secant pairs across steps and spends an HVP budget."""

    METHODS = ('dcg', 'gcrodr', 'nystrom', 'lbfgs')

    def __init__(self, d: int, seed: int, options: dict):
        options = dict(options or {})
        self.d = int(d)
        self.method = options.get('method', 'dcg')
        if self.method not in self.METHODS:
            raise ValueError(f'unknown method {self.method!r}; choose one of {self.METHODS}')
        self.rank = int(options.get('rank', 20))
        self.update = str(options.get('update', 'step'))
        self.restart = int(options.get('restart', 20))
        self.refresh_every = options.get('refresh_every', 'phase')
        self.memory = int(options.get('memory', 12))
        self.tol = float(options.get('tol', 1e-8))
        self.mean_hvps = int(options.get('mean_hvps', 50))
        if min(self.rank, self.memory, self.restart, self.mean_hvps) <= 0 or self.update not in ('step', 'phase'):
            raise ValueError('invalid recycle parameters')
        self.rng = np.random.default_rng(seed)
        self.recycler = _Recycler(self.rank, self.update)
        self.secant = _LimitedMemory(self.memory)
        self.preconditioner = None
        self.sketch_rank = 0
        self.spent = 0
        self.previous = None

    def _allowance(self, context: dict) -> int:
        steps, step = int(context['steps']), int(context['step'])
        return (self.mean_hvps * steps - self.spent) // (steps - step)

    def _resketch(self, context: dict) -> bool:
        if self.preconditioner is None:
            return True
        if self.refresh_every == 'phase':
            return bool(context.get('phase_changed'))
        return int(context['step']) % max(1, int(self.refresh_every)) == 0

    def solve(self, hvp, b, context):
        b = np.asarray(b, dtype=np.float64)
        counter = _Counter(hvp, self._allowance(context), float(context.get('sequence_deadline', float('inf'))))
        changed = bool(context.get('phase_changed'))
        if changed:
            self.recycler.u = None
            self.secant.history.clear()
            self.preconditioner = None
        mu, upper = float(context['mu']), float(context['L'])
        norm_b = np.linalg.norm(b)
        target = self.tol * norm_b
        x, r = np.zeros_like(b), b.copy()
        refreshed, effective = False, 0
        try:
            if self.previous is not None and not changed:
                warm = b - counter(self.previous)
                if np.linalg.norm(warm) <= norm_b:
                    x, r = self.previous.copy(), warm
            if self.method in ('dcg', 'gcrodr'):
                if self.method == 'dcg':
                    x = _deflated_cg(counter, x, r, target, self.recycler, context)
                else:
                    x = _gcrodr(counter, x, r, target, self.recycler, self.restart)
                refreshed, effective = self.recycler.refreshed, self.recycler.used_rank
            elif self.method == 'nystrom':
                refreshed = self._resketch(context)
                if refreshed:
                    self.preconditioner, self.sketch_rank = _nystrom(counter, self.d, self.rank, mu, upper, self.rng)
                effective = self.sketch_rank
                x = _pcg(counter, x, r, target, self.preconditioner)
            else:
                self.secant.rebuild(counter, mu, upper)
                effective = len(self.secant.pairs)
                refreshed = bool(effective)
                x = _pcg(counter, x, r, target, self.secant.apply, self.secant.observe)
        except BudgetExceeded:
            counter.guard_hit = True
        self.spent += counter.used
        self.previous = x
        return x, {'hvps': counter.used, 'allowance': counter.left + counter.used, 'method': self.method,
                   'guard_hit': counter.guard_hit, 'rank': self.rank, 'effective_rank': effective,
                   'memory': self.memory, 'update': self.update, 'restart': self.restart,
                   'mean_hvps': self.mean_hvps, 'refresh_every': self.refresh_every,
                   'phase_changed': changed, 'refreshed': refreshed}


def make_solver(d, seed, options):
    return Solver(d, seed, options)
