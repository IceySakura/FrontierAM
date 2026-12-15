"""Krylov solvers with subspace recycling for a sequence of symmetric positive definite systems.

Written from the papers named in references/r3/SELECTION.md, without looking at any model submission:

  dcg      Saad, Yeung, Erhel & Guyomarc'h, SISC 21(5) 2000: deflated conjugate gradients. A recycle space U is
           carried between systems; for the current operator the method forms W = A U and G = U'A U, starts from the
           Galerkin solution in range(U) so that U'r = 0, and A-orthogonalises every search direction against U. The
           space is refreshed from the harmonic Ritz vectors of the Krylov space just built, as in Parks,
           de Sturler, Mackey, Johnson & Maiti, SISC 28(5) 2006.
  nystrom  Frangella, Tropp & Udell, SIMAX 44(2) 2023, algorithm 2.1 and section 5.2: a randomised Nystrom sketch of
           the current operator gives P^-1 = (lambda_k + mu) U (Lambda + mu)^-1 U' + (I - U U'), used inside CG.
  lbfgs    Morales & Nocedal, SIOPT 10(4) 2000: the limited-memory secant preconditioner, built from the (s, y) pairs
           the CG iteration itself produces. The incumbent r1 method, kept as the control.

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

    def __call__(self, v: np.ndarray) -> np.ndarray:
        if not self.available:
            raise BudgetExceeded('step allowance')
        self.left -= 1
        self.used += 1
        return np.asarray(self._hvp(v), dtype=np.float64)

    @property
    def available(self) -> bool:
        return self.left > 0 and time.monotonic() < self.deadline - self.margin


def _orthonormalise(columns: np.ndarray) -> np.ndarray:
    """Column-orthonormal basis, dropping numerically dependent columns."""
    q, r = np.linalg.qr(columns)
    diagonal = np.abs(np.diag(r))
    keep = diagonal > 1e-10 * max(1.0, float(diagonal.max(initial=0.0)))
    return np.ascontiguousarray(q[:, keep])


class _Recycler:
    """The recycle space: U spans it; against the current operator W = A U and G = U'A U = R'R."""

    def __init__(self, rank: int, update: str):
        self.rank, self.update, self.u = int(rank), update, None

    def wanted(self, context: dict) -> bool:
        return self.update == 'step' or bool(context.get('phase_changed')) or self.u is None

    def build(self, hvp: _Counter):
        """(U, W, R) for the current operator, or None when nothing is carried or the budget is too small."""
        if self.u is None or self.u.shape[1] == 0:
            return None
        columns = min(self.u.shape[1], max(0, hvp.left // 2))   # never spend over half the step rebuilding W
        if columns == 0:
            return None
        u = np.ascontiguousarray(self.u[:, :columns])
        try:
            w = np.column_stack([hvp(u[:, j]) for j in range(columns)])
        except BudgetExceeded:
            return None
        gram = u.T @ w
        gram = (gram + gram.T) / 2
        try:
            factor = np.linalg.cholesky(gram + 1e-14 * np.eye(len(gram)) * max(1.0, float(np.trace(gram))))
        except np.linalg.LinAlgError:
            return None
        return u, w, factor

    def refresh(self, basis: list[np.ndarray], images: list[np.ndarray]) -> None:
        """Harmonic Ritz vectors of the space just built: the pencil (V'A'A V) y = theta^-1 (V'A V) y, keeping the
        vectors of smallest harmonic Ritz value (Parks et al. 2006, section 3)."""
        if len(basis) < 2:
            return
        v, av = np.column_stack(basis), np.column_stack(images)
        left, right = av.T @ av, v.T @ av
        left, right = (left + left.T) / 2, (right + right.T) / 2
        try:
            values, vectors = np.linalg.eigh(np.linalg.solve(left + 1e-12 * np.eye(len(left)) * max(1.0, float(np.trace(left))), right))
        except np.linalg.LinAlgError:
            return
        order = np.argsort(-np.real(values))[:self.rank]   # largest of (V'A'AV)^-1 V'AV = smallest harmonic Ritz
        self.u = _orthonormalise(v @ np.real(vectors[:, order]))


def _deflated_cg(hvp: _Counter, b: np.ndarray, x0: np.ndarray, recycler: _Recycler, tol: float,
                 keep: int = 64) -> np.ndarray:
    """Deflated CG (Saad et al. 2000) with the recycle space, refreshing it from the Krylov space built here."""
    built = recycler.build(hvp)
    x = np.array(x0, dtype=np.float64, copy=True)
    if built is None:
        remove = lambda vec: vec                       # no deflation: plain CG
    else:
        u, w, factor = built
        solve_gram = lambda rhs: np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
        # A-orthogonal projection of a direction onto the complement of range(U)
        remove = lambda vec: vec - u @ solve_gram(w.T @ vec)
    try:
        r = b - hvp(x)
    except BudgetExceeded:
        return x
    if built is not None:
        u, w, factor = built
        x = x + u @ solve_gram(u.T @ r)                # Galerkin solution in range(U): afterwards U'r = 0
        r = r - w @ solve_gram(u.T @ r)
    p = remove(r)
    rr = float(r @ r)
    target = (tol * float(np.linalg.norm(b))) ** 2
    basis, images = [], []
    while rr > target and hvp.available:
        try:
            ap = hvp(p)
        except BudgetExceeded:
            break
        if len(basis) < keep:
            norm = float(np.linalg.norm(p))
            if norm > 0:
                basis.append(p / norm)
                images.append(ap / norm)
        curvature = float(p @ ap)
        if not np.isfinite(curvature) or curvature <= 0:
            break
        alpha = rr / curvature
        x = x + alpha * p
        r = r - alpha * ap
        new = float(r @ r)
        if not np.isfinite(new):
            break
        p = remove(r) + (new / rr) * p
        rr = new
    recycler.refresh(basis, images)
    return x


def _nystrom(hvp: _Counter, d: int, rank: int, mu: float, rng: np.random.Generator):
    """Randomised Nystrom preconditioner (Frangella, Tropp & Udell 2023)."""
    rank = min(int(rank), max(0, hvp.left // 2), d)
    if rank == 0:
        return None
    omega = _orthonormalise(rng.standard_normal((d, rank)))
    try:
        sketch = np.column_stack([hvp(omega[:, j]) for j in range(omega.shape[1])])
    except BudgetExceeded:
        return None
    shift = float(np.sqrt(d) * np.finfo(float).eps * max(float(np.linalg.norm(sketch)), 1.0))
    sketch = sketch + shift * omega
    try:
        factor = np.linalg.cholesky(omega.T @ sketch)
    except np.linalg.LinAlgError:
        return None
    u, singular, _ = np.linalg.svd(np.linalg.solve(factor, sketch.T).T, full_matrices=False)
    values = np.maximum(singular ** 2 - shift, 0.0)
    smallest = float(values[-1])

    def apply(vec: np.ndarray) -> np.ndarray:
        projection = u.T @ vec
        return u @ (((smallest + mu) / (values + mu)) * projection) + (vec - u @ projection)

    return apply


class _LimitedMemory:
    """Morales & Nocedal (2000): a limited-memory secant preconditioner built from the CG iteration's own pairs."""

    def __init__(self, memory: int):
        self.memory, self.pairs = int(memory), []

    def observe(self, s: np.ndarray, y: np.ndarray) -> None:
        curvature = float(s @ y)
        if curvature > 1e-14 * float(np.linalg.norm(s) * np.linalg.norm(y) + 1e-300):
            self.pairs.append((s, y, curvature))
            del self.pairs[:-self.memory]

    def apply(self, vec: np.ndarray) -> np.ndarray:
        if not self.pairs:
            return vec
        q, alphas = np.array(vec, dtype=np.float64, copy=True), []
        for s, y, curvature in reversed(self.pairs):
            alpha = float(s @ q) / curvature
            alphas.append((alpha, s, y, curvature))
            q = q - alpha * y
        s, y, curvature = self.pairs[-1]
        q = q * (curvature / float(y @ y))
        for alpha, s, y, curvature in reversed(alphas):
            q = q + s * (alpha - float(y @ q) / curvature)
        return q


def _pcg(hvp: _Counter, b: np.ndarray, x0: np.ndarray, apply, tol: float, secant: _LimitedMemory | None = None):
    """Preconditioned CG; when `secant` is given, its (s, y) pairs are collected from this iteration."""
    x = np.array(x0, dtype=np.float64, copy=True)
    try:
        r = b - hvp(x)
    except BudgetExceeded:
        return x
    apply = apply or (lambda vec: vec)
    z = apply(r)
    p = np.array(z, dtype=np.float64, copy=True)
    rz = float(r @ z)
    target = (tol * float(np.linalg.norm(b))) ** 2
    while float(r @ r) > target and hvp.available:
        try:
            ap = hvp(p)
        except BudgetExceeded:
            break
        curvature = float(p @ ap)
        if not np.isfinite(curvature) or curvature <= 0 or rz == 0:
            break
        alpha = rz / curvature
        if secant is not None:
            secant.observe(alpha * p, alpha * ap)      # s = alpha p, y = A s
        x = x + alpha * p
        r = r - alpha * ap
        z = apply(r)
        new = float(r @ z)
        if not np.isfinite(new):
            break
        p = z + (new / rz) * p
        rz = new
    return x


class Solver:
    """One sequence: keeps the recycle space or the secant pairs across steps and spends an HVP budget."""

    METHODS = ('dcg', 'nystrom', 'lbfgs')

    def __init__(self, d: int, seed: int, options: dict):
        options = dict(options or {})
        self.d = int(d)
        self.method = options.get('method', 'dcg')
        if self.method not in self.METHODS:
            raise ValueError(f'unknown method {self.method!r}; choose one of {self.METHODS}')
        self.rank = int(options.get('rank', 20))
        self.update = str(options.get('update', 'step'))
        self.refresh_every = options.get('refresh_every', 'phase')
        self.memory = int(options.get('memory', 12))
        self.tol = float(options.get('tol', 1e-10))
        self.mean_hvps = int(options.get('mean_hvps', 50))
        self.rng = np.random.default_rng(seed)
        self.recycler = _Recycler(self.rank, self.update)
        self.secant = _LimitedMemory(self.memory)
        self.preconditioner = None
        self.spent = 0
        self.previous = None

    def _allowance(self, context: dict) -> int:
        steps, step = int(context['steps']), int(context['step'])
        return max(1, (self.mean_hvps * steps - self.spent) // max(1, steps - step))

    def _resketch(self, context: dict) -> bool:
        if self.preconditioner is None:
            return True
        if self.refresh_every == 'phase':
            return bool(context.get('phase_changed'))
        return int(context['step']) % max(1, int(self.refresh_every)) == 0

    def solve(self, hvp, b, context):
        b = np.asarray(b, dtype=np.float64)
        counter = _Counter(hvp, self._allowance(context), float(context.get('sequence_deadline', float('inf'))))
        x0 = self.previous if self.previous is not None and self.previous.shape == b.shape else np.zeros_like(b)
        try:
            if self.method == 'dcg':
                x = _deflated_cg(counter, b, x0, self.recycler, self.tol)
            elif self.method == 'nystrom':
                if self._resketch(context):
                    self.preconditioner = _nystrom(counter, self.d, self.rank, float(context.get('mu', 0.0)), self.rng)
                x = _pcg(counter, b, x0, self.preconditioner, self.tol)
            else:
                if bool(context.get('phase_changed')):
                    self.secant.pairs.clear()          # the operator changed shape: old curvature pairs are stale
                x = _pcg(counter, b, x0, self.secant.apply, self.tol, secant=self.secant)
        except BudgetExceeded:
            x = x0
        self.spent += counter.used
        x = np.asarray(x, dtype=np.float64)
        if x.shape != b.shape or not np.all(np.isfinite(x)):
            x = np.zeros_like(b)
        self.previous = x
        return x, {'hvps': counter.used, 'allowance': counter.left + counter.used, 'method': self.method}


def make_solver(d, seed, options):
    return Solver(d, seed, options)
