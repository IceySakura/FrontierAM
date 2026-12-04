"""Black-box cubature on [0,1]^d under a fixed evaluation budget.

Strategy
--------
d = 2
    Composite tensor Gauss-Legendre rule: each axis is split into two cells and
    every cell carries a high-order Gauss rule.  This is far more robust than a
    single tensor rule of the same total order when the integrand has kinks, steps,
    spikes or directional oscillation, and it still reaches machine precision for
    entire functions.

d >= 3
    Full tensor rules are hopeless, so a randomly shifted rank-1 lattice rule
    supplies a space-filling design and the integral is estimated by Gaussian
    process (kernel) quadrature: a product Matern-5/2 kernel with automatic
    relevance determination over the coordinates, whose posterior mean integrates
    in closed form.  Length scales come from a multi-start profile marginal
    likelihood fit and the answer averages the estimator over a range of
    regularisation levels, which is much more robust than committing to the single
    likelihood optimum.  Since lam -> inf degenerates to the plain lattice mean,
    the estimator never drifts far from a valid quasi-Monte Carlo rule.
"""
import math
import time

import numpy as np
from scipy.linalg import solve_triangular

import gpq
import qmc

T_DEADLINE = 9.0          # seconds of wall clock we allow ourselves (limit is 30)
_START = time.time()
BEST = 0.0                 # last valid estimate, used if something blows up

NU = 2.5
LAM_GRID = (1e-6, 1e-4, 1e-2, 1.0)
FIT_N = 224
MAXITER = 26
RESTARTS = ((0.3, 1e-2), (1.0, 1e-3), (0.12, 1e-1))
ELL_LO, ELL_HI = -7.0, 4.5
LAM_LO, LAM_HI = -14.0, 4.0
GP_N_MAX = 3072            # largest design we are willing to put a dense kernel on
GP_D_MAX = 24              # beyond this the distance cache would eat too much memory


class _OutOfTime(Exception):
    pass


def _time_left():
    return T_DEADLINE - (time.time() - _START)


def _guard(margin):
    if _time_left() < margin:
        raise _OutOfTime()


def _remember(est):
    global BEST
    if est is not None and np.isfinite(est):
        BEST = float(est)
    return BEST


# --------------------------------------------------------------------------- d = 2
def solve_d2(ch, budget, seed):
    per_axis = int(math.isqrt(max(budget, 4)))
    n_cells = 2
    p = max(per_axis // n_cells, 1)
    while p > 1 and (n_cells * p) ** 2 > budget:
        p -= 1
    nx, wx = qmc.composite_1d(n_cells, p)
    ny, wy = qmc.composite_1d(n_cells, p)
    P = np.empty((len(nx) * len(ny), 2))
    P[:, 0] = np.repeat(nx, len(ny))
    P[:, 1] = np.tile(ny, len(nx))
    W = np.repeat(wx, len(ny)) * np.tile(wy, len(nx))
    vals = ch.query(P)
    return float(vals @ W)


def solve_d1(ch, budget, seed):
    n = min(budget, 1024)
    x, w = np.polynomial.legendre.leggauss(n)
    vals = ch.query((0.5 * (x + 1.0)).reshape(-1, 1))
    return float((0.5 * w) @ vals)


# ------------------------------------------------------------------------- d >= 3
def _profile_nll(theta, Ds, y, d):
    """Negative profile log marginal likelihood and its exact gradient.

    The constant prior mean and the signal variance are profiled out analytically,
    so only the ARD length scales and the regularisation level are optimised; the
    analytic gradient keeps the fit affordable inside the wall-clock budget.
    """
    ells = np.exp(np.clip(theta[:d], ELL_LO, ELL_HI))
    lam = float(np.exp(np.clip(theta[d], LAM_LO, LAM_HI)))
    n = len(y)
    zero_grad = np.zeros(d + 1)
    K = gpq.kernel_from_dists(Ds, ells, NU)
    A = K.copy()
    A[np.diag_indices(n)] += lam
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return 1e12, zero_grad
    one = np.ones(n)
    B = np.column_stack([one, y])
    W = solve_triangular(L.T, solve_triangular(L, B, lower=True), lower=False)
    s_, al = W[:, 0], W[:, 1]                                 # A^-1 1, A^-1 y
    ss = one @ s_
    if not np.isfinite(ss) or ss <= 0:
        return 1e12, zero_grad
    c = (one @ al) / ss
    r = y - c * one
    u = al - c * s_                                           # A^-1 r
    q = r @ al                                                # r^T A^-1 r
    if not np.isfinite(q) or q <= 1e-300:
        return 1e12, zero_grad
    val = 0.5 * (n - 1) * math.log(q) + float(np.log(np.diag(L)).sum())
    if not np.isfinite(val):
        return 1e12, zero_grad
    Ainv = solve_triangular(L.T, solve_triangular(L, np.eye(n), lower=True), lower=False)
    Z = c * np.outer(al, s_) - (c * c) * np.outer(s_, s_) - np.outer(u, al)
    ZK = Z * K
    AK = Ainv * K
    k = 0.5 * (n - 1) / q
    grad = np.empty(d + 1)
    for i in range(d):
        G = gpq.dlog_kernel_1d(Ds[i], ells[i], NU)
        grad[i] = k * float(np.sum(ZK * G)) + 0.5 * float(np.sum(AK * G))
    grad[d] = k * lam * float(np.trace(Z)) + 0.5 * lam * float(np.trace(Ainv))
    return val, grad


def _fit_lengthscales(Ds, y, d):
    from scipy.optimize import minimize

    def cb(xk):
        _guard(2.5)

    best = None
    bounds = [(ELL_LO, ELL_HI)] * d + [(LAM_LO, LAM_HI)]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    for ell0, lam0 in RESTARTS:
        try:
            _guard(3.0)
        except _OutOfTime:
            break
        th0 = np.clip(np.concatenate([np.full(d, math.log(ell0)), [math.log(lam0)]]), lo, hi)
        try:
            r = minimize(_profile_nll, th0, args=(Ds, y, d), method='L-BFGS-B', jac=True,
                         callback=cb, bounds=bounds,
                         options=dict(maxiter=MAXITER, maxfun=2 * MAXITER + 4,
                                      ftol=1e-9, gtol=1e-7))
            x, fun = r.x, r.fun
        except _OutOfTime:
            break
        except Exception:
            continue
        if np.isfinite(fun) and (best is None or fun < best[1]):
            best = (x, fun)
    if best is None:
        return np.full(d, 0.3)
    return np.exp(np.clip(best[0][:d], ELL_LO, ELL_HI))


def _bq_estimates(X, y, ells, lams):
    """Posterior-mean integral for each regularisation level, reusing one kernel build."""
    n = len(y)
    K0, _ = gpq.build(X, ells, NU)
    z = np.ones(n)
    for i, ell in enumerate(ells):
        z *= gpq.kernel_int_1d(X[:, i], ell, NU)
    B = np.column_stack([np.ones(n), y])
    out = []
    for lam in lams:
        _guard(1.5)
        K = K0.copy()
        K[np.diag_indices(n)] += lam
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            K[np.diag_indices(n)] += 1e-8
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                continue
        W = solve_triangular(L.T, solve_triangular(L, B, lower=True), lower=False)
        Ki1, Kiy = W[:, 0], W[:, 1]
        c = float(Kiy.sum() / Ki1.sum())
        est = c + float(z @ (Kiy - c * Ki1))
        if np.isfinite(est):
            out.append(est)
        del K, L, W, Ki1, Kiy
    if not out:
        return None
    return float(np.mean(out))


def solve_hi(ch, d, budget, seed):
    X = qmc.lattice(d, budget, seed)
    y = ch.query(X)
    _remember(float(y.mean()))
    _guard(4.0)
    if len(y) > GP_N_MAX or d > GP_D_MAX:
        # Keep the kernel matrix comfortably inside the memory budget.
        return BEST
    n_fit = min(FIT_N, len(y))
    ells = _fit_lengthscales(gpq.dists(X[:n_fit]), y[:n_fit], d)
    est = _bq_estimates(X, y, ells, LAM_GRID)
    return BEST if est is None else _remember(est)


class _Box:
    """Maps unit-cube query points onto the actual bounds; values need no rescaling."""

    def __init__(self, ch, lo, span):
        self._ch = ch
        self._lo = lo
        self._span = span

    @property
    def left(self):
        return self._ch.left

    @property
    def used(self):
        return self._ch.used

    def query(self, U):
        U = np.asarray(U, dtype=float)
        if U.ndim == 1:
            U = U.reshape(1, -1)
        return self._ch.query(self._lo + U * self._span)


def _solve_unit(ch, d, budget, seed):
    """Estimate the integral over the unit cube; ch maps unit points to the real box."""
    if d == 1:
        est = solve_d1(ch, budget, seed)
        return _remember(est) if np.isfinite(est) else BEST
    if d == 2:
        est = solve_d2(ch, budget, seed)
        if np.isfinite(est):
            return _remember(est)
    return solve_hi(ch, d, ch.left, seed)


def solve(ch, d, budget, seed, lo=None, hi=None):
    global BEST, _START
    BEST = 0.0
    _START = time.time()
    if d <= 0 or budget <= 0:
        return 0.0
    lo = np.zeros(d) if lo is None else np.asarray(lo, dtype=float)
    hi = np.ones(d) if hi is None else np.asarray(hi, dtype=float)
    span = hi - lo
    scale = float(np.prod(span))
    if not np.isfinite(scale) or scale <= 0.0 or not np.all(np.isfinite(span)):
        lo, span, scale = np.zeros(d), np.ones(d), 1.0
    try:
        est = _solve_unit(_Box(ch, lo, span), d, budget, seed)
    except Exception:
        est = BEST
    if est is None or not np.isfinite(est):
        est = BEST if np.isfinite(BEST) else 0.0
    return float(est * scale)
