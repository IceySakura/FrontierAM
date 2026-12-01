"""Barrier oracles for the cones used by the offline conic optimizer.

Cone encoding
-------------
``cones`` is a list of dictionaries ``{"type": ..., "dim": ...}`` in row
order.  ``zero``, ``nonnegative`` and ``soc`` occupy ``dim`` rows, an
``exponential`` cone occupies 3 rows ``(u, v, w)`` and a ``psd`` cone of
order ``d`` occupies ``w = d (d+1)/2`` rows.  The PSD vector holds the upper
triangle in COLUMN-major order (index of ``(i, j)``, ``i <= j`` is
``j*(j+1)//2 + i``) and off-diagonal entries are multiplied by ``sqrt(2)``.
Consequently the maps ``mat`` (vector -> matrix) and ``svec`` (matrix ->
vector) form an isometry: ``v @ u == trace(mat(v) @ mat(u))``.

Barriers (all are log-homogeneous, with ``nu`` the barrier parameter)
--------------------------------------------------------------------
* zero: no barrier; rows are pinned to zero.
* nonnegative: ``f = -sum(log s_i)``, ``nu = dim``.
* soc: ``f = -log(t^2 - ||v||^2)``, ``nu = 2``.  With ``D = t^2-||v||^2``
  and ``u = (t, -v)``, ``g = -2u/D`` and

      H = (4/D^2) u u' + (2/D) diag(-1, +1, ..., +1).

  (The diagonal ``I`` version is NOT the Hessian: the first diagonal entry
  has the opposite sign.  This H is SPD, satisfies ``H s = -g`` and
  ``g' s = -2``.)
* psd: ``f = -log det S``, ``S = mat(s)``, ``nu = d``.  ``g = -svec(S^-1)``
  and ``H v = svec(S^-1 mat(v) S^-1)``.
* exponential: ``f = -log(rho) - log(v) - log(w)`` with
  ``rho = v log(w/v) - u``, ``nu = 3``.  See ``exp_gradient_hessian``.

All Hessian actions and step limits are computed with Cholesky / triangular
solves for PSD blocks.  ``ConeInfo.defects`` reproduces the independent
checker's normalized cone defects exactly.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import linalg

__all__ = [
    "ConeInfo",
    "mat",
    "svec",
    "smat",
    "psd_order",
    "exp_rho",
    "exp_interior",
    "exp_gradient_hessian",
    "SQRT2",
    "E",
]

SQRT2 = math.sqrt(2.0)
E = math.e
_KINDS = ("zero", "nonnegative", "soc", "psd", "exponential")
_FINFO = np.finfo(np.float64)


# --------------------------------------------------------------------------
# PSD encoding helpers
# --------------------------------------------------------------------------

@lru_cache(maxsize=128)
def _triu_colmajor(d: int):
    """(rows, cols) index pairs for the upper triangle, column by column."""
    rows = np.concatenate([np.arange(j + 1, dtype=np.intp) for j in range(d)])
    cols = np.repeat(np.arange(d, dtype=np.intp), np.arange(1, d + 1))
    return rows, cols


def psd_order(width: int) -> int:
    """Matrix order ``d`` for a PSD vector of length ``width``."""
    d = int((math.isqrt(8 * int(width) + 1) - 1) // 2)
    if d * (d + 1) // 2 != int(width) or d < 1:
        raise ValueError(f"invalid PSD vector width {width}")
    return d


def mat(v, d=None):
    """Vector -> symmetric matrix (inverse of the PSD encoding).

    ``v`` has length ``d*(d+1)/2``; off-diagonal entries are divided by
    ``sqrt(2)``.  ``d`` is inferred from ``len(v)`` when omitted.
    """
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if d is None:
        d = psd_order(v.size)
    d = int(d)
    if v.size != d * (d + 1) // 2:
        raise ValueError("PSD vector length does not match matrix order")
    rows, cols = _triu_colmajor(d)
    values = v.copy()
    values[rows != cols] /= SQRT2
    M = np.zeros((d, d), dtype=np.float64)
    M[rows, cols] = values
    M[cols, rows] = values
    return M


def svec(M):
    """Symmetric matrix -> vector (the PSD encoding).

    Off-diagonal entries are multiplied by ``sqrt(2)``; the symmetrized
    matrix ``(M+M')/2`` is used, so small numerical asymmetries are removed.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("svec expects a square matrix")
    d = M.shape[0]
    rows, cols = _triu_colmajor(d)
    values = 0.5 * (M[rows, cols] + M[cols, rows])
    values[rows != cols] *= SQRT2
    return values


def smat(x, d=None):
    """Isometry in either direction: vector -> matrix or matrix -> vector."""
    a = np.asarray(x)
    if a.ndim == 1:
        return mat(a, d)
    return svec(a)


# --------------------------------------------------------------------------
# Exponential cone helpers
# --------------------------------------------------------------------------

def _exp_log_ratio(v: float, w: float) -> float:
    """Accurately evaluate ``log(w/v)`` for finite positive ``v, w``."""
    ratio = w / v
    if 0.5 <= ratio <= 2.0:
        return math.log1p((w - v) / v)
    return math.log(w) - math.log(v)


def exp_rho(u, v, w):
    """``rho = v*log(w/v) - u``, or ``-inf`` outside ``v>0, w>0``."""
    u, v, w = float(u), float(v), float(w)
    if not (math.isfinite(u) and math.isfinite(v) and math.isfinite(w)):
        return -math.inf
    if v <= 0.0 or w <= 0.0:
        return -math.inf
    l = _exp_log_ratio(v, w)
    with np.errstate(over="ignore", invalid="ignore"):
        rho = v * l - u
    return float(rho)


def exp_interior(s) -> bool:
    """Strict interior test of a single exponential block ``(u, v, w)``."""
    u, v, w = (float(x) for x in np.asarray(s, dtype=np.float64).reshape(-1)[:3])
    rho = exp_rho(u, v, w)
    return bool(rho > 0.0)  # rho == +inf is an interior direction at this scale


def exp_gradient_hessian(s):
    """Gradient and Hessian of the exponential barrier at an interior point."""
    u, v, w = (float(x) for x in np.asarray(s, dtype=np.float64).reshape(-1)[:3])
    rho = exp_rho(u, v, w)
    if not (rho > 0.0 and math.isfinite(rho)):
        raise ValueError("exponential barrier evaluated outside its interior")
    l = _exp_log_ratio(v, w)
    # Use numpy scalars with suppressed warnings: 1/(w*w) can underflow to
    # zero in plain Python floats and raise ZeroDivisionError.
    vf, wf = np.float64(v), np.float64(w)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        inv_v = np.float64(1.0) / vf
        inv_w = np.float64(1.0) / wf
        inv_v2 = inv_v * inv_v
        inv_w2 = inv_w * inv_w
        r = np.array([-1.0, l - 1.0, vf * inv_w], dtype=np.float64)
        hess_rho = np.array(
            [[0.0, 0.0, 0.0],
             [0.0, -inv_v, inv_w],
             [0.0, inv_w, -vf * inv_w2]],
            dtype=np.float64,
        )
        g = -r / rho - np.array([0.0, inv_v, inv_w], dtype=np.float64)
        H = np.outer(r, r) / (rho * rho) - hess_rho / rho + np.diag(
            [0.0, inv_v2, inv_w2]
        )
    if not (np.isfinite(g).all() and np.isfinite(H).all()):
        raise ValueError("nonfinite exponential barrier derivatives")
    return g, H


def _exp_violation(v):
    """The checker's ``E(a, b, c)`` for a (possibly transformed) exp block."""
    a, b, c = (float(x) for x in v)
    boundary = max(abs(b), max(a, 0.0), max(-c, 0.0))
    if b > 0.0 and c > 0.0:
        interior = max(0.0, a - b * (math.log(c) - math.log(b)))
        return min(interior, boundary)
    return boundary


def _exp_step(sk, dsk):
    """Maximal step in a single exponential block, by bisection."""
    if not exp_interior(sk):
        return 0.0
    dmax = float(np.max(np.abs(dsk)))
    hi_cap = min(1.0e150, _FINFO.max / max(dmax, 1.0))

    def inside(alpha):
        with np.errstate(over="ignore", invalid="ignore"):
            p = sk + alpha * dsk
        if not np.all(np.isfinite(p)):
            return None  # overflow: regard the ray as numerically unbounded
        return exp_interior(p)

    hi = 1.0
    state = inside(hi)
    if state is None:
        return math.inf
    if state:
        # Grow until the ray leaves the interior.
        while True:
            hi *= 2.0
            if hi > hi_cap:
                return math.inf
            state = inside(hi)
            if state is None:
                return math.inf
            if not state:
                lo = 0.5 * hi
                break
    else:
        # Shrink until hi/lo == 2 with lo interior and hi outside.
        lo = 0.0
        for _ in range(1100):
            half = 0.5 * hi
            if half <= 0.0:
                return max(hi, np.nextafter(0.0, 1.0))
            state = inside(half)
            if state is None:
                return math.inf
            if state:
                lo = half
                break
            hi = half
        if lo <= 0.0:
            return hi

    # 64 bisections on [lo, hi] with hi/lo == 2: relative accuracy ~2^-64.
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        state = inside(mid)
        if state is None or state:
            lo = mid
        else:
            hi = mid
    return float(hi)


# --------------------------------------------------------------------------
# Second-order cone helpers
# --------------------------------------------------------------------------

def _soc_terms(sk):
    """Scale-invariant ingredients of the SOC barrier at ``sk``.

    Returns ``(scale, D_scaled, u_scaled)`` with ``D = D_scaled*scale^2`` and
    ``u = scale*u_scaled``.  Scaling avoids overflow for huge iterates.
    """
    scale = max(1.0, float(np.max(np.abs(sk), initial=0.0)))
    x = sk / scale
    t = float(x[0])
    v = x[1:]
    radius = float(np.linalg.norm(v))
    D_scaled = (t - radius) * (t + radius)
    u_scaled = np.concatenate(([t], -v))
    return scale, D_scaled, u_scaled


def _soc_interior(sk) -> bool:
    scale = max(1.0, float(np.max(np.abs(sk), initial=0.0)))
    x = sk / scale
    return bool(np.isfinite(x).all() and float(x[0]) > float(np.linalg.norm(x[1:])))


def _soc_step(sk, dsk):
    """Maximal SOC step from the quadratic ``(t+a dt)^2 - ||v+a dv||^2 > 0``."""
    scale_s = max(1.0, float(np.max(np.abs(sk), initial=0.0)))
    scale_d = max(1.0, float(np.max(np.abs(dsk), initial=0.0)))
    x = np.asarray(sk, dtype=np.longdouble) / np.longdouble(scale_s)
    y = np.asarray(dsk, dtype=np.longdouble) / np.longdouble(scale_d)
    t, v = x[0], x[1:]
    dt, dv = y[0], y[1:]
    radius = np.linalg.norm(v)
    c = (t - radius) * (t + radius)  # > 0 in the interior
    if not np.isfinite(c) or c <= 0:
        return 0.0
    a = dt * dt - dv @ dv
    b = 2 * (t * dt - v @ dv)
    disc = b * b - 4 * a * c
    # Mathematically disc >= 0 (reverse Cauchy-Schwarz in the Lorentz cone).
    if disc < 0:
        disc = np.longdouble(0.0)
    sq = np.sqrt(disc)
    roots = []
    if a == 0:
        if b < 0:
            roots.append(-c / b)
    else:
        q = -np.longdouble(0.5) * (b + np.copysign(sq, b))
        if q != 0:
            roots.extend((q / a, c / q))
    # The t + a*dt > 0 branch of the cone.
    beta = -t / dt if dt < 0 else np.longdouble(np.inf)
    for root in roots:
        if np.isfinite(root) and root > 0:
            beta = min(beta, root)
    if not np.isfinite(beta):
        return math.inf
    alpha = beta * (np.longdouble(scale_s) / np.longdouble(scale_d))
    if not np.isfinite(alpha) or alpha <= 0:
        return math.inf if alpha > 0 else 0.0
    return float(alpha)


# --------------------------------------------------------------------------
# PSD helpers
# --------------------------------------------------------------------------

def _psd_cholesky(S):
    """Lower Cholesky factor of a symmetric PD matrix, or ``None``."""
    try:
        L = linalg.cholesky(S, lower=True, check_finite=False)
    except (linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite(L).all() or np.any(np.diag(L) <= 0.0):
        return None
    return L


def _psd_hessian_apply(S, L, V, d):
    """Batched ``H V = svec(S^-1 mat(V_j) S^-1)`` via four triangular solves.

    Columns are processed in chunks so that building a dense Hessian for a
    large PSD block never allocates an unbounded ``(ncols, d, d)`` array.
    """
    ncols = V.shape[1]
    out = np.empty_like(V)
    chunk = max(1, min(ncols, 4_000_000 // max(1, d * d)))
    for j0 in range(0, ncols, chunk):
        j1 = min(ncols, j0 + chunk)
        Vj = V[:, j0:j1]
        n = j1 - j0
        M = np.empty((n, d, d), dtype=np.float64)
        for j in range(n):
            M[j] = mat(Vj[:, j], d)
        # S = L L', so S^-1 M S^-1 = L^-T (L^-1 M L^-T) L^-1.
        T = linalg.solve_triangular(L, M, lower=True, check_finite=False)
        C = linalg.solve_triangular(L, np.swapaxes(T, -1, -2), lower=True,
                                    check_finite=False)
        B = linalg.solve_triangular(L.T, C, lower=False, check_finite=False)
        A = linalg.solve_triangular(L.T, np.swapaxes(B, -1, -2),
                                    lower=False, check_finite=False)
        A = 0.5 * (A + np.swapaxes(A, -1, -2))
        for j in range(n):
            out[:, j0 + j] = svec(A[j])
    return out


def _psd_min_eigenvalue(M):
    """Smallest eigenvalue, matching the checker's ``eigh`` settings."""
    try:
        vals = linalg.eigh(M, subset_by_index=[0, 0], eigvals_only=True,
                           driver="evr", check_finite=False)
    except (linalg.LinAlgError, ValueError):
        vals = linalg.eigh(M, eigvals_only=True, check_finite=False)
    return float(vals[0]) if np.isfinite(vals).all() else math.inf


# --------------------------------------------------------------------------
# ConeInfo
# --------------------------------------------------------------------------

class ConeInfo:
    """Barrier/oracles for a Cartesian product of cones in row order."""

    def __init__(self, cones):
        if cones is None:
            cones = []
        blocks = []
        zero_row_parts = []
        nu = 0
        start = 0
        for index, cone in enumerate(cones):
            kind = cone["type"]
            dim_raw = cone["dim"]
            if kind not in _KINDS:
                raise ValueError(f"unsupported cone type {kind!r}")
            if not isinstance(dim_raw, (int, np.integer)) or isinstance(dim_raw, bool):
                raise ValueError("cone dim must be a positive integer")
            dim = int(dim_raw)
            if dim <= 0:
                raise ValueError("cone dim must be a positive integer")
            if kind == "exponential" and dim != 3:
                raise ValueError("exponential cone dim must be 3")
            if kind == "soc" and dim < 2:
                raise ValueError("soc cone dim must be at least 2")
            width = dim * (dim + 1) // 2 if kind == "psd" else dim
            stop = start + width
            blocks.append({"type": kind, "dim": dim, "width": width,
                           "start": start, "stop": stop})
            if kind == "zero":
                zero_row_parts.append(np.arange(start, stop, dtype=np.int64))
            else:
                nu += {"nonnegative": dim, "soc": 2, "exponential": 3,
                       "psd": dim}[kind]
            start = stop
        self.blocks = blocks
        self.m = int(start)
        self.nu = int(nu)
        self.zero_rows = (np.concatenate(zero_row_parts).astype(np.int64, copy=False)
                          if zero_row_parts else np.empty(0, dtype=np.int64))
        self.barrier_mask = np.ones(self.m, dtype=bool)
        self.barrier_mask[self.zero_rows] = False
        self._block_nu = tuple(
            0 if b["type"] == "zero" else
            {"nonnegative": b["dim"], "soc": 2, "exponential": 3,
             "psd": b["dim"]}[b["type"]]
            for b in blocks
        )

    # -- small utilities ---------------------------------------------------
    def _vector(self, a, name):
        v = np.asarray(a, dtype=np.float64).reshape(-1)
        if v.size != self.m:
            raise ValueError(f"{name} must have length {self.m}, got {v.size}")
        return v

    def _block_vector(self, s, b):
        v = np.asarray(s, dtype=np.float64).reshape(-1)
        if v.size == b["width"]:
            return v
        if v.size == self.m:
            return v[b["start"]:b["stop"]]
        raise ValueError("s must be the full iterate or a single cone block")

    def _block(self, k):
        k = int(k)
        n = len(self.blocks)
        if k < 0:
            k += n
        if k < 0 or k >= n:
            raise IndexError(f"block index {k} out of range")
        return self.blocks[k]

    def block_slice(self, k):
        b = self._block(k)
        return slice(b["start"], b["stop"])

    def block_nu(self, k):
        if not self.blocks:
            raise IndexError("no cone blocks")
        return int(self._block_nu[int(k) % len(self.blocks)])

    # -- initialization ----------------------------------------------------
    def initial_point(self):
        """A strictly interior point on barrier rows, exactly zero on zero rows."""
        s = np.zeros(self.m, dtype=np.float64)
        for b in self.blocks:
            sl = slice(b["start"], b["stop"])
            kind, dim = b["type"], b["dim"]
            if kind == "zero":
                continue
            if kind == "nonnegative":
                s[sl] = 1.0
            elif kind == "soc":
                s[sl] = 0.0
                s[b["start"]] = 1.0
            elif kind == "psd":
                s[sl] = svec(np.eye(dim))
            else:  # exponential: (u, v, w) = (0, 1, e), rho = 1
                s[sl] = (0.0, 1.0, E)
        return s

    # -- barrier values ----------------------------------------------------
    def block_barrier(self, k, s):
        """Barrier value of block ``k`` (``s`` may be the full iterate)."""
        b = self._block(k)
        sk = self._block_vector(s, b)
        kind, dim = b["type"], b["dim"]
        if kind == "zero":
            return 0.0
        if kind == "nonnegative":
            if np.any(sk <= 0.0):
                return math.inf
            return float(-np.sum(np.log(sk)))
        if kind == "soc":
            scale, D_scaled, _ = _soc_terms(sk)
            if not np.isfinite(D_scaled) or D_scaled <= 0.0:
                return math.inf
            return float(-math.log(D_scaled) - 2.0 * math.log(scale))
        if kind == "psd":
            S = mat(sk, dim)
            L = _psd_cholesky(S)
            if L is None:
                return math.inf
            return float(-2.0 * np.sum(np.log(np.diag(L))))
        # exponential
        u, v, w = (float(x) for x in sk)
        rho = exp_rho(u, v, w)
        if not (rho > 0.0 and math.isfinite(rho)):
            return math.inf
        return float(-math.log(rho) - math.log(v) - math.log(w))

    def barrier(self, s):
        """Total barrier value at the full iterate ``s``."""
        s = self._vector(s, "s")
        return float(sum(self.block_barrier(k, s) for k in range(len(self.blocks))))

    # -- gradient ----------------------------------------------------------
    def gradient(self, s):
        """Gradient of the barrier; zero rows are exactly zero."""
        s = self._vector(s, "s")
        g = np.zeros(self.m, dtype=np.float64)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for k, b in enumerate(self.blocks):
                sl = slice(b["start"], b["stop"])
                kind, dim = b["type"], b["dim"]
                if kind == "zero":
                    continue
                sk = s[sl]
                if kind == "nonnegative":
                    if np.any(sk <= 0.0) or not np.isfinite(sk).all():
                        raise ValueError("nonnegative gradient outside interior")
                    g[sl] = -1.0 / sk
                elif kind == "soc":
                    scale, D_scaled, u_scaled = _soc_terms(sk)
                    if not np.isfinite(D_scaled) or D_scaled <= 0.0:
                        raise ValueError("SOC gradient outside interior")
                    # g = -2 u / D = -(2/(D_scaled*scale)) u_scaled
                    g[sl] = -(2.0 / (D_scaled * scale)) * u_scaled
                elif kind == "psd":
                    S = mat(sk, dim)
                    L = _psd_cholesky(S)
                    if L is None:
                        raise ValueError("PSD gradient outside interior")
                    Sinv = linalg.cho_solve((L, True), np.eye(dim),
                                            check_finite=False)
                    Sinv = 0.5 * (Sinv + Sinv.T)
                    g[sl] = -svec(Sinv)
                else:  # exponential
                    g[sl] = exp_gradient_hessian(sk)[0]
        g[self.zero_rows] = 0.0
        if not np.isfinite(g).all():
            raise ValueError("nonfinite barrier gradient")
        return g

    def dual_point(self, s, mu):
        """``-mu*gradient(s)`` on barrier rows, exactly zero on zero rows."""
        mu = float(mu)
        z = -mu * self.gradient(s)
        z[self.zero_rows] = 0.0
        return z

    # -- Hessian -----------------------------------------------------------
    def block_hessian_apply(self, k, s, V):
        """Apply block ``k``'s barrier Hessian to ``V`` (shape (width, ncols))."""
        b = self._block(k)
        width = b["width"]
        V_in = np.asarray(V, dtype=np.float64)
        was_1d = V_in.ndim == 1
        if was_1d:
            V2 = V_in.reshape(-1, 1)
        elif V_in.ndim == 2:
            V2 = V_in
        else:
            raise ValueError("V must be a 1-D or 2-D array")
        if V2.shape[0] != width:
            raise ValueError(f"V must have {width} rows for block {k}")
        if V2.shape[1] == 0:
            out = np.empty(V2.shape, dtype=np.float64)
            return out[:, 0] if was_1d else out

        kind, dim = b["type"], b["dim"]
        if kind == "zero":
            out = np.zeros(V2.shape, dtype=np.float64)
            return out[:, 0] if was_1d else out
        sk = self._block_vector(s, b)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            if kind == "nonnegative":
                if np.any(sk <= 0.0):
                    raise ValueError("nonnegative Hessian outside interior")
                out = V2 / (sk * sk)[:, None]
            elif kind == "soc":
                scale, D_scaled, u_scaled = _soc_terms(sk)
                if not np.isfinite(D_scaled) or D_scaled <= 0.0:
                    raise ValueError("SOC Hessian outside interior")
                sign = np.full(width, 2.0 / D_scaled)
                sign[0] *= -1.0
                out = (sign[:, None] * V2
                       + (4.0 / (D_scaled * D_scaled))
                       * np.outer(u_scaled, u_scaled @ V2))
                out /= scale * scale
            elif kind == "psd":
                S = mat(sk, dim)
                L = _psd_cholesky(S)
                if L is None:
                    raise ValueError("PSD Hessian outside interior")
                out = _psd_hessian_apply(S, L, V2, dim)
            else:  # exponential
                _, H = exp_gradient_hessian(sk)
                out = H @ V2
        out = np.asarray(out, dtype=np.float64)
        if not np.isfinite(out).all():
            raise ValueError("nonfinite barrier Hessian action")
        return out[:, 0] if was_1d else out

    def block_hessian(self, k, s):
        """Dense Hessian matrix of block ``k``."""
        return self.block_hessian_apply(k, s, np.eye(self._block(k)["width"]))

    def hessian_apply(self, s, V):
        """Apply the full block-diagonal Hessian to ``V`` (shape (m, ncols))."""
        V_in = np.asarray(V, dtype=np.float64)
        was_1d = V_in.ndim == 1
        V2 = V_in.reshape(-1, 1) if was_1d else V_in
        if V2.ndim != 2 or V2.shape[0] != self.m:
            raise ValueError(f"V must have {self.m} rows")
        out = np.zeros(V2.shape, dtype=np.float64)
        for k, b in enumerate(self.blocks):
            sl = slice(b["start"], b["stop"])
            if b["type"] == "zero":
                continue
            out[sl] = self.block_hessian_apply(k, s, V2[sl])
        return out[:, 0] if was_1d else out

    # -- interior / step limits -------------------------------------------
    def interior(self, s):
        """Strict interior check on barrier rows (zero rows are ignored)."""
        s = self._vector(s, "s")
        if not np.isfinite(s).all():
            return False
        for b in self.blocks:
            kind, dim = b["type"], b["dim"]
            if kind == "zero":
                continue
            sk = s[b["start"]:b["stop"]]
            if kind == "nonnegative":
                ok = bool(np.all(sk > 0.0))
            elif kind == "soc":
                ok = _soc_interior(sk)
            elif kind == "exponential":
                ok = exp_interior(sk)
            else:
                ok = _psd_cholesky(mat(sk, dim)) is not None
            if not ok:
                return False
        return True

    def step_limit(self, s, ds):
        """Largest ``alpha > 0`` with ``s + alpha*ds`` strictly interior.

        Returns ``np.inf`` when the ray never leaves the interior.  Never
        returns a negative number or NaN; nonfinite data or a non-interior
        starting point produce ``0.0``.
        """
        s = self._vector(s, "s")
        ds = self._vector(ds, "ds")
        if not (np.isfinite(s).all() and np.isfinite(ds).all()):
            return 0.0
        limit = math.inf
        for b in self.blocks:
            kind, dim = b["type"], b["dim"]
            if kind == "zero":
                continue
            sl = slice(b["start"], b["stop"])
            sk, dsk = s[sl], ds[sl]
            if kind == "psd":
                S = mat(sk, dim)
                L = _psd_cholesky(S)
                if L is None:
                    return 0.0
                if not np.any(dsk):
                    continue
                dS = mat(dsk, dim)
                # C = L^-1 dS L^-T has the same eigenvalues as
                # S^-1/2 dS S^-1/2 (S = L L'), and
                # S + a dS = L (I + a C) L'.  Hence a_max = -1/lambda_min(C).
                # Explicit whitening is used instead of eigh(S, -dS): the
                # latter needs -dS positive definite and can return the wrong
                # (negative) eigenvalue branch for indefinite directions.
                T = linalg.solve_triangular(L, dS, lower=True, check_finite=False)
                C = linalg.solve_triangular(L, T.T, lower=True, check_finite=False)
                C = 0.5 * (C + C.T)
                lam = _psd_min_eigenvalue(C)
                if not math.isfinite(lam):
                    return 0.0
                step = math.inf if lam >= 0.0 else -1.0 / lam
            else:
                if kind == "nonnegative":
                    ok = bool(np.all(sk > 0.0))
                elif kind == "soc":
                    ok = _soc_interior(sk)
                else:
                    ok = exp_interior(sk)
                if not ok:
                    return 0.0
                if not np.any(dsk):
                    continue
                if kind == "nonnegative":
                    neg = dsk < 0.0
                    if np.any(neg):
                        with np.errstate(over="ignore", divide="ignore"):
                            step = float(np.min(-sk[neg] / dsk[neg]))
                    else:
                        step = math.inf
                elif kind == "soc":
                    step = _soc_step(sk, dsk)
                else:
                    step = _exp_step(sk, dsk)
            if math.isnan(step):
                return 0.0
            if step < 0.0:
                return 0.0
            if step < limit:
                limit = step
        return float(limit)

    # -- cone defects (identical to the independent checker) ---------------
    def _cone_defect(self, v, dual):
        worst = 0.0
        for b in self.blocks:
            block = v[b["start"]:b["stop"]]
            if not np.isfinite(block).all():
                return math.inf
            norm = float(np.max(np.abs(block), initial=0.0))
            u = block / max(1.0, norm)
            kind, dim = b["type"], b["dim"]
            if kind == "zero":
                violation = 0.0 if dual else float(np.max(np.abs(u), initial=0.0))
            elif kind == "nonnegative":
                violation = max(0.0, -float(np.min(u)))
            elif kind == "soc":
                violation = max(0.0, float(np.linalg.norm(u[1:])) - float(u[0]))
            elif kind == "exponential":
                transformed = (-u[1], -u[0], E * u[2]) if dual else u
                violation = _exp_violation(transformed)
            else:  # psd
                lam = _psd_min_eigenvalue(mat(u, dim))
                violation = max(0.0, -lam) if math.isfinite(lam) else math.inf
            if not math.isfinite(violation):
                return math.inf
            worst = max(worst, violation)
        return float(worst)

    def defects(self, s, z):
        """Checker-equivalent ``(primal_cone_defect, dual_cone_defect)``."""
        s = self._vector(s, "s")
        z = self._vector(z, "z")
        return self._cone_defect(s, False), self._cone_defect(z, True)
