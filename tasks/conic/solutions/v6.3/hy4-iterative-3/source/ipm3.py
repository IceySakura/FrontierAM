"""Numerically stable primal-dual interior-point solver for convex cone programs.

    min  .5 x'P x + q'x    s.t.  A x + s = b,   s in K.

The iterate is (x, s, z), with z an INDEPENDENT dual variable in K*.  The
linear KKT defects

    F1 = P x + q + A' z,     F2 = A x + s - b

are linear in the step, so a (near) full Newton step drives them to machine
precision.  Complementarity is linearized with a cone-wise SPD scaling W
(normalized by mu = s'z / nu) that satisfies W s = z, the property that makes
the Newton direction reduce complementarity:

    nonnegative : W = diag(z / s)                      (exact NT scaling)
    soc         : W = (dz/ds) [A A'/(1+a) - J]        (exact NT scaling)
    psd         : W v = svec(P mat(v) P), P S P = Z  (exact NT scaling)
    exponential : W = rho * mu * H(s)                 (primal Hessian)

Unlike a pure ``z = -mu grad Phi(s)`` recomputation, these scalings are built
from the independent iterate pair (s, z), avoid cancellation-prone gradients
at near-boundary slacks, and keep the dual iterate exact.  Zero rows are
equalities with free multipliers.

The Newton system (E = zero-cone rows, B = barrier rows) is

    dz_B = c1_B - W_B ds_B,   ds = -F2 - A dx,  c1_B = -(1-sigma) z_B,
    [ P + A_B' W_B A_B   A_E' ] [ dx   ]   [ -F1 - A_B'(c1_B + W_B F2_B) ]
    [ A_E                 0   ] [ dz_E ] = [ -F2_E                        ]

sigma is chosen from a Mehrotra affine predictor (one factorization serves
both directions).  Steps obey fraction-to-boundary limits for s and z plus an
Armijo backtrack on the linear residual and the complementarity gap.

Every answer that leaves this module is verified with the published
check_solution (or an exact local replica if the samples module is absent),
so `solved` is never returned unverified.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import time

import numpy as np
from scipy import sparse
import scipy.linalg as sla
import scipy.sparse.linalg as spla

from cones import ConeInfo, mat, svec, exp_gradient_hessian, E as EULER
from functools import lru_cache

SQRT2 = math.sqrt(2.0)


@lru_cache(maxsize=64)
def _psd_idx(d):
    rows = np.concatenate([np.arange(j + 1, dtype=np.intp)
                           for j in range(d)])
    cols = np.repeat(np.arange(d, dtype=np.intp), np.arange(1, d + 1))
    return rows, cols, rows != cols


def _psd_batch_mat(V, d):
    """(width, ncols) -> (ncols, d, d) symmetric matrices."""
    rows, cols, off = _psd_idx(d)
    vals = V.T.copy()
    vals[:, off] /= SQRT2
    M = np.zeros((V.shape[1], d, d))
    M[:, rows, cols] = vals
    M[:, cols, rows] = vals
    return M


def _psd_batch_svec(M, d):
    """(ncols, d, d) -> (width, ncols) svec encoding."""
    rows, cols, off = _psd_idx(d)
    vals = 0.5 * (M[:, rows, cols] + M[:, cols, rows])
    vals[:, off] *= SQRT2
    return vals.T


DENSE_MAX = 2600
_BLOCKW_MAX = 24
_UNRESOLVED = {"status": "unresolved", "x": None, "s": None, "z": None}


def _maxabs(v):
    if v is None or np.size(v) == 0:
        return 0.0
    return float(np.max(np.abs(v)))


def _colmax(M, n):
    out = np.zeros(n)
    np.maximum.at(out, M.indices, np.abs(M.data))
    return out


# --------------------------------------------------------------------------
# Cone-wise dual scaling (all formulae use z, never grad Phi(s)).
# --------------------------------------------------------------------------

_TEXP = np.array([[0.0, -1.0, 0.0],
                  [-1.0, 0.0, 0.0],
                  [0.0, 0.0, EULER]], dtype=np.float64)
_TEXP_INV = np.array([[0.0, -1.0, 0.0],
                      [-1.0, 0.0, 0.0],
                      [0.0, 0.0, 1.0 / EULER]], dtype=np.float64)


MODE = "hybrid"  # exact NT for LP/SOC/PSD; normalized primal Hessian for exp
PSD_MODE = "nt"      # "nt" (exact W s = z) or "dual" (rho-normalized H_*^-1)
EXP_MODE = "primal"  # "primal" (rho-normalized mu*H(s)) or "dual" or "rank1"


class _DualScaling:
    """SPD scaling with W_k s_k = z_k, applied blockwise.

    ``rank1`` uses the cone-agnostic Broyden/NT-like update

        W = z z'/gap + beta (I - s s'/||s||^2),   beta = gap/||s||^2,

    which satisfies W s = z exactly for arbitrary interior s,z, has no
    cancellation-prone barrier derivatives, and is SPD whenever gap>0.
    ``dual`` uses the dual barrier Hessian inverse (kept for comparison).
    """

    def __init__(self, ci, mu, s, mode=None):
        self.ci = ci
        self.mu = max(float(mu), 1e-300)
        self.s = np.asarray(s, dtype=np.float64)
        self.mode = mode or MODE
        self.kinds = [b["type"] for b in ci.blocks]
        self.dims = [b["dim"] for b in ci.blocks]

    @staticmethod
    def _det(v):
        """Lorentz determinant (t-|v|)(t+|v|) in extended precision."""
        t = np.longdouble(float(v[0]))
        vv = np.asarray(v[1:], dtype=np.longdouble)
        r = np.sqrt(np.sum(vv * vv))
        return float((t - r) * (t + r))

    def _item_apply(self, item, V2):
        """Apply one cached scaling (without its rho factor)."""
        kind = item[0]
        if kind == "rank1":
            zk, gapk, sk, ss, beta = item[1:6]
            return (np.outer(zk, zk @ V2) / gapk
                    + beta * (V2 - np.outer(sk, sk @ V2) / ss))
        if kind == "diag":
            return item[1][:, None] * V2
        if kind == "socnt":
            A, scale, ipa = item[1], item[2], item[3]
            JV = V2.copy()
            JV[1:] *= -1.0
            return scale * (np.outer(A, A @ V2) / ipa - JV)
        if kind == "soc":
            zk, det, sc = item[1], item[2], item[3]
            JV = V2.copy()
            JV[1:] *= -1.0
            return sc * (2.0 * np.outer(zk, zk @ V2) - det * JV)
        if kind == "psd":
            Z, d, sc = item[1], item[2], item[3]
            M = _psd_batch_mat(V2, d)
            return sc * _psd_batch_svec(np.matmul(np.matmul(Z, M), Z), d)
        if kind == "psdnt":
            P, d = item[1], item[2]
            M = _psd_batch_mat(V2, d)
            return _psd_batch_svec(np.matmul(np.matmul(P, M), P), d)
        return item[1] @ V2

    def prepare(self, z):
        """Return a cache (one entry per cone block) computed from (s, z)."""
        cache = [None] * len(self.ci.blocks)
        z = np.asarray(z, dtype=np.float64)
        if self.mode == "identity":
            for k, b in enumerate(self.ci.blocks):
                if self.kinds[k] != "zero":
                    cache[k] = ("diag", np.ones(b["width"]), 1.0)
            return cache
        if self.mode == "active":
            # Pin slacks that have essentially reached the boundary: a large
            # diagonal weight makes their ds negligible, so a FULL Newton step
            # can kill F1/F2 without leaving the cone.
            for k, b in enumerate(self.ci.blocks):
                sl = slice(b["start"], b["stop"])
                if self.kinds[k] == "zero":
                    continue
                sk = self.s[sl]
                w = np.where(np.abs(sk) < 1e-5, 1e8, 1.0)
                cache[k] = ("diag", w, 1.0)
            return cache
        mu = self.mu
        for k, b in enumerate(self.ci.blocks):
            sl = slice(b["start"], b["stop"])
            kind = self.kinds[k]
            if kind == "zero":
                continue
            sk, zk = self.s[sl], z[sl]
            gapk = max(float(sk @ zk), 1e-300)
            if self.mode == "rank1":
                ss = max(float(sk @ sk), 1e-300)
                cache[k] = ("rank1", zk.copy(), gapk, sk.copy(), ss,
                            gapk / ss, 1.0)
                continue
            if self.mode == "hybrid" and kind == "nonnegative":
                # Exact NT scaling for the nonnegative cone.
                cache[k] = ("diag", zk / np.maximum(sk, 1e-300), 1.0)
                continue
            if self.mode == "hybrid" and kind == "soc":
                ds, dz = self._det(sk), self._det(zk)
                if ds > 0.0 and dz > 0.0 and math.isfinite(ds + dz):
                    rds, rdz = math.sqrt(ds), math.sqrt(dz)
                    a = gapk / (rds * rdz)
                    Js = sk.copy()
                    Js[1:] *= -1.0
                    A = Js / rds + zk / rdz
                    cache[k] = ("socnt", A, rdz / rds, 1.0 + a, 1.0)
                    continue
            item = None
            if self.mode == "hybrid" and kind == "psd" and PSD_MODE == "nt":
                # NT scaling P S P = Z, so W v = svec(P mat(v) P) has W s = z.
                try:
                    d = self.dims[k]
                    S = mat(sk, d)
                    Zm = mat(zk, d)
                    vals, Q = sla.eigh(0.5 * (S + S.T), check_finite=False)
                    vals = np.maximum(vals, 1e-300)
                    Sh = (Q * np.sqrt(vals)) @ Q.T
                    Shi = (Q / np.sqrt(vals)) @ Q.T
                    T = 0.5 * (Sh @ Zm @ Sh + (Sh @ Zm @ Sh).T)
                    tv, V = sla.eigh(T, check_finite=False)
                    Th = (V * np.sqrt(np.maximum(tv, 1e-300))) @ V.T
                    P = Shi @ Th @ Shi
                    P = 0.5 * (P + P.T)
                    if np.isfinite(P).all() and np.max(np.abs(P)) < 1e6:
                        item = ("psdnt", P, d)
                except Exception:
                    item = None
            if (item is None and self.mode == "hybrid"
                    and kind == "exponential" and EXP_MODE == "primal"):
                try:
                    _, H = exp_gradient_hessian(sk)
                    item = ("exp", mu * H)
                except Exception:
                    item = None
            if (item is None and self.mode == "hybrid"
                    and kind == "exponential" and EXP_MODE == "rank1"):
                ss = max(float(sk @ sk), 1e-300)
                item = ("rank1", zk.copy(), gapk, sk.copy(), ss,
                        gapk / ss)
            if item is None:
                # Dual-barrier scaling W = H_*(z)^{-1}/mu.
                if kind == "nonnegative":
                    item = ("diag", zk * zk / mu)
                elif kind == "soc":
                    det = self._det(zk)
                    item = ("soc", zk.copy(), det, 0.5 / mu)
                elif kind == "psd":
                    d = self.dims[k]
                    item = ("psd", mat(zk, d), d, 1.0 / mu)
                else:
                    y = _TEXP @ zk
                    try:
                        _, H = exp_gradient_hessian(y)
                        Hinv = sla.inv(H, check_finite=False)
                        W = (_TEXP_INV @ Hinv @ _TEXP_INV) / mu
                        if not np.isfinite(W).all():
                            raise ValueError("nonfinite exp scaling")
                    except Exception:
                        W = np.eye(3) * max(1e-12, float(zk @ zk) / mu)
                    item = ("exp", W)
            rho = 1.0
            if self.mode == "hybrid":
                # Normalize so that s_k' W_k s_k = s_k' z_k (and, when
                # W_k s_k is parallel to z_k, W_k s_k = z_k exactly).
                try:
                    Ws = self._item_apply(item, sk.reshape(-1, 1))[:, 0]
                    denom = float(sk @ Ws)
                    good = (math.isfinite(denom) and denom > 0.0
                            and np.isfinite(Ws).all())
                except Exception:
                    good = False
                if good:
                    rho = float(np.clip(gapk / denom, 1e-10, 1e10))
                else:
                    # Ill-conditioned barrier Hessian near the boundary:
                    # fall back to a positive diagonal (always SPD, stable).
                    diag = np.maximum(np.abs(zk), 1e-8) / np.maximum(
                        np.abs(sk), 1e-8)
                    item = ("diag", diag)
                    Ws = self._item_apply(item, sk.reshape(-1, 1))[:, 0]
                    denom = float(sk @ Ws)
                    if math.isfinite(denom) and denom > 0.0:
                        rho = float(np.clip(gapk / denom, 1e-10, 1e10))
            cache[k] = item + (rho,)
        return cache

    def apply(self, k, Vk, cache):
        """Apply W_k to Vk of shape (width, ncols)."""
        Vk = np.asarray(Vk, dtype=np.float64)
        was1 = Vk.ndim == 1
        V2 = Vk.reshape(-1, 1) if was1 else Vk
        item = cache[k]
        if item is None:
            out = np.zeros(V2.shape)
            return out[:, 0] if was1 else out
        with np.errstate(over="ignore", invalid="ignore"):
            out = self._item_apply(item, V2) * item[-1]
        return out[:, 0] if was1 else out


def _dual_view(ci, z):
    """Map z (in K*) into K for step limits (identity except exp cones)."""
    out = np.asarray(z, dtype=np.float64).copy()
    for b in ci.blocks:
        if b["type"] == "exponential":
            st = b["start"]
            a, bb, c = out[st], out[st + 1], out[st + 2]
            out[st], out[st + 1], out[st + 2] = -bb, -a, EULER * c
    return out


def _initial_dual(ci):
    """A central dual point -grad Phi(s0) at the canonical interior point."""
    s0 = ci.initial_point()
    z = -ci.gradient(s0)
    z[ci.zero_rows] = 0.0
    return s0, z


def _block_shift(kind, dim, sk, e):
    """Smallest shift tau>=0 such that sk + tau*e is strictly interior."""
    if kind == "nonnegative":
        return max(0.0, 1.0 - float(np.min(sk)))
    if kind == "soc":
        r = float(np.linalg.norm(sk[1:]))
        return max(0.0, r - float(sk[0])) + 1.0
    if kind == "psd":
        S = mat(sk, dim)
        try:
            lam = float(sla.eigh(S, eigvals_only=True, check_finite=False)[0])
        except Exception:
            lam = -_maxabs(sk) * max(1, dim)
        return max(0.0, -lam) + 1.0
    # Exponential: the canonical ray (0,1,e) enters the interior for large tau.
    tau = max(1.0 - float(sk[1]), 1.0 - float(sk[2]) / EULER, 0.0) + 1.0
    for _ in range(60):
        p = sk + tau * e
        u, v, w = float(p[0]), float(p[1]), float(p[2])
        if v > 0.0 and w > 0.0:
            ratio = w / v
            l = math.log1p((w - v) / v) if 0.5 <= ratio <= 2.0 \
                else math.log(w) - math.log(v)
            if v * l - u > 0.0:
                return tau
        tau *= 2.0
        if tau > 1e150:
            break
    return tau


# --------------------------------------------------------------------------
# Scaling of the problem data (Ruiz-style, from ipm.py).
# --------------------------------------------------------------------------

def _scaling(P, q, A, b, ci):
    n, m = q.size, b.size
    e = np.ones(n)
    r = np.ones(m)
    try:
        Ac = A.tocsr().astype(np.float64)
        Pc = P.tocsr().astype(np.float64)
        for _ in range(3):
            As = Ac.multiply(r[:, None]).multiply(e[None, :]).tocsr()
            Ps = Pc.multiply(e[:, None]).multiply(e[None, :]).tocsr()
            col = np.zeros(n)
            if As.nnz:
                col = np.maximum(col, _colmax(As, n))
            if Ps.nnz:
                col = np.maximum(col, _colmax(Ps, n))
            col = np.maximum(col, np.abs(q * e))
            de = np.clip(1.0 / np.sqrt(np.maximum(1.0, col)), 1e-4, 1e4)
            e = e * de
            As = Ac.multiply(r[:, None]).multiply(e[None, :]).tocsr()
            bs = b * r
            Aabs = abs(As).tocsr()
            for blk in ci.blocks:
                sl = slice(blk["start"], blk["stop"])
                sub = Aabs[sl]
                mx = float(sub.data.max()) if sub.nnz else 0.0
                mx = max(mx, float(np.abs(bs[sl]).max(initial=0.0)))
                dr = min(max(1.0 / math.sqrt(max(1.0, mx)), 1e-4), 1e4)
                r[sl] *= dr
        qs = q * e
        Ps = Pc.multiply(e[:, None]).multiply(e[None, :]).tocsr()
        bs = b * r
        pm = float(np.abs(Ps.data).max(initial=0.0)) if Ps.nnz else 0.0
        c = 1.0 / max(1.0, float(np.abs(qs).max(initial=0.0)), pm,
                      float(np.abs(bs).max(initial=0.0)))
    except Exception:
        return np.ones(n), np.ones(m), 1.0
    if not (np.isfinite(e).all() and np.isfinite(r).all() and math.isfinite(c)):
        return np.ones(n), np.ones(m), 1.0
    return e, r, c


# --------------------------------------------------------------------------
# Work data and linear algebra.
# --------------------------------------------------------------------------

class _Work:
    def __init__(self, P, q, A, b, cones, offset):
        self.P0, self.q0, self.A0, self.b0 = P, q, A, b
        self.cones, self.offset = cones, offset
        self.n, self.m = q.size, b.size
        self.ci = ConeInfo(cones)
        ci = self.ci
        self.zero = np.asarray(ci.zero_rows, dtype=np.int64)
        self.mE = int(self.zero.size)
        self.isbar = np.ones(self.m, dtype=bool)
        self.isbar[self.zero] = False
        self.bar_rows = np.flatnonzero(self.isbar)
        self.nu = max(1.0, float(ci.nu))
        self.bar_blocks = [k for k, bl in enumerate(ci.blocks)
                           if bl["type"] != "zero"]
        self.e, self.r, self.c = _scaling(P, q, A, b, ci)
        E = sparse.diags(self.e, format="csr")
        R = sparse.diags(self.r, format="csr")
        self.As = (R @ A @ E).tocsr()
        self.Ps = (self.c * (E @ P @ E)).tocsr()
        self.qs = self.c * (self.e * q)
        self.bs = self.r * b
        self.At = self.As.T.tocsr()
        self.Pdense = self.Ps.toarray() if self.n <= DENSE_MAX else None
        self.AEdense = self.As[self.zero].toarray() if self.mE else None
        self.blocks = []
        for k in self.bar_blocks:
            bl = ci.blocks[k]
            sl = slice(bl["start"], bl["stop"])
            self.blocks.append((k, bl["width"], sl, self.As[sl].tocsr()))
        self.use_dense = self.n <= DENSE_MAX and len(self.blocks) > 0
        self.small_blocks = all(w <= _BLOCKW_MAX for _, w, _, _ in self.blocks)
        self.Kdense = None
        if self.use_dense:
            self.Kdense = np.zeros((self.n + self.mE, self.n + self.mE))
            if self.mE:
                self.Kdense[:self.n, self.n:] = self.AEdense.T
                self.Kdense[self.n:, :self.n] = self.AEdense

    def F(self, x, s, z):
        return (self.Ps @ x + self.qs + self.At @ z,
                self.As @ x + s - self.bs)

    def step_limit(self, s, ds, z, dz):
        try:
            amax_s = self.ci.step_limit(s, ds)
            amax_z = self.ci.step_limit(_dual_view(self.ci, z),
                                        _dual_view(self.ci, dz))
        except Exception:
            return 1.0
        amax = min(amax_s, amax_z)
        if not math.isfinite(amax) or amax <= 0.0:
            return 1.0
        return amax

    def interiors(self, s, z):
        try:
            return (bool(self.ci.interior(s)) and
                    bool(self.ci.interior(_dual_view(self.ci, z))))
        except Exception:
            return False


class _Newton:
    """One factorization of the KKT matrix per iteration."""

    def __init__(self, work, s, z, mu, F1, F2, identity=False,
                 polish_mode=None):
        self.W = work
        self.s = np.asarray(s, dtype=np.float64)
        self.F1, self.F2 = F1, F2
        self.zB = z[work.bar_rows].copy()
        self.ok = False
        self.HV = []
        self.Winv = []
        n, mE = work.n, work.mE
        try:
            ws = _DualScaling(work.ci, mu, self.s,
                              mode=polish_mode or ("identity" if identity
                                                   else None))
            cache = ws.prepare(z)
            if work.use_dense:
                M = work.Pdense.copy()
                for k, w, sl, Ak in work.blocks:
                    V = np.empty((w, n + 1))
                    V[:, :n] = Ak.toarray()
                    V[:, n] = F2[sl]
                    WV = ws.apply(k, V, cache)
                    if not np.isfinite(WV).all():
                        return
                    self.HV.append((k, sl, WV))
                    M += Ak.T @ WV[:, :n]
                # Tiny ABSOLUTE regularization: scaling it by max|M| would
                # inject an O(max|M|) perturbation into the Newton equations
                # and destroy stationarity once W has 1/mu-sized entries.
                M.flat[::n + 1] += 1e-10
                # Symmetric equilibration: x_s = d*x makes the (1,1) block
                # O(1) even when W has 1/mu-sized entries.  Without this the
                # normal equations lose 10+ digits near an active boundary.
                d = np.sqrt(np.maximum(np.abs(np.diag(M)), 1e-12))
                d = np.maximum(d, 1e-6)
                Ms = M / np.outer(d, d)
                AEd = work.AEdense / d[None, :] if mE else None
                K = work.Kdense.copy()
                K[:n, :n] = Ms
                if mE:
                    K[:n, n:] = AEd.T
                    K[n:, :n] = AEd
                self.d2 = 0.0
                for d2 in ((0.0, 1e-11, 1e-8, 1e-6) if mE else (0.0,)):
                    if mE and d2:
                        K[n:, n:] = -d2 * np.eye(mE)
                    try:
                        self.lu = sla.lu_factor(K, check_finite=False)
                        self.d2 = d2
                        break
                    except Exception:
                        self.lu = None
                if self.lu is None:
                    return
                self.M, self.K, self.d, self.AEd = Ms, K, d, AEd
                self.ok = True
            elif work.small_blocks and work.blocks:
                Bs = []
                for k, w, sl, Ak in work.blocks:
                    Wk = ws.apply(k, np.eye(w), cache)
                    try:
                        Winv = sla.inv(Wk, check_finite=False)
                    except Exception:
                        Winv = np.eye(w) / max(mu, 1e-12)
                    self.Winv.append((sl, Winv))
                    Bs.append(sparse.csr_matrix(-Winv))
                D = sparse.block_diag(Bs, format="csr")
                A_B = work.As[work.bar_rows].tocsr()
                A_E = work.As[work.zero].tocsr() if mE else sparse.csr_matrix((0, n))
                rows = [[work.Ps + 1e-10 * sparse.eye(n, format="csr"), A_B.T,
                         A_E.T if mE else sparse.csr_matrix((n, 0))],
                        [A_B, D, sparse.csr_matrix((len(work.bar_rows), mE))],
                        [A_E if mE else sparse.csr_matrix((0, n)),
                         sparse.csr_matrix((mE, len(work.bar_rows))),
                         -1e-9 * sparse.eye(mE, format="csr")]]
                K = sparse.bmat(rows, format="csc")
                self.lu = spla.splu(K)
                self.ok = True
        except Exception:
            self.ok = False

    def solve(self, sigma):
        """Return (dx, ds, dz) for centering parameter sigma, or None."""
        W = self.W
        if not self.ok:
            return None
        n, mE, zero = W.n, W.mE, W.zero
        F1, F2 = self.F1, self.F2
        c1 = np.zeros(W.m)
        c1[W.bar_rows] = -(1.0 - float(sigma)) * self.zB
        try:
            if W.use_dense:
                rhs_x = -F1.copy()
                for k, sl, WV in self.HV:
                    rhs_x -= W.As[sl].T @ (c1[sl] + WV[:, n])
                rhs_E = -F2[zero] if mE else np.empty(0)
                rhs_x_s = rhs_x / self.d
                rhs = np.concatenate([rhs_x_s, rhs_E])
                sol = sla.lu_solve(self.lu, rhs, check_finite=False)
                # Iterative refinement on the equilibrated KKT residual.
                for _ in range(3):
                    xs0, dE0 = sol[:n], sol[n:]
                    r1 = rhs_x_s - (self.M @ xs0 + (
                        self.AEd.T @ dE0 if mE else 0.0))
                    r2 = rhs_E - (self.AEd @ xs0 if mE else 0.0) \
                         - (self.K[n:, n:] @ dE0 if mE else 0.0)
                    delta = sla.lu_solve(self.lu, np.concatenate([r1, r2]),
                                         check_finite=False)
                    sol = sol + delta
                    if _maxabs(delta) <= 1e-14 * (1.0 + _maxabs(sol)):
                        break
                if not np.isfinite(sol).all():
                    return None
                dx = sol[:n] / self.d
                ds = -F2 - W.As @ dx
                ds[zero] = 0.0
                dz = np.zeros(W.m)
                dz[W.bar_rows] = c1[W.bar_rows]
                for k, sl, WV in self.HV:
                    dz[sl] += WV[:, :n] @ dx + WV[:, n]
                if mE:
                    dz[zero] = sol[n:]
                return dx, ds, dz
            else:
                c1W = np.zeros(len(W.bar_rows))
                lookup = -np.ones(W.m, dtype=np.int64)
                lookup[W.bar_rows] = np.arange(len(W.bar_rows), dtype=np.int64)
                for sl, Winv in self.Winv:
                    idx = lookup[sl.start:sl.stop]
                    if np.any(idx < 0):
                        continue
                    c1W[idx] = Winv @ c1[sl]
                rhs = np.concatenate([
                    -F1, -F2[W.bar_rows] - c1W,
                    -F2[zero] if mE else np.empty(0)])
                sol = self.lu.solve(rhs)
                if not np.isfinite(sol).all():
                    return None
                dx = sol[:n]
                dzB = sol[n:n + len(W.bar_rows)]
                ds = -F2 - W.As @ dx
                ds[zero] = 0.0
                dz = np.zeros(W.m)
                dz[W.bar_rows] = dzB
                if mE:
                    dz[zero] = sol[n + len(W.bar_rows):]
                return dx, ds, dz
        except Exception:
            return None


# --------------------------------------------------------------------------
# Independent verification (published checker, with exact local fallback).
# --------------------------------------------------------------------------

_CHECKER = None
_CHECKER_TRIED = False


class _ProblemView:
    def __init__(self, P, q, A, b, cones, offset):
        self.P, self.q, self.A, self.b = P, q, A, b
        self.cones = cones
        self.objective_offset = float(offset)


def _get_checker():
    global _CHECKER, _CHECKER_TRIED
    if _CHECKER_TRIED:
        return _CHECKER
    _CHECKER_TRIED = True
    try:
        sys.path.insert(0, "/workspace/samples/io")
        from check import check_solution  # type: ignore
        _CHECKER = check_solution
        return _CHECKER
    except Exception:
        pass
    for root in ("/workspace/samples/io", "/workspace/samples",
                 os.path.dirname(os.path.dirname(os.path.abspath(__file__)))):
        for path in (os.path.join(root, "check.py"),
                     os.path.join(root, "io", "check.py")):
            if os.path.isfile(path):
                try:
                    spec = importlib.util.spec_from_file_location("_ipm3_check", path)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    _CHECKER = mod.check_solution
                    return _CHECKER
                except Exception:
                    continue
    return None


def _local_check(P, q, A, b, cones, offset, x, s, z, tol=1e-8, ci=None):
    """Exact replica of the published check_solution for status='solved'."""
    try:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        s = np.asarray(s, dtype=np.float64).reshape(-1)
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        if not (x.size == q.size and s.size == b.size and z.size == b.size):
            return False, {}
        if not (np.isfinite(x).all() and np.isfinite(s).all()
                and np.isfinite(z).all()):
            return False, {}
        Ax, Px, Atz = A @ x, P @ x, A.T @ z
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rp = _maxabs(Ax + s - b) / (1.0 + max(_maxabs(Ax), _maxabs(s),
                                                   _maxabs(b)))
            rd = _maxabs(Px + q + Atz) / (1.0 + max(_maxabs(Px), _maxabs(q),
                                                     _maxabs(Atz)))
            xPx, qx, bz = float(x @ Px), float(q @ x), float(b @ z)
            p0, d0 = 0.5 * xPx + qx, -0.5 * xPx - bz
            gap = abs(p0 - d0)
            scale = max(abs(p0), abs(d0))
            rel = gap / scale if scale else 0.0
        if ci is None:
            ci = ConeInfo(cones)
        cp, cd = ci.defects(s, z)
        ok = (rp <= tol and rd <= tol and cp <= tol and cd <= tol
              and (gap <= tol or rel <= tol))
        return bool(ok), {"primal": rp, "dual": rd, "primal_cone": cp,
                         "dual_cone": cd, "gap_absolute": gap,
                         "gap_relative": rel}
    except Exception:
        return False, {}


def _verify(work, x, s, z):
    """Check a candidate in ORIGINAL coordinates with the official checker."""
    res = {"status": "solved", "x": x, "s": s, "z": z}
    fn = _get_checker()
    if fn is not None:
        try:
            rep = fn(_ProblemView(work.P0, work.q0, work.A0, work.b0,
                                 work.cones, work.offset), res, tol=1e-8)
            return bool(rep.get("passed"))
        except Exception:
            pass  # only an unavailable/broken checker falls back to the replica
    ok, _ = _local_check(work.P0, work.q0, work.A0, work.b0, work.cones,
                         work.offset, x, s, z, tol=1e-8, ci=work.ci)
    return ok


def _assemble(work, xs, ss, zs, polish_dual=True):
    """Map scaled iterate to original coordinates; polish free duals."""
    if not (np.isfinite(xs).all() and np.isfinite(ss).all()
            and np.isfinite(zs).all()):
        return None
    zs = zs.copy()
    if polish_dual and work.mE and work.AEdense is not None:
        try:
            r1 = work.Ps @ xs + work.qs + work.At @ zs
            dlam, *_ = sla.lstsq(work.AEdense.T, -r1, check_finite=False)
            zs2 = zs.copy()
            zs2[work.zero] += dlam
            r2 = r1 + work.AEdense.T @ dlam
            if _maxabs(r2) < _maxabs(r1):
                zs = zs2
        except Exception:
            pass
    return (work.e * xs, ss / work.r, work.r * zs / work.c)


# --------------------------------------------------------------------------
# Main driver.
# --------------------------------------------------------------------------

def _run(work, deadline, max_iter, verbose, sigma_fixed=None,
         start_mode="feasible"):
    """Return a list of scaled candidate triples (x,s,z), best first."""
    def vprint(*args):
        if verbose:
            print(*args, flush=True)

    ci, zero, n = work.ci, work.zero, work.n
    s_can, z = _initial_dual(ci)
    s_can = np.asarray(s_can, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64).copy()
    z[zero] = 0.0
    try:
        wp = np.ones(work.m)
        if work.mE:
            wp[zero] = 1e4
        WA = work.As.multiply(wp[:, None]).tocsr()
        rhs = (work.bs - s_can) * wp
        xx, *_ = spla.lsqr(WA, rhs, atol=1e-14, btol=1e-14, iter_lim=400)
        x = np.asarray(xx, dtype=np.float64)
        if not np.isfinite(x).all():
            x = np.zeros(n)
        if start_mode == "feasible":
            # Primal-feasible start: s = b - A x, shifted minimally into the
            # interior.  This removes the huge first-step residual of a purely
            # canonical start on instances with large |b|.
            s = work.bs - work.As @ x
            s[zero] = 0.0
            for k, b in enumerate(ci.blocks):
                if b["type"] == "zero":
                    continue
                sl = slice(b["start"], b["stop"])
                tau = _block_shift(b["type"], b["dim"], s[sl], s_can[sl])
                if math.isfinite(tau) and tau > 0.0:
                    s[sl] += tau * s_can[sl]
            if not ci.interior(s):
                s = s_can.copy()
            # Scale the (interior) dual so that s'z = nu (mu = 1 initially).
            g0 = float(s @ z)
            if math.isfinite(g0) and g0 > 0.0:
                z *= work.nu / g0
            z[zero] = 0.0
        else:
            s = s_can.copy()
        if work.mE and work.AEdense is not None:
            r1 = work.Ps @ x + work.qs + work.At @ z
            dlam, *_ = sla.lstsq(work.AEdense.T, -r1, check_finite=False)
            z[zero] = dlam
    except Exception:
        x = np.zeros(n)
        s = s_can.copy()

    best = []

    def record(x, s, z, fnorm, fscale, gap, p0s):
        qv = max(fnorm / (1e-10 * fscale),
                 gap / (3e-11 * (1.0 + abs(p0s))))
        if math.isfinite(qv):
            best.append((qv, x.copy(), s.copy(), z.copy()))
            best.sort(key=lambda t: t[0])
            del best[8:]

    for it in range(int(max_iter)):
        if deadline is not None and time.monotonic() > deadline:
            break
        F1, F2 = work.F(x, s, z)
        fscale = 1.0 + max(_maxabs(F1), _maxabs(F2),
                          _maxabs(work.qs), _maxabs(work.bs))
        fnorm = math.sqrt(float(F1 @ F1) + float(F2 @ F2))
        gap = max(0.0, float(s @ z))
        p0s = 0.5 * float(x @ (work.Ps @ x)) + float(work.qs @ x)
        record(x, s, z, fnorm, fscale, gap, p0s)
        mu = max(gap / work.nu, 1e-16)
        vprint("it %2d mu %.2e F %.2e gap %.2e" % (it, mu, fnorm, gap))
        if fnorm <= 1e-12 * fscale and gap <= 1e-11 * (1.0 + abs(p0s)):
            break
        if deadline is not None and time.monotonic() > deadline:
            break
        try:
            nw = _Newton(work, s, z, mu, F1, F2)
        except Exception:
            break
        if not nw.ok:
            break
        if sigma_fixed is not None:
            sigma = float(sigma_fixed)
            alpha_a = 0.0
        else:
            d_aff = nw.solve(0.0)
            if d_aff is None:
                break
            dxa, dsa, dza = d_aff
            amax_a = work.step_limit(s, dsa, z, dza)
            alpha_a = min(1.0, 0.995 * amax_a)
            if not (alpha_a > 0.0):
                break
            sigma = float(np.clip((1.0 - alpha_a) ** 3, 0.02, 0.85))
            if not math.isfinite(sigma):
                sigma = 0.2
        # Scalar Mehrotra corrector: the affine direction predicts a positive
        # second-order term alpha^2 * ds'dz in the complementarity gap.  Shift
        # sigma so that the combined step targets sigma*gap rather than
        # sigma*gap + alpha^2*ds'dz.  The KKT matrix is unchanged, so each
        # correction costs only one triangular solve.
        sigma_eff = float(sigma)
        d = None
        amax = 0.0
        alpha = 0.0
        for _corr in range(3):
            d = nw.solve(sigma_eff)
            if d is None:
                break
            dx, ds, dz = d
            amax = work.step_limit(s, ds, z, dz)
            alpha = min(1.0, 0.995 * amax)
            if not (alpha > 0.0):
                break
            second = alpha * alpha * float(ds @ dz)
            new_sigma = float(np.clip(sigma - second / max(gap, 1e-300),
                                      -0.6, 0.95))
            if abs(new_sigma - sigma_eff) <= 1e-8:
                break
            sigma_eff = new_sigma
        if d is None or not (alpha > 0.0):
            break
        sigma = sigma_eff
        accepted = 0.0
        for _ls in range(24):
            if (_ls % 4 == 3 and deadline is not None
                    and time.monotonic() > deadline):
                break
            xt, st, zt = x + alpha * dx, s + alpha * ds, z + alpha * dz
            st[zero] = 0.0
            if not (np.isfinite(xt).all() and np.isfinite(st).all()
                    and np.isfinite(zt).all()):
                alpha *= 0.6
                continue
            F1t, F2t = work.F(xt, st, zt)
            ft = math.sqrt(float(F1t @ F1t) + float(F2t @ F2t))
            gt = float(st @ zt)
            ft_ok = (ft <= (1.0 - 0.02 * alpha) * fnorm + 1e-13 * fscale
                     or ft <= 1e-13 * fscale)
            gap_ok = (gt <= gap * (1.0 - 0.05 * (1.0 - sigma) * alpha)
                      + 1e-15 * (1.0 + abs(p0s)))
            if ft_ok and gap_ok and work.interiors(st, zt):
                accepted = alpha
                break
            alpha *= 0.6
        vprint("   alpha_a %.3g sigma %.3g alpha %.3g amax %.3g"
               % (alpha_a, sigma, accepted, amax))
        if accepted <= 0.0:
            break
        x = x + accepted * dx
        s = s + accepted * ds
        z = z + accepted * dz
        s[zero] = 0.0
        if not (np.isfinite(x).all() and np.isfinite(s).all()
                and np.isfinite(z).all()):
            break
    return best


def _polish(work, best, deadline, verbose):
    """Extra full Newton steps to kill the linear residuals exactly."""
    out = []
    if not best:
        return out
    xs, ss, zs = best[0][1].copy(), best[0][2].copy(), best[0][3].copy()
    zero = work.zero
    for _ in range(3):
        if deadline is not None and time.monotonic() > deadline:
            break
        F1, F2 = work.F(xs, ss, zs)
        f0 = math.sqrt(float(F1 @ F1) + float(F2 @ F2))
        gap = max(0.0, float(ss @ zs))
        mu = max(gap / work.nu, 1e-16)
        try:
            nw = _Newton(work, ss, zs, mu, F1, F2)
            if not nw.ok:
                break
            d = nw.solve(0.0)
            if d is None:
                break
            dx, ds, dz = d
            amax = work.step_limit(ss, ds, zs, dz)
            alpha = min(1.0, 0.999 * amax)
            if alpha <= 1e-8:
                break
            xt, st, zt = xs + alpha * dx, ss + alpha * ds, zs + alpha * dz
            st[zero] = 0.0
            if not work.interiors(st, zt):
                break
            F1t, F2t = work.F(xt, st, zt)
            ft = math.sqrt(float(F1t @ F1t) + float(F2t @ F2t))
            if ft > f0 + 1e-13:
                break
            xs, ss, zs = xt, st, zt
            out.append((xs.copy(), ss.copy(), zs.copy()))
            if ft <= 1e-13:
                break
        except Exception:
            break
    return out


def _polish_identity(work, best, deadline, mode="identity"):
    """Final well-conditioned KKT steps with W = I (sigma = 1).

    F1 and F2 are linear, so one full step makes them vanish; with W = I the
    correction is tiny near optimality, hence s stays in K, z stays in K*
    and the complementarity gap is essentially unchanged.  This recovers
    instances whose barrier-Hessian scaling degenerates at the boundary.
    """
    out = []
    if not best:
        return out
    zero = work.zero
    for qv, x0, s0, z0 in best[:4]:
        if deadline is not None and time.monotonic() > deadline:
            break
        xs, ss, zs = x0.copy(), s0.copy(), z0.copy()
        for _ in range(3):
            if deadline is not None and time.monotonic() > deadline:
                break
            F1, F2 = work.F(xs, ss, zs)
            f0 = math.sqrt(float(F1 @ F1) + float(F2 @ F2))
            if f0 <= 1e-14:
                break
            try:
                nw = _Newton(work, ss, zs, max(float(ss @ zs) / work.nu, 1e-16),
                             F1, F2, identity=(mode == "identity"),
                             polish_mode=(None if mode == "identity" else mode))
                if not nw.ok:
                    break
                d = nw.solve(1.0)
                if d is None:
                    break
                dx, ds, dz = d
                amax = work.step_limit(ss, ds, zs, dz)
                alpha = min(1.0, 0.995 * amax)
                if not (alpha > 1e-10):
                    break
                xt, st, zt = xs + alpha * dx, ss + alpha * ds, zs + alpha * dz
                st[zero] = 0.0
                if not work.interiors(st, zt):
                    break
                F1t, F2t = work.F(xt, st, zt)
                ft = math.sqrt(float(F1t @ F1t) + float(F2t @ F2t))
                if ft > f0 + 1e-13 or not np.isfinite(ft):
                    break
                xs, ss, zs = xt, st, zt
                out.append((xs.copy(), ss.copy(), zs.copy()))
                if ft <= 1e-14:
                    break
            except Exception:
                break
    return out


def solve_conic(P, q, A, b, cones, offset=0.0, deadline=None, max_iter=80,
                verbose=False):
    """Solve a convex cone program; never raises, never prints (unless verbose).

    Returns {'status':'solved','x','s','z'} only when the published checker
    (or its exact local replica) verifies the result; otherwise unresolved.
    `deadline` is an absolute time.monotonic() stamp.
    """
    def vprint(*args):
        if verbose:
            print(*args, flush=True)
    work = None
    try:
        np.random.seed(0)  # deterministic (no stochastic choices are used).
        P = sparse.csc_matrix(P, dtype=np.float64)
        A = sparse.csc_matrix(A, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        P.sum_duplicates()
        A.sum_duplicates()
        work = _Work(P, q, A, b, cones, float(offset))
        if not (work.use_dense or (work.small_blocks and work.blocks)):
            return dict(_UNRESOLVED)
        if deadline is not None and time.monotonic() > deadline:
            return dict(_UNRESOLVED)
        # Reserve a small margin for the final assembly + official checker so
        # the absolute deadline is never overrun by a long final iteration.
        margin = 0.12
        inner_deadline = (deadline - margin) if deadline is not None else None

        # Several cheap configurations; each is fully verified before the next
        # one is tried, so easy instances return immediately.  The two starts
        # are complementary: the feasible start handles large-|b| LPs, the
        # canonical start stays central on tiny nonlinear-cone instances.
        configs = [(None, "feasible"), (None, "canonical"),
                   (0.35, "feasible"), (0.35, "canonical")]
        for sigma_fixed, start_mode in configs:
            if deadline is not None and time.monotonic() > inner_deadline:
                break
            best = _run(work, inner_deadline, max_iter, verbose,
                        sigma_fixed=sigma_fixed, start_mode=start_mode)
            if not best:
                continue

            def try_candidates(cands):
                for xs, ss, zs in cands:
                    if deadline is not None and time.monotonic() > deadline:
                        return None
                    assembled = _assemble(work, xs, ss, zs, polish_dual=True)
                    if assembled is None:
                        continue
                    if _verify(work, *assembled):
                        return {"status": "solved", "x": assembled[0],
                                "s": assembled[1], "z": assembled[2]}
                return None

            # Verify the raw iterates first: most instances pass here, and no
            # extra Newton factorizations are needed.
            raw = [(b[1], b[2], b[3]) for b in best[:4]]
            answer = try_candidates(raw)
            if answer is not None:
                return answer
            if deadline is not None and time.monotonic() > inner_deadline:
                break
            polished = _polish(work, best, inner_deadline, verbose)
            answer = try_candidates(polished)
            if answer is not None:
                return answer
            if deadline is not None and time.monotonic() > inner_deadline:
                break
            answer = try_candidates(_polish_identity(work, best,
                                                     inner_deadline,
                                                     mode="active"))
            if answer is not None:
                return answer
            answer = try_candidates(_polish_identity(work, best,
                                                     inner_deadline))
            if answer is not None:
                return answer
        return dict(_UNRESOLVED)
    except Exception as exc:
        vprint("ipm3 exception:", repr(exc))
        return dict(_UNRESOLVED)
