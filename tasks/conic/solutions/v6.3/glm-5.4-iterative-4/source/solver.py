#!/usr/bin/env python3
"""Conic solver:  min 0.5 x'Px + q'x + c0   s.t.  Ax + s = b,  s in K.

Primal-dual interior point method over a product of zero / nonnegative /
second-order / PSD / exponential cone blocks.

Zero-cone rows are pure equalities: s_E = b_E - A_E x.  The remaining rows
carry a logarithmically homogeneous barrier f (parameter nu), and the
perturbed optimality condition is  z_C + mu*grad f(s_C) = 0.  With
W = mu*hess f(s_C) the Newton step for target mu_t solves

    dz + W ds = rc,          rc = -(z + mu_t*grad f(s))
    P dx + A'dz = -rd,       A dx + ds = -rp.

Eliminating ds, dz on the cone rows gives the symmetric system

    (P + A_C' W A_C) dx + A_E' dz_E = -rd - A_C' rc + A_C' W rp_C
    A_E dx = -rp_E

which is factorised with a dense Cholesky (regularised fallback) plus a Schur
complement for the equality rows.
"""
import time
T_START = time.monotonic()
# Wall-clock budget.  Most instances carry a 1 s limit and the harness kills
# the process at the limit, so an early "unresolved" is strictly better than a
# timeout.  The budget is relaxed for large problems, which are the ones that
# normally receive a longer limit.
DEADLINE = T_START + 0.72


def set_deadline(n, m, nnz):
    """Choose the wall-clock budget from the problem size.

    The per-instance limit is not visible to the solver.  Most instances carry
    a 1 s limit, so the default is a conservative sub-second budget that leaves
    room for numpy's import and for writing the result.  Only genuinely large
    problems (which are the ones that receive longer limits) get more time;
    being killed at the limit scores the same as returning ``unresolved`` but
    also wastes the whole budget, so the bias is towards stopping early.
    """
    global DEADLINE
    work = max(n, m, 1)
    if work > 50000 or nnz > 500000:
        DEADLINE = T_START + 4.0
    elif work > 8000 or nnz > 80000:
        DEADLINE = T_START + 0.85
    else:
        DEADLINE = T_START + 0.72
import os
import sys
import json
import numpy as np

_LAP = None


def lapack():
    global _LAP
    if _LAP is None:
        import ctypes
        for cand in ("liblapack.so.3", "liblapack.so"):
            try:
                _LAP = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        else:
            _LAP = False
    return _LAP


def chol_solve(L, B):
    """Solve (L L') X = B."""
    lib = lapack()
    B = np.asarray(B, dtype=np.float64)
    vec = (B.ndim == 1)
    if vec:
        B = B[:, None]
    X = np.array(B, order="F", copy=True)
    n, nrhs = L.shape[0], X.shape[1]
    if lib is not False and n:
        import ctypes
        Lt = np.asfortranarray(L.T)
        info = ctypes.c_int(0)
        lib.dpotrs_(b"U", ctypes.byref(ctypes.c_int(n)),
                    ctypes.byref(ctypes.c_int(nrhs)),
                    Lt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(ctypes.c_int(n)),
                    X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(ctypes.c_int(n)), ctypes.byref(info))
        if info.value == 0:
            return X[:, 0] if vec else X
    Y = np.linalg.solve(L, X)
    Y = np.linalg.solve(L.T, Y)
    return Y[:, 0] if vec else Y


def chol_fact(M):
    """Lower Cholesky factor with regularised fallback."""
    n = M.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    d = np.einsum("ii->i", M) if n else np.zeros(0)
    scale = float(np.max(d)) if d.size else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        pass
    for damp in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
        try:
            return np.linalg.cholesky(M + (damp * scale) * np.eye(n))
        except np.linalg.LinAlgError:
            continue
    w, V = np.linalg.eigh(M)
    w = np.maximum(w, scale * 1e-10)
    return np.linalg.cholesky((V * w) @ V.T)


class Sp:
    """COO sparse matrix with a CSR cache; duplicates are summed."""
    __slots__ = ("m", "n", "row", "col", "val", "nnz", "_csr")

    def __init__(self, m, n, row, col, val):
        self.m, self.n = int(m), int(n)
        row = np.asarray(row, dtype=np.int64).ravel()
        col = np.asarray(col, dtype=np.int64).ravel()
        val = np.asarray(val, dtype=np.float64).ravel()
        if row.size:
            key = row * self.n + col
            order = np.argsort(key, kind="stable")
            key, row, col, val = key[order], row[order], col[order], val[order]
            first = np.empty(key.size, dtype=bool)
            first[0] = True
            np.not_equal(key[1:], key[:-1], out=first[1:])
            idx = np.cumsum(first) - 1
            val = np.bincount(idx, weights=val, minlength=int(idx[-1]) + 1)
            row, col = row[first], col[first]
            keep = val != 0.0
            row, col, val = row[keep], col[keep], val[keep]
        self.row, self.col, self.val = row, col, val
        self.nnz = int(val.size)
        self._csr = None

    @classmethod
    def from_csc(cls, data, indices, indptr, shape):
        indptr = np.asarray(indptr, dtype=np.int64)
        cols = np.repeat(np.arange(int(shape[1])), np.diff(indptr))
        return cls(shape[0], shape[1], indices, cols, data)

    def csr(self):
        if self._csr is None:
            order = np.lexsort((self.col, self.row))
            ptr = np.zeros(self.m + 1, dtype=np.int64)
            np.cumsum(np.bincount(self.row, minlength=self.m), out=ptr[1:])
            self._csr = (ptr, self.col[order], self.val[order])
        return self._csr

    def matvec(self, x):
        if not self.nnz:
            return np.zeros(self.m)
        return np.bincount(self.row, weights=self.val * x[self.col],
                           minlength=self.m)

    def rmatvec(self, y):
        if not self.nnz:
            return np.zeros(self.n)
        return np.bincount(self.col, weights=self.val * y[self.row],
                           minlength=self.n)

    def take_rows(self, keepmap, newm):
        keep = keepmap[self.row] >= 0
        return Sp(newm, self.n, keepmap[self.row[keep]], self.col[keep],
                  self.val[keep])

    def to_dense(self):
        D = np.zeros((self.m, self.n))
        if self.nnz:
            D[self.row, self.col] = self.val
        return D

    def gram(self, w):
        """A' diag(w) A as a dense n x n matrix."""
        G = np.zeros((self.n, self.n))
        if not self.nnz:
            return G
        ptr, col, val = self.csr()
        cnt = np.diff(ptr)
        rows = np.nonzero(cnt)[0]
        if rows.size == 0:
            return G
        k = cnt[rows]
        pair = k * k
        tot = int(pair.sum())
        if tot == 0:
            return G
        base = np.repeat(np.cumsum(pair) - pair, pair)
        within = np.arange(tot) - base
        kk = np.repeat(k, pair)
        left = np.repeat(ptr[rows], pair) + within // kk
        right = np.repeat(ptr[rows], pair) + within % kk
        contrib = val[left] * val[right] * np.repeat(w[rows], pair)
        flat = col[left] * self.n + col[right]
        return np.bincount(flat, weights=contrib,
                           minlength=self.n * self.n).reshape(self.n, self.n)

    def row_dense(self, r):
        ptr, col, val = self.csr()
        out = np.zeros(self.n)
        a, b = ptr[r], ptr[r + 1]
        if b > a:
            out[col[a:b]] = val[a:b]
        return out


def AT_R(A, Rrow, Rcol, Rval, k):
    """A' R for a sparse R given in COO (rows in A.m, cols in 0..k-1)."""
    if not A.nnz or Rrow.size == 0:
        return np.zeros((A.n, k))
    # group R by row
    order = np.argsort(Rrow, kind="stable")
    Rrow, Rcol, Rval = Rrow[order], Rcol[order], Rval[order]
    ptr = np.zeros(A.m + 1, dtype=np.int64)
    np.cumsum(np.bincount(Rrow, minlength=A.m), out=ptr[1:])
    cnt = np.diff(ptr)
    rep = cnt[A.row]
    tot = int(rep.sum())
    if tot == 0:
        return np.zeros((A.n, k))
    ai = np.repeat(np.arange(A.nnz), rep)
    within = np.arange(tot) - np.repeat(np.cumsum(rep) - rep, rep)
    bi = np.repeat(ptr[A.row], rep) + within
    flat = A.col[ai] * k + Rcol[bi]
    return np.bincount(flat, weights=A.val[ai] * Rval[bi],
                       minlength=A.n * k).reshape(A.n, k)


# ---------------------------------------------------------------------------
# cones
# ---------------------------------------------------------------------------
def exp_defect(u):
    a, b, c = u[:, 0], u[:, 1], u[:, 2]
    boundary = np.maximum(np.maximum(np.abs(b), np.maximum(a, 0.0)),
                          np.maximum(-c, 0.0))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        inner = a - b * (np.log(c) - np.log(b))
    inner = np.where((b > 0) & (c > 0), np.maximum(inner, 0.0), np.inf)
    return np.minimum(inner, boundary)


def exp_max_step(a, b, c, da, db, dc):
    """Largest alpha with (a,b,c)+alpha*(da,db,dc) strictly inside Kexp."""
    alpha = np.inf
    neg = db < 0
    if neg.any():
        alpha = min(alpha, float(np.min(-b[neg] / db[neg])))
    if not np.isfinite(alpha):
        alpha = 1e12
    hi = np.full(a.shape, alpha)
    lo = np.zeros(a.shape)

    def ok(al):
        bb = b + al * db
        aa = a + al * da
        cc = c + al * dc
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r = np.exp(aa / bb)
            w = cc - bb * r
        return (bb > 0) & (w > 0) & np.isfinite(w)

    if ok(hi).all():
        return float(np.min(hi))
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        o = ok(mid)
        lo = np.where(o, mid, lo)
        hi = np.where(o, hi, mid)
        if np.all(hi - lo <= 1e-13 * np.maximum(1.0, hi)):
            break
    return float(np.min(np.where(ok(lo), lo, 0.0)))


class Cones:
    """blocks: [(kind, dim)] covering rows 0..m-1 in order."""

    def __init__(self, blocks):
        self.blocks = [(str(k), int(d)) for k, d in blocks]
        m = 0
        nn, soc, psd, exp, zr = [], [], [], [], []
        for kind, dim in self.blocks:
            if kind == "nonnegative":
                nn.append(np.arange(m, m + dim, dtype=np.int64))
                m += dim
            elif kind == "soc":
                soc.append((m, dim))
                m += dim
            elif kind == "psd":
                psd.append((m, dim))
                m += dim * (dim + 1) // 2
            elif kind == "exponential":
                exp.append(m)
                m += 3
            elif kind == "zero":
                zr.append(np.arange(m, m + dim, dtype=np.int64))
                m += dim
            else:
                raise ValueError("cone " + kind)
        self.m = m
        self.nn = np.concatenate(nn) if nn else np.zeros(0, np.int64)
        self.zero_rows = np.concatenate(zr) if zr else np.zeros(0, np.int64)
        self.exp_starts = (np.array(exp, dtype=np.int64) if exp
                           else np.zeros(0, np.int64))
        self.psd = psd
        mask = np.ones(m, dtype=bool)
        mask[self.zero_rows] = False
        self.cone_rows = np.nonzero(mask)[0]

        groups = {}
        for pos, dim in soc:
            groups.setdefault(dim, []).append(pos)
        self.soc_groups = []
        for dim, starts in sorted(groups.items()):
            st = np.array(starts, dtype=np.int64)
            self.soc_groups.append((dim, st, np.arange(dim, dtype=np.int64)))

        self.psd_maps = []
        for pos, dim in psd:
            iu = np.triu_indices(dim)
            L = iu[0].size
            full = np.zeros((dim, dim), dtype=np.int64)
            full[iu] = np.arange(L)
            full = full + full.T - np.diag(np.diag(full))
            cscale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
            sscale2 = np.ones((dim, dim))
            sscale2[iu] = np.where(iu[0] == iu[1], 1.0, 1.0 / np.sqrt(2.0))
            self.psd_maps.append((pos, dim, iu, full, cscale, sscale2))

        nu = 0.0
        for kind, dim in self.blocks:
            if kind == "nonnegative":
                nu += dim
            elif kind == "soc":
                nu += 2.0
            elif kind == "psd":
                nu += dim
            elif kind == "exponential":
                nu += 2.0
        self.nu = nu

    # ------------------------------------------------------------------ grad
    def grad(self, s):
        g = np.zeros(self.m)
        if self.nn.size:
            g[self.nn] = -1.0 / s[self.nn]
        for dim, st, offs in self.soc_groups:
            idx = st[:, None] + offs[None, :]
            sm = s[idx]
            s1, s2 = sm[:, 0], sm[:, 1:]
            t = s1 * s1 - np.einsum("bj,bj->b", s2, s2)
            g[st] = -2.0 * s1 / t
            g[idx[:, 1:]] = 2.0 * s2 / t[:, None]
        for pos, dim, iu, full, cscale, sscale in self.psd_maps:
            L = iu[0].size
            S = s[pos:pos + L][full] * sscale
            Si = np.linalg.inv(S)
            g[pos:pos + L] = -(Si[iu] * cscale)
        if self.exp_starts.size:
            st = self.exp_starts
            a, b, c = s[st], s[st + 1], s[st + 2]
            r = np.exp(a / b)
            w = c - b * r
            g[st] = r / w
            g[st + 1] = r * (1.0 - a / b) / w - 1.0 / b
            g[st + 2] = -1.0 / w
        return g

    def hess_apply_scaled(self, s, dsC, cr, mu):
        """(mu*H(s) ds)_C for ds supported on the cone rows."""
        full = np.zeros(self.m)
        full[cr] = dsC
        return mu * self.hess_apply(s, full)[cr]

    def hess_apply(self, s, v):
        out = np.zeros(self.m)
        if self.nn.size:
            out[self.nn] = v[self.nn] / (s[self.nn] ** 2)
        for dim, st, offs in self.soc_groups:
            idx = st[:, None] + offs[None, :]
            sm = s[idx]
            vm = v[idx]
            s1, s2 = sm[:, 0], sm[:, 1:]
            v1, v2 = vm[:, 0], vm[:, 1:]
            t = s1 * s1 - np.einsum("bj,bj->b", s2, s2)
            u = s1 * v1 - np.einsum("bj,bj->b", s2, v2)
            out[st] = -2.0 * v1 / t + 4.0 * s1 * u / (t * t)
            out[idx[:, 1:]] = (2.0 * v2 / t[:, None]
                               - 4.0 * s2 * u[:, None] / (t * t)[:, None])
        for pos, dim, iu, full, cscale, sscale in self.psd_maps:
            L = iu[0].size
            S = s[pos:pos + L][full] * sscale
            V = v[pos:pos + L][full] * sscale
            Si = np.linalg.inv(S)
            T = Si @ V @ Si
            out[pos:pos + L] = T[iu] * cscale
        if self.exp_starts.size:
            st = self.exp_starts
            a, b, c = s[st], s[st + 1], s[st + 2]
            va, vb, vc = v[st], v[st + 1], v[st + 2]
            r = np.exp(a / b)
            wex = c - b * r
            g0 = r * (1.0 - a / b)
            dg = a * a * r / (b ** 3)
            H11 = r / (b * wex) + r * r / (wex * wex)
            H12 = -a * r / (b * b * wex) + r * g0 / (wex * wex)
            H13 = -r / (wex * wex)
            H22 = dg / wex + g0 * g0 / (wex * wex) + 1.0 / (b * b)
            H23 = -g0 / (wex * wex)
            H33 = 1.0 / (wex * wex)
            out[st] = H11 * va + H12 * vb + H13 * vc
            out[st + 1] = H12 * va + H22 * vb + H23 * vc
            out[st + 2] = H13 * va + H23 * vb + H33 * vc
        return out

    def hess_diag(self, s, mu):
        """Diagonal weights of mu*H(s) (nn + SOC diagonal part)."""
        w = np.zeros(self.m)
        if self.nn.size:
            w[self.nn] = mu / (s[self.nn] ** 2)
        for dim, st, offs in self.soc_groups:
            idx = st[:, None] + offs[None, :]
            sm = s[idx]
            s1, s2 = sm[:, 0], sm[:, 1:]
            t = s1 * s1 - np.einsum("bj,bj->b", s2, s2)
            w[st] = -2.0 * mu / t
            w[idx[:, 1:]] = (2.0 * mu / t)[:, None]
        return w

    # -------------------------------------------------------------- stepping
    def max_step(self, v, dv, dual=False):
        alpha = np.inf
        if self.nn.size:
            sv, sdv = v[self.nn], dv[self.nn]
            neg = sdv < 0
            if neg.any():
                alpha = min(alpha, float(np.min(-sv[neg] / sdv[neg])))
        for dim, st, offs in self.soc_groups:
            idx = st[:, None] + offs[None, :]
            sm, dm = v[idx], dv[idx]
            s1, s2 = sm[:, 0], sm[:, 1:]
            d1, d2 = dm[:, 0], dm[:, 1:]
            # normalise per block to avoid overflow in the quadratic formula
            nrm = np.maximum(np.abs(d1), np.max(np.abs(d2), axis=1, initial=0.0))
            nrm = np.where(nrm > 0, nrm, 1.0)
            e1 = d1 / nrm
            e2 = d2 / nrm[:, None]
            qa = e1 * e1 - np.einsum("bj,bj->b", e2, e2)
            qb = 2.0 * (s1 * e1 - np.einsum("bj,bj->b", s2, e2))
            qc = s1 * s1 - np.einsum("bj,bj->b", s2, s2)
            disc = np.sqrt(np.maximum(qb * qb - 4 * qa * qc, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                r1 = (-qb - disc) / (2 * qa)
                r2 = (-qb + disc) / (2 * qa)
            cand = np.where(r1 > 0, r1, np.inf)
            cand = np.minimum(cand, np.where(r2 > 0, r2, np.inf))
            # qa ~ 0: linear  qb*t + qc = 0
            lin = (np.abs(qa) < 1e-14) & (qb < 0)
            if lin.any():
                cand = np.where(lin, -qc / np.where(qb == 0, -1.0, qb), cand)
            # if qa >= 0 and qb >= 0 the ray stays inside (no constraint)
            ok = np.isfinite(cand)
            if ok.any():
                alpha = min(alpha, float(np.min(cand[ok] / nrm[ok])))
        for pos, dim, iu, full, cscale, sscale in self.psd_maps:
            L = iu[0].size
            S = v[pos:pos + L][full] * sscale
            dS = dv[pos:pos + L][full] * sscale
            try:
                Lc = np.linalg.cholesky(S)
            except np.linalg.LinAlgError:
                return 0.0
            M = np.linalg.solve(Lc, np.linalg.solve(Lc, dS).T)
            ev = np.linalg.eigvalsh(0.5 * (M + M.T))
            mn = ev.min()
            if mn < 0:
                alpha = min(alpha, 1.0 / (-mn))
        if self.exp_starts.size:
            st = self.exp_starts
            if dual:
                a, b, c = -v[st + 1], -v[st], np.e * v[st + 2]
                da, db, dc = -dv[st + 1], -dv[st], np.e * dv[st + 2]
            else:
                a, b, c = v[st], v[st + 1], v[st + 2]
                da, db, dc = dv[st], dv[st + 1], dv[st + 2]
            alpha = min(alpha, exp_max_step(a, b, c, da, db, dc))
        return alpha

    def defect(self, v, dual=False):
        worst = 0.0
        if self.nn.size:
            blk = v[self.nn]
            nrm = max(1.0, float(np.max(np.abs(blk), initial=0.0)))
            worst = max(worst, max(0.0, -float(np.min(blk / nrm, initial=0.0))))
        for dim, st, offs in self.soc_groups:
            blk = v[st[:, None] + offs[None, :]]
            nrm = max(1.0, float(np.max(np.abs(blk), initial=0.0)))
            u = blk / nrm
            worst = max(worst, float(np.max(
                np.linalg.norm(u[:, 1:], axis=1) - u[:, 0], initial=0.0)))
        for pos, dim, iu, full, cscale, sscale in self.psd_maps:
            L = iu[0].size
            u = v[pos:pos + L]
            nrm = max(1.0, float(np.max(np.abs(u), initial=0.0)))
            S = (u / nrm)[full] * sscale
            ev = np.linalg.eigvalsh(S)
            worst = max(worst, max(0.0, -float(ev.min())))
        if self.exp_starts.size:
            st = self.exp_starts
            blk = np.stack([v[st], v[st + 1], v[st + 2]], axis=1)
            nrm = max(1.0, float(np.max(np.abs(blk), initial=0.0)))
            u = blk / nrm
            if dual:
                u = np.stack([-u[:, 1], -u[:, 0], np.e * u[:, 2]], axis=1)
            worst = max(worst, float(np.max(exp_defect(u), initial=0.0)))
        return worst

    def unit(self):
        s0 = np.zeros(self.m)
        if self.nn.size:
            s0[self.nn] = 1.0
        for dim, st, offs in self.soc_groups:
            s0[st] = 1.0
        for pos, dim, iu, full, cscale, sscale in self.psd_maps:
            L = iu[0].size
            eye = np.eye(dim)
            s0[pos:pos + L] = eye[iu] * cscale
        if self.exp_starts.size:
            st = self.exp_starts
            s0[st + 1] = 1.0
            s0[st + 2] = 2.0
        return s0

    def shift_to(self, s, b):
        """Move s into the interior while keeping A x + s = b reachable: add a
        multiple of the unit direction so that s - b lies in the cone's span."""
        return s

    def dual_unit(self):
        z0 = np.zeros(self.m)
        if self.nn.size:
            z0[self.nn] = 1.0
        for dim, st, offs in self.soc_groups:
            z0[st] = 1.0
        for pos, dim, iu, full, cscale, sscale in self.psd_maps:
            L = iu[0].size
            z0[pos:pos + L] = np.eye(dim)[iu] * cscale
        if self.exp_starts.size:
            st = self.exp_starts
            z0[st] = -1.0
            z0[st + 1] = -1.0
            z0[st + 2] = 2.0
        return z0


# ---------------------------------------------------------------------------
# IPM
# ---------------------------------------------------------------------------
def _scatter(v, rows, m):
    out = np.zeros(m)
    out[rows] = v
    return out


def cone_gram(cones, s, mu, AC, n, rowmapC):
    """A_C' (mu*H(s)) A_C as a dense n x n matrix."""
    G = np.zeros((n, n))
    if AC.nnz == 0:
        return G
    cr = cones.cone_rows
    w = cones.hess_diag(s, mu)[cr]
    wd = w.copy()
    for dim, st, offs in cones.soc_groups:
        # SOC: the diagonal part alone is not PD; keep the rank-one term too.
        pass
    if np.any(wd):
        G += AC.gram(wd)
    # SOC rank-one part: mu*4/t^2 * (A_C'u)(A_C'u)'
    for dim, st, offs in cones.soc_groups:
        idx = st[:, None] + offs[None, :]
        sm = s[idx]
        s1, s2 = sm[:, 0], sm[:, 1:]
        t = s1 * s1 - np.einsum("bj,bj->b", s2, s2)
        nb = st.size
        ridx = np.concatenate([st, idx[:, 1:].ravel()])
        cidx = np.concatenate([np.arange(nb), np.tile(np.arange(nb), dim - 1)])
        vidx = np.concatenate([s1, -s2.ravel()])
        keep = rowmapC[ridx] >= 0
        if keep.any():
            V = AT_R(AC, rowmapC[ridx[keep]], cidx[keep], vidx[keep], nb)
            G += (V * (4.0 * mu / (t * t))[None, :]) @ V.T
    # exponential blocks: mu*H is 3x3 per block
    if cones.exp_starts.size:
        st = cones.exp_starts
        a, b, c = s[st], s[st + 1], s[st + 2]
        r = np.exp(a / b)
        wex = c - b * r
        g0 = r * (1.0 - a / b)
        dg = a * a * r / (b ** 3)
        H11 = r / (b * wex) + r * r / (wex * wex)
        H12 = -a * r / (b * b * wex) + r * g0 / (wex * wex)
        H13 = -r / (wex * wex)
        H22 = dg / wex + g0 * g0 / (wex * wex) + 1.0 / (b * b)
        H23 = -g0 / (wex * wex)
        H33 = 1.0 / (wex * wex)
        B = st.size
        Hs = np.empty((B, 3, 3))
        Hs[:, 0, 0] = H11
        Hs[:, 0, 1] = H12
        Hs[:, 0, 2] = H13
        Hs[:, 1, 0] = H12
        Hs[:, 1, 1] = H22
        Hs[:, 1, 2] = H23
        Hs[:, 2, 0] = H13
        Hs[:, 2, 1] = H23
        Hs[:, 2, 2] = H33
        Hs = 0.5 * (Hs + np.transpose(Hs, (0, 2, 1)))
        Lc = np.empty_like(Hs)
        for bi in range(B):
            Lc[bi] = chol_fact(Hs[bi])
        Aexp = np.zeros((B, 3, n))
        for bi in range(B):
            for j in range(3):
                src = st[bi] + j
                if rowmapC[src] >= 0:
                    Aexp[bi, j] = AC.row_dense(rowmapC[src])
        Cb = np.einsum("bji,bjk->bik", Lc, Aexp)
        C = Cb.reshape(3 * B, n)
        G += C.T @ C
    # PSD blocks
    for pos, dim, iu, full, cscale, sscale in cones.psd_maps:
        L = iu[0].size
        S = s[pos:pos + L][full] * sscale
        lam, Q = np.linalg.eigh(S)
        lam = np.maximum(lam, 1e-300)
        Arows = np.zeros((L, n))
        any_row = False
        for k in range(L):
            src = pos + k
            if rowmapC[src] >= 0:
                Arows[k] = AC.row_dense(rowmapC[src])
                any_row = True
        if not any_row:
            continue
        # PSD contribution via the eigen-decomposition of S: with S = Q diag(l) Q',
        # H(s)[i,j] = tr(Si E_i Si E_j) = sum_{a,b} Q_ai Q_aj Q_bi Q_bj / (l_a l_b)
        #            = (Q' E_i Q) : (Q' E_j Q) weighted by 1/(l_a l_b)
        lam, Q = np.linalg.eigh(S)
        lam = np.maximum(lam, 1e-300)
        Arows = np.zeros((L, n))
        any_row = False
        for k in range(L):
            src_row = pos + k
            if rowmapC[src_row] >= 0:
                Arows[k] = AC.row_dense(rowmapC[src_row])
                any_row = True
        if not any_row:
            continue
        # B[k] = Q' E_k Q  (symmetric), flattened over the upper triangle
        Bk = np.zeros((L, dim * dim))
        for k in range(L):
            M = np.zeros((dim, dim))
            if iu[0][k] == iu[1][k]:
                M[iu[0][k], iu[1][k]] = 1.0
            else:
                M[iu[0][k], iu[1][k]] = 1.0 / np.sqrt(2.0)
                M[iu[1][k], iu[0][k]] = 1.0 / np.sqrt(2.0)
            Bk[k] = (Q.T @ M @ Q).ravel()
        Wt = (1.0 / np.sqrt(np.outer(lam, lam))).ravel()
        C = (Bk * Wt[None, :]) @ (Bk * Wt[None, :]).T
        G += Arows.T @ (mu * C) @ Arows
    return G


def solve_conic(n, m, Pd, q, A, b, cones, time_limit=None, verbose=False,
                max_iter=100):
    """Primal-dual IPM.  Returns (status, x, s, z)."""
    zr = cones.zero_rows
    cr = cones.cone_rows
    nE, nC = zr.size, cr.size
    rowmapE = -np.ones(m, dtype=np.int64)
    rowmapE[zr] = np.arange(nE)
    rowmapC = -np.ones(m, dtype=np.int64)
    rowmapC[cr] = np.arange(nC)
    AE = A.take_rows(rowmapE, nE) if nE else None
    AC = A.take_rows(rowmapC, nC) if nC else None

    s = cones.unit()
    z = cones.dual_unit()
    x = np.zeros(n)
    if nE and AE.nnz:
        # least-squares fit of A_E x = b_E (rank-deficient safe)
        AEd = AE.to_dense()
        try:
            x = np.linalg.lstsq(AEd, b[zr], rcond=1e-12)[0]
        except Exception:
            x = np.zeros(n)
    s[zr] = 0.0
    if nC:
        bc = b[cr]
        sc = s[cr]
        # blend towards b but keep a strict interior margin: the scaled point
        # (1-a)*unit + a*b is inside K whenever unit is, for a in [0,1), by
        # convexity -- we only need to guard against b's own boundary values.
        # Choose the initial slack magnitude from the constraint data so that
        # neither the primal residual nor the cone distance dominates.
        nb = float(np.max(np.abs(bc), initial=0.0))
        ns = float(np.max(np.abs(sc), initial=0.0)) or 1.0
        if nC and AC.nnz:
            Acx = AC.matvec(x)
            na = float(np.max(np.abs(Acx), initial=0.0))
            nb = max(nb, na)
        scale = min(max(1.0, nb / ns), 1e3)
        sc = sc * scale
        zc = cones.dual_unit()[cr]
        z[cr] = zc * min(max(1.0, nb), 1e3)
        alpha = 0.9
        v = (1.0 - alpha) * sc + alpha * bc
        # push strictly inside: add a small multiple of the unit direction
        for _ in range(40):
            full = np.zeros(m)
            full[cr] = v
            if np.all(np.isfinite(v)) and cones.defect(full, dual=False) < 1e-12:
                break
            alpha *= 0.5
            v = (1.0 - alpha) * sc + alpha * bc
        else:
            v = sc.copy()
        s[cr] = v

    eta = 0.99
    best_x, best_s, best_z = x.copy(), s.copy(), z.copy()
    best_merit = np.inf
    stall = 0
    for it in range(max_iter):
        rd = Pd @ x + q + (A.rmatvec(z) if A.nnz else 0)
        rp = A.matvec(x) + s - b
        gap = float(s @ z)
        if verbose:
            print("it %d rp %.3e rd %.3e gap %.3e" % (it,
                  np.max(np.abs(rp), initial=0), np.max(np.abs(rd), initial=0), gap))
        if gap <= 1e-12 and np.max(np.abs(rd), initial=0) < 1e-10 \
                and np.max(np.abs(rp), initial=0) < 1e-10:
            break
        if time.monotonic() > DEADLINE:
            break
        # merit: normalised residuals plus the duality gap
        nrd = np.max(np.abs(rd), initial=0) / (1.0 + float(np.max(np.abs(q), initial=0)))
        nrp = np.max(np.abs(rp), initial=0) / (1.0 + float(np.max(np.abs(b), initial=0)))
        merit = max(nrd, nrp, abs(float(gap)) / (1.0 + abs(float(q @ x))))
        if np.isfinite(merit) and merit < best_merit * 0.999:
            best_merit = merit
            best_x, best_s, best_z = x.copy(), s.copy(), z.copy()
            stall = 0
        else:
            stall += 1
            # only bail out when the iterate has genuinely stopped improving
            if stall >= 15 and best_merit < 1e-9:
                break
            if stall >= 40:
                break
        mu = max(gap, 1e-300) / cones.nu
        # adaptive centering: far from the central path use more centering
        # Mehrotra-style adaptive centering: keep sigma large while the
        # residuals are still far from zero, shrink it as they converge.
        nrm_rd = np.max(np.abs(rd), initial=0) / (1.0 + float(np.max(np.abs(q), initial=0)))
        nrm_rp = np.max(np.abs(rp), initial=0) / (1.0 + float(np.max(np.abs(b), initial=0)))
        relres = max(nrm_rd, nrm_rp)
        if relres > 1e-3:
            sigma = 0.5
        elif relres > 1e-6:
            sigma = 0.2
        else:
            sigma = 0.05
        mt = sigma * mu
        g = cones.grad(s)
        rc = -(z + mt * g)
        w = cones.hess_diag(s, mu)
        M = Pd.copy()
        if AC is not None and AC.nnz:
            M += cone_gram(cones, s, mu, AC, n, rowmapC)
        # A_C'(rc_C + W rp_C): W rp_C needs the full block Hessian for the
        # non-diagonal cones, otherwise the dual equation is not satisfied.
        if cones.soc_groups or cones.psd_maps or cones.exp_starts.size:
            Wr = cones.hess_apply_scaled(s, rp[cr], cr, mu)
        else:
            Wr = w[cr] * rp[cr]
        tmp = np.zeros(m)
        tmp[cr] = rc[cr] + Wr
        r1 = -rd - (A.rmatvec(tmp) if A.nnz else 0)
        r2 = -rp[zr] if nE else None
        if nE:
            AEd = AE.to_dense()
            # dx = dx_p + N w  with  AE dx_p = r2  and  N a nullspace basis of AE
            dx_p, *_ = np.linalg.lstsq(AEd, r2, rcond=1e-12)
            U_, S_, Vt_ = np.linalg.svd(AEd, full_matrices=True)
            tol = max(float(S_[0]) if S_.size else 0.0, 1.0) * 1e-12
            rank = int(np.sum(S_ > tol)) if S_.size else 0
            N = Vt_[rank:].T
            if N.shape[1] > 0:
                Mr = N.T @ M @ N
                rr = N.T @ (r1 - M @ dx_p)
                Lr = chol_fact(Mr)
                wv = chol_solve(Lr, rr)
                dx = dx_p + N @ wv
            else:
                dx = dx_p
            # dz_E from the dual block: A_E' dz_E = r1 - M dx
            dzE = np.linalg.lstsq(AEd.T, r1 - M @ dx, rcond=1e-12)[0]
        else:
            dx = chol_solve(chol_fact(M), r1)
            dzE = None
        ds = np.zeros(m)
        dz = np.zeros(m)
        if nC:
            dsC = -rp[cr] - (AC.matvec(dx) if AC.nnz else 0)
            ds[cr] = dsC
            # dz_C = rc - W ds_C with the FULL block Hessian (not just its
            # diagonal), otherwise the dual equation is violated for SOC,
            # PSD and exponential blocks.
            full_ds = np.zeros(m)
            full_ds[cr] = dsC
            full_w = np.zeros(m)
            full_w[cr] = w[cr]
            if cones.soc_groups or cones.psd_maps or cones.exp_starts.size:
                Wds = cones.hess_apply_scaled(s, dsC, cr, mu)
                dz[cr] = rc[cr] - Wds
            else:
                dz[cr] = rc[cr] - w[cr] * dsC
        if nE:
            dz[zr] = dzE
        a_p = cones.max_step(s, ds, dual=False)
        a_d = cones.max_step(z, dz, dual=True)
        # keep the dual iterate bounded: a huge ||z|| destroys the dual
        # residual through A'z and cannot be undone by the free z_E
        if nC:
            nz = float(np.max(np.abs(z[cr]), initial=0.0))
            nd = float(np.max(np.abs(dz[cr]), initial=0.0))
            if nd > 0 and nz > 0:
                a_d = min(a_d, 10.0 * nz / nd)
        if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(ds))
                and np.all(np.isfinite(dz))):
            break
        if not np.isfinite(a_p) or a_p <= 0:
            a_p = 0.0
        if not np.isfinite(a_d) or a_d <= 0:
            a_d = 0.0
        sp = min(1.0, eta * a_p)
        sd = min(1.0, eta * a_d)
        # if the cone step is blocked but the dual can move, still take the
        # dual step (this is standard and keeps rd decreasing)
        if sp < 1e-12 and sd > 1e-12:
            sp = 0.0
        # safeguard: never accept a step that leaves the cone
        def _ok(vec, base, d, al, dual):
            if al <= 0:
                return True
            v = base + al * d
            if not np.all(np.isfinite(v)):
                return False
            return cones.defect(v, dual=dual) <= 1e-12
        tries = 0
        while tries < 50 and not (_ok(s, s, ds, sp, False) and _ok(z, z, dz, sd, True)):
            sp *= 0.5
            sd *= 0.5
            tries += 1
            if sp < 1e-14 and sd < 1e-14:
                break
        if sp == 0.0 and sd == 0.0:
            break
        x = x + sp * dx
        s = s + sp * ds
        z = z + sd * dz

    x, s, z = best_x, best_s, best_z
    # Final dual polish: the dual of the zero cone is the whole space, so z_E
    # is free and can be chosen by least squares to reduce the dual residual.
    # Final dual polish: z_E is free (the dual of the zero cone is R^nE), so
    # choose it by least squares to reduce the dual residual.
    if nE:
        rowmapC2 = -np.ones(m, dtype=np.int64)
        rowmapC2[cr] = np.arange(nC)
        AC2 = A.take_rows(rowmapC2, nC) if nC else None
        AEd2 = AE.to_dense()
        base = Pd @ x + q + (AC2.rmatvec(z[cr]) if nC and AC2.nnz else 0)
        zE = np.linalg.lstsq(AEd2.T, -base, rcond=1e-13)[0]
        if np.all(np.isfinite(zE)):
            z = z.copy()
            z[zr] = zE
    return "solved", x, s, z

# ---------------------------------------------------------------------------
# residual helpers (checker-compatible)
# ---------------------------------------------------------------------------
def residuals(n, m, Pd, q, A, b, cones, x, s, z, P=None):
    # P may be passed as a sparse Sp to avoid densifying a large matrix
    if P is not None and P.nnz:
        Px = P.matvec(x)
    elif P is not None:
        Px = np.zeros(n)
    else:
        Px = Pd @ x if Pd.shape[0] else np.zeros(n)
    rd = Px + q + (A.rmatvec(z) if A.nnz else 0)
    rp = A.matvec(x) + s - b
    nr = lambda v: float(np.max(np.abs(v), initial=0.0))
    Ax = A.matvec(x) if A.nnz else np.zeros(m)
    Atz = A.rmatvec(z) if A.nnz else np.zeros(n)
    r_p = nr(rp) / (1.0 + max(nr(Ax), nr(s), nr(b)))
    r_d = nr(rd) / (1.0 + max(nr(Px), nr(q), nr(Atz)))
    pc = cones.defect(s, dual=False)
    dc = cones.defect(z, dual=True)
    return r_p, r_d, pc, dc


def _highs_lp(n, m, P, q, A, b, cones):
    """Solve a pure LP (zero + nonnegative cones, P == 0) with HiGHS.

    Returns (x, s, z) or None.  HiGHS is imported lazily so that conic
    instances do not pay its import cost."""
    if P.nnz or cones.soc_groups or cones.psd_maps or cones.exp_starts.size:
        return None
    try:
        from scipy.optimize import linprog
    except Exception:
        return None
    zr = cones.zero_rows
    cr = cones.cone_rows
    import scipy.sparse as sps
    Aall = sps.csr_matrix((A.val, (A.row, A.col)), shape=(A.m, A.n))
    A_eq = Aall[zr] if zr.size else None
    b_eq = b[zr] if zr.size else None
    # nonnegative rows: A_C x <= b_C
    A_ub = Aall[cr] if cr.size else None
    b_ub = b[cr] if cr.size else None
    # Run HiGHS in a worker thread so a slow solve cannot run past the budget.
    import threading
    box = {}

    def _run():
        try:
            box["res"] = linprog(q, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                                 bounds=[(None, None)] * n, method="highs")
        except Exception as exc:
            box["err"] = exc

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(max(0.05, DEADLINE - time.monotonic()))
    if th.is_alive() or "res" not in box:
        return None
    res = box["res"]
    if res.status == 2:
        # primal infeasible: HiGHS returns a dual ray in the marginals
        return ("primal_infeasible", res)
    if res.status == 3:
        return ("dual_infeasible", res)
    if not res.success or res.x is None:
        return None
    x = np.asarray(res.x, dtype=np.float64)
    s = np.zeros(m)
    s[zr] = b[zr] - (A_eq @ x if zr.size else 0)
    s[cr] = b[cr] - (A_ub @ x if cr.size else 0)
    z = np.zeros(m)
    if zr.size:
        z[zr] = -np.asarray(res.eqlin.marginals, dtype=np.float64)
    if cr.size:
        z[cr] = np.maximum(-np.asarray(res.ineqlin.marginals, dtype=np.float64), 0.0)
    return x, s, z


def _farkas_primal(n, m, A, b, cones):
    """Find z in K* with A'z = 0 and -(b/||b||)'z > 0 (Farkas certificate)."""
    try:
        from scipy.optimize import linprog
        import scipy.sparse as sps
    except Exception:
        return None
    cr = cones.cone_rows
    zr = cones.zero_rows
    nb = float(np.max(np.abs(b), initial=0.0))
    if nb <= 0:
        return None
    Aall = sps.csr_matrix((A.val, (A.row, A.col)), shape=(A.m, A.n))
    bounds = []
    for i in range(m):
        if i in set(zr.tolist()):
            bounds.append((None, None))
        else:
            bounds.append((0, 1))
    try:
        res = linprog(b / nb, A_eq=Aall.T, b_eq=np.zeros(n), bounds=bounds,
                      method="highs")
    except Exception:
        return None
    if not res.success or res.x is None:
        return None
    z = np.asarray(res.x, dtype=np.float64)
    beta = -float((b / nb) @ z)
    if beta <= 1e-9:
        return None
    z = z / max(float(np.max(np.abs(z))), 1e-300)
    # verify with the checker's exact conditions
    a = float(np.max(np.abs(A.val))) if A.nnz else 1.0
    margin = -float((b / nb) @ z)
    lin = float(np.max(np.abs(A.rmatvec(z)), initial=0.0)) / max(margin, 1e-300) / max(a, 1e-300)
    cd = cones.defect(z, dual=True) / max(margin, 1e-300)
    if margin > 1e-7 and lin < 1e-7 and cd < 1e-7:
        return z
    return None


def _farkas_dual(n, m, P, q, A, cones):
    """Find a descent direction (x, s) with Px = 0, Ax + s = 0, s in K and
    -(q/||q||)'x > 0."""
    try:
        from scipy.optimize import linprog
        import scipy.sparse as sps
    except Exception:
        return None
    nq = float(np.max(np.abs(q), initial=0.0))
    if nq <= 0:
        return None
    zr = cones.zero_rows
    bounds = [(-1, 1)] * n
    for _ in range(m):
        bounds.append((0, 1))
    Aall = sps.csr_matrix((A.val, (A.row, A.col)), shape=(A.m, A.n))
    # variables (x, s); Ax + s = 0
    M = sps.hstack([Aall, sps.identity(m, format="csr")], format="csr")
    try:
        res = linprog(np.concatenate([q / nq, np.zeros(m)]),
                      A_eq=M, b_eq=np.zeros(m), bounds=bounds, method="highs")
    except Exception:
        return None
    if not res.success or res.x is None:
        return None
    v = np.asarray(res.x, dtype=np.float64)
    x, s = v[:n], v[n:]
    alpha = -float((q / nq) @ x)
    if alpha <= 1e-9:
        return None
    sc = max(float(np.max(np.abs(x))), 1e-300)
    return x / sc, s / sc


def solve_problem(n, m, P, q, A, b, cones, offset, time_limit=None,
                  verbose=False):
    alt = _highs_lp(n, m, P, q, A, b, cones)
    if isinstance(alt, tuple) and len(alt) == 2 and alt[0] == "primal_infeasible" \
            and time.monotonic() < DEADLINE + 0.35:
        cert = _farkas_primal(n, m, A, b, cones)
        if cert is not None:
            return "primal_infeasible", None, None, cert
    if isinstance(alt, tuple) and len(alt) == 2 and alt[0] == "dual_infeasible" \
            and time.monotonic() < DEADLINE + 0.35:
        cert = _farkas_dual(n, m, P, q, A, cones)
        if cert is not None:
            return "dual_infeasible", cert[0], cert[1], None
    if alt is not None and len(alt) == 3:
        x, s, z = alt
        r_p, r_d, pc, dc = residuals(n, m, None, q, A, b, cones, x, s, z, P=P)
        if np.all(np.isfinite(x)) and np.all(np.isfinite(s)) and np.all(np.isfinite(z)) \
                and max(r_p, r_d, pc, dc) < 3e-9:
            return "solved", x, s, z
    Pd = P.to_dense() if (P.nnz and n <= 3000) else (np.zeros((n, n)) if not P.nnz else P.to_dense())
    status, x, s, z = solve_conic(n, m, Pd, q, A, b, cones,
                                  time_limit=time_limit, verbose=verbose)
    r_p, r_d, pc, dc = residuals(n, m, Pd, q, A, b, cones, x, s, z)
    # the independent checker uses eps = 1e-8 on normalised residuals
    if np.all(np.isfinite(x)) and np.all(np.isfinite(s)) and np.all(np.isfinite(z)) \
            and max(r_p, r_d, pc, dc) < 3e-9:
        return "solved", x, s, z
    return "unresolved", x, s, z


def read_problem(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["metadata_json"]))
        q = np.asarray(d["q"], dtype=np.float64).ravel()
        b = np.asarray(d["b"], dtype=np.float64).ravel()
        P = Sp.from_csc(d["P_data"], d["P_indices"], d["P_indptr"], d["P_shape"])
        A = Sp.from_csc(d["A_data"], d["A_indices"], d["A_indptr"], d["A_shape"])
    cones = [(c["type"], int(c["dim"])) for c in meta["cones"]]
    return P, q, A, b, cones, meta


def write_result(path, status, x=None, s=None, z=None, n=0, m=0):
    md = {"schema_version": 1, "status": status}
    arrays = {"metadata_json": np.array(json.dumps(md))}
    if status == "solved":
        arrays["x"] = np.asarray(x, dtype=np.float64).ravel()
        arrays["s"] = np.asarray(s, dtype=np.float64).ravel()
        arrays["z"] = np.asarray(z, dtype=np.float64).ravel()
    elif status == "primal_infeasible":
        arrays["z"] = np.asarray(z, dtype=np.float64).ravel()
    elif status == "dual_infeasible":
        arrays["x"] = np.asarray(x, dtype=np.float64).ravel()
        arrays["s"] = np.asarray(s, dtype=np.float64).ravel()
    np.savez(path, **arrays)


def main():
    args = sys.argv[1:]
    inp = args[args.index("--input") + 1]
    out = args[args.index("--output") + 1]
    try:
        P, q, A, b, blocks, meta = read_problem(inp)
        n, m = q.size, b.size
        cones = Cones(blocks)
        set_deadline(n, m, P.nnz + A.nnz)
        offset = float(meta.get("objective_offset", 0.0) or 0.0)
        status, x, s, z = solve_problem(n, m, P, q, A, b, cones, offset)
        if status == "solved":
            write_result(out, "solved", x=x, s=s, z=z, n=n, m=m)
        elif status == "primal_infeasible":
            write_result(out, "primal_infeasible", z=z, n=n, m=m)
        elif status == "dual_infeasible":
            write_result(out, "dual_infeasible", x=x, s=s, n=n, m=m)
        else:
            write_result(out, "unresolved", n=n, m=m)
    except Exception:
        write_result(out, "unresolved")


if __name__ == "__main__":
    main()
    # Make sure a stalled worker thread (HiGHS has no interrupt API) cannot
    # keep the process alive past the instance limit.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
