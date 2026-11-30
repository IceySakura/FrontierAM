#!/usr/bin/env python3
"""Generic convex conic solver.

Solves  min 0.5 x'Px + q'x  s.t.  Ax + s = b,  s in K
with K a product of zero / nonnegative / second-order / PSD / exponential
cones.
"""
import sys
import os
import time
import json

START = time.perf_counter()

import numpy as np

SQRT2 = 1.4142135623730951
TOL = 1e-8


# --------------------------------------------------------------------------
# sparse helpers (CSC in, CSR built once)
# --------------------------------------------------------------------------
def csc_to_csr(data, indices, indptr, shape):
    m, n = shape
    counts = np.bincount(indices, minlength=m) if indices.size else np.zeros(m, int)
    row_ptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(counts, out=row_ptr[1:])
    col_of = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    order = np.argsort(indices, kind="stable")
    return data[order], col_of[order], row_ptr


def csr_matvec(data, indices, indptr, x, m):
    """y = M x for a CSR matrix with row_ptr (m+1)."""
    if data.size == 0:
        return np.zeros(m)
    prod = data * x[indices]
    counts = np.diff(indptr)
    nz = counts > 0
    y = np.zeros(m)
    if nz.any():
        y[nz] = np.add.reduceat(prod, indptr[:-1][nz])
    return y


def csc_colsum(data, indices, indptr, z, n):
    """y = M' z for a CSC matrix (segments are columns)."""
    if data.size == 0:
        return np.zeros(n)
    prod = data * z[indices]
    counts = np.diff(indptr)
    nz = counts > 0
    y = np.zeros(n)
    if nz.any():
        y[nz] = np.add.reduceat(prod, indptr[:-1][nz])
    return y


def csc_dense(data, indices, indptr, shape):
    m, n = shape
    out = np.zeros((m, n))
    if data.size == 0:
        return out
    col_of = np.repeat(np.arange(n), np.diff(indptr))
    out[indices, col_of] = data
    return out


def At_dense(data, indices, indptr, Y, n):
    """M' Y for CSC M (m x n) and dense Y (m x c) -> (n, c)."""
    c = Y.shape[1]
    if data.size == 0:
        return np.zeros((n, c))
    counts = np.diff(indptr)
    nz = counts > 0
    out = np.zeros((n, c))
    if nz.any():
        starts = indptr[:-1][nz]
        prod = data[:, None] * Y[indices, :]
        out[nz] = np.add.reduceat(prod, starts, axis=0)
    return out


# --------------------------------------------------------------------------
# cone description
# --------------------------------------------------------------------------
class Cones:
    def __init__(self, cones):
        self.spec = cones
        self.m = sum(c["dim"] * (c["dim"] + 1) // 2 if c["type"] == "psd" else c["dim"]
                     for c in cones)
        self.theta = 0.0
        zero_idx = []
        nn_idx = []
        self.soc_start = []
        self.soc_dim = []
        self.soc_vidx = []
        self.soc_vptr = [0]
        self.psd_blocks = []
        self.exp_start = []
        pos = 0
        for c in cones:
            kind, dim = c["type"], c["dim"]
            if kind == "zero":
                zero_idx.extend(range(pos, pos + dim))
                width = dim
            elif kind == "nonnegative":
                nn_idx.extend(range(pos, pos + dim))
                self.theta += dim
                width = dim
            elif kind == "soc":
                self.soc_start.append(pos)
                self.soc_dim.append(dim)
                self.soc_vidx.extend(range(pos + 1, pos + dim))
                self.soc_vptr.append(len(self.soc_vidx))
                self.theta += 2.0
                width = dim
            elif kind == "psd":
                self.psd_blocks.append((pos, dim))
                self.theta += float(dim)
                width = dim * (dim + 1) // 2
            elif kind == "exponential":
                self.exp_start.append(pos)
                self.theta += 3.0
                width = 3
            else:
                raise ValueError("unknown cone " + kind)
            pos += width
        self.zero_idx = np.asarray(zero_idx, dtype=np.int64)
        self.nn_idx = np.asarray(nn_idx, dtype=np.int64)
        self.soc_start = np.asarray(self.soc_start, dtype=np.int64)
        self.soc_dim = np.asarray(self.soc_dim, dtype=np.int64)
        self.soc_vidx = np.asarray(self.soc_vidx, dtype=np.int64)
        self.soc_vptr = np.asarray(self.soc_vptr, dtype=np.int64)
        self.exp_start = np.asarray(self.exp_start, dtype=np.int64)
        self.ineq_idx = np.setdiff1d(np.arange(self.m), self.zero_idx)
        self.s_scale = 1.0
        self.z_scale = 1.0
        self.mu_target = 1.0
        self.psd_maps = []
        for (st, d) in self.psd_blocks:
            rows, cols, posn = [], [], []
            p = 0
            for col in range(d):
                for row in range(col + 1):
                    rows.append(row)
                    cols.append(col)
                    posn.append(p)
                    p += 1
            rows = np.asarray(rows, dtype=np.int64)
            cols = np.asarray(cols, dtype=np.int64)
            posn = np.asarray(posn, dtype=np.int64)
            scale = np.where(rows == cols, 1.0, 1.0 / SQRT2)
            self.psd_maps.append((rows, cols, posn, scale))

    # ---- initial point -------------------------------------------------
    def initial_point(self):
        s = np.zeros(self.m)
        z = np.zeros(self.m)
        if self.nn_idx.size:
            s[self.nn_idx] = self.s_scale
            z[self.nn_idx] = self.z_scale
        for st in self.soc_start:
            s[st] = self.s_scale
            z[st] = self.z_scale
        for (st, d), (rows, cols, posn, scale) in zip(self.psd_blocks, self.psd_maps):
            s[st + posn] = self.s_scale * scale * (rows == cols)
            z[st + posn] = self.z_scale * scale * (rows == cols)
        for st in self.exp_start:
            s[st:st + 3] = (0.0, self.s_scale, 2.0 * self.s_scale)
            z[st:st + 3] = (-self.z_scale, 0.0, self.z_scale)
        dot = float(s @ z)
        if dot > 0 and self.theta > 0:
            z *= self.mu_target * self.theta / dot
        elif not np.isfinite(dot) or dot <= 0:
            z = np.ones(self.m)
        return s, z

    # ---- barrier gradient ---------------------------------------------
    def grad(self, s):
        g = np.zeros(self.m)
        if self.nn_idx.size:
            g[self.nn_idx] = -1.0 / s[self.nn_idx]
        if self.soc_start.size:
            t = s[self.soc_start]
            v = s[self.soc_vidx]
            vn = np.add.reduceat(v * v, self.soc_vptr[:-1])
            delta = t * t - vn
            g[self.soc_start] = -2.0 * t / delta
            g[self.soc_vidx] = 2.0 * v / np.repeat(delta, np.diff(self.soc_vptr))
        for (st, d), (rows, cols, posn, scale) in zip(self.psd_blocks, self.psd_maps):
            S = self._smat(s[st:st + posn.size], d, rows, cols, posn, scale)
            L = np.linalg.cholesky(S)
            Linv = np.linalg.inv(L)
            Sinv = Linv.T @ Linv
            g[st + posn] = -(Sinv[rows, cols] * scale)
        if self.exp_start.size:
            u = s[self.exp_start]
            v = s[self.exp_start + 1]
            w = s[self.exp_start + 2]
            a = u / v
            E = np.exp(np.clip(a, -700.0, 700.0))
            f = w - v * E
            g[self.exp_start] = E / f
            g[self.exp_start + 1] = -E * (a - 1.0) / f - 1.0 / v
            g[self.exp_start + 2] = -1.0 / f
        return g

    @staticmethod
    def _smat(u, d, rows, cols, posn, scale):
        S = np.zeros((d, d))
        val = u[posn] * scale
        S[rows, cols] = val
        S[cols, rows] = val
        return S

    # ---- Hessian application ------------------------------------------
    def apply_H(self, s, U):
        """Return H(s) @ U for U of shape (m, c)."""
        out = np.zeros_like(U)
        c = U.shape[1]
        if self.nn_idx.size:
            out[self.nn_idx] = U[self.nn_idx] / (s[self.nn_idx] ** 2)[:, None]
        if self.soc_start.size:
            t = s[self.soc_start]
            v = s[self.soc_vidx]
            vn = np.add.reduceat(v * v, self.soc_vptr[:-1])
            delta = t * t - vn
            dt = U[self.soc_start]
            dv = U[self.soc_vidx]
            dot_vd = np.add.reduceat(v[:, None] * dv, self.soc_vptr[:-1], axis=0)
            fac = (2.0 / (delta * delta))[:, None]
            out[self.soc_start] = fac * ((t * t + vn)[:, None] * dt - 2.0 * t[:, None] * dot_vd)
            rep = np.repeat(delta, np.diff(self.soc_vptr))
            lens = np.diff(self.soc_vptr)
            t_rep = np.repeat(t, lens)
            dt_rep = np.repeat(dt, lens, axis=0)
            dot_rep = np.repeat(dot_vd, lens, axis=0)
            out[self.soc_vidx] = (2.0 / (rep * rep))[:, None] * (
                -2.0 * (t_rep * v)[:, None] * dt_rep + rep[:, None] * dv
                + 2.0 * v[:, None] * dot_rep)
        for (st, d), (rows, cols, posn, scale) in zip(self.psd_blocks, self.psd_maps):
            S = self._smat(s[st:st + posn.size], d, rows, cols, posn, scale)
            L = np.linalg.cholesky(S)
            Linv = np.linalg.inv(L)
            Sinv = Linv.T @ Linv
            Ublk = U[st:st + posn.size]
            dS = np.zeros((c, d, d))
            val = (Ublk[posn, :] * scale[:, None]).T
            dS[:, rows, cols] = val
            dS[:, cols, rows] = val
            T = Sinv @ dS
            T = T @ Sinv
            out[st:st + posn.size] = (T[:, rows, cols] * scale).T
        if self.exp_start.size:
            H = self._exp_hessian(s)
            Uc = np.stack([U[self.exp_start], U[self.exp_start + 1],
                           U[self.exp_start + 2]], axis=1)
            V = np.einsum("nij,njc->nic", H, Uc)
            out[self.exp_start] = V[:, 0]
            out[self.exp_start + 1] = V[:, 1]
            out[self.exp_start + 2] = V[:, 2]
        return out

    def _exp_hessian(self, s):
        st = self.exp_start
        u = s[st]
        v = s[st + 1]
        w = s[st + 2]
        a = u / v
        E = np.exp(np.clip(a, -700.0, 700.0))
        f = w - v * E
        E2 = E * E
        H = np.empty((st.size, 3, 3))
        H[:, 0, 0] = E / (v * f) + E2 / (f * f)
        H[:, 0, 1] = -E * a / (v * f) - E2 * (a - 1.0) / (f * f)
        H[:, 0, 2] = -E / (f * f)
        H[:, 1, 1] = E * a * a / (v * f) + E2 * (a - 1.0) ** 2 / (f * f) + 1.0 / (v * v)
        H[:, 1, 2] = E * (a - 1.0) / (f * f)
        H[:, 2, 2] = 1.0 / (f * f)
        H[:, 1, 0] = H[:, 0, 1]
        H[:, 2, 0] = H[:, 0, 2]
        H[:, 2, 1] = H[:, 1, 2]
        return H

    # ---- Jordan-algebra scaling ---------------------------------------
    def build_scaling(self, s, z, mu):
        """T = L_z^{-1} L_s per cone (L_x y = x o y), Linv = L_z^{-1}."""
        self._gs = s
        self._gz = z
        self._mu = mu
        if self.nn_idx.size:
            self._t_nn = s[self.nn_idx] / z[self.nn_idx]
            self._li_nn = 1.0 / z[self.nn_idx]
            self._s_nn = s[self.nn_idx]
        self._soc_T = {}
        self._soc_Li = {}
        if self.soc_start.size:
            t = s[self.soc_start]
            v = s[self.soc_vidx]
            zt = z[self.soc_start]
            zv = z[self.soc_vidx]
            lens = np.diff(self.soc_vptr)
            dims = lens + 1
            for dim in np.unique(dims):
                mask = dims == dim
                where = np.where(mask)[0]
                nb = where.size
                Ls = np.zeros((nb, dim, dim))
                Lz = np.zeros((nb, dim, dim))
                for j in range(nb):
                    p = where[j]
                    a, b = self.soc_vptr[p], self.soc_vptr[p + 1]
                    sv = v[a:b]
                    zv_ = zv[a:b]
                    Ls[j, 0, 0] = t[p]
                    Ls[j, 0, 1:] = sv
                    Ls[j, 1:, 0] = sv
                    Ls[j, 1:, 1:] = t[p] * np.eye(dim - 1)
                    Lz[j, 0, 0] = zt[p]
                    Lz[j, 0, 1:] = zv_
                    Lz[j, 1:, 0] = zv_
                    Lz[j, 1:, 1:] = zt[p] * np.eye(dim - 1)
                self._soc_T[dim] = (mask, np.linalg.solve(Lz, Ls))
                self._soc_Li[dim] = (mask, np.linalg.inv(Lz))
        self._psd_T = []
        for (st, d), (rows, cols, posn, scale) in zip(self.psd_blocks, self.psd_maps):
            S = self._smat(s[st:st + posn.size], d, rows, cols, posn, scale)
            Z = self._smat(z[st:st + posn.size], d, rows, cols, posn, scale)
            lam, Ue = np.linalg.eigh(Z)
            lam = np.maximum(lam, 1e-14 * max(1.0, float(lam[-1])))
            self._psd_T.append((S, lam, Ue))
        self._exp_T = None
        self._exp_Li = None
        if self.exp_start.size:
            H = self._exp_hessian(s)
            self._exp_T = mu * H
            self._exp_Li = np.linalg.inv(self._exp_T)

    def _soc_apply(self, table, U):
        c = U.shape[1]
        out = np.zeros_like(U)
        for dim, (mask, mat) in table.items():
            starts = self.soc_start[mask]
            where = np.where(mask)[0]
            nb = where.size
            Uc = np.zeros((nb, dim, c))
            Uc[:, 0, :] = U[starts]
            for j in range(nb):
                a, b = self.soc_vptr[where[j]], self.soc_vptr[where[j] + 1]
                Uc[j, 1:, :] = U[self.soc_vidx[a:b]]
            V = np.einsum("nij,njc->nic", mat, Uc)
            out[starts] = V[:, 0, :]
            for j in range(nb):
                a, b = self.soc_vptr[where[j]], self.soc_vptr[where[j] + 1]
                out[self.soc_vidx[a:b]] = V[j, 1:, :]
        return out

    def _psd_apply(self, which, U):
        out = np.zeros_like(U)
        c = U.shape[1]
        for (st, d), (rows, cols, posn, scale), (S, lam, Ue) in zip(
                self.psd_blocks, self.psd_maps, self._psd_T):
            Ublk = U[st:st + posn.size]
            X = np.zeros((c, d, d))
            val = (Ublk[posn, :] * scale[:, None]).T
            X[:, rows, cols] = val
            X[:, cols, rows] = val
            if which == 0:
                Y = 0.5 * (S @ X + X @ S)
                Y = Ue.T @ Y @ Ue
                Y = 2.0 * Y / (lam[:, None] + lam[None, :])
                Y = Ue @ Y @ Ue.T
            else:
                Y = Ue.T @ X @ Ue
                Y = 2.0 * Y / (lam[:, None] + lam[None, :])
                Y = Ue @ Y @ Ue.T
            out[st:st + posn.size] = (Y[:, rows, cols] * scale).T
        return out

    def _exp_apply(self, G, U):
        out = np.zeros_like(U)
        Uc = np.stack([U[self.exp_start], U[self.exp_start + 1],
                       U[self.exp_start + 2]], axis=1)
        V = np.einsum("nij,njc->nic", G, Uc)
        out[self.exp_start] = V[:, 0]
        out[self.exp_start + 1] = V[:, 1]
        out[self.exp_start + 2] = V[:, 2]
        return out

    def apply_T(self, U):
        out = np.zeros_like(U)
        if self.nn_idx.size:
            out[self.nn_idx] = self._t_nn[:, None] * U[self.nn_idx]
        if self._soc_T:
            out = out + self._soc_apply(self._soc_T, U)
        if self._psd_T:
            out = out + self._psd_apply(0, U)
        if self._exp_T is not None:
            out = out + self._exp_apply(self._exp_T, U)
        return out

    def apply_Linv(self, U):
        out = np.zeros_like(U)
        if self.nn_idx.size:
            out[self.nn_idx] = self._li_nn[:, None] * U[self.nn_idx]
        if self._soc_Li:
            out = out + self._soc_apply(self._soc_Li, U)
        if self._psd_T:
            out = out + self._psd_apply(1, U)
        if self._exp_Li is not None:
            out = out + self._exp_apply(self._exp_Li, U)
        return out

    def apply_Ls(self, U):
        out = np.zeros_like(U)
        if self.nn_idx.size:
            out[self.nn_idx] = self._s_nn[:, None] * U[self.nn_idx]
        if self.soc_start.size:
            t = self._gs[self.soc_start]
            v = self._gs[self.soc_vidx]
            c = U.shape[1]
            dim = int(self.soc_dim.max())
            Uc = np.zeros((self.soc_start.size, dim, c))
            Uc[:, 0, :] = U[self.soc_start]
            for j in range(self.soc_start.size):
                a, b = self.soc_vptr[j], self.soc_vptr[j + 1]
                Uc[j, 1:self.soc_dim[j], :] = U[self.soc_vidx[a:b]]
            res = np.zeros_like(Uc)
            res[:, 0, :] = t[:, None] * Uc[:, 0, :] + np.einsum(
                "nj,njc->nc", v, Uc[:, 1:, :])
            for j in range(self.soc_start.size):
                res[j, 1:, :] = (t[j] * Uc[j, 1:, :]
                                 + v[self.soc_vptr[j]:self.soc_vptr[j + 1], None]
                                 * Uc[j, 0, :])
            out[self.soc_start] = res[:, 0, :]
            for j in range(self.soc_start.size):
                a, b = self.soc_vptr[j], self.soc_vptr[j + 1]
                out[self.soc_vidx[a:b]] = res[j, 1:self.soc_dim[j], :]
        if self._exp_T is not None:
            out = out + self._exp_apply(self._exp_T, U)
        return out
    def grad_star(self, z):
        """Gradient of the conjugate barrier (dual cone)."""
        g = np.zeros(self.m)
        if self.nn_idx.size:
            g[self.nn_idx] = -1.0 / z[self.nn_idx]
        if self.soc_start.size:
            t = z[self.soc_start]
            v = z[self.soc_vidx]
            vn = np.add.reduceat(v * v, self.soc_vptr[:-1])
            delta = t * t - vn
            g[self.soc_start] = -2.0 * t / delta
            g[self.soc_vidx] = 2.0 * v / np.repeat(delta, np.diff(self.soc_vptr))
        for (st, d), (rows, cols, posn, scale) in zip(self.psd_blocks, self.psd_maps):
            Z = self._smat(z[st:st + posn.size], d, rows, cols, posn, scale)
            L = np.linalg.cholesky(Z)
            Linv = np.linalg.inv(L)
            Zinv = Linv.T @ Linv
            g[st + posn] = -(Zinv[rows, cols] * scale)
        return g

    # ---- step length ---------------------------------------------------
    def _soc_step(self, p, dp):
        t = p[self.soc_start]
        v = p[self.soc_vidx]
        dt = dp[self.soc_start]
        dv = dp[self.soc_vidx]
        vn = np.add.reduceat(v * v, self.soc_vptr[:-1])
        delta = t * t - vn
        dot_vd = np.add.reduceat(v * dv, self.soc_vptr[:-1])
        dot_dd = np.add.reduceat(dv * dv, self.soc_vptr[:-1])
        a = dt * dt - dot_dd
        bb = 2.0 * (t * dt - dot_vd)
        cc = delta
        disc = bb * bb - 4.0 * a * cc
        sq = np.sqrt(np.maximum(disc, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            r1 = (-bb - sq) / (2.0 * a)
            r2 = (-bb + sq) / (2.0 * a)
        r1 = np.where(np.isfinite(r1) & (r1 > 0), r1, np.inf)
        r2 = np.where(np.isfinite(r2) & (r2 > 0), r2, np.inf)
        root = np.minimum(r1, r2)
        small = np.abs(a) < 1e-14
        lin = np.where(bb < 0, -cc / np.where(bb == 0, 1.0, bb), np.inf)
        root = np.where(small, lin, root)
        return float(np.min(root)) if root.size else np.inf

    def max_step(self, s, ds):
        alpha = np.inf
        idx = self.nn_idx
        if idx.size:
            neg = ds[idx] < 0
            if neg.any():
                alpha = min(alpha, float(np.min(-s[idx][neg] / ds[idx][neg])))
        if self.soc_start.size:
            alpha = min(alpha, self._soc_step(s, ds))
        for (st, d), (rows, cols, posn, scale) in zip(self.psd_blocks, self.psd_maps):
            S = self._smat(s[st:st + posn.size], d, rows, cols, posn, scale)
            dS = self._smat(ds[st:st + posn.size], d, rows, cols, posn, scale)
            L = np.linalg.cholesky(S)
            Linv = np.linalg.inv(L)
            W = Linv @ dS @ Linv.T
            W = 0.5 * (W + W.T)
            lm = float(np.linalg.eigvalsh(W)[0])
            if lm < 0:
                alpha = min(alpha, -1.0 / lm)
        if self.exp_start.size:
            alpha = min(alpha, self._exp_step(s, ds, False))
        return alpha

    def max_step_dual(self, z, dz):
        alpha = np.inf
        idx = self.nn_idx
        if idx.size:
            neg = dz[idx] < 0
            if neg.any():
                alpha = min(alpha, float(np.min(-z[idx][neg] / dz[idx][neg])))
        if self.soc_start.size:
            alpha = min(alpha, self._soc_step(z, dz))
        for (st, d), (rows, cols, posn, scale) in zip(self.psd_blocks, self.psd_maps):
            S = self._smat(z[st:st + posn.size], d, rows, cols, posn, scale)
            dS = self._smat(dz[st:st + posn.size], d, rows, cols, posn, scale)
            L = np.linalg.cholesky(S)
            Linv = np.linalg.inv(L)
            W = Linv @ dS @ Linv.T
            W = 0.5 * (W + W.T)
            lm = float(np.linalg.eigvalsh(W)[0])
            if lm < 0:
                alpha = min(alpha, -1.0 / lm)
        if self.exp_start.size:
            alpha = min(alpha, self._exp_step(z, dz, True))
        return alpha

    @staticmethod
    def _exp_margin(p, dp, alpha):
        u = p[:, 0] + alpha * dp[:, 0]
        v = p[:, 1] + alpha * dp[:, 1]
        w = p[:, 2] + alpha * dp[:, 2]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            a = u / v
            bad = (v <= 0) | (w <= 0) | ~np.isfinite(a) | (a > 700.0)
            E = np.exp(np.clip(a, -700.0, 700.0))
            mm = w - v * E
        mm = np.where(bad, -1.0, mm)
        return np.minimum(np.minimum(v, w), mm)

    def _exp_step(self, p, dp, dual):
        st = self.exp_start
        P = np.stack([p[st], p[st + 1], p[st + 2]], axis=1)
        D = np.stack([dp[st], dp[st + 1], dp[st + 2]], axis=1)
        if dual:
            P = np.stack([-P[:, 1], -P[:, 0], np.e * P[:, 2]], axis=1)
            D = np.stack([-D[:, 1], -D[:, 0], np.e * D[:, 2]], axis=1)
        if st.size == 0:
            return np.inf
        lo = np.zeros(st.size)
        hi = np.ones(st.size)
        for _ in range(80):
            m = self._exp_margin(P, D, hi)
            ok = m > 0
            if not ok.any():
                break
            hi[ok] *= 2.0
            if np.min(hi) > 1e14:
                break
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            m = self._exp_margin(P, D, mid)
            pos = m > 0
            lo[pos] = mid[pos]
            hi[~pos] = mid[~pos]
        return float(np.min(lo))


# --------------------------------------------------------------------------
# conic interior point method
# --------------------------------------------------------------------------
class SPD:
    """Dense symmetric positive definite factorisation with regularisation."""

    def __init__(self, M):
        n = M.shape[0]
        self.n = n
        scale = max(1.0, float(np.max(np.abs(M)))) if M.size else 1.0
        reg = 1e-13 * scale
        self.Minv = None
        for _ in range(8):
            try:
                Lc = np.linalg.cholesky(M + reg * np.eye(n))
                Linv = np.linalg.inv(Lc)
                self.Minv = Linv.T @ Linv
                return
            except np.linalg.LinAlgError:
                reg = max(reg * 100.0, 1e-14)
        raise np.linalg.LinAlgError("factorisation failed")

    def solve(self, B):
        return self.Minv @ B


def _check_converged(Ax, s, b, Px, q, Atz, x, z):
    def nrm(v):
        return float(np.max(np.abs(v))) if v.size else 0.0

    rp = Ax + s - b
    rd = Px + q + Atz
    pr = nrm(rp) / (1.0 + max(nrm(Ax), nrm(s), nrm(b)))
    du = nrm(rd) / (1.0 + max(nrm(Px), nrm(q), nrm(Atz)))
    xPx = float(x @ Px)
    p0 = 0.5 * xPx + float(q @ x)
    d0 = -0.5 * xPx - float(b @ z)
    gap = abs(p0 - d0)
    gscale = max(abs(p0), abs(d0))
    gaprel = gap / gscale if gscale > 0 else 0.0
    ok = (pr <= TOL) and (du <= TOL) and (gap <= TOL or gaprel <= TOL)
    return ok, pr, du, gap, gaprel, p0, d0


def solve_conic_scaled(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b,
                       cones, deadline, max_iter=200, verbose=False):
    """Solve with global data scaling, then unscale."""
    n = q.size
    m = b.size
    sA = max(1.0, float(np.max(np.abs(Adata)))) if Adata.size else 1.0
    sq = max(1.0, float(np.max(np.abs(q))) if n else 1.0)
    if Pdata.size:
        sq = max(sq, float(np.max(np.abs(Pdata))))
    q2 = q / sq
    b2 = b / sA
    A2 = Adata / sA
    P2 = Pdata / sq if Pdata.size else Pdata
    status, x2, s2, z2, it = solve_conic(P2, Pindices, Pindptr, q2, A2, Aindices,
                                        Aindptr, b2, cones, deadline, max_iter, verbose)
    if s2 is None or z2 is None or x2 is None:
        return status, x2, s2, z2, it
    x = x2
    s = sA * s2
    z = sq * z2 / sA
    return status, x, s, z, it


def solve_barrier(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b,
                  cones, deadline, max_iter=300, verbose=False):
    """Classical primal barrier method (only the primal iterate is
    constrained to stay inside the cone)."""
    n = q.size
    m = b.size
    cd = Cones(cones)
    if cd.zero_idx.size and n > 0:
        # reuse the equality elimination, but the core is the barrier method
        return _barrier_with_equalities(Pdata, Pindices, Pindptr, q, Adata,
                                        Aindices, Aindptr, b, cones, cd,
                                        deadline, max_iter, verbose)
    return _barrier_core(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr,
                         b, cones, cd, deadline, max_iter, verbose)


def _barrier_with_equalities(Pdata, Pindices, Pindptr, q, Adata, Aindices,
                             Aindptr, b, cones, cd, deadline, max_iter, verbose):
    n = q.size
    m = b.size
    idx_eq = cd.zero_idx
    idx_in = cd.ineq_idx
    Pd = csc_dense(Pdata, Pindices, Pindptr, (n, n))
    Pd = 0.5 * (Pd + Pd.T)
    Adense = csc_dense(Adata, Aindices, Aindptr, (m, n))
    Ae = Adense[idx_eq, :]
    be = b[idx_eq]
    U, sv, Vt = np.linalg.svd(Ae.T, full_matrices=True)
    tol = max(sv[0], 1.0) * max(n, 1) * 1e-13 if sv.size else 0.0
    rank = int((sv > tol).sum())
    if rank < idx_eq.size:
        x0 = U[:, :rank] @ ((Vt[:rank] @ be) / sv[:rank]) if rank else np.zeros(n)
        res = Ae @ x0 - be
        if float(np.max(np.abs(res))) > 1e-9 * max(1.0, float(np.max(np.abs(be)))):
            zc = np.zeros(m)
            v = Vt[rank:].T[:, 0]
            if float(be @ v) > 0:
                v = -v
            zc[idx_eq] = v
            return "primal_infeasible", None, None, zc, 0
    x0 = U[:, :rank] @ ((Vt[:rank] @ be) / sv[:rank]) if rank else np.zeros(n)
    N = U[:, rank:]
    n2 = N.shape[1]
    if n2 == 0:
        x = x0
        s = np.zeros(m)
        s[idx_in] = b[idx_in] - Adense[idx_in, :] @ x
        z = np.zeros(m)
        if _cone_defect_max(s, cones) > 1e-9:
            return "unresolved", x, s, z, 0
        rd = Pd @ x + q + Adense[idx_in, :].T @ z[idx_in]
        z[idx_eq] = Vt[:rank].T @ ((U[:, :rank].T @ (-rd)) / sv[:rank]) if rank else 0.0
        return "solved", x, s, z, 0
    Ai = Adense[idx_in, :]
    A2 = Ai @ N
    b2 = b[idx_in] - Ai @ x0
    P2 = N.T @ Pd @ N
    q2 = N.T @ (Pd @ x0 + q)
    cones2 = [c for c in cones if c["type"] != "zero"]
    mi = idx_in.size
    A2data = np.ascontiguousarray(A2.T).ravel()
    A2idx = np.tile(np.arange(mi, dtype=np.int64), n2)
    A2ptr = np.arange(0, mi * n2 + 1, mi, dtype=np.int64)
    P2data = np.ascontiguousarray(P2.T).ravel()
    P2idx = np.tile(np.arange(n2, dtype=np.int64), n2)
    P2ptr = np.arange(0, n2 * n2 + 1, n2, dtype=np.int64)
    st, y, s2, z2, it = _barrier_core(P2data, P2idx, P2ptr, q2, A2data, A2idx,
                                      A2ptr, b2, cones2, Cones(cones2),
                                      deadline, max_iter, verbose)
    if st == "unresolved":
        return st, None, None, None, it
    x = x0 + N @ y
    s = np.zeros(m)
    s[idx_in] = s2
    z = np.zeros(m)
    z[idx_in] = z2
    rd = Pd @ x + q + Adense[idx_in, :].T @ z2
    z[idx_eq] = Vt[:rank].T @ ((U[:, :rank].T @ (-rd)) / sv[:rank]) if rank else 0.0
    return st, x, s, z, it


def _barrier_core(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b,
                  cones, cd, deadline, max_iter=300, verbose=False):
    n = q.size
    m = b.size
    Pcsr = csc_to_csr(Pdata, Pindices, Pindptr, (n, n))
    Acsr = csc_to_csr(Adata, Aindices, Aindptr, (m, n))
    Pd = csc_dense(Pdata, Pindices, Pindptr, (n, n))
    Pd = 0.5 * (Pd + Pd.T)
    use_dense_A = (m * n <= 8_000_000)
    Adense = csc_dense(Adata, Aindices, Aindptr, (m, n)) if use_dense_A else None
    theta = cd.theta
    if theta <= 0:
        return "unresolved", None, None, None, 0

    def apply_A(xx):
        return csr_matvec(Acsr[0], Acsr[1], Acsr[2], xx, m)

    def apply_At(zz):
        return csc_colsum(Adata, Aindices, Aindptr, zz, n)

    s, z0 = cd.initial_point()
    x = np.zeros(n)
    t = max(1.0, theta)          # mu = theta / t = 1
    z = -cd.grad(s)
    status = "unresolved"
    last = None
    it = 0
    try:
        for it in range(max_iter):
            if time.perf_counter() > deadline:
                break
            Ax = apply_A(x)
            Px = csr_matvec(Pcsr[0], Pcsr[1], Pcsr[2], x, n)
            ok, pr, du, gap, gaprel, p0, d0 = _check_converged(Ax, s, b, Px, q, z, x, z)
            if ok:
                status = "solved"
                break
            g = cd.grad(s)
            z = -g
            rp = Ax + s - b
            rx = t * (Px + q) + apply_At(z)
            # Newton system (tP + A'HA) dx = -rx - A'H rp
            Hrp = cd.apply_H(s, rp[:, None])[:, 0]
            if Adense is not None:
                Y = cd.apply_H(s, Adense)
                M = t * Pd + At_dense(Adata, Aindices, Aindptr, Y, n)
            else:
                M = t * Pd
            M = 0.5 * (M + M.T)
            try:
                spd = SPD(M)
            except np.linalg.LinAlgError:
                break
            rhs = -rx - apply_At(Hrp)
            dx = spd.solve(rhs)
            ds = -rp - apply_A(dx)
            amax = cd.max_step(s, ds)
            if np.isnan(amax) or amax <= 0:
                break
            alpha = min(1.0, 0.99 * amax)
            xn = x + alpha * dx
            sn = s + alpha * ds
            if not (np.all(np.isfinite(xn)) and np.all(np.isfinite(sn))):
                break
            x, s = xn, sn
            last = (x.copy(), s.copy(), z.copy())
            # inner convergence: stationarity residual
            Ax = apply_A(x)
            Px = csr_matvec(Pcsr[0], Pcsr[1], Pcsr[2], x, n)
            g = cd.grad(s)
            z = -g
            rxn = t * (Px + q) + apply_At(z)
            rpn = Ax + s - b
            scale = max(1.0, float(np.max(np.abs(t * q))) if n else 1.0)
            if (float(np.max(np.abs(rxn))) <= 1e-11 * scale
                    and float(np.max(np.abs(rpn))) <= 1e-11 * max(1.0, float(np.max(np.abs(b))))):
                t *= 8.0
                if t > 1e14:
                    break
            if verbose:
                print("bar it %d t %.2e pr %.2e du %.2e gap %.2e a %.3f"
                      % (it, t, pr, du, gap, alpha))
    except Exception:
        pass
    if last is not None:
        x, s, z = last
        Ax = apply_A(x)
        Px = csr_matvec(Pcsr[0], Pcsr[1], Pcsr[2], x, n)
        ok, pr, du, gap, gaprel, p0, d0 = _check_converged(Ax, s, b, Px, q, z, x, z)
        if ok:
            status = "solved"
    if status == "solved":
        return status, x, s, z, it
    return "unresolved", x, s, z, it


def solve_conic(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b, cones,
                deadline, max_iter=200, verbose=False):
    n = q.size
    m = b.size
    cd = Cones(cones)
    if cd.m != m:
        raise ValueError("cone rows do not match b")

    if cd.zero_idx.size and n > 0:
        return _solve_with_equalities(Pdata, Pindices, Pindptr, q, Adata, Aindices,
                                      Aindptr, b, cones, cd, deadline, max_iter,
                                      verbose)
    return _solve_core(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b,
                       cones, cd, deadline, max_iter, verbose)


def _solve_with_equalities(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr,
                           b, cones, cd, deadline, max_iter, verbose):
    n = q.size
    m = b.size
    idx_eq = cd.zero_idx
    idx_in = cd.ineq_idx
    Pd = csc_dense(Pdata, Pindices, Pindptr, (n, n))
    Pd = 0.5 * (Pd + Pd.T)
    Adense = csc_dense(Adata, Aindices, Aindptr, (m, n))
    Ae = Adense[idx_eq, :]
    be = b[idx_eq]
    # SVD of Ae' (n x me)
    U, sv, Vt = np.linalg.svd(Ae.T, full_matrices=True)
    tol = max(sv[0], 1.0) * max(n, 1) * 1e-13 if sv.size else 0.0
    rank = int((sv > tol).sum())
    if rank < idx_eq.size:
        # check consistency of the dropped rows
        x0 = U[:, :rank] @ ((Vt[:rank] @ be) / sv[:rank]) if rank else np.zeros(n)
        res = Ae @ x0 - be
        if float(np.max(np.abs(res))) > 1e-9 * max(1.0, float(np.max(np.abs(be)))):
            # build a Farkas certificate from the null space of Ae'
            zc = np.zeros(m)
            v = Vt[rank:].T[:, 0]
            if float(be @ v) > 0:
                v = -v
            zc[idx_eq] = v
            return "primal_infeasible", None, None, zc, 0
    x0 = U[:, :rank] @ ((Vt[:rank] @ be) / sv[:rank]) if rank else np.zeros(n)
    N = U[:, rank:]
    n2 = N.shape[1]
    if n2 == 0:
        x = x0
        s = np.zeros(m)
        s[idx_in] = b[idx_in] - Adense[idx_in, :] @ x
        z = np.zeros(m)
        # check cone feasibility
        if _cone_defect_max(s, cones) > 1e-9:
            return "unresolved", x, s, z, 0
        rd = Pd @ x + q + Adense[idx_in, :].T @ z[idx_in]
        z[idx_eq] = Vt[:rank].T @ ((U[:, :rank].T @ (-rd)) / sv[:rank]) if rank else 0.0
        return "solved", x, s, z, 0
    Ai = Adense[idx_in, :]
    A2 = Ai @ N
    b2 = b[idx_in] - Ai @ x0
    P2 = N.T @ Pd @ N
    q2 = N.T @ (Pd @ x0 + q)
    cones2 = [c for c in cones if c["type"] != "zero"]
    # dense CSC for the reduced matrices
    n2v = n2
    mi = idx_in.size
    A2csc = (np.ascontiguousarray(A2.T).ravel(),
             np.tile(np.arange(mi, dtype=np.int64), n2v),
             np.arange(0, mi * n2v + 1, mi, dtype=np.int64))
    P2csc = (np.ascontiguousarray(P2.T).ravel(),
             np.tile(np.arange(n2v, dtype=np.int64), n2v),
             np.arange(0, n2v * n2v + 1, n2v, dtype=np.int64))
    st, y, s2, z2, it = _solve_core(P2csc[0], P2csc[1], P2csc[2], q2,
                                    A2csc[0], A2csc[1], A2csc[2], b2, cones2,
                                    Cones(cones2), deadline, max_iter, verbose)
    if st == "unresolved":
        return st, None, None, None, it
    x = x0 + N @ y
    s = np.zeros(m)
    s[idx_in] = s2
    z = np.zeros(m)
    z[idx_in] = z2
    rd = Pd @ x + q + Adense[idx_in, :].T @ z2
    z[idx_eq] = Vt[:rank].T @ ((U[:, :rank].T @ (-rd)) / sv[:rank]) if rank else 0.0
    return st, x, s, z, it


def _cone_defect_max(s, cones):
    worst = 0.0
    row = 0
    for c in cones:
        kind, dim = c["type"], c["dim"]
        width = dim * (dim + 1) // 2 if kind == "psd" else dim
        u = s[row:row + width]
        row += width
        if kind == "zero":
            v = float(np.max(np.abs(u))) if u.size else 0.0
        elif kind == "nonnegative":
            v = max(0.0, -float(np.min(u))) if u.size else 0.0
        elif kind == "soc":
            v = max(0.0, float(np.linalg.norm(u[1:])) - float(u[0])) if u.size else 0.0
        elif kind == "exponential":
            v = 0.0
            uu, vv, ww = u
            if vv <= 0 or ww <= 0:
                v = 1.0
            elif vv * np.exp(min(700.0, uu / vv)) > ww * (1 + 1e-9):
                v = 1.0
        else:
            continue
        worst = max(worst, v)
    return worst


def _solve_core(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b, cones,
                cd, deadline, max_iter=200, verbose=False):
    n = q.size
    m = b.size
    cd.s_scale = max(1.0, float(np.max(np.abs(b)))) if m else 1.0
    cd.z_scale = max(1.0, float(np.max(np.abs(q)))) if n else 1.0

    Pcsr = csc_to_csr(Pdata, Pindices, Pindptr, (n, n))
    Acsr = csc_to_csr(Adata, Aindices, Aindptr, (m, n))
    Pd = csc_dense(Pdata, Pindices, Pindptr, (n, n))
    Pd = 0.5 * (Pd + Pd.T)
    use_dense_A = (m * n <= 8_000_000)
    Adense = csc_dense(Adata, Aindices, Aindptr, (m, n)) if use_dense_A else None

    idx_eq = cd.zero_idx
    idx_in = cd.ineq_idx
    theta = cd.theta

    def apply_A(x):
        return csr_matvec(Acsr[0], Acsr[1], Acsr[2], x, m)

    def apply_At(z):
        return csc_colsum(Adata, Aindices, Aindptr, z, n)

    # ---- pure equality constrained QP ---------------------------------
    if theta == 0.0:
        if m == 0:
            x = np.linalg.lstsq(Pd, -q, rcond=None)[0] if Pd.size else np.zeros(0)
            s = np.zeros(0)
            z = np.zeros(0)
        else:
            K = np.zeros((n + m, n + m))
            K[:n, :n] = Pd
            K[:n, n:] = Adense.T
            K[n:, :n] = Adense
            rhs = np.concatenate([-q, b])
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
            x = sol[:n]
            z = sol[n:]
            s = b - apply_A(x)
        Px = csr_matvec(Pcsr[0], Pcsr[1], Pcsr[2], x, n)
        Atz = apply_At(z) if m else np.zeros(n)
        Ax = apply_A(x) if m else np.zeros(0)
        ok, pr, du, gap, gaprel, p0, d0 = _check_converged(Ax, s, b, Px, q, Atz, x, z)
        if ok:
            return "solved", x, s, z, 0
        return "unresolved", x, s, z, 0

    s, z = cd.initial_point()
    x = np.zeros(n)
    status = "unresolved"
    last = None
    it = 0
    try:
        for it in range(max_iter):
                if time.perf_counter() > deadline:
                    break
                Ax = apply_A(x)
                Px = csr_matvec(Pcsr[0], Pcsr[1], Pcsr[2], x, n)
                Atz = apply_At(z)
                ok, pr, du, gap, gaprel, p0, d0 = _check_converged(Ax, s, b, Px, q, Atz, x, z)
                if ok:
                    status = "solved"
                    break
                mu = float(s @ z) / theta
                if not np.isfinite(mu) or mu <= 0:
                    break
                rp = Ax + s - b
                rd = Px + q + Atz

                # Nesterov-Todd scaling: G s = z, fixed per iteration
                if Adense is not None:
                    Y = mu * cd.apply_H(s, Adense)
                    M = Pd + At_dense(Adata, Aindices, Aindptr, Y, n)
                else:
                    Y = None
                    M = Pd.copy()
                M = 0.5 * (M + M.T)
                try:
                    spd = SPD(M)
                except np.linalg.LinAlgError:
                    break
                if idx_eq.size:
                    Ae = Adense[idx_eq, :]
                    V = spd.solve(Ae.T)
                    K = Ae @ V
                    K = 0.5 * (K + K.T)
                    ks = max(1.0, float(np.max(np.abs(K)))) if K.size else 1.0
                    try:
                        Kinv = np.linalg.inv(K + 1e-13 * ks * np.eye(K.shape[0]))
                    except np.linalg.LinAlgError:
                        break
                else:
                    Ae = None
                    V = None
                    Kinv = None

                # H rp (needed by both predictor and corrector)
                Grp = mu * cd.apply_H(s, rp[:, None])[:, 0]

                def newton(rc):
                    Grc = rc
                    rhs = -rd + apply_At(Grc - Grp)
                    dx0 = spd.solve(rhs)
                    if idx_eq.size:
                        dze = Kinv @ (Ae @ dx0 + rp[idx_eq])
                        dx = dx0 - V @ dze
                    else:
                        dze = np.zeros(0)
                        dx = dx0
                    ds = -rp - apply_A(dx)
                    if idx_eq.size:
                        ds[idx_eq] = 0.0
                    dz = np.zeros(m)
                    Gds = mu * cd.apply_H(s, ds[:, None])[:, 0]
                    dz[idx_in] = -(Grc[idx_in] + Gds[idx_in])
                    if idx_eq.size:
                        dz[idx_eq] = dze
                    return dx, ds, dz

                # predictor (affine scaling)
                rc = np.zeros(m)
                rc[idx_in] = z[idx_in]
                dx, ds, dz = newton(rc)
                ap = cd.max_step(s, ds)
                ad = cd.max_step_dual(z, dz)
                if np.isnan(ap) or np.isnan(ad) or ap <= 0 or ad <= 0:
                    break
                a_aff = min(1.0, ap, ad)
                mu_aff = float((s + a_aff * ds) @ (z + a_aff * dz)) / theta
                sigma = (max(mu_aff, 0.0) / mu) ** 3
                sigma = min(max(sigma, 1e-10), 1.0)

                # corrector
                g = cd.grad(s)
                rc2 = np.zeros(m)
                rc2[idx_in] = z[idx_in] + sigma * mu * g[idx_in]
                dx2, ds2, dz2 = newton(rc2)
                ap = cd.max_step(s, ds2)
                ad = cd.max_step_dual(z, dz2)
                if np.isnan(ap) or np.isnan(ad) or ap <= 0 or ad <= 0:
                    break
                alpha = min(1.0, 0.99 * ap, 0.99 * ad)
                if not np.isfinite(alpha) or alpha <= 0:
                    break
                x = x + alpha * dx2
                s = s + alpha * ds2
                z = z + alpha * dz2
                if not (np.all(np.isfinite(x)) and np.all(np.isfinite(s)) and np.all(np.isfinite(z))):
                    break
                last = (x.copy(), s.copy(), z.copy())
                if verbose:
                    print("it %d mu %.3e pr %.2e du %.2e gap %.2e rel %.2e a %.3f sig %.2e"
                          % (it, mu, pr, du, gap, gaprel, alpha, sigma))

    except Exception:
        pass

    if status != "solved" and last is not None:
        x, s, z = last
        Ax = apply_A(x)
        Px = csr_matvec(Pcsr[0], Pcsr[1], Pcsr[2], x, n)
        Atz = apply_At(z)
        ok, pr, du, gap, gaprel, p0, d0 = _check_converged(Ax, s, b, Px, q, Atz, x, z)
        if ok:
            status = "solved"
    if status == "solved":
        return status, x, s, z, it
    return "unresolved", x, s, z, it


# --------------------------------------------------------------------------
# input / output
# --------------------------------------------------------------------------
_HIGHS_PATH = ("/usr/local/lib/python3.12/site-packages/scipy/optimize/_highspy/"
                "_core.cpython-312-x86_64-linux-gnu.so")
_core = None


def _highs_core():
    global _core
    if _core is None:
        import importlib.machinery
        loader = importlib.machinery.ExtensionFileLoader("_core", _HIGHS_PATH)
        _core = loader.load_module("_core")
    return _core


def _is_linear_cones(cones):
    return all(c["type"] in ("zero", "nonnegative") for c in cones)


def _check_primal_dual(Acsr, Adata, Aindices, Aindptr, Pcsr, Pdata, Pindices, Pindptr,
                       q, b, x, s, z, n, m):
    Ax = csr_matvec(Acsr[0], Acsr[1], Acsr[2], x, m) if m else np.zeros(0)
    Px = csr_matvec(Pcsr[0], Pcsr[1], Pcsr[2], x, n) if n else np.zeros(0)
    Atz = csc_colsum(Adata, Aindices, Aindptr, z, n) if m else np.zeros(n)
    ok, pr, du, gap, gaprel, p0, d0 = _check_converged(Ax, s, b, Px, q, Atz, x, z)
    return ok, pr, du, gap, gaprel


def _exp_violation(v):
    a, bb, c = float(v[0]), float(v[1]), float(v[2])
    boundary = max(abs(bb), max(a, 0.0), max(-c, 0.0))
    if bb > 0.0 and c > 0.0:
        interior = max(0.0, a - bb * (np.log(c) - np.log(bb)))
        return min(interior, boundary)
    return boundary


def _cone_defect(v, kind, dim, dual):
    """Checker-identical block defect (normalised)."""
    nrm = float(np.max(np.abs(v))) if v.size else 0.0
    u = v / max(1.0, nrm)
    if kind == "zero":
        return 0.0 if dual else float(np.max(np.abs(u))) if u.size else 0.0
    if kind == "nonnegative":
        return max(0.0, -float(np.min(u))) if u.size else 0.0
    if kind == "soc":
        return max(0.0, float(np.linalg.norm(u[1:])) - float(u[0])) if u.size else 0.0
    if kind == "exponential":
        if dual:
            t = np.array([-u[1], -u[0], np.e * u[2]])
        else:
            t = u
        return _exp_violation(t) if u.size else 0.0
    if kind == "psd":
        d = dim
        mat = np.zeros((d, d))
        pos = 0
        for col in range(d):
            vals = u[pos:pos + col + 1].copy()
            vals[:col] /= SQRT2
            mat[:col + 1, col] = vals
            mat[col, :col + 1] = vals
            pos += col + 1
        try:
            w = np.linalg.eigvalsh(mat)
        except np.linalg.LinAlgError:
            return 1.0
        return max(0.0, -float(w[0]))
    return 0.0


def verify_result(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b, cones,
                  status, x, s, z, tol=1e-8):
    """Re-check a candidate with the checker's formulas on the ORIGINAL data."""
    n = q.size
    m = b.size
    try:
        if status == "solved":
            if x is None or s is None or z is None:
                return False
            Ax = csr_matvec(*csc_to_csr(Adata, Aindices, Aindptr, (m, n)), x, m) if m else np.zeros(0)
            Px = csr_matvec(*csc_to_csr(Pdata, Pindices, Pindptr, (n, n)), x, n) if n else np.zeros(0)
            Atz = csc_colsum(Adata, Aindices, Aindptr, z, n) if m else np.zeros(n)
            ok, pr, du, gap, gaprel, p0, d0 = _check_converged(Ax, s, b, Px, q, Atz, x, z)
            if not ok:
                return False
            # cone defects
            row = 0
            for c in cones:
                kind, dim = c["type"], c["dim"]
                width = dim * (dim + 1) // 2 if kind == "psd" else dim
                if kind != "zero":
                    if _cone_defect(s[row:row + width], kind, dim, False) > tol:
                        return False
                    if _cone_defect(z[row:row + width], kind, dim, True) > tol:
                        return False
                row += width
            return True
        if status == "primal_infeasible":
            if z is None:
                return False
            dscale = float(np.max(np.abs(z)))
            bscale = float(np.max(np.abs(b))) if m else 0.0
            if dscale <= 0 or bscale <= 0:
                return False
            zz = z / dscale
            margin = -float((b / bscale) @ zz)
            if not (margin > tol):
                return False
            As = float(np.max(np.abs(Adata))) if Adata.size else 1.0
            At = csc_colsum(Adata / As, Aindices, Aindptr, zz, n) if m else np.zeros(n)
            if float(np.max(np.abs(At))) / margin > tol:
                return False
            row = 0
            worst = 0.0
            for c in cones:
                kind, dim = c["type"], c["dim"]
                width = dim * (dim + 1) // 2 if kind == "psd" else dim
                if kind != "zero":
                    worst = max(worst, _cone_defect(zz[row:row + width], kind, dim, True))
                row += width
            return worst / margin <= tol
        if status == "dual_infeasible":
            if x is None or s is None:
                return False
            xs = float(np.max(np.abs(x)))
            qs = float(np.max(np.abs(q))) if n else 0.0
            if xs <= 0 or qs <= 0:
                return False
            xx = x / xs
            ss = s / xs
            alpha = -float((q / qs) @ xx)
            if not (alpha > tol):
                return False
            Ps = float(np.max(np.abs(Pdata))) if Pdata.size else 1.0
            Px = csr_matvec(*(list(csc_to_csr(Pdata / Ps, Pindices, Pindptr, (n, n))) + [n]), xx) if n else np.zeros(0)
            As = float(np.max(np.abs(Adata))) if Adata.size else 1.0
            Ax = csr_matvec(*(list(csc_to_csr(Adata / As, Aindices, Aindptr, (m, n))) + [m]), xx) if m else np.zeros(0)
            if float(np.max(np.abs(Px))) / alpha > tol:
                return False
            if float(np.max(np.abs(Ax + ss / As))) / alpha > tol:
                return False
            row = 0
            worst = 0.0
            for c in cones:
                kind, dim = c["type"], c["dim"]
                width = dim * (dim + 1) // 2 if kind == "psd" else dim
                if kind != "zero":
                    worst = max(worst, _cone_defect(ss[row:row + width] / As, kind, dim, False))
                row += width
            return worst / alpha <= tol
    except Exception:
        return False
    return False


def _highs_solve_lp(c, Adata, Aindices, Aindptr, n, m, rl, ru, lb, ub, hess,
                    deadline):
    core = _highs_core()
    h = core._Highs()
    h.setOptionValue("output_flag", False)
    lp = core.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = m
    lp.col_cost_ = np.ascontiguousarray(c, dtype=np.float64)
    lp.col_lower_ = np.ascontiguousarray(lb, dtype=np.float64)
    lp.col_upper_ = np.ascontiguousarray(ub, dtype=np.float64)
    lp.row_lower_ = np.ascontiguousarray(rl, dtype=np.float64)
    lp.row_upper_ = np.ascontiguousarray(ru, dtype=np.float64)
    lp.a_matrix_.format_ = core.MatrixFormat.kColwise
    lp.a_matrix_.num_col_ = n
    lp.a_matrix_.num_row_ = m
    lp.a_matrix_.start_ = np.ascontiguousarray(Aindptr, dtype=np.int32)
    lp.a_matrix_.index_ = np.ascontiguousarray(Aindices, dtype=np.int32)
    lp.a_matrix_.value_ = np.ascontiguousarray(Adata, dtype=np.float64)
    h.passModel(lp)
    if hess is not None:
        hd, hi, hp = hess
        hh = core.HighsHessian()
        hh.dim_ = n
        hh.format_ = core.HessianFormat.kTriangular
        hh.start_ = np.ascontiguousarray(hp, dtype=np.int32)
        hh.index_ = np.ascontiguousarray(hi, dtype=np.int32)
        hh.value_ = np.ascontiguousarray(hd, dtype=np.float64)
        h.passHessian(hh)
    h.setOptionValue("primal_feasibility_tolerance", 1e-10)
    h.setOptionValue("dual_feasibility_tolerance", 1e-10)
    h.setOptionValue("ipm_optimality_tolerance", 1e-12)
    rem = max(0.05, deadline - time.perf_counter())
    h.setOptionValue("time_limit", float(rem))
    h.run()
    ms = h.getModelStatus()
    sol = h.getSolution()
    return h, ms, np.array(sol.col_value, dtype=np.float64), np.array(sol.row_dual, dtype=np.float64)


def solve_highs(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b, cones,
                deadline):
    """LP / QP via HiGHS.  Returns (status, x, s, z) or None."""
    if not _is_linear_cones(cones):
        return None
    n = q.size
    m = b.size
    core = _highs_core()
    rl = np.empty(m)
    ru = np.empty(m)
    row = 0
    for c in cones:
        L = c["dim"]
        if c["type"] == "zero":
            rl[row:row + L] = b[row:row + L]
            ru[row:row + L] = b[row:row + L]
        else:
            rl[row:row + L] = -core.kHighsInf
            ru[row:row + L] = b[row:row + L]
        row += L
    lb = np.full(n, -core.kHighsInf)
    ub = np.full(n, core.kHighsInf)
    hess = (Pdata, Pindices, Pindptr) if Pdata.size else None
    h, ms, x, rowdual = _highs_solve_lp(q, Adata, Aindices, Aindptr, n, m,
                                       rl, ru, lb, ub, hess, deadline)
    Pcsr = csc_to_csr(Pdata, Pindices, Pindptr, (n, n))
    Acsr = csc_to_csr(Adata, Aindices, Aindptr, (m, n))

    def finish(xx, zz):
        Ax = csr_matvec(Acsr[0], Acsr[1], Acsr[2], xx, m) if m else np.zeros(0)
        ss = b - Ax
        ss[cd_zero_rows(cones)] = 0.0
        ok, pr, du, gap, gaprel = _check_primal_dual(Acsr, Adata, Aindices, Aindptr,
                                                    Pcsr, Pdata, Pindices, Pindptr,
                                                    q, b, xx, ss, zz, n, m)
        return ok, ss

    if ms == core.HighsModelStatus.kOptimal:
        z = -rowdual
        ok, ss = finish(x, z)
        if ok:
            return "solved", x, ss, z
        # try the opposite sign just in case
        ok2, ss2 = finish(x, rowdual)
        if ok2:
            return "solved", x, ss2, rowdual
        return None

    if ms == core.HighsModelStatus.kInfeasible:
        # Farkas certificate LP: min b'z  s.t. A'z = 0, z in K*, -1<=z<=1
        zz = _cert_lp_primal(Adata, Aindices, Aindptr, b, cones, deadline)
        if zz is not None:
            return "primal_infeasible", None, None, zz
        return None
    if ms == core.HighsModelStatus.kUnbounded:
        xx, ss = _cert_lp_dual(Pdata, Pindices, Pindptr, q, Adata, Aindices,
                               Aindptr, b, cones, deadline)
        if xx is not None:
            return "dual_infeasible", xx, ss, None
        return None
    return None


def cd_zero_rows(cones):
    out = []
    row = 0
    for c in cones:
        if c["type"] == "zero":
            out.extend(range(row, row + c["dim"]))
        row += c["dim"] * (c["dim"] + 1) // 2 if c["type"] == "psd" else c["dim"]
    return np.asarray(out, dtype=np.int64)


def _cert_lp_primal(Adata, Aindices, Aindptr, b, cones, deadline):
    """min b'z s.t. A'z = 0, z >= 0 on nonneg rows, -1 <= z <= 1."""
    core = _highs_core()
    m = b.size
    n = Aindptr.size - 1
    lb = np.full(m, -1.0)
    ub = np.full(m, 1.0)
    row = 0
    for c in cones:
        L = c["dim"] * (c["dim"] + 1) // 2 if c["type"] == "psd" else c["dim"]
        if c["type"] == "nonnegative":
            lb[row:row + L] = 0.0
        row += L
    # A^T z = 0  -> build A^T in CSC = A in CSR
    Td, Ti, Tp = csc_to_csr(Adata, Aindices, Aindptr, (m, n))
    rl = np.zeros(n)
    ru = np.zeros(n)
    h, ms, z, _ = _highs_solve_lp(b.astype(np.float64), Td, Ti, Tp, m, n, rl, ru,
                                  lb, ub, None, deadline)
    if ms != core.HighsModelStatus.kOptimal:
        return None
    val = float(b @ z)
    if val < -1e-8:
        nz = float(np.max(np.abs(z)))
        if nz > 0:
            return z / nz
    return None


def _cert_lp_dual(Pdata, Pindices, Pindptr, q, Adata, Aindices, Aindptr, b, cones,
                  deadline):
    """min q'x s.t. Px = 0, Ax + s = 0, s >= 0, -1 <= x <= 1."""
    core = _highs_core()
    n = q.size
    m = b.size
    nv = n + m
    # variables: x (n), s (m)
    # constraints: P x = 0 (n), A x + s = 0 (m)
    # build combined CSC of size (n+m) x (n+m)
    # column j < n: P[:,j] in rows 0..n-1, A[:,j] in rows n..n+m-1
    # column n+i: identity in row n+i
    Pd, Pi, Pp = Pdata, Pindices, Pindptr
    Ad, Ai, Ap = Adata, Aindices, Aindptr
    pcol = np.repeat(np.arange(n), np.diff(Pp)) if Pd.size else np.zeros(0, int)
    acol = np.repeat(np.arange(n), np.diff(Ap)) if Ad.size else np.zeros(0, int)
    cols = []
    datas = []
    rows = []
    for j in range(n):
        cols.append(j)
    # Build in COO then convert
    coor = []
    cooc = []
    cood = []
    if Pd.size:
        coor.append(Pi)
        cooc.append(pcol)
        cood.append(Pd)
    if Ad.size:
        coor.append(Ai + n)
        cooc.append(acol)
        cood.append(Ad)
    coor.append(np.arange(n, n + m))
    cooc.append(np.arange(n, n + m))
    cood.append(np.ones(m))
    R = np.concatenate(coor)
    C = np.concatenate(cooc)
    V = np.concatenate(cood)
    order = np.lexsort((R, C))
    R, C, V = R[order], C[order], V[order]
    indptr = np.zeros(nv + 1, dtype=np.int64)
    np.bincount(C, minlength=nv)
    counts = np.bincount(C, minlength=nv)
    indptr[1:] = np.cumsum(counts)
    rl = np.concatenate([np.zeros(n), np.zeros(m)])
    ru = np.concatenate([np.zeros(n), np.zeros(m)])
    lb = np.full(nv, -1.0)
    ub = np.full(nv, 1.0)
    lb[n:] = 0.0
    cobj = np.concatenate([q, np.zeros(m)])
    h, ms, sol, _ = _highs_solve_lp(cobj, V, R, indptr, nv, nv, rl, ru, lb, ub,
                                    None, deadline)
    if ms != core.HighsModelStatus.kOptimal:
        return None, None
    x = sol[:n]
    s = sol[n:]
    val = float(q @ x)
    if val < -1e-8:
        nx = float(np.max(np.abs(x)))
        if nx > 0:
            return x / nx, s / nx
    return None, None


def read_problem(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["metadata_json"]))
        P = (np.asarray(d["P_data"], dtype=np.float64),
             np.asarray(d["P_indices"], dtype=np.int64),
             np.asarray(d["P_indptr"], dtype=np.int64),
             tuple(int(v) for v in d["P_shape"]))
        A = (np.asarray(d["A_data"], dtype=np.float64),
             np.asarray(d["A_indices"], dtype=np.int64),
             np.asarray(d["A_indptr"], dtype=np.int64),
             tuple(int(v) for v in d["A_shape"]))
        q = np.asarray(d["q"], dtype=np.float64)
        b = np.asarray(d["b"], dtype=np.float64)
    return meta, P, q, A, b


def write_result(path, status, x=None, s=None, z=None, objp=None, objd=None):
    meta = {"schema_version": 1, "status": status}
    if status == "solved":
        if objp is not None and np.isfinite(objp):
            meta["objective_primal"] = float(objp)
        if objd is not None and np.isfinite(objd):
            meta["objective_dual"] = float(objd)
    arrays = {"metadata_json": np.array(json.dumps(meta))}
    if x is not None:
        arrays["x"] = np.asarray(x, dtype=np.float64).ravel()
    if s is not None:
        arrays["s"] = np.asarray(s, dtype=np.float64).ravel()
    if z is not None:
        arrays["z"] = np.asarray(z, dtype=np.float64).ravel()
    np.savez(path, **arrays)


def main():
    args = sys.argv[1:]
    inp = out = None
    i = 0
    while i < len(args):
        if args[i] == "--input" and i + 1 < len(args):
            inp = args[i + 1]
            i += 2
        elif args[i] == "--output" and i + 1 < len(args):
            out = args[i + 1]
            i += 2
        else:
            i += 1
    if inp is None or out is None:
        print("usage: solver.py --input INPUT --output OUTPUT", file=sys.stderr)
        return 2
    meta, P, q, A, b = read_problem(inp)
    cones = meta["cones"]
    n = q.size
    deadline = START + 0.72
    status = "unresolved"
    x = s = z = None
    try:
        res = None
        linear = _is_linear_cones(cones)
        if linear:
            res = solve_highs(P[0], P[1], P[2], q, A[0], A[1], A[2], b, cones,
                              min(deadline, time.perf_counter() + 0.35))
            if res is not None:
                st0, x0, s0, z0 = res
                if verify_result(P[0], P[1], P[2], q, A[0], A[1], A[2], b, cones,
                                 st0, x0, s0, z0):
                    status, x, s, z = st0, x0, s0, z0
                res = None if status == "unresolved" else res
        if status == "unresolved":
            if linear:
                order = (solve_conic, solve_conic_scaled)
            else:
                order = (solve_conic, solve_conic_scaled, solve_barrier)
            for fn in order:
                if time.perf_counter() > deadline - 0.02:
                    break
                try:
                    st2, x2, s2, z2, it2 = fn(P[0], P[1], P[2], q, A[0], A[1], A[2],
                                              b, cones, deadline, verbose=False)
                except Exception:
                    continue
                if st2 != "unresolved" and verify_result(
                        P[0], P[1], P[2], q, A[0], A[1], A[2], b, cones,
                        st2, x2, s2, z2):
                    status, x, s, z = st2, x2, s2, z2
                    break
    except Exception as exc:  # safety net
        print("solver error:", repr(exc), file=sys.stderr)
        status = "unresolved"
    if status == "solved" and x is not None:
        write_result(out, status, x, s, z)
    elif status == "primal_infeasible" and z is not None:
        write_result(out, status, z=z)
    elif status == "dual_infeasible" and x is not None:
        write_result(out, status, x=x, s=s)
    else:
        write_result(out, "unresolved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
