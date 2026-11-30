#!/usr/bin/env python3
"""Primal-dual interior point conic solver.

    min 0.5 x'Px + q'x + c0   s.t.  Ax + s = b,  s in K
"""

import json
import math
import sys
import time

import numpy as np

TOL = 1e-8
_ACC = 9.9e-9
_OK = 4.9e-9


def infnorm(v):
    return float(np.max(np.abs(v), initial=0.0))


# ------------------------------------------------------------------ sparse


class CSC:
    __slots__ = ("data", "indices", "indptr", "shape", "col", "cnt")

    def __init__(self, data, indices, indptr, shape):
        self.data = np.ascontiguousarray(data, dtype=np.float64)
        self.indices = np.ascontiguousarray(indices, dtype=np.intp)
        self.indptr = np.ascontiguousarray(indptr, dtype=np.intp)
        self.shape = (int(shape[0]), int(shape[1]))
        self.cnt = np.diff(self.indptr)
        if self.data.size:
            self.col = np.repeat(np.arange(self.shape[1], dtype=np.intp), self.cnt)
        else:
            self.col = np.zeros(0, dtype=np.intp)

    def matvec(self, x):
        if self.data.size == 0:
            return np.zeros(self.shape[0])
        return np.bincount(self.indices, weights=self.data * x[self.col],
                           minlength=self.shape[0])

    def rmatvec(self, y):
        if self.data.size == 0:
            return np.zeros(self.shape[1])
        return np.bincount(self.col, weights=self.data * y[self.indices],
                           minlength=self.shape[1])

    def column(self, j, m):
        """column j as a dense length-m vector (helper for tiny problems)."""
        v = np.zeros(m)
        sl = slice(self.indptr[j], self.indptr[j + 1])
        v[self.indices[sl]] += self.data[sl]
        return v


def csr_rows(A):
    """Rows of A: (col index, value, row pointer)."""
    if A.data.size == 0:
        return (np.zeros(0, np.intp), np.zeros(0), np.zeros(A.shape[0] + 1, np.intp))
    order = np.argsort(A.indices, kind="stable")
    cols = A.col[order]
    vals = A.data[order]
    cnt = np.bincount(A.indices, minlength=A.shape[0])
    ptr = np.zeros(A.shape[0] + 1, dtype=np.intp)
    np.cumsum(cnt, out=ptr[1:])
    return cols, vals, ptr


def pairs_gram(cols, vals, ptr, weight, n, cap=8_000_000):
    """Dense G = sum_t w_t v_t v_t' over sparse vectors (CSR layout)."""
    cnt = np.diff(ptr)
    tot = cnt.astype(np.int64) * cnt
    total = int(tot.sum())
    if total == 0:
        return np.zeros((n, n))
    if total > cap:
        G = np.zeros((n, n))
        i, nv = 0, len(cnt)
        while i < nv:
            j, acc = i, 0
            while j < nv and (acc == 0 or acc + int(tot[j]) <= cap):
                acc += int(tot[j])
                j += 1
            G += pairs_gram(cols[ptr[i]:ptr[j]], vals[ptr[i]:ptr[j]],
                            ptr[:j - i + 1] - ptr[i],
                            None if weight is None else weight[i:j], n, cap)
            i = j
        return G
    if weight is not None:
        vals = vals * np.repeat(np.sqrt(np.abs(weight)), cnt)
    starts = np.zeros(tot.size + 1, dtype=np.int64)
    np.cumsum(tot, out=starts[1:])
    base = np.arange(total, dtype=np.int64) - np.repeat(starts[:-1], tot)
    k = np.repeat(cnt, tot)
    ai = base // k
    bi = base - ai * k
    rs = np.repeat(ptr[:-1], tot)
    li = rs + ai
    ri = rs + bi
    w = vals[li] * vals[ri]
    flat = cols[li].astype(np.int64) * n + cols[ri]
    return np.bincount(flat, weights=w, minlength=n * n).reshape(n, n)


def row_gram(A, rowweight, n):
    """sum_i rowweight_i a_i a_i' over rows of A (signed weights ok)."""
    cols, vals, ptr = csr_rows(A)
    cnt = np.diff(ptr)
    G = np.zeros((n, n))
    for sgn in (1.0, -1.0):
        w = np.where(np.sign(rowweight) == sgn, np.abs(rowweight), 0.0)
        keep = np.nonzero(w != 0.0)[0]
        if keep.size == 0:
            continue
        sel = np.zeros(cnt.size, bool)
        sel[keep] = True
        msk = np.repeat(sel, cnt)
        c = cols[msk]
        v = vals[msk] * np.repeat(np.sqrt(w[keep]), cnt[keep])
        p = np.zeros(keep.size + 1, np.intp)
        np.cumsum(cnt[keep], out=p[1:])
        G += sgn * pairs_gram(c, v, p, None, n)
    return G


def block_rmatvecs(A, idx, vals):
    """y_t = A' v_t for vectors v_t supported on rows idx[t] with vals[t].

    Returns (cols, vals, ptr): the sparse rows of Y (one per t), so that
    Y Y' = sum_t y_t y_t'.  Single O(nnz) pass over A.
    """
    nb, dm = idx.shape
    if nb == 0 or A.data.size == 0:
        return (np.zeros(0, np.intp), np.zeros(0), np.zeros(1, np.intp))
    blk = -np.ones(A.shape[0], np.intp)
    off = np.zeros(A.shape[0], np.intp)
    for t in range(nb):
        blk[idx[t]] = t
        off[idx[t]] = np.arange(dm)
    bi = blk[A.indices]
    hit = bi >= 0
    if not np.any(hit):
        return (np.zeros(0, np.intp), np.zeros(0), np.zeros(1, np.intp))
    rows = A.indices[hit]
    cols = A.col[hit]
    dat = A.data[hit]
    boff = off[rows]
    bt = bi[hit]
    v = vals[bt, boff]
    w = dat * v
    key = cols.astype(np.int64) * nb + bt
    uk, inv = np.unique(key, return_inverse=True)
    yv = np.bincount(inv, weights=w, minlength=uk.size)
    j = (uk // nb).astype(np.intp)
    t = (uk % nb).astype(np.intp)
    order = np.argsort(t, kind="stable")
    j = j[order]
    yv = yv[order]
    cnt = np.bincount(t, minlength=nb)
    ptr = np.zeros(nb + 1, np.intp)
    np.cumsum(cnt, out=ptr[1:])
    return (j, yv, ptr)


def rank1_gram_blocks(A, idx, vals, n):
    cols, yv, ptr = block_rmatvecs(A, idx, vals)
    return pairs_gram(cols, yv, ptr, None, n)


def rank1_gram(A, vecs, coefs, n):
    """sum_t coef_t (A' v_t)(A' v_t)' for block-supported v_t."""
    G = np.zeros((n, n))
    for v, cf in zip(vecs, coefs):
        if cf == 0.0:
            continue
        y = A.rmatvec(v)
        nz = np.nonzero(y)[0]
        if nz.size == 0:
            continue
        G[np.ix_(nz, nz)] += cf * np.outer(y[nz], y[nz])
    return G


# --------------------------------------------------------------------- I/O


class Problem:
    def __init__(self, P, q, A, b, cones, offset=0.0, name=""):
        self.P, self.q, self.A, self.b = P, q, A, b
        self.cones = cones
        self.offset = offset
        self.name = name
        self.n = q.size
        self.m = b.size


def load_problem(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["metadata_json"]))
        q = np.ascontiguousarray(d["q"], dtype=np.float64).reshape(-1)
        b = np.ascontiguousarray(d["b"], dtype=np.float64).reshape(-1)
        P = CSC(d["P_data"], d["P_indices"], d["P_indptr"], d["P_shape"])
        A = CSC(d["A_data"], d["A_indices"], d["A_indptr"], d["A_shape"])
    cones = [(c["type"], int(c["dim"])) for c in meta["cones"]]
    return Problem(P, q, A, b, cones,
                   float(meta.get("objective_offset", 0.0) or 0.0),
                   meta.get("name", ""))


def _triu_cc(d):
    """(row, col, scale) of the svec layout, column by column."""
    rows = np.concatenate([np.full(j + 1, j, np.intp) for j in range(d)])
    cols = np.concatenate([np.arange(j + 1, dtype=np.intp) for j in range(d)])
    scale = np.full(rows.size, 0.7071067811865476)
    p = 0
    for j in range(d):
        scale[p + j] = 1.0
        p += j + 1
    return rows, cols, scale


def smat(v, d):
    M = np.zeros((d, d))
    p = 0
    for j in range(d):
        col = v[p:p + j + 1].copy()
        col[:-1] /= 1.4142135623730951
        M[:j + 1, j] = col
        M[j, :j + 1] = col
        p += j + 1
    return M


def svec(M, d):
    v = np.empty(d * (d + 1) // 2)
    p = 0
    for j in range(d):
        if j:
            v[p:p + j] = M[:j, j] * 1.4142135623730951
        v[p + j] = M[j, j]
        p += j + 1
    return v


# ------------------------------------------------------------------- cones

def psd_min_eig(v, d):
    try:
        w = np.linalg.eigvalsh(smat(v, d))
        return float(w[0]) if w.size else 0.0
    except np.linalg.LinAlgError:
        return -1.0


def exp_defect(blk):
    t = np.maximum(1.0, np.abs(blk).max(1))
    u = blk[:, 0] / t
    v = blk[:, 1] / t
    w = blk[:, 2] / t
    bnd = np.maximum(np.abs(v), np.maximum(np.maximum(u, 0.0), np.maximum(-w, 0.0)))
    pos = (v > 0) & (w > 0)
    lv = np.log(np.where(pos, v, 1.0))
    lw = np.log(np.where(pos, w, 1.0))
    alt = np.maximum(0.0, u - v * (lw - lv))
    return np.where(pos, np.minimum(alt, bnd), bnd)


def exp_defect_dual(blk):
    t = np.maximum(1.0, np.abs(blk).max(1))
    tr = np.stack([-blk[:, 1] / t, -blk[:, 0] / t, math.e * blk[:, 2] / t], 1)
    return exp_defect(tr)


def exp_grad_hess(z):
    z1, z2, z3 = z[:, 0], z[:, 1], z[:, 2]
    a = -z1
    c = z3
    L = np.log(c / a)
    t = a * (1.0 + L) + z2
    g = np.empty_like(z)
    g[:, 0] = L / t
    g[:, 1] = -1.0 / t
    g[:, 2] = -1.0 / c - a / (c * t)
    H = np.empty((z.shape[0], 3, 3))
    H[:, 0, 0] = 1.0 / (a * t) + L * L / (t * t)
    H[:, 0, 1] = H[:, 1, 0] = -L / (t * t)
    H[:, 0, 2] = H[:, 2, 0] = 1.0 / (c * t) - a * L / (c * t * t)
    H[:, 1, 1] = 1.0 / (t * t)
    H[:, 1, 2] = H[:, 2, 1] = a / (c * t * t)
    H[:, 2, 2] = 1.0 / (c * c) + a / (c * c * t) + a * a / (c * c * t * t)
    return g, H


class ConeSet:
    def __init__(self, cones, m):
        self.m = m
        zero, nneg, soc, psd, exp = [], [], [], [], []
        pos = 0
        for kind, dim in cones:
            if kind == "zero":
                zero.extend(range(pos, pos + dim))
                w = dim
            elif kind == "nonnegative":
                nneg.extend(range(pos, pos + dim))
                w = dim
            elif kind == "soc":
                soc.append((pos, dim))
                w = dim
            elif kind == "psd":
                psd.append((pos, dim))
                w = dim * (dim + 1) // 2
            else:
                exp.append(pos)
                w = 3
            pos += w
        if pos != m:
            raise ValueError("cone blocks do not cover rows")
        self.zero = np.array(zero, np.intp)
        self.nneg = np.array(nneg, np.intp)
        self.soc = soc
        self.psd = psd
        if exp:
            st = np.array(exp, np.intp)
            self.exp = st[:, None] + np.arange(3, dtype=np.intp)
        else:
            self.exp = np.zeros((0, 3), np.intp)
        groups = {}
        for st, dm in soc:
            groups.setdefault(dm, []).append(st)
        self.soc_groups = [(dm, np.array(sts, np.intp)) for dm, sts in groups.items()]
        self.nu = self.nneg.size + 2 * len(soc) + sum(d for _, d in psd) + 2 * len(exp)

    def unit(self, dual):
        v = np.zeros(self.m)
        v[self.nneg] = 1.0
        for st, dm in self.soc:
            v[st] = 1.0
        for st, d in self.psd:
            for j in range(d):
                v[st + j * (j + 1) // 2 + j] = 1.0
        if self.exp.shape[0]:
            v[self.exp] = (-1.0, 0.0, 1.0) if dual else (-1.0, 1.0, 1.0)
        return v

    def defect(self, v, dual):
        worst = 0.0
        if self.nneg.size:
            worst = max(worst, -float(np.min(v[self.nneg])))
        for dm, sts in self.soc_groups:
            blk = v[sts[:, None] + np.arange(dm)[None, :]]
            sc = np.maximum(1.0, np.abs(blk).max(1))
            nr = np.sqrt(np.sum(blk[:, 1:] ** 2, 1))
            worst = max(worst, float(np.max((nr - blk[:, 0]) / sc, initial=0.0)))
        for st, d in self.psd:
            w = d * (d + 1) // 2
            u = v[st:st + w]
            worst = max(worst, -psd_min_eig(u / max(1.0, infnorm(u)), d))
        if self.exp.shape[0]:
            e = exp_defect_dual(v[self.exp]) if dual else exp_defect(v[self.exp])
            worst = max(worst, float(np.max(e, initial=0.0)))
        return worst

    def maxstep(self, v, dv, dual, tau=0.97):
        alpha = 1.0
        if self.nneg.size:
            idx = self.nneg
            neg = dv[idx] < 0
            if np.any(neg):
                alpha = min(alpha, tau * float(np.min(-v[idx][neg] / dv[idx][neg])))
        for dm, sts in self.soc_groups:
            idx = sts[:, None] + np.arange(dm)[None, :]
            S = v[idx]
            DS = dv[idx]
            Aq = DS[:, 0] ** 2 - np.sum(DS[:, 1:] ** 2, 1)
            Bq = S[:, 0] * DS[:, 0] - np.sum(S[:, 1:] * DS[:, 1:], 1)
            Cq = S[:, 0] ** 2 - np.sum(S[:, 1:] ** 2, 1)
            for A_, B_, C_ in zip(Aq, Bq, Cq):
                if C_ <= 0:
                    continue
                if A_ > 1e-300:
                    if B_ < 0:
                        disc = B_ * B_ - A_ * C_
                        if disc >= 0:
                            r = (-B_ - math.sqrt(disc)) / A_
                            if r > 0:
                                alpha = min(alpha, tau * r)
                elif A_ < -1e-300:
                    disc = B_ * B_ - A_ * C_
                    r = (-B_ - math.sqrt(disc)) / A_
                    if r > 0:
                        alpha = min(alpha, tau * r)
                elif B_ < -1e-300:
                    r = -C_ / (2.0 * B_)
                    if r > 0:
                        alpha = min(alpha, tau * r)
        for st, d in self.psd:
            w = d * (d + 1) // 2
            alpha = min(alpha, tau * _psd_step(v[st:st + w], dv[st:st + w], d))
        if self.exp.shape[0]:
            alpha = min(alpha, tau * _exp_step(v[self.exp], dv[self.exp], dual))
        return max(alpha, 0.0)

    def interior(self, v, dual):
        ok = True
        if self.nneg.size:
            ok &= bool(np.all(v[self.nneg] > 0))
        for dm, sts in self.soc_groups:
            blk = v[sts[:, None] + np.arange(dm)[None, :]]
            ok &= bool(np.all(blk[:, 0] > np.sqrt(np.sum(blk[:, 1:] ** 2, 1))))
        for st, d in self.psd:
            w = d * (d + 1) // 2
            ok &= psd_min_eig(v[st:st + w], d) > 0
        if self.exp.shape[0]:
            e = v[self.exp]
            if dual:
                z1, z2, z3 = e[:, 0], e[:, 1], e[:, 2]
                with np.errstate(over="ignore", invalid="ignore"):
                    ex = np.exp(np.minimum(z2 / np.where(z1 < 0, z1, -1e-300), 700.0))
                ok &= bool(np.all((z1 < 0) & (math.e * z3 + z1 * ex > 0)))
            else:
                u, vv, w = e[:, 0], e[:, 1], e[:, 2]
                with np.errstate(invalid="ignore", divide="ignore"):
                    lg = np.log(np.where((vv > 0) & (w > 0), w / np.where(vv > 0, vv, 1.0), -1.0))
                ok &= bool(np.all((vv > 0) & (w > 0) & (u < vv * lg)))
        return ok


def _Jflip(v):
    r = v.copy()
    r[..., 1:] *= -1.0
    return r


def _psd_step(v, dv, d):
    try:
        M = smat(v, d)
        D = smat(dv, d)
        if np.linalg.eigvalsh(D)[0] >= 0:
            return 1e9
        w, V = np.linalg.eigh(M)
        if w[0] <= 0:
            return 0.0
        R = V @ ((V.T @ D @ V) / np.sqrt(np.outer(w, w))) @ V.T
        mu = np.linalg.eigvalsh(R)[0]
    except np.linalg.LinAlgError:
        return 0.0
    return 1e9 if mu >= 0 else -1.0 / mu


def _exp_step(v, dv, dual):
    if v.shape[0] == 0:
        return 1e9

    if dual:
        a0 = -v[:, 0]
        c0 = v[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            t_old = a0 * (1.0 + np.log(np.where((a0 > 0) & (c0 > 0), c0 / np.where(a0 > 0, a0, 1.0), 1.0))) + v[:, 1]
        t_old = np.where(np.isfinite(t_old) & (t_old > 0), t_old, np.inf)
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            m_old = v[:, 1] * np.log(np.where((v[:, 1] > 0) & (v[:, 2] > 0),
                                              v[:, 2] / np.where(v[:, 1] > 0, v[:, 1], 1.0), -1.0)) - v[:, 0]
        m_old = np.where(np.isfinite(m_old) & (m_old > 0), m_old, np.inf)
    keep = 0.05

    def okfun(a):
        t = v + a[:, None] * dv
        if dual:
            z1, z2, z3 = t[:, 0], t[:, 1], t[:, 2]
            a_ = -z1
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                r = np.where(z1 < 0, z2 / np.where(z1 < 0, z1, -1e-300), 1e9)
                ex = np.exp(np.minimum(r, 700.0))
                tn = a_ * (1.0 + np.log(np.where((a_ > 0) & (z3 > 0),
                                                  z3 / np.where(a_ > 0, a_, 1.0), 1.0))) + z2
            return (z1 < 0) & (math.e * z3 + z1 * ex > 0) & (tn >= keep * t_old)
        u, vv, w = t[:, 0], t[:, 1], t[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            lg = np.log(np.where((vv > 0) & (w > 0), w / np.where(vv > 0, vv, 1.0), -1.0))
            mn = vv * lg - u
        return (vv > 0) & (w > 0) & (u < vv * lg) & (mn >= keep * m_old)

    ones = np.ones(v.shape[0])
    zeros = np.zeros(v.shape[0])
    if np.all(okfun(ones)):
        return 1.0
    lo = zeros.copy()
    hi = ones.copy()
    if not np.all(okfun(zeros)):
        return 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        g = okfun(mid)
        lo = np.where(g, mid, lo)
        hi = np.where(g, hi, mid)
    return float(np.min(lo))


# ----------------------------------------------------------------- scaling


class Scaling:
    def __init__(self, cones, s, z, delta):
        C = cones
        self.C = C
        self.delta = delta
        self.m = s.size
        self.has_neg = C.nneg.size > 0
        if self.has_neg:
            self.neg_idx = C.nneg
            self.neg_d = s[C.nneg] / z[C.nneg]
            self.neg_g = -1.0 / z[C.nneg]
        self.soc = []
        for dm, sts in C.soc_groups:
            idx = sts[:, None] + np.arange(dm)[None, :]
            S = s[idx]
            Z = z[idx]
            JS = S[:, 0] ** 2 - np.sum(S[:, 1:] ** 2, 1)
            JZ = Z[:, 0] ** 2 - np.sum(Z[:, 1:] ** 2, 1)
            JS = np.maximum(JS, 1e-300)
            JZ = np.maximum(JZ, 1e-300)
            gam = np.sqrt(JZ / JS)
            Jz = Z.copy()
            Jz[:, 1:] *= -1.0
            Js = S.copy()
            Js[:, 1:] *= -1.0
            w = (Z + gam[:, None] * Js) / np.sqrt(
                2.0 * (np.sum(S * Z, 1) + gam * JS))[:, None]
            wJw = w[:, 0] ** 2 - np.sum(w[:, 1:] ** 2, 1)
            wJw = np.maximum(wJw, 1e-14 * np.abs(w[:, 0]) ** 2 + 1e-300)
            u = w.copy()
            u[:, 1:] *= -1.0
            u /= wJw[:, None]                     # u = w^{-1} (Jordan)
            # wh = w^{1/2} (spectral)
            n2 = np.sqrt(np.sum(w[:, 1:] ** 2, 1))
            lp = w[:, 0] + n2
            lm = np.maximum(w[:, 0] - n2, 1e-300)
            sp = np.sqrt(lp)
            sm = np.sqrt(lm)
            wh = np.empty_like(w)
            wh[:, 0] = 0.5 * (sp + sm)
            safe = n2 > 0
            scale = np.where(safe, 0.5 * (sp - sm) / np.where(safe, n2, 1.0), 0.0)
            wh[:, 1:] = w[:, 1:] * scale[:, None]
            whJ = wh[:, 0] ** 2 - np.sum(wh[:, 1:] ** 2, 1)
            whJ = np.maximum(whJ, 1e-14 * np.abs(wh[:, 0]) ** 2 + 1e-300)
            wm = wh.copy()
            wm[:, 1:] *= -1.0
            wm /= whJ[:, None]                    # wm = w^{-1/2}
            # lambda = P(w^{1/2}) s,  lambda^{-1}
            whs = np.sum(wh * S, 1)
            lam = 2.0 * wh * whs[:, None] - (whJ[:, None] * Js)
            lamJ = lam[:, 0] ** 2 - np.sum(lam[:, 1:] ** 2, 1)
            lamJ = np.maximum(lamJ, 1e-14 * np.abs(lam[:, 0]) ** 2 + 1e-300)
            lam_inv = lam.copy()
            lam_inv[:, 1:] *= -1.0
            lam_inv /= lamJ[:, None]
            lam_inv = np.where(np.isfinite(lam_inv), lam_inv, 0.0)
            # Sherman-Morrison data for (D+delta)^{-1},  D = P(u)
            uJ = u[:, 0] ** 2 - np.sum(u[:, 1:] ** 2, 1)
            dd = np.empty_like(u)
            dd[:, 0] = delta - uJ
            dd[:, 1:] = (delta + uJ)[:, None]
            wv = u / dd
            den = 1.0 + 2.0 * np.sum(u * wv, 1)
            self.soc.append(dict(idx=idx, u=u, dd=dd, w=w, wv=wv, den=den,
                                 wh=wh, wm=wm, Js=Js, Jz=Jz, lam=lam,
                                 lam_inv=lam_inv, dim=dm))
        self.psd = []
        for st, d in C.psd:
            w = d * (d + 1) // 2
            sv = s[st:st + w]
            zv = z[st:st + w]
            S = smat(sv, d)
            Z = smat(zv, d)
            Ls, Vs = np.linalg.eigh(S)
            Ls = np.maximum(Ls, max(1e-300, 1e-13 * float(Ls.max(initial=0.0))))
            Sh = (Vs * np.sqrt(Ls)) @ Vs.T
            Sm = (Vs / np.sqrt(Ls)) @ Vs.T
            M = Sh @ Z @ Sh
            Lm, Vm = np.linalg.eigh(M)
            Lm = np.maximum(Lm, max(1e-300, 1e-13 * float(Lm.max(initial=0.0))))
            nt = Sm @ ((Vm * np.sqrt(Lm)) @ Vm.T) @ Sm
            Th, Uw = np.linalg.eigh(nt)
            Th = np.maximum(Th, max(1e-300, 1e-14 * float(Th.max(initial=0.0))))
            wh = (Uw * np.sqrt(Th)) @ Uw.T
            wm = (Uw / np.sqrt(Th)) @ Uw.T
            lamM = wh @ S @ wh
            Sinv = (Vs / Ls) @ Vs.T
            self.psd.append(dict(st=st, d=d, w=w, s=sv, Th=Th, Uw=Uw, wh=wh,
                                 wm=wm, lam=lamM, lam_inv=wm @ Sinv @ wm))
        self.exp = None
        if C.exp.shape[0]:
            E = z[C.exp]
            g, H = exp_grad_hess(E)
            mu_c = np.sum(s[C.exp] * E, 1) / 2.0
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                Hi = np.linalg.inv(H * mu_c[:, None, None] + delta * np.eye(3))
            Hi = np.where(np.isfinite(Hi), Hi, 0.0)
            Hi = 0.5 * (Hi + np.transpose(Hi, (0, 2, 1)))
            self.exp = dict(idx=C.exp, g=g, H=H, mu_c=mu_c, Hi=Hi)

    def dinv(self, v):
        out = v.copy()
        if self.has_neg:
            out[self.neg_idx] = v[self.neg_idx] / (self.neg_d + self.delta)
        for b in self.soc:
            blk = v[b["idx"]]
            t1 = blk / b["dd"]
            t2 = np.sum(blk * b["wv"], 1) / b["den"]
            out[b["idx"]] = t1 - 2.0 * t2[:, None] * b["wv"]
        for b in self.psd:
            M = smat(v[b["st"]:b["st"] + b["w"]], b["d"])
            R = b["Uw"].T @ M @ b["Uw"]
            ww = 1.0 / np.outer(b["Th"], b["Th"]) + self.delta
            out[b["st"]:b["st"] + b["w"]] = svec(b["Uw"] @ (R / ww) @ b["Uw"].T, b["d"])
        if self.exp is not None:
            out[self.exp["idx"]] = np.einsum("nij,nj->ni", self.exp["Hi"],
                                             v[self.exp["idx"]])
        return out

    def dgrad(self):
        out = np.zeros(self.m)
        if self.has_neg:
            out[self.neg_idx] = self.neg_g
        for b in self.soc:
            out[b["idx"]] = 0.0
        for b in self.psd:
            out[b["st"]:b["st"] + b["w"]] = 0.0
        if self.exp is not None:
            out[self.exp["idx"]] = self.exp["g"]
        return out

    def cone_rhs(self, s, mu_eff, dsa=None, dza=None, second=True):
        out = np.zeros(self.m)
        if self.has_neg:
            me = np.full(self.neg_idx.size, mu_eff)
            if dsa is not None:
                me = me - dsa[self.neg_idx] * dza[self.neg_idx]
            out[self.neg_idx] = -s[self.neg_idx] - me * self.neg_g
        for b in self.soc:
            me = mu_eff
            if dsa is not None and second:
                me -= float(np.sum(dsa[b["idx"]] * dza[b["idx"]])) / 2.0
            me = max(me, 0.0)
            rc = me * b["lam_inv"] - b["lam"]
            wm = b["wm"]
            wmr = np.sum(wm * rc, 1)
            wmJ = wm[:, 0] ** 2 - np.sum(wm[:, 1:] ** 2, 1)
            out[b["idx"]] = 2.0 * wm * wmr[:, None] - (wmJ[:, None] * _Jflip(rc))
        for b in self.psd:
            me = mu_eff
            if dsa is not None and second:
                me -= float(dsa[b["st"]:b["st"] + b["w"]] @
                            dza[b["st"]:b["st"] + b["w"]]) / b["d"]
            me = max(me, 0.0)
            R = me * b["lam_inv"] - b["lam"]
            out[b["st"]:b["st"] + b["w"]] = svec(b["wm"] @ R @ b["wm"], b["d"])
        if self.exp is not None:
            e = self.exp
            me = np.full(e["idx"].shape[0], mu_eff)
            if dsa is not None and second:
                me = me - np.sum(dsa[e["idx"]] * dza[e["idx"]], 1) / 2.0
            me = np.maximum(me, 0.0)
            out[e["idx"]] = -s[e["idx"]] - me[:, None] * e["g"]
        return out

    def gram(self, A, n):
        G = np.zeros((n, n))
        wt = np.zeros(self.m)
        if self.has_neg:
            wt[self.neg_idx] = 1.0 / (self.neg_d + self.delta)
        for b in self.soc:
            wt[b["idx"].reshape(-1)] = (1.0 / b["dd"]).reshape(-1)
        if np.any(wt != 0.0):
            G += row_gram(A, wt, n)
        for b in self.soc:
            # (D+delta)^{-1} = diag(1/dd) - 2/den * wv wv'  with wv = u/dd
            coef = -2.0 / b["den"]
            wv = b["wv"]
            for sgn in (1.0, -1.0):
                sel = np.sign(coef) == sgn
                if not np.any(sel):
                    continue
                sc = np.sqrt(np.abs(coef[sel]))[:, None]
                G += sgn * rank1_gram_blocks(A, b["idx"][sel], wv[sel] * sc, n)
        if self.exp is not None:
            e = self.exp
            Hi = e["Hi"]
            Lt = np.empty_like(Hi)
            ok = np.ones(Hi.shape[0], bool)
            for t in range(Hi.shape[0]):
                try:
                    Lt[t] = np.linalg.cholesky(Hi[t])
                except np.linalg.LinAlgError:
                    ok[t] = False
                    Lt[t] = np.eye(3)
            for k in range(3):
                G += rank1_gram_blocks(A, e["idx"][ok], Lt[ok][:, :, k], n)
        for b in self.psd:
            st, d, w = b["st"], b["d"], b["w"]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                ww = 1.0 / np.outer(b["Th"], b["Th"]) + self.delta
            ww = np.where(np.isfinite(ww) & (ww > 0), ww, np.inf)
            sw = 1.0 / np.sqrt(ww)
            V = b["Uw"]
            if A.data.size:
                sel = (A.indices >= st) & (A.indices < st + w)
                acols = np.unique(A.col[sel])
            else:
                acols = np.zeros(0, np.intp)
            nc = acols.size
            if nc == 0:
                continue
            F = np.zeros((nc, d * d))
            pos = {int(j): i for i, j in enumerate(acols)}
            for j in acols:
                av = np.zeros(w)
                sl = slice(A.indptr[j], A.indptr[j + 1])
                rows = A.indices[sl]
                hit = (rows >= st) & (rows < st + w)
                av[rows[hit] - st] = A.data[sl][hit]
                M = smat(av, d)
                F[pos[int(j)]] = ((V.T @ M @ V) * sw).reshape(-1)
            G[np.ix_(acols, acols)] += F @ F.T
        return G


# ------------------------------------------------------------------ solver


class Result:
    def __init__(self):
        self.status = "unresolved"
        self.x = None
        self.s = None
        self.z = None
        self.obj = None


def build_kkt_csc(P, A, sc, dp, dd, n, m):
    """Augmented KKT  [[P+dp I, A'],[A, -(D+dd I)]] as scipy csc (or None)."""
    import scipy.sparse as sp
    diag = np.zeros(m)
    off_r, off_c, off_v = [], [], []
    if sc.has_neg:
        diag[sc.neg_idx] = sc.neg_d
    for b in sc.soc:
        idx = b["idx"]
        for t in range(idx.shape[0]):
            v = b["u"][t]
            vJv = v[0] ** 2 - np.sum(v[1:] ** 2)
            dm = idx.shape[1]
            diag[idx[t, 0]] += 2.0 * v[0] ** 2 - vJv
            for i in range(1, dm):
                diag[idx[t, i]] += 2.0 * v[i] ** 2 + vJv
                off_r.append(idx[t, i]); off_c.append(idx[t, 0]); off_v.append(2.0 * v[i] * v[0])
            for i in range(1, dm):
                for j in range(i + 1, dm):
                    off_r.append(idx[t, i]); off_c.append(idx[t, j])
                    off_v.append(2.0 * v[i] * v[j])
    if sc.exp is not None:
        e = sc.exp
        for t in range(e["idx"].shape[0]):
            idx = e["idx"][t]
            Dm = e["H"][t] * e["mu_c"][t]
            for i in range(3):
                diag[idx[i]] += Dm[i, i]
                for j in range(i + 1, 3):
                    off_r.append(idx[i]); off_c.append(idx[j]); off_v.append(Dm[i, j])
    if sc.psd:
        return None
    if off_r:
        Dm = sp.csc_matrix((np.array(off_v), (np.array(off_r, np.intp),
                                              np.array(off_c, np.intp))), shape=(m, m))
        Dm = Dm + Dm.T
    else:
        Dm = sp.csc_matrix((m, m))
    Dm = Dm + sp.diags(diag)
    Pm = sp.csc_matrix((P.data, P.indices, P.indptr), shape=P.shape) if P.data.size \
        else sp.csc_matrix((n, n))
    Am = sp.csc_matrix((A.data, A.indices, A.indptr), shape=A.shape)
    K = sp.bmat([[Pm + dp * sp.eye(n, format="csc"), Am.T],
                 [Am, -(Dm + dd * sp.eye(m, format="csc"))]], format="csc")
    return K


def dense_of(P, n):
    G = np.bincount(P.indices.astype(np.int64) * n + P.col, weights=P.data,
                    minlength=n * n)
    return G.reshape(n, n)


def _quad_root(c0, c1, c2):
    """smallest positive root of c0 + c1 a + c2 a^2 = 0."""
    if abs(c2) < 1e-300:
        if abs(c1) < 1e-300:
            return None
        r = -c0 / c1
        return r if r > 0 else None
    disc = c1 * c1 - 4.0 * c2 * c0
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    r1 = (-c1 - sq) / (2 * c2)
    r2 = (-c1 + sq) / (2 * c2)
    cands = [r for r in (r1, r2) if r > 0]
    return min(cands) if cands else None


def solve(prob, maxiter=80, tol=1e-9, verbose=False, deadline=None, regs=None,
          sigma_floor=1e-8, res_floor=False, gap_guard=False, guard_k=1.0,
          loose=False, sparse=None, center_retry=True, init_scale=0):
    global _ACC, _OK
    if loose:
        _ACC = 1e-6
        _OK = 1e-5
    else:
        _ACC = 9.9e-9
        _OK = 4.9e-9
    n, m = prob.n, prob.m
    A, P, q, b = prob.A, prob.P, prob.q, prob.b
    cones = ConeSet(prob.cones, m)
    res = Result()
    if cones.nu == 0 and cones.zero.size == 0:
        pass
    cone_rows = np.ones(m, bool)
    cone_rows[cones.zero] = False
    zrows = cones.zero
    mz = zrows.size
    Pd = dense_of(P, n) if P.data.size else np.zeros((n, n))
    if sparse is None:
        sparse = (n + cones.zero.size > 1200) and not cones.psd
    lu = None
    splu = None
    if sparse:
        import scipy.sparse.linalg as _spl
        splu = _spl.splu
    scale = max(1.0, infnorm(A.data), infnorm(P.data), infnorm(q), infnorm(b))
    delta = 1e-11 * scale if regs is None else regs[0]
    dp = 1e-11 * scale if regs is None else regs[1]

    x = np.zeros(n)
    s = cones.unit(False)
    z = cones.unit(True)
    if init_scale == 0:
        k0 = max(1.0, infnorm(b), infnorm(q))
    elif init_scale == 1:
        k0 = max(1.0, infnorm(b) ** 0.5, infnorm(q) ** 0.5)
    else:
        k0 = 1.0
    s = s * k0
    z = z * k0

    best = None
    reason = "iter"
    mu0 = float(s @ z) / cones.nu if cones.nu else 0.0
    rp0 = rd0 = 0.0
    _r = A.matvec(x) + s - b
    _d = P.matvec(x) + q + A.rmatvec(z)
    _m = _metrics(prob, cones, x, s, z, _r, _d)
    rp0, rd0 = _m["rp"], _m["rd"]
    zkeep = np.zeros(mz, bool)
    Az = np.zeros((mz, n))
    if mz and A.data.size:
        zmap = -np.ones(m, np.intp)
        zmap[zrows] = np.arange(mz)
        zi = zmap[A.indices]
        hit = zi >= 0
        Az = np.bincount(zi[hit].astype(np.int64) * n + A.col[hit],
                         weights=A.data[hit], minlength=mz * n).reshape(mz, n)
        zkeep = np.any(Az != 0.0, axis=1)
    zpos = np.nonzero(zkeep)[0]
    mz2 = zpos.size

    for it in range(maxiter):
        r_p = A.matvec(x) + s - b
        r_d = P.matvec(x) + q + A.rmatvec(z)
        gap = float(s @ z)
        mu = gap / cones.nu if cones.nu else 0.0
        met = _metrics(prob, cones, x, s, z, r_p, r_d)
        if met["ok"]:
            res.status = "solved"
            res.x, res.s, res.z = x, s, z
            res.obj = 0.5 * float(x @ P.matvec(x)) + float(q @ x)
            res.metrics = met
            return res
        if best is None or met["score"] < best[0]:
            best = (met["score"], x.copy(), s.copy(), z.copy())
        if not np.isfinite(gap) or infnorm(x) > 1e12 or infnorm(z) > 1e12 \
                or infnorm(s) > 1e12:
            reason = "diverged"
            break
        if deadline is not None and time.time() > deadline:
            reason = "time"
            break
        if cones.nu > 0 and mu < 1e-16 and (met["rp"] > 1e-6 or met["rd"] > 1e-6):
            reason = "stalled"
            break

        if verbose:
            sys.stderr.write("it %d mu=%.3e rp=%.2e rd=%.2e cs=%.2e cz=%.2e sc=%.2e\n"
                             % (it, mu, met["rp"], met["rd"], met["cs"],
                                met["cz"], met["score"]))
        try:
            sc = Scaling(cones, s, z, delta)
            if sparse:
                K = build_kkt_csc(P, A, sc, dp, delta, n, m)
                if K is None:
                    reason = "kkt"
                    break
                try:
                    lu = splu(K)
                except Exception:
                    K = build_kkt_csc(P, A, sc, dp, 1e-10 * scale, n, m)
                    if K is None:
                        reason = "kkt"
                        break
                    try:
                        lu = splu(K)
                    except Exception:
                        reason = "lu"
                        break
            else:
                G = sc.gram(A, n)
        except (np.linalg.LinAlgError, FloatingPointError, ZeroDivisionError):
            reason = "scaling"
            break
        H = Pd + dp * np.eye(n) + (0.0 if sparse else sc.gram(A, n))
        if mz2:
            M = np.zeros((n + mz2, n + mz2))
            M[:n, :n] = H
            M[:n, n:] = Az[zpos].T
            M[n:, :n] = Az[zpos]
        else:
            M = H
        if not np.all(np.isfinite(M)):
            reason = "kkt"
            break

        gdelta = sc.dgrad()

        def kkt(cr):
            rz = np.zeros(m)
            rz[cone_rows] = -r_p[cone_rows] - cr[cone_rows]
            rz[zrows] = -r_p[zrows]
            if sparse:
                rhs = np.concatenate([-r_d, rz])
                sol = lu.solve(rhs)
                dx = sol[:n]
                Adx = A.matvec(dx)
                dz = sol[n:].copy()
                ds = -(r_p + Adx) * cone_rows
                if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dz))):
                    return None
                return dx, ds, dz
            v = sc.dinv(rz * cone_rows)
            rhsx = -r_d + A.rmatvec(v)
            rhs = np.concatenate([rhsx, rz[zrows[zpos]]]) if mz2 else rhsx
            sol = None
            for reg in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
                try:
                    Mr = M if reg == 0.0 else M + np.diag(
                        np.concatenate([np.full(n, max(reg * scale, dp)),
                                        np.full(M.shape[0] - n, reg * scale)]))
                    cand = np.linalg.solve(Mr, rhs)
                except np.linalg.LinAlgError:
                    continue
                if np.all(np.isfinite(cand)) and infnorm(cand) < 1e14:
                    sol = cand
                    break
            if sol is None:
                return None
            dx = sol[:n]
            Adx = A.matvec(dx)
            dv = np.zeros(m)
            dv[cone_rows] = (Adx - rz)[cone_rows]
            dzc = sc.dinv(dv)
            dz = np.zeros(m)
            dz[cone_rows] = dzc[cone_rows]
            if mz2:
                dz[zrows[zpos]] = sol[n:]
            ds = -(r_p + Adx) * cone_rows
            return dx, ds, dz

        out = kkt(sc.cone_rhs(s, 0.0))
        if out is None:
            reason = "lu"
            break
        dx_a, ds_a, dz_a = out
        ap = cones.maxstep(s, ds_a, False)
        ad = cones.maxstep(z, dz_a, True)
        a_aff = min(ap, ad)
        gap_aff = float((s + a_aff * ds_a) @ (z + a_aff * dz_a))
        mu_aff = gap_aff / cones.nu if cones.nu else 0.0
        sigma = (mu_aff / mu) ** 3 if mu > 0 else 0.0
        sigma = min(max(sigma, sigma_floor), 1.0)
        mu_t = sigma * mu
        if res_floor and mu0 > 0 and (rp0 > 0 or rd0 > 0):
            fl = mu0 * max(met["rp"] / rp0 if rp0 > 0 else 0.0,
                           met["rd"] / rd0 if rd0 > 0 else 0.0)
            mu_t = max(mu_t, min(fl, mu))
        out = kkt(sc.cone_rhs(s, mu_t, ds_a, dz_a))
        if out is None:
            reason = "lu"
            break
        dx, ds, dz = out
        cap = cones.maxstep(s, ds, False)
        cad = cones.maxstep(z, dz, True)
        if verbose:
            sys.stderr.write("   aff(%.3e,%.3e) sig=%.2e corr(%.3e,%.3e) "
                             "mu_t=%.2e |dx|=%.1e |ds|=%.1e |dz|=%.1e\n"
                             % (ap, ad, sigma, cap, cad, mu_t, infnorm(dx),
                                infnorm(ds), infnorm(dz)))
        ap = cap
        ad = cad
        if P.data.size:
            ap = ad = min(ap, ad)
        if gap_guard:
            c1 = float(s @ dz) + float(ds @ z)
            c2 = float(ds @ dz)
            floor = guard_k * (1.0 + abs(met["p0"])) * max(met["rp"], met["rd"])
            if floor > 0.0 and gap > floor > 0.0 and (c1 + c2) < 0.0:
                r = _quad_root(gap - floor, c1, c2)
                if r is not None and 0.0 < r < min(ap, ad):
                    ap = min(ap, r)
                    ad = min(ad, r)
        alpha = max(min(ap, ad), 0.0)
        if alpha < 1e-14:
            reason = "step"
            break
        ref = 1e6 * (1.0 + infnorm(x) + infnorm(s) + infnorm(z))
        if max(infnorm(dx), infnorm(ds), infnorm(dz)) > ref:
            reason = "dir"
            break
        x = x + ap * dx
        s = s + ap * ds
        z = z + ad * dz
        s = _clean(s, cones, False)
        z = _clean(z, cones, True)

    if best is not None:
        bx, bs, bz = best[1], best[2], best[3]
        rp, rd, Ax, Px, Atz = None, None, None, None, None
        m = _metrics(prob, cones, bx, bs, bz, A.matvec(bx) + bs - b,
                     P.matvec(bx) + q + A.rmatvec(bz))
        if m["acc"]:
            res.status = "solved"
            res.x, res.s, res.z = bx, bs, bz
            res.obj = 0.5 * float(bx @ P.matvec(bx)) + float(q @ bx)
            res.metrics = m
            res.reason = "best"
            return res
        res.x, res.s, res.z = bx, bs, bz
        res.metrics = m
    res.reason = reason
    return res


def _clean(v, cones, dual):
    return v


def _metrics(prob, cones, x, s, z, r_p, r_d):
    Ax = r_p - s + prob.b
    Ax = prob.A.matvec(x)
    Px = prob.P.matvec(x)
    Atz = prob.A.rmatvec(z)
    rp = infnorm(r_p) / (1.0 + max(infnorm(Ax), infnorm(s), infnorm(prob.b)))
    rd = infnorm(r_d) / (1.0 + max(infnorm(Px), infnorm(prob.q), infnorm(Atz)))
    xPx = float(x @ Px)
    p0 = 0.5 * xPx + float(prob.q @ x)
    d0 = -0.5 * xPx - float(prob.b @ z)
    gap = abs(p0 - d0)
    rel = gap / max(abs(p0), abs(d0)) if max(abs(p0), abs(d0)) > 0 else 0.0
    cs = cones.defect(s, False)
    cz = cones.defect(z, True)
    score = max(rp, rd, cs, cz, min(gap, rel))
    return dict(rp=rp, rd=rd, gap=gap, rel=rel, cs=cs, cz=cz, p0=p0, d0=d0,
                score=score,
                ok=(rp <= _OK and rd <= _OK and cs <= _OK and cz <= _OK
                    and (gap <= _OK or rel <= _OK)),
                acc=(rp <= _ACC and rd <= _ACC and cs <= _ACC and cz <= _ACC
                     and (gap <= _ACC or rel <= _ACC)))


# --------------------------------------------------------------------- main


def write_result(path, status, x=None, s=None, z=None, obj=None, offset=0.0):
    meta = {"schema_version": 1, "status": status}
    if status == "solved" and obj is not None:
        meta["objective_primal"] = float(obj["primal"] + offset)
        meta["objective_dual"] = float(obj["dual"] + offset)
    arrays = {"metadata_json": np.array(json.dumps(meta))}
    req = {"solved": ("x", "s", "z"), "primal_infeasible": ("z",),
           "dual_infeasible": ("x", "s")}.get(status, ())
    vecs = {"x": x, "s": s, "z": z}
    for key in ("x", "s", "z"):
        v = vecs[key]
        if v is None:
            if key in req:
                arrays[key] = np.zeros(0)
            continue
        arrays[key] = np.asarray(v, np.float64).reshape(-1)
    with open(path, "wb") as fh:
        np.savez(fh, **arrays)


def solve_file(inp, out, deadline=None, verbose=False):
    prob = load_problem(inp)
    n0 = prob.n + int(np.sum([1 for _ in ()]))  # placeholder
    cones = ConeSet(prob.cones, prob.m)
    n0 = prob.n + cones.zero.size
    if n0 + prob.m > 400000:
        write_result(out, "unresolved")
        return "unresolved"
    res = solve(prob, deadline=deadline)
    if res.status != "solved":
        for sc in (1, 2, 0):
            try:
                r2 = solve(prob, deadline=deadline, init_scale=sc)
            except Exception:
                continue
            if r2.status == "solved":
                res = r2
                break
    if res.status != "solved":
        try:
            z = primal_infeasibility_certificate(prob)
            if z is not None and check_primal_cert(prob, z):
                write_result(out, "primal_infeasible", None, None, z)
                return "primal_infeasible"
        except Exception:
            pass
        try:
            dc = dual_infeasibility_certificate(prob)
            if dc is not None and check_dual_cert(prob, dc[0], dc[1]):
                write_result(out, "dual_infeasible", dc[0], dc[1])
                return "dual_infeasible"
        except Exception:
            pass
    if res.status == "solved":
        Px = prob.P.matvec(res.x)
        p0 = 0.5 * float(res.x @ Px) + float(prob.q @ res.x)
        d0 = -0.5 * float(res.x @ Px) - float(prob.b @ res.z)
        write_result(out, "solved", res.x, res.s, res.z,
                     dict(primal=p0, dual=d0), prob.offset)
    else:
        write_result(out, res.status)
    return res.status


def main(argv):
    inp = out = None
    i = 1
    while i < len(argv):
        if argv[i] == "--input":
            inp = argv[i + 1]
            i += 2
        elif argv[i] == "--output":
            out = argv[i + 1]
            i += 2
        else:
            i += 1
    if inp is None or out is None:
        sys.stderr.write("usage: run.sh --input IN --output OUT\n")
        return 2
    try:
        solve_file(inp, out)
    except Exception as exc:  # never crash without an output file
        try:
            write_result(out, "unresolved")
        except Exception:
            pass
        sys.stderr.write("error: %s\n" % (exc,))
        return 0
    return 0




# ------------------------------------------------------- infeasibility proofs


def _interior_dir(cones, m):
    d = np.zeros(m)
    for kind, dim in cones:
        pass
    cs = ConeSet(cones, m)
    d[cs.nneg] = 1.0
    for st, dm in cs.soc:
        d[st] = 1.0
    for st, dd in cs.psd:
        for j in range(dd):
            d[st + j * (j + 1) // 2 + j] = 1.0
    if cs.exp.shape[0]:
        d[cs.exp] = (-1.0, 1.0, 1.0)
    return d


def _empty_csc(k):
    return CSC(np.zeros(0), np.zeros(0, np.intp), np.zeros(k + 1, np.intp), (k, k))


def _csc_from_coo(rows, cols, data, shape):
    rows = np.asarray(rows, np.intp)
    cols = np.asarray(cols, np.intp)
    data = np.asarray(data, float)
    order = np.lexsort((rows, cols))
    rows, cols, data = rows[order], cols[order], data[order]
    cnt = np.bincount(cols, minlength=shape[1])
    indptr = np.zeros(shape[1] + 1, np.intp)
    np.cumsum(cnt, out=indptr[1:])
    return CSC(data, rows, indptr, shape)


def primal_infeasibility_certificate(prob):
    """Phase-1:  min t  s.t.  Ax - t d + s = b, s in K, -t + s_t = 0, s_t >= 0.

    A positive optimal t means the primal is infeasible and the multipliers of
    the K rows are a Farkas certificate z in K*, A'z = 0, b'z < 0.
    """
    n, m = prob.n, prob.m
    d = _interior_dir(prob.cones, m)
    A = prob.A
    rows = np.concatenate([A.indices, np.arange(m + 1)])
    cols = np.concatenate([A.col, np.full(m + 1, n)])
    data = np.concatenate([A.data, -d, [-1.0]])
    Aext = _csc_from_coo(rows, cols, data, (m + 1, n + 1))
    q = np.zeros(n + 1)
    q[n] = 1.0
    b = np.concatenate([prob.b, [0.0]])
    cones = list(prob.cones) + [("nonnegative", 1)]
    res = solve(Problem(_empty_csc(n + 1), q, Aext, b, cones), loose=True)
    if res.status != "solved":
        return None
    t = res.x[n]
    if t <= 1e-12:
        return None
    return res.z[:m]


def dual_infeasibility_certificate(prob):
    """min q'x s.t. Px = 0, Ax + s = 0 (s in K), ||x||_2 <= 1.

    A negative optimum yields a descent ray certificate (x, s = -Ax).
    """
    n, m = prob.n, prob.m
    P, A = prob.P, prob.A
    rows = np.concatenate([P.indices, A.indices + n,
                           n + m + 1 + np.arange(n)])
    cols = np.concatenate([P.col, A.col, np.arange(n)])
    data = np.concatenate([P.data, A.data, np.full(n, -1.0)])
    Aext = _csc_from_coo(rows, cols, data, (n + m + n + 1, n))
    b = np.concatenate([np.zeros(n), np.zeros(m), [1.0], np.zeros(n)])
    cones = [("zero", n)] + list(prob.cones) + [("soc", n + 1)]
    res = solve(Problem(_empty_csc(n), prob.q.copy(), Aext, b, cones), loose=True)
    if res.status != "solved":
        return None
    x = res.x
    if float(prob.q @ x) >= -1e-12:
        return None
    return x, -prob.A.matvec(x)


def check_primal_cert(prob, z):
    a = infnorm(prob.A.data) or 1.0
    bn = infnorm(prob.b)
    if bn <= 0 or infnorm(z) <= 0:
        return False
    zz = z / infnorm(z)
    beta = -float((prob.b / bn) @ zz)
    if beta <= 1e-8:
        return False
    lin = infnorm(prob.A.rmatvec(zz)) / a
    cs = ConeSet(prob.cones, prob.m).defect(zz, True)
    return lin / beta <= 1e-8 and cs / beta <= 1e-8


def check_dual_cert(prob, x, s):
    a = infnorm(prob.A.data) or 1.0
    h = infnorm(prob.P.data) or 1.0
    qn = infnorm(prob.q)
    xn = infnorm(x)
    if qn <= 0 or xn <= 0:
        return False
    xx = x / xn
    alpha = -float((prob.q / qn) @ xx)
    if alpha <= 1e-8:
        return False
    quad = infnorm(prob.P.matvec(xx)) / h
    ss = s / xn
    lin = infnorm(prob.A.matvec(xx) + ss / a)
    cs = ConeSet(prob.cones, prob.m).defect(ss / a, False)
    return (quad / alpha <= 1e-8 and lin / alpha <= 1e-8
            and cs / alpha <= 1e-8)
if __name__ == "__main__":
    sys.exit(main(sys.argv))
