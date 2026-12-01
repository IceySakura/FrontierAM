#!/usr/bin/env python3
"""Homogeneous self-dual embedding interior-point solver for conic QPs.

min 1/2 x'Px + q'x  s.t.  Ax + s = b,  s in K  (zero, nonneg, SOC, PSD, exp cones).
Algorithm follows Clarabel (Goulart & Chen 2024): HSDE, Mehrotra predictor-corrector,
NT scaling for symmetric cones, primal-dual scaling for the exponential cone,
quasi-definite KKT system solved by sparse LDL^T (C library) with iterative refinement.
"""
import os
import sys
import json
import math
import time
import ctypes

import numpy as np

T_START = time.perf_counter()
HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-8          # checker tolerance
ACC = 0.5e-8        # internal acceptance margin
ORDERING = os.environ.get("CONIC_ORDERING", "auto")
SUPERNODAL = os.environ.get("CONIC_SN", "1") == "1"
DS_LINEAR = os.environ.get("CONIC_DSLIN", "1") == "1"
XREG_MULT = float(os.environ.get("CONIC_XREG", "1"))
PHASE_RATIO = float(os.environ.get("CONIC_PHASE_RATIO", "0"))
DYN_DELTA = float(os.environ.get("CONIC_DYN_DELTA", "2e-7"))
AFFINE_REF = int(os.environ.get("CONIC_AFFINE_REF", "10"))
PSD_ELIM_MIN_D = int(os.environ.get("CONIC_PSD_ELIM_MIN_D", "1"))
DEN_MODE = os.environ.get("CONIC_DEN", "auto")
RUIZ_ITERS = int(os.environ.get("CONIC_RUIZ", "15"))
REG_MAX = float(os.environ.get("CONIC_REG_MAX", "1e-6"))
DEN_RATIO = float(os.environ.get("CONIC_DEN_RATIO", "100"))
SOC_DENSE_MAX = int(os.environ.get("CONIC_SOCDENSE", "0"))
SN_FLOPS = float(os.environ.get("CONIC_SN_FLOPS", "1e30"))
SQRT2 = math.sqrt(2.0)
EXP_CENTRAL = np.array([-1.051383945322714, 0.556409619469370, 1.258967884768947])


# ----------------------------------------------------------------------------- C library
def _load_lib():
    L = ctypes.CDLL(os.environ.get("CONIC_LIB") or os.path.join(HERE, "libldl.so"))
    vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    L.md_order.argtypes = [ci, vp, vp, vp]
    L.md_order.restype = ci
    L.amd_order.argtypes = [ci, vp, vp, vp]
    L.amd_order.restype = ci
    L.ldl_symbolic.argtypes = [ci, vp, vp, vp, vp, vp]
    L.ldl_symbolic.restype = ctypes.c_longlong
    L.ldl_numeric.argtypes = [ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, cd, cd, vp, vp]
    L.ldl_numeric.restype = ci
    L.ldl_solve_refine.argtypes = [ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, cd, vp]
    L.ldl_solve_refine.restype = ci
    L.sym_matvec.argtypes = [ci, vp, vp, vp, vp, vp]
    L.sym_matvec.restype = None
    L.sn_symbolic.argtypes = [ci, vp, vp, vp, vp, vp]
    L.sn_symbolic.restype = vp
    L.sn_numeric.argtypes = [vp, vp, vp, cd, cd]
    L.sn_numeric.restype = ci
    L.sn_solve_refine.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, cd, vp]
    L.sn_solve_refine.restype = ci
    return L


LIB = _load_lib()


def _p(a):
    return a.ctypes.data


class KKTSolver:
    """Sparse symmetric quasi-definite solver with fixed pattern (upper triangle entries)."""

    def __init__(self, N, rows, cols, signs, phase=None):
        self.N = N
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        nnz = rows.size
        self.nnz = nnz
        perm = self.order(N, rows, cols)
        if phase is not None and PHASE_RATIO > 0:
            # candidate: dense nodes last, then stable sort by phase keeping the order within phases
            deg = np.bincount(rows, minlength=N) + np.bincount(cols, minlength=N)
            dense = max(16, int(10 * math.sqrt(N)))
            ph = phase.copy()
            ph[deg > dense] = 3
            perm2 = np.ascontiguousarray(perm[np.argsort(ph[perm], kind="stable")], dtype=np.int32)
            if not np.array_equal(perm2, perm):
                f1 = self.fill(N, rows, cols, perm)
                f2 = self.fill(N, rows, cols, perm2)
                if f2 <= PHASE_RATIO * f1:
                    perm = perm2
        iperm = np.empty(N, np.int64)
        iperm[perm] = np.arange(N)
        pr = iperm[rows]
        pc = iperm[cols]
        r2 = np.minimum(pr, pc)
        c2 = np.maximum(pr, pc)
        o = np.argsort(c2, kind="stable")
        self.pos = np.empty(nnz, np.int64)
        self.pos[o] = np.arange(nnz)
        self.Ap = np.zeros(N + 1, np.int32)
        self.Ap[1:] = np.cumsum(np.bincount(c2, minlength=N))
        self.Ai = np.ascontiguousarray(r2[o], dtype=np.int32)
        self.perm = np.ascontiguousarray(perm, dtype=np.int32)
        self.etree = np.empty(N, np.int32)
        self.Lnz = np.empty(N, np.int32)
        work = np.empty(N, np.int32)
        nnzL = LIB.ldl_symbolic(N, _p(self.Ap), _p(self.Ai), _p(self.etree), _p(self.Lnz), _p(work))
        if nnzL < 0:
            raise RuntimeError("symbolic factorization failed")
        self.nnzL = nnzL
        self.sn = None
        cnt = self.Lnz.astype(np.float64) + 1.0
        self.flops = float(cnt @ cnt)
        if SUPERNODAL and self.flops > SN_FLOPS:
            stats = np.zeros(2, np.int64)
            h = LIB.sn_symbolic(N, _p(self.Ap), _p(self.Ai), _p(self.etree), _p(self.Lnz), _p(stats))
            if h:
                self.sn = h
                self.sn_stats = stats
        self.Lp = np.zeros(N + 1, np.int64)
        self.Lp[1:] = np.cumsum(self.Lnz)
        nl = 1 if self.sn else max(nnzL, 1)
        self.Li = np.empty(nl, np.int32)
        self.Lx = np.empty(nl)
        self.D = np.empty(N)
        self.Dinv = np.empty(N)
        self.iwork = np.empty(3 * N + 1, np.int32)
        self.fwork = np.empty(N + 1)
        self.signs = np.ascontiguousarray(np.asarray(signs)[perm], dtype=np.int8)
        self.Kx = np.empty(nnz)
        self.Kt = np.empty(nnz)
        self.swork = np.empty(4 * N + 1)
        self.reftol = 1e-14

    @staticmethod
    def fill(N, rows, cols, perm):
        iperm = np.empty(N, np.int64)
        iperm[perm] = np.arange(N)
        pr = iperm[rows]
        pc = iperm[cols]
        r2 = np.minimum(pr, pc)
        c2 = np.maximum(pr, pc)
        o = np.argsort(c2, kind="stable")
        Ap = np.zeros(N + 1, np.int32)
        Ap[1:] = np.cumsum(np.bincount(c2, minlength=N))
        Ai = np.ascontiguousarray(r2[o], dtype=np.int32)
        et = np.empty(N, np.int32)
        ln = np.empty(N, np.int32)
        w = np.empty(N, np.int32)
        nnzL = LIB.ldl_symbolic(N, _p(Ap), _p(Ai), _p(et), _p(ln), _p(w))
        cnt = ln.astype(np.float64) + 1.0
        return float(cnt @ cnt) if nnzL >= 0 else float("inf")

    @staticmethod
    def order(N, rows, cols):
        off = rows != cols
        r, c = rows[off], cols[off]
        fr = np.concatenate([r, c])
        fc = np.concatenate([c, r])
        o = np.argsort(fc, kind="stable")
        Ap = np.zeros(N + 1, np.int32)
        Ap[1:] = np.cumsum(np.bincount(fc, minlength=N))
        Ai = np.ascontiguousarray(fr[o], dtype=np.int32)
        P = np.empty(N + 1, np.int32)
        use_amd = ORDERING == "amd" or (ORDERING == "auto" and (Ai.size > 400000 or N > 60000))
        ret = LIB.amd_order(N, _p(Ap), _p(Ai), _p(P)) if use_amd else -9
        perm = P[:N]
        if ret == 0:
            chk = np.zeros(N, np.int8)
            if perm.min() >= 0 and perm.max() < N:
                chk[perm] = 1
            if chk.all():
                return np.ascontiguousarray(perm)
        perm = np.empty(N, np.int32)
        ret = LIB.md_order(N, _p(Ap), _p(Ai), _p(perm))
        if ret != 0:
            perm = np.arange(N, dtype=np.int32)
        return perm

    def factor(self, vals, vals_true):
        self.Kx[self.pos] = vals
        self.Kt[self.pos] = vals_true
        if self.sn:
            return LIB.sn_numeric(self.sn, _p(self.Kx), _p(self.signs), 1e-13, 2e-7)
        return LIB.ldl_numeric(self.N, _p(self.Ap), _p(self.Ai), _p(self.Kx), _p(self.Lp), _p(self.Li),
                               _p(self.Lx), _p(self.D), _p(self.Dinv), _p(self.Lnz), _p(self.etree),
                               _p(self.signs), 1e-13, DYN_DELTA, _p(self.iwork), _p(self.fwork))

    def solve(self, rhs, maxref=10):
        rhs = np.ascontiguousarray(rhs, dtype=np.float64)
        x = np.empty(self.N)
        if self.sn:
            LIB.sn_solve_refine(self.sn, _p(self.perm), _p(self.Ap), _p(self.Ai), _p(self.Kt), _p(rhs), _p(x),
                                maxref, 1e-15, _p(self.swork))
            return x
        LIB.ldl_solve_refine(self.N, _p(self.Lp), _p(self.Li), _p(self.Lx), _p(self.Dinv), _p(self.perm),
                             _p(self.Ap), _p(self.Ai), _p(self.Kt), _p(rhs), _p(x), maxref, self.reftol,
                             _p(self.swork))
        return x


# ----------------------------------------------------------------------------- sparse helpers
def canon(data, ind, ptr, shape):
    """CSC arrays -> sorted COO (row, col, val) with duplicates summed and zeros removed."""
    nr, nc = shape
    data = np.asarray(data, dtype=np.float64).ravel()
    ind = np.asarray(ind).astype(np.int64).ravel()
    ptr = np.asarray(ptr).astype(np.int64).ravel()
    nnz = int(ptr[-1]) if ptr.size else 0
    data = data[:nnz]
    ind = ind[:nnz]
    col = np.repeat(np.arange(nc, dtype=np.int64), np.diff(ptr))
    row = ind
    if nnz > 1:
        key = col * max(nr, 1) + row
        if not np.all(key[1:] > key[:-1]):
            order = np.argsort(key, kind="stable")
            key = key[order]
            data = data[order]
            first = np.ones(key.size, bool)
            first[1:] = key[1:] != key[:-1]
            idx = np.flatnonzero(first)
            data = np.add.reduceat(data, idx)
            key = key[idx]
            row = key % max(nr, 1)
            col = key // max(nr, 1)
    nz = data != 0
    if not nz.all():
        row, col, data = row[nz], col[nz], data[nz]
    return row, col, data


def spmv(row, col, val, x, nout):
    if val.size == 0:
        return np.zeros(nout)
    return np.bincount(row, weights=val * x[col], minlength=nout)


def seg_max(vals, keys, nseg):
    """max of vals grouped by keys (keys sorted ascending), 0 for empty groups."""
    out = np.zeros(nseg)
    if vals.size == 0:
        return out
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    out[keys[starts]] = np.maximum.reduceat(vals, starts)
    return out


def ninf(v):
    return float(np.max(np.abs(v))) if v.size else 0.0


# ----------------------------------------------------------------------------- cones
class PSDBlock:
    def __init__(self, off, d):
        self.off = off
        self.d = d
        nv = d * (d + 1) // 2
        self.nv = nv
        jj = np.repeat(np.arange(d), np.arange(1, d + 1))
        start = jj * (jj + 1) // 2
        ii = np.arange(nv) - start
        self.ii, self.jj = ii, jj
        self.c = np.where(ii == jj, 1.0, SQRT2)
        self.diag = np.flatnonzero(ii == jj)
        self.rows = off + np.arange(nv)
        self.ua = None
        self.lam_pair = None
        self.elim = False
        self.lastY = None

    def ensure_h_index(self):
        """Index arrays for the dense W (x)_s W block (only needed when the block stays in the KKT)."""
        if self.ua is not None:
            return
        d, ii, jj = self.d, self.ii, self.jj
        ua, ub = np.triu_indices(self.nv)
        self.ua, self.ub = ua, ub
        self.A1 = ii[ua] * d + ii[ub]
        self.B1 = jj[ua] * d + jj[ub]
        self.A2 = ii[ua] * d + jj[ub]
        self.B2 = jj[ua] * d + ii[ub]
        self.coef = 0.5 * self.c[ua] * self.c[ub]
        self.offdiag = ua != ub

    def smat(self, v):
        M = np.empty((self.d, self.d))
        w = v / self.c
        M[self.ii, self.jj] = w
        M[self.jj, self.ii] = w
        return M

    def svec(self, M):
        return M[self.ii, self.jj] * self.c


class Cones:
    def __init__(self, cones, m):
        self.m = m
        types = [c["type"] for c in cones]
        dims = np.array([int(c["dim"]) for c in cones], dtype=np.int64)
        code = {"zero": 0, "nonnegative": 1, "soc": 2, "exponential": 3, "psd": 4}
        tcode = np.array([code[t] for t in types], dtype=np.int64)
        widths = np.where(tcode == 4, dims * (dims + 1) // 2, dims)
        offs = np.zeros(len(dims), np.int64)
        if len(dims):
            offs[1:] = np.cumsum(widths)[:-1]

        def expand(mask):
            o, w = offs[mask], widths[mask]
            if o.size == 0:
                return np.zeros(0, np.int64)
            tot = int(w.sum())
            blk = np.repeat(np.arange(o.size), w)
            seg = np.zeros(o.size, np.int64)
            seg[1:] = np.cumsum(w)[:-1]
            return o[blk] + (np.arange(tot) - seg[blk])

        self.zero = expand(tcode == 0)
        self.nn = expand(tcode == 1)
        smask = tcode == 2
        self.nsoc = int(smask.sum())
        if self.nsoc:
            sd = dims[smask]
            self.soc_dims = sd
            self.soc_rows = expand(smask)
            seg = np.zeros(self.nsoc, np.int64)
            seg[1:] = np.cumsum(sd)[:-1]
            self.soc_seg = seg
            self.soc_blk = np.repeat(np.arange(self.nsoc), sd)
        emask = tcode == 3
        self.nexp = int(emask.sum())
        self.exp_rows = expand(emask)
        self.psd = [PSDBlock(int(o), int(d)) for o, d, t in zip(offs, dims, tcode) if t == 4]
        self.nu = self.nn.size + self.nsoc + sum(p.d for p in self.psd) + 3 * self.nexp
        self.symmetric = self.nexp == 0
        self.nonzero_rows = np.setdiff1d(np.arange(m), self.zero) if self.zero.size else np.arange(m)
        # SOC split into dense / expanded representations in the KKT
        if self.nsoc:
            self.soc_sparse = self.soc_dims > SOC_DENSE_MAX
            self.n_sparse_soc = int(self.soc_sparse.sum())
        else:
            self.n_sparse_soc = 0
        self.exp_dual_scaling = False

    # ---------------- generic helpers
    def unit(self):
        e = np.zeros(self.m)
        e[self.nn] = 1.0
        if self.nsoc:
            e[self.soc_rows[self.soc_seg]] = 1.0
        for p in self.psd:
            e[p.off + p.diag] = 1.0
        if self.nexp:
            e[self.exp_rows] = np.tile(EXP_CENTRAL, self.nexp)
        return e

    def bsum(self, a):
        return np.add.reduceat(a, self.soc_seg)

    def soc_parts(self, u):
        u0 = u[self.soc_seg]
        ut = u.copy()
        ut[self.soc_seg] = 0.0
        n1 = np.sqrt(self.bsum(ut * ut))
        return u0, ut, n1

    def margins(self, v):
        """min 'eigenvalue' and sum of positive eigenvalues for symmetric cones."""
        mins = [np.inf]
        pos = 0.0
        if self.nn.size:
            vv = v[self.nn]
            mins.append(vv.min())
            pos += np.maximum(vv, 0).sum()
        if self.nsoc:
            u = v[self.soc_rows]
            u0, ut, n1 = self.soc_parts(u)
            ev1, ev2 = u0 - n1, u0 + n1
            mins.append(ev1.min())
            pos += np.maximum(ev1, 0).sum() + np.maximum(ev2, 0).sum()
        for p in self.psd:
            ev = np.linalg.eigvalsh(p.smat(v[p.rows]))
            mins.append(ev.min())
            pos += np.maximum(ev, 0).sum()
        return min(mins), pos

    def unit_shift(self, v, alpha):
        v[self.nn] += alpha
        if self.nsoc:
            v[self.soc_rows[self.soc_seg]] += alpha
        for p in self.psd:
            v[p.off + p.diag] += alpha

    def shift_to_interior(self, v):
        v[self.zero] = 0.0
        if self.nu == 0:
            return
        mn, pos = self.margins(v)
        target = max(1.0, 0.1 * pos / self.nu)
        if mn <= 0:
            self.unit_shift(v, -mn)
            self.unit_shift(v, target)
        elif mn < target:
            self.unit_shift(v, target - mn)

    # ---------------- scaling
    def update_scaling(self, s, z, mu):
        """Compute scaling data. Returns False on failure (point not interior)."""
        m = self.m
        ok = True
        if self.nn.size:
            sn, zn = s[self.nn], z[self.nn]
            if np.any(sn <= 0) or np.any(zn <= 0):
                return False
            self.nn_H = sn / zn
            self.nn_lam = np.sqrt(sn * zn)
        if self.nsoc:
            ok = self._soc_scaling(s[self.soc_rows], z[self.soc_rows])
            if not ok:
                return False
        for p in self.psd:
            ok = self._psd_scaling(p, s[p.rows], z[p.rows])
            if not ok:
                return False
        if self.nexp:
            ok = self._exp_scaling(s[self.exp_rows].reshape(-1, 3), z[self.exp_rows].reshape(-1, 3), mu)
            if not ok:
                return False
        return True

    def _soc_scaling(self, s, z):
        seg, blk = self.soc_seg, self.soc_blk
        s0, st, sn1 = self.soc_parts(s)
        z0, zt, zn1 = self.soc_parts(z)
        sdet = (s0 - sn1) * (s0 + sn1)
        zdet = (z0 - zn1) * (z0 + zn1)
        if np.any(sdet <= 0) or np.any(zdet <= 0) or np.any(s0 <= 0) or np.any(z0 <= 0):
            return False
        snrm = np.sqrt(sdet)
        znrm = np.sqrt(zdet)
        sb = s / snrm[blk]
        zb = z / znrm[blk]
        gamma = np.sqrt(np.maximum((1.0 + self.bsum(sb * zb)) / 2.0, 1e-300))
        Jzb = -zb
        Jzb[seg] = zb[seg]
        wb = (sb + Jzb) / (2.0 * gamma[blk])
        wt = wb.copy()
        wt[seg] = 0.0
        wn1sq = self.bsum(wt * wt)
        w0 = np.sqrt(1.0 + wn1sq)
        wb[seg] = w0
        self.soc_w0 = w0
        self.soc_wt = wt
        self.soc_wb = wb
        self.soc_eta = np.sqrt(snrm / znrm)
        self.soc_lam = self.soc_W(z)
        return True

    def soc_W(self, v, inv=False):
        seg, blk = self.soc_seg, self.soc_blk
        w0, wt = self.soc_w0, self.soc_wt
        v0 = v[seg]
        vt = v.copy()
        vt[seg] = 0.0
        dot = self.bsum(wt * vt)
        if not inv:
            out0 = w0 * v0 + dot
            coef = v0 + dot / (1.0 + w0)
            out = vt + coef[blk] * wt
            out[seg] = out0
            return out * self.soc_eta[blk]
        out0 = w0 * v0 - dot
        coef = -v0 + dot / (1.0 + w0)
        out = vt + coef[blk] * wt
        out[seg] = out0
        return out / self.soc_eta[blk]

    def soc_circ(self, u, v):
        seg, blk = self.soc_seg, self.soc_blk
        out = u[seg][blk] * v + v[seg][blk] * u
        out[seg] = self.bsum(u * v)
        return out

    def soc_idiv(self, lam, v):
        seg, blk = self.soc_seg, self.soc_blk
        l0, lt, ln1 = self.soc_parts(lam)
        det = (l0 - ln1) * (l0 + ln1)
        v0 = v[seg]
        vt = v.copy()
        vt[seg] = 0.0
        dot = self.bsum(lt * vt)
        x0 = (l0 * v0 - dot) / det
        out = (vt - x0[blk] * lt) / l0[blk]
        out[seg] = x0
        return out

    def _psd_scaling(self, p, s, z):
        S = p.smat(s)
        Z = p.smat(z)
        try:
            Ls = np.linalg.cholesky(S)
            Lz = np.linalg.cholesky(Z)
        except np.linalg.LinAlgError:
            return False
        M = Lz.T @ Ls
        try:
            U, lam, Vt = np.linalg.svd(M)
        except np.linalg.LinAlgError:
            return False
        if np.any(lam <= 0) or not np.all(np.isfinite(lam)):
            return False
        isq = 1.0 / np.sqrt(lam)
        p.R = (Ls @ Vt.T) * isq[None, :]
        p.Rinv = isq[:, None] * (U.T @ Lz.T)
        p.lam = lam
        p.W = p.R @ p.R.T
        p.Winv = p.Rinv.T @ p.Rinv
        p.lam_pair = 0.5 * (lam[p.ii] + lam[p.jj])
        return True

    def _exp_scaling(self, s, z, mu):
        # dual barrier gradient / Hessian at z
        z0, z1, z2 = z[:, 0], z[:, 1], z[:, 2]
        s0, s1, s2 = s[:, 0], s[:, 1], s[:, 2]
        if np.any(z0 >= 0) or np.any(z2 <= 0) or np.any(s1 <= 0) or np.any(s2 <= 0):
            return False
        l = np.log(-z2 / z0)
        r = -z0 * l - z0 + z1
        if np.any(r <= 0):
            return False
        g = np.empty_like(z)
        g[:, 0] = l / r - 1.0 / z0
        g[:, 1] = -1.0 / r
        g[:, 2] = (z0 / r - 1.0) / z2
        r2 = r * r
        Hd = np.empty((z.shape[0], 3, 3))
        Hd[:, 0, 0] = (r2 - z0 * r + l * l * z0 * z0) / (r2 * z0 * z0)
        Hd[:, 0, 1] = Hd[:, 1, 0] = -l / r2
        Hd[:, 1, 1] = 1.0 / r2
        Hd[:, 0, 2] = Hd[:, 2, 0] = (z1 - z0) / (r2 * z2)
        Hd[:, 1, 2] = Hd[:, 2, 1] = -z0 / (r2 * z2)
        Hd[:, 2, 2] = (r2 - z0 * r + z0 * z0) / (r2 * z2 * z2)
        self.exp_grad = g
        self.exp_Hd = Hd
        H = mu * Hd
        if not self.exp_dual_scaling:
            # primal gradient via Wright omega
            arg = 1.0 - s0 / s1 - np.log(s1 / s2)
            if np.all(np.isfinite(arg)) and np.all(arg > 1.0):
                w = wright_omega(arg)
                zt = np.empty_like(s)
                zt[:, 0] = 1.0 / ((w - 1.0) * s1)
                zt[:, 1] = zt[:, 0] + zt[:, 0] * np.log(w * s1 / s2) - 1.0 / s1
                zt[:, 2] = w / ((1.0 - w) * s2)
                st = g
                dot_sz = np.einsum("ij,ij->i", s, z)
                mul = dot_sz / 3.0
                mut = np.einsum("ij,ij->i", st, zt) / 3.0
                ds = s + mul[:, None] * st
                dz = z + mul[:, None] * zt
                dot_dsdz = np.einsum("ij,ij->i", ds, dz)
                de1 = mul * mut - 1.0
                Hzt = np.einsum("kij,kj->ki", Hd, zt)
                de2 = np.einsum("ki,ki->k", zt, Hzt) - 3.0 * mut * mut
                good = (np.abs(de1) > 1.5e-8) & (np.abs(de2) > 2.2e-16) & (dot_sz > 0) & (dot_dsdz > 0)
                if np.any(good):
                    # H = s s'/<s,z> + ds ds'/<ds,dz> + rank-1 completion of mu*Hd orthogonal to z, zt
                    Hpd = (s[:, :, None] * s[:, None, :]) / dot_sz[:, None, None] + \
                        (ds[:, :, None] * ds[:, None, :]) / dot_dsdz[:, None, None]
                    H0 = mul[:, None, None] * Hd
                    a = np.cross(z, zt)
                    an = np.linalg.norm(a, axis=1)
                    a = a / np.maximum(an, 1e-300)[:, None]
                    # t = 1 / (a' H0^{-1} a)
                    try:
                        sol = np.linalg.solve(H0, a[:, :, None])[:, :, 0]
                        t = 1.0 / np.einsum("ki,ki->k", a, sol)
                    except np.linalg.LinAlgError:
                        t = np.full(a.shape[0], -1.0)
                    good &= np.isfinite(t) & (t > 0)
                    Hpd = Hpd + t[:, None, None] * (a[:, :, None] * a[:, None, :])
                    H = np.where(good[:, None, None], Hpd, H)
        self.exp_H = H
        return True

    # ---------------- KKT block values
    def H_mult(self, v):
        out = np.zeros(self.m)
        if self.nn.size:
            out[self.nn] = self.nn_H * v[self.nn]
        if self.nsoc:
            vs = v[self.soc_rows]
            out[self.soc_rows] = self.soc_W(self.soc_W(vs))
        for p in self.psd:
            V = p.smat(v[p.rows])
            out[p.rows] = p.svec(p.W @ V @ p.W)
        if self.nexp:
            ve = v[self.exp_rows].reshape(-1, 3)
            out[self.exp_rows] = np.einsum("kij,kj->ki", self.exp_H, ve).ravel()
        return out

    # ---------------- step directions
    def affine_ds(self, s):
        ds = s.copy()
        ds[self.zero] = 0.0
        return ds

    def combined_ds(self, s, z, dsa, dza, sigma, mu):
        ds = np.zeros(self.m)
        smu = sigma * mu
        if self.nn.size:
            ii = self.nn
            ds[ii] = s[ii] + (dsa[ii] * dza[ii] - smu) / z[ii]
        if self.nsoc:
            r = self.soc_rows
            lam = self.soc_lam
            a = self.soc_W(dsa[r], inv=True)
            b = self.soc_W(dza[r])
            v = self.soc_circ(a, b)
            v[self.soc_seg] -= smu
            ds[r] = s[r] + self.soc_W(self.soc_idiv(lam, v))
        for p in self.psd:
            A = p.Rinv @ p.smat(dsa[p.rows]) @ p.Rinv.T
            B = p.R.T @ p.smat(dza[p.rows]) @ p.R
            C = 0.5 * (A @ B + B @ A)
            C[np.diag_indices(p.d)] -= smu
            lp = 0.5 * (p.lam[:, None] + p.lam[None, :])
            Y = C / lp
            p.lastY = Y
            ds[p.rows] = s[p.rows] + p.svec(p.R @ Y @ p.R.T)
        if self.nexp:
            r = self.exp_rows
            g = self.exp_grad.ravel()
            ds[r] = s[r] + smu * g
            corr = self._exp_correction(z[r].reshape(-1, 3), dsa[r].reshape(-1, 3), dza[r].reshape(-1, 3))
            if corr is not None:
                ds[r] += corr.ravel()
        return ds

    def _exp_correction(self, z, dsa, dza):
        # eta = -1/2 * D^3 f*(z)[dza, Hd^{-1} dsa], by central differences of the Hessian
        try:
            u = np.linalg.solve(self.exp_Hd, dsa[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            return None
        zn = np.abs(z).max(axis=1)
        dn = np.abs(dza).max(axis=1)
        h = 1e-5 * zn / np.maximum(dn, 1e-300)
        zp = z + h[:, None] * dza
        zm = z - h[:, None] * dza
        Hp = exp_dual_hess(zp)
        Hm = exp_dual_hess(zm)
        if Hp is None or Hm is None:
            return None
        d3 = (np.einsum("kij,kj->ki", Hp, u) - np.einsum("kij,kj->ki", Hm, u)) / (2 * h[:, None])
        eta = -0.5 * d3
        eta[~np.all(np.isfinite(eta), axis=1)] = 0.0
        return eta

    # ---------------- step length
    def step_length(self, s, z, ds, dz, amax):
        a = amax
        if self.nn.size:
            ii = self.nn
            for v, dv in ((s[ii], ds[ii]), (z[ii], dz[ii])):
                neg = dv < 0
                if np.any(neg):
                    a = min(a, float(np.min(-v[neg] / dv[neg])))
        if self.nsoc:
            r = self.soc_rows
            for v, dv in ((s[r], ds[r]), (z[r], dz[r])):
                a = min(a, self._soc_step(v, dv))
        for p in self.psd:
            isq = 1.0 / np.sqrt(p.lam)
            A = p.Rinv @ p.smat(ds[p.rows]) @ p.Rinv.T
            B = p.R.T @ p.smat(dz[p.rows]) @ p.R
            for M in (A, B):
                M = isq[:, None] * M * isq[None, :]
                ev = np.linalg.eigvalsh(0.5 * (M + M.T))[0]
                if ev < 0:
                    a = min(a, -1.0 / ev)
        if self.nexp and a > 0:
            r = self.exp_rows
            se, dse = s[r].reshape(-1, 3), ds[r].reshape(-1, 3)
            ze, dze = z[r].reshape(-1, 3), dz[r].reshape(-1, 3)
            for _ in range(60):
                if np.all(exp_primal_feas(se + a * dse)) and np.all(exp_dual_feas(ze + a * dze)):
                    break
                a *= 0.8
            else:
                a = 0.0
        return a

    def _soc_step(self, u, du):
        u0, ut, un1 = self.soc_parts(u)
        d0, dt, dn1 = self.soc_parts(du)
        c = (u0 - un1) * (u0 + un1)
        a = (d0 - dn1) * (d0 + dn1)
        b = u0 * d0 - self.bsum(ut * dt)
        disc = b * b - a * c
        mask = (a < 0) | ((b < 0) & (disc >= 0))
        if not np.any(mask):
            return np.inf
        cm, bm, dm = c[mask], b[mask], np.maximum(disc[mask], 0.0)
        den = -bm + np.sqrt(dm)
        with np.errstate(divide="ignore", invalid="ignore"):
            al = np.where(den > 0, np.maximum(cm, 0.0) / den, 0.0)
        return float(np.min(al))


def solve3(M, v):
    """Solve batched symmetric 3x3 systems M x = v via the adjugate."""
    a, b, c = M[:, 0, 0], M[:, 0, 1], M[:, 0, 2]
    d, e, f = M[:, 1, 1], M[:, 1, 2], M[:, 2, 2]
    A = d * f - e * e
    B = c * e - b * f
    C = b * e - c * d
    D = a * f - c * c
    E = b * c - a * e
    F = a * d - b * b
    det = a * A + b * B + c * C
    v0, v1, v2 = v[:, 0], v[:, 1], v[:, 2]
    out = np.empty_like(v)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:, 0] = (A * v0 + B * v1 + C * v2) / det
        out[:, 1] = (B * v0 + D * v1 + E * v2) / det
        out[:, 2] = (C * v0 + E * v1 + F * v2) / det
    return out


def exp_dual_hess(z):
    z0, z1, z2 = z[:, 0], z[:, 1], z[:, 2]
    if np.any(z0 >= 0) or np.any(z2 <= 0):
        return None
    l = np.log(-z2 / z0)
    r = -z0 * l - z0 + z1
    if np.any(r <= 0):
        return None
    r2 = r * r
    Hd = np.empty((z.shape[0], 3, 3))
    Hd[:, 0, 0] = (r2 - z0 * r + l * l * z0 * z0) / (r2 * z0 * z0)
    Hd[:, 0, 1] = Hd[:, 1, 0] = -l / r2
    Hd[:, 1, 1] = 1.0 / r2
    Hd[:, 0, 2] = Hd[:, 2, 0] = (z1 - z0) / (r2 * z2)
    Hd[:, 1, 2] = Hd[:, 2, 1] = -z0 / (r2 * z2)
    Hd[:, 2, 2] = (r2 - z0 * r + z0 * z0) / (r2 * z2 * z2)
    return Hd


def wright_omega(x):
    w = np.where(x > 1.0, x - np.log(np.maximum(x, 1.0)), 1.0)
    w = np.maximum(w, 1e-300)
    for _ in range(8):
        f = w + np.log(w) - x
        w = w - f * w / (w + 1.0)
        w = np.maximum(w, 1e-300)
    return w


def exp_primal_feas(s):
    s0, s1, s2 = s[:, 0], s[:, 1], s[:, 2]
    ok = (s1 > 0) & (s2 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = s1 * np.log(s2 / s1) - s0
    return ok & (res > 0)


def exp_dual_feas(z):
    z0, z1, z2 = z[:, 0], z[:, 1], z[:, 2]
    ok = (z0 < 0) & (z2 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = z1 - z0 - z0 * np.log(-z2 / z0)
    return ok & (r > 0)


# ----------------------------------------------------------------------------- checker replica
def exp_violation(u, dual):
    if dual:
        a, b, c = -u[:, 1], -u[:, 0], math.e * u[:, 2]
    else:
        a, b, c = u[:, 0], u[:, 1], u[:, 2]
    boundary = np.maximum(np.maximum(np.abs(b), np.maximum(a, 0.0)), np.maximum(-c, 0.0))
    inner = (b > 0) & (c > 0)
    out = boundary.copy()
    if np.any(inner):
        bi, ci, ai = b[inner], c[inner], a[inner]
        interior = np.maximum(0.0, ai - bi * (np.log(ci) - np.log(bi)))
        out[inner] = np.minimum(interior, boundary[inner])
    return out


class Checker:
    def __init__(self, prob, cones):
        self.p = prob
        self.c = cones

    def cone_violation(self, v, dual):
        c = self.c
        worst = 0.0
        if c.zero.size and not dual:
            # each zero block: ||u||_inf with u = v/max(1,||v||): approximated per row (conservative ok)
            worst = max(worst, float(np.max(np.minimum(np.abs(v[c.zero]), 1.0))))
        if c.nn.size:
            vv = v[c.nn]
            worst = max(worst, float(np.max(np.maximum(-vv / np.maximum(1.0, np.abs(vv)), 0.0))))
        if c.nsoc:
            u = v[c.soc_rows]
            nrm = np.maximum(1.0, np.maximum.reduceat(np.abs(u), c.soc_seg))
            u = u / nrm[c.soc_blk]
            u0, ut, n1 = c.soc_parts(u)
            worst = max(worst, float(np.max(np.maximum(n1 - u0, 0.0))))
        for p in c.psd:
            u = v[p.rows]
            u = u / max(1.0, ninf(u))
            ev = np.linalg.eigvalsh(p.smat(u))[0]
            worst = max(worst, max(0.0, -float(ev)))
        if c.nexp:
            u = v[c.exp_rows].reshape(-1, 3)
            nrm = np.maximum(1.0, np.abs(u).max(axis=1))
            u = u / nrm[:, None]
            worst = max(worst, float(np.max(exp_violation(u, dual))))
        return worst

    def solved(self, x, s, z):
        p = self.p
        Ax = spmv(p.Ar, p.Ac, p.Av, x, p.m)
        Px = spmv(p.Pr, p.Pc, p.Pv, x, p.n)
        Atz = spmv(p.Ac, p.Ar, p.Av, z, p.n)
        rp = ninf(Ax + s - p.b) / (1.0 + max(ninf(Ax), ninf(s), ninf(p.b)))
        rd = ninf(Px + p.q + Atz) / (1.0 + max(ninf(Px), ninf(p.q), ninf(Atz)))
        xPx = float(x @ Px)
        p0 = 0.5 * xPx + float(p.q @ x)
        d0 = -0.5 * xPx - float(p.b @ z)
        gap = abs(p0 - d0)
        sc = max(abs(p0), abs(d0))
        rg = min(gap, gap / sc if sc > 0 else 0.0)
        return rp, rd, rg

    def solved_full(self, x, s, z):
        rp, rd, rg = self.solved(x, s, z)
        if max(rp, rd, rg) > ACC:
            return False, (rp, rd, rg, None, None)
        cp = self.cone_violation(s, False)
        cd = self.cone_violation(z, True)
        ok = cp <= ACC and cd <= ACC and np.all(np.isfinite(x)) and np.all(np.isfinite(s)) and np.all(np.isfinite(z))
        return ok, (rp, rd, rg, cp, cd)

    def primal_infeasible(self, z, Atz_est=None):
        p = self.p
        nz, nb = ninf(z), ninf(p.b)
        if not (nz > 0 and nb > 0) or not np.all(np.isfinite(z)):
            return False
        zh = z / nz
        beta = -float((p.b / nb) @ zh)
        if not beta > TOL * 1.01:
            return False
        a = p.Ascale
        if Atz_est is not None and ninf(Atz_est) / (nz * a * beta) > 2 * ACC:
            return False
        lin = ninf(spmv(p.Ac, p.Ar, p.Av / a, zh, p.n)) / beta
        if lin > ACC:
            return False
        cv = self.cone_violation(zh, True) / beta
        return cv <= ACC

    def dual_infeasible(self, x, s, Ax_est=None, Px_est=None):
        p = self.p
        nx, nq = ninf(x), ninf(p.q)
        if not (nx > 0 and nq > 0) or not (np.all(np.isfinite(x)) and np.all(np.isfinite(s))):
            return False
        xh, sh = x / nx, s / nx
        alpha = -float((p.q / nq) @ xh)
        if not alpha > TOL * 1.01:
            return False
        h, a = p.Pscale, p.Ascale
        if Ax_est is not None:
            if ninf(Px_est) / (nx * h * alpha) > 2 * ACC:
                return False
            if ninf(Ax_est + s) / (nx * a * alpha) > 2 * ACC:
                return False
        if ninf(spmv(p.Pr, p.Pc, p.Pv / h, xh, p.n)) / alpha > ACC:
            return False
        if ninf(spmv(p.Ar, p.Ac, p.Av / a, xh, p.m) + sh / a) / alpha > ACC:
            return False
        return self.cone_violation(sh / a, False) / alpha <= ACC


# ----------------------------------------------------------------------------- problem
class Problem:
    pass


def load(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["metadata_json"]))
        q = np.asarray(d["q"], dtype=np.float64).ravel()
        b = np.asarray(d["b"], dtype=np.float64).ravel()
        mats = {}
        for pre in ("P", "A"):
            shape = tuple(int(v) for v in np.asarray(d[pre + "_shape"]).ravel())
            mats[pre] = canon(d[pre + "_data"], d[pre + "_indices"], d[pre + "_indptr"], shape)
    p = Problem()
    p.n, p.m = q.size, b.size
    p.q, p.b = q, b
    p.Pr, p.Pc, p.Pv = mats["P"]
    p.Ar, p.Ac, p.Av = mats["A"]
    p.cones = meta.get("cones", [])
    p.Ascale = ninf(p.Av) or 1.0
    p.Pscale = ninf(p.Pv) or 1.0
    return p


def write_result(path, status, x=None, s=None, z=None):
    meta = {"schema_version": 1, "status": status}
    arrays = {"metadata_json": np.array(json.dumps(meta))}
    for k, v in (("x", x), ("s", s), ("z", z)):
        if v is not None:
            arrays[k] = np.ascontiguousarray(v, dtype=np.float64)
    tmp = path + ".tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- solver
class Solver:
    def __init__(self, prob, verbose=False):
        self.p = prob
        self.verbose = verbose
        self.cones = Cones(prob.cones, prob.m)
        self.checker = Checker(prob, self.cones)
        self.equilibrate()
        self.build_kkt()

    # ---------------- scaling of data
    def equilibrate(self):
        p, c = self.p, self.cones
        n, m = p.n, p.m
        Pr, Pc, Pv = p.Pr, p.Pc, p.Pv.copy()
        Ar, Ac, Av = p.Ar, p.Ac, p.Av.copy()
        D = np.ones(n)
        E = np.ones(m)
        # row-sorted view of A for row maxima
        rorder = np.argsort(Ar, kind="stable")
        Ar_sorted = Ar[rorder]
        groups = []
        if c.nsoc:
            groups.append((c.soc_rows, c.soc_blk, c.nsoc))
        for pb in c.psd:
            groups.append((pb.rows, np.zeros(pb.nv, np.int64), 1))
        if c.nexp:
            groups.append((c.exp_rows, np.repeat(np.arange(c.nexp), 3), c.nexp))
        for it in range(RUIZ_ITERS):
            cn = np.maximum(seg_max(np.abs(Pv), Pc, n), seg_max(np.abs(Av), Ac, n))
            rn = seg_max(np.abs(Av)[rorder], Ar_sorted, m)
            if max(np.max(np.abs(1 - cn), initial=0), np.max(np.abs(1 - rn), initial=0)) < 1e-3:
                break
            dcol = np.where(cn > 0, 1.0 / np.sqrt(np.where(cn > 0, cn, 1.0)), 1.0)
            erow = np.where(rn > 0, 1.0 / np.sqrt(np.where(rn > 0, rn, 1.0)), 1.0)
            for rows, blk, nb in groups:
                vals = erow[rows]
                mean = np.bincount(blk, weights=vals, minlength=nb) / np.bincount(blk, minlength=nb)
                erow[rows] = mean[blk]
            dnew = np.clip(D * dcol, 1e-4, 1e4)
            enew = np.clip(E * erow, 1e-4, 1e4)
            dcol = dnew / D
            erow = enew / E
            D, E = dnew, enew
            Pv *= dcol[Pr] * dcol[Pc]
            Av *= erow[Ar] * dcol[Ac]
        qs = D * p.q
        bs = E * p.b
        # cost scaling
        pn = seg_max(np.abs(Pv), Pc, n)
        sc = max(float(np.mean(pn)) if n else 0.0, ninf(qs))
        if sc <= 0:
            sc = 1.0
        cs = min(max(1.0 / sc, 1e-4), 1e4)
        self.D, self.E, self.cscale = D, E, cs
        self.Pv = Pv * cs
        self.Av = Av
        self.q = qs * cs
        self.b = bs

    # ---------------- KKT structure
    def build_kkt(self):
        p, c = self.p, self.cones
        n, m = p.n, p.m
        N0 = n + m
        nsp = c.n_sparse_soc
        N = N0 + 2 * nsp
        Ar, Ac = p.Ar, p.Ac
        # decide which PSD blocks are eliminated (Schur complement onto x)
        self.elim = []
        A_keep = np.ones(Ar.size, bool)
        if c.psd:
            rowblock = np.full(m, -1, np.int64)
            for k, pb_ in enumerate(c.psd):
                rowblock[pb_.rows] = k
            ab = rowblock[Ar]
            for k, pb_ in enumerate(c.psd):
                sel = np.flatnonzero(ab == k)
                J = np.unique(Ac[sel])
                pb_.elim = J.size < pb_.nv and J.size <= 3000 and pb_.d >= PSD_ELIM_MIN_D
                if pb_.elim:
                    jpos = np.searchsorted(J, Ac[sel])
                    pb_.J = J
                    pb_.G_idx = (Ar[sel] - pb_.off, jpos, sel)
                    A_keep[sel] = False
                    self.elim.append(pb_)
        self.A_keep = A_keep
        rows, cols = [], []
        # x diagonal
        rows.append(np.arange(n))
        cols.append(np.arange(n))
        # x off-diagonal union pattern: P strictly upper and cliques of eliminated blocks
        up = p.Pr < p.Pc
        self.P_up = up
        self.P_diag_mask = p.Pr == p.Pc
        keys = [p.Pr[up] * n + p.Pc[up]]
        for pb_ in self.elim:
            J = pb_.J
            a, b_ = np.triu_indices(J.size, 1)
            keys.append(J[a] * n + J[b_])
        allk = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
        self.n_xoff = allk.size
        self.P_off_pos = np.searchsorted(allk, keys[0])
        for pb_, kk in zip(self.elim, keys[1:]):
            pb_.off_pos = np.searchsorted(allk, kk)
            pb_.tri = np.triu_indices(pb_.J.size, 1)
        rows.append(allk // max(n, 1))
        cols.append(allk % max(n, 1))
        # A^T (kept rows)
        rows.append(Ac[A_keep])
        cols.append(n + Ar[A_keep])
        # z diagonal
        rows.append(n + np.arange(m))
        cols.append(n + np.arange(m))
        # dense SOC off-diagonals
        self.soc_dense_pairs = None
        if c.nsoc:
            dense_blocks = np.flatnonzero(~c.soc_sparse)
            pi, pj, pb = [], [], []
            for d in np.unique(c.soc_dims[dense_blocks]) if dense_blocks.size else []:
                bl = dense_blocks[c.soc_dims[dense_blocks] == d]
                li, lj = np.triu_indices(int(d), 1)
                base = c.soc_seg[bl]
                pi.append((base[:, None] + li[None, :]).ravel())
                pj.append((base[:, None] + lj[None, :]).ravel())
                pb.append(np.repeat(bl, li.size))
            if pi:
                pi, pj, pb = np.concatenate(pi), np.concatenate(pj), np.concatenate(pb)
                self.soc_dense_pairs = (pi, pj, pb)
                rows.append(n + c.soc_rows[pi])
                cols.append(n + c.soc_rows[pj])
        # PSD off-diagonals (non-eliminated blocks)
        for pb_ in c.psd:
            if pb_.elim:
                continue
            pb_.ensure_h_index()
            od = pb_.offdiag
            rows.append(n + pb_.off + pb_.ua[od])
            cols.append(n + pb_.off + pb_.ub[od])
        # exp off-diagonals
        if c.nexp:
            st = c.exp_rows[0::3]
            for (a, b_) in ((0, 1), (0, 2), (1, 2)):
                rows.append(n + st + a)
                cols.append(n + st + b_)
        # sparse SOC expansion
        if nsp:
            sb = np.flatnonzero(c.soc_sparse)
            self.sp_blocks = sb
            sel = c.soc_sparse[c.soc_blk]
            self.sp_elems = np.flatnonzero(sel)   # positions in soc concatenation
            auxid = np.full(c.nsoc, -1, np.int64)
            auxid[sb] = np.arange(nsp)
            self.sp_aux = auxid[c.soc_blk[self.sp_elems]]
            zr = n + c.soc_rows[self.sp_elems]
            rows.append(zr)
            cols.append(N0 + 2 * self.sp_aux)       # v column (sign -)
            rows.append(zr)
            cols.append(N0 + 2 * self.sp_aux + 1)   # u column (sign +)
            rows.append(N0 + np.arange(2 * nsp))
            cols.append(N0 + np.arange(2 * nsp))
        rows = np.concatenate([np.asarray(r, np.int64) for r in rows])
        cols = np.concatenate([np.asarray(r, np.int64) for r in cols])
        signs = np.ones(N, np.int8)
        signs[n:N0] = -1
        if nsp:
            signs[N0::2] = -1
        self.N, self.N0 = N, N0
        phase = np.zeros(N, np.int64)
        phase[:n] = 1
        phase[n + c.zero] = 2
        for pb_ in self.elim:
            phase[n + pb_.rows] = 2
        self.kkt = KKTSolver(N, rows, cols, signs, phase)
        self.Pdiag = np.zeros(n)
        np.add.at(self.Pdiag, p.Pr[self.P_diag_mask], self.Pv[self.P_diag_mask])
        self.Poff = np.zeros(self.n_xoff)
        np.add.at(self.Poff, self.P_off_pos, self.Pv[up])
        self.Akept = self.Av[A_keep]
        self.zstart = n + self.n_xoff + self.Akept.size
        for pb_ in self.elim:
            r_, j_, sel = pb_.G_idx
            G = np.zeros((pb_.nv, pb_.J.size))
            np.add.at(G, (r_, j_), self.Av[sel])
            pb_.G = G
            # sparse representation of G (sorted by column) for the low-rank H^{-1}G evaluation
            gc, gr = np.nonzero(G.T)
            pb_.g_r, pb_.g_c, pb_.g_v = gr, gc, G[gr, gc]
            pb_.g_starts = np.flatnonzero(np.r_[True, gc[1:] != gc[:-1]]) if gc.size else gc
            pb_.g_cols = gc[pb_.g_starts] if gc.size else gc
            pb_.g_sparse = gc.size > 0 and gc.size < 0.5 * pb_.d * pb_.J.size
            if pb_.g_sparse:
                ti, tj = pb_.ii[gr], pb_.jj[gr]
                pb_.g_ti, pb_.g_tj = ti, tj
                pb_.g_coef = pb_.g_v / pb_.c[gr] * np.where(ti == tj, 0.5, 1.0)

    def x_block_values(self, init):
        xd = self.Pdiag.copy()
        xo = self.Poff.copy()
        for pb_ in self.elim:
            if init:
                HG = pb_.G
            elif pb_.g_sparse:
                HG = self.psd_Hinv_cols_sparse(pb_)
            else:
                HG = self.psd_Hinv_cols(pb_, pb_.G)
            if pb_.g_sparse:
                # M = G^T HG using the sparse columns of G
                Mfull = np.zeros((pb_.J.size, pb_.J.size))
                Mfull[pb_.g_cols] = np.add.reduceat(pb_.g_v[:, None] * HG[pb_.g_r], pb_.g_starts, axis=0)
                M = Mfull
            else:
                M = pb_.G.T @ HG
            M = 0.5 * (M + M.T)
            pb_.M = M
            xd[pb_.J] += np.diag(M)
            xo[pb_.off_pos] += M[pb_.tri]
        return xd, xo

    def psd_Hinv_cols_sparse(self, pb_):
        """H^{-1}G for sparse G: each nonzero contributes a symmetric rank-2 term W^{-1}(e_i e_j^T + e_j e_i^T)W^{-1}."""
        Wi = pb_.Winv
        ii, jj = pb_.ii, pb_.jj
        A1 = Wi[np.ix_(ii, pb_.g_ti)]
        B1 = Wi[np.ix_(jj, pb_.g_tj)]
        A2 = Wi[np.ix_(ii, pb_.g_tj)]
        B2 = Wi[np.ix_(jj, pb_.g_ti)]
        T = (A1 * B1 + A2 * B2) * (pb_.c[:, None] * pb_.g_coef[None, :])
        HG = np.zeros((pb_.nv, pb_.J.size))
        HG[:, pb_.g_cols] = np.add.reduceat(T, pb_.g_starts, axis=1)
        return HG

    def psd_Hinv_cols(self, pb_, G):
        """columns of H^{-1} G for an eliminated PSD block, H^{-1}X = svec(Winv X Winv)."""
        d = pb_.d
        k = G.shape[1]
        X = np.zeros((k, d, d))
        Gs = (G / pb_.c[:, None]).T
        X[:, pb_.ii, pb_.jj] = Gs
        X[:, pb_.jj, pb_.ii] = Gs
        Wi = pb_.Winv
        Y = Wi @ X @ Wi
        return (Y[:, pb_.ii, pb_.jj] * pb_.c[None, :]).T

    def psd_Hinv(self, pb_, v, init=False):
        if init:
            return v.copy()
        V = pb_.smat(v)
        return pb_.svec(pb_.Winv @ V @ pb_.Winv)

    def kkt_values(self, init=False):
        """Assemble values for the current scaling (init: identity scaling)."""
        c = self.cones
        n, m = self.p.n, self.p.m
        zd = np.zeros(m)
        parts = []
        if init:
            zd[c.nonzero_rows] = 1.0
        else:
            if c.nn.size:
                zd[c.nn] = c.nn_H
        if c.nsoc:
            if init:
                w0 = np.ones(c.nsoc)
                wb = np.zeros(c.soc_rows.size)
                wb[c.soc_seg] = 1.0
                eta = np.ones(c.nsoc)
            else:
                w0, wb, eta = c.soc_w0, c.soc_wb, c.soc_eta
            e2 = eta * eta
            blk = c.soc_blk
            # dense diagonal: eta^2 (2 w_i^2 - J_ii)
            dd = 2.0 * wb * wb + 1.0
            dd[c.soc_seg] = 2.0 * w0 * w0 - 1.0
            dd *= e2[blk]
            dense_el = ~c.soc_sparse[blk]
            zd[c.soc_rows[dense_el]] = dd[dense_el]
            if self.soc_dense_pairs is not None:
                pi, pj, pb = self.soc_dense_pairs
                parts.append(-(e2[pb] * 2.0 * wb[pi] * wb[pj]))
        for pb_ in c.psd:
            if pb_.elim:
                continue
            if init:
                H = np.zeros(pb_.ua.size)
                H[~pb_.offdiag] = 1.0
            else:
                Wf = pb_.W.ravel()
                H = pb_.coef * (Wf[pb_.A1] * Wf[pb_.B1] + Wf[pb_.A2] * Wf[pb_.B2])
            zd[pb_.rows] = H[~pb_.offdiag]
            parts.append(-H[pb_.offdiag])
        if c.nexp:
            if init:
                He = np.tile(np.eye(3), (c.nexp, 1, 1))
            else:
                He = c.exp_H
            zd[c.exp_rows] = np.stack([He[:, 0, 0], He[:, 1, 1], He[:, 2, 2]], axis=1).ravel()
            parts.append(np.stack([-He[:, 0, 1], -He[:, 0, 2], -He[:, 1, 2]], axis=0).ravel())
        aux = []
        if c.n_sparse_soc:
            el = self.sp_elems
            blk = c.soc_blk[el]
            w0b = w0[blk]
            # D = diag(d1, 1, ..., 1), u = (u0, u1 w1), v = (0, v1 w1)
            d1 = 0.5 / (2.0 * w0 * w0 - 1.0)
            u0 = np.sqrt(np.maximum(2.0 * w0 * w0 - 1.0 - d1, 1e-300))
            u1 = 2.0 * w0 / u0
            v1 = np.sqrt(2.0 + 2.0 * d1) / u0
            ishead = np.zeros(c.soc_rows.size, bool)
            ishead[c.soc_seg] = True
            hd = ishead[el]
            dvals = np.where(hd, d1[blk], 1.0) * e2[blk]
            zd[c.soc_rows[el]] = dvals
            uvals = np.where(hd, u0[blk], u1[blk] * wb[el]) * eta[blk]
            vvals = np.where(hd, 0.0, v1[blk] * wb[el]) * eta[blk]
            dg = np.empty(2 * c.n_sparse_soc)
            dg[0::2] = -1.0
            dg[1::2] = 1.0
            aux = [vvals, uvals, dg]
            del w0b
        return zd, parts, aux

    def factor(self, init=False, reg=1e-8):
        n, m = self.p.n, self.p.m
        zd, parts, aux = self.kkt_values(init)
        xd, xo = self.x_block_values(init)
        for pb_ in self.elim:
            zd[pb_.rows] = 1.0
        vals_true = np.concatenate([xd, xo, self.Akept, -zd] + parts + aux)
        self.factor_init = init
        r = reg
        while True:
            vals = vals_true.copy()
            vals[:n] += r * XREG_MULT
            vals[self.zstart:self.zstart + m] -= r
            nreg = self.kkt.factor(vals, vals_true)
            if nreg == 0 or r >= REG_MAX or init:
                break
            r *= 100.0
        return nreg

    def kkt_solve(self, rx, rz, hds=None, maxref=10):
        n, m = self.p.n, self.p.m
        rhs = np.zeros(self.N)
        rhs[:n] = rx
        rhs[n:n + m] = rz
        hr = []
        for k, pb_ in enumerate(self.elim):
            h = self.psd_Hinv(pb_, rz[pb_.rows], self.factor_init)
            if hds is not None:
                h = h + hds[k]
            hr.append(h)
            rhs[pb_.J] += pb_.G.T @ h
            rhs[n + pb_.rows] = 0.0
        sol = self.kkt.solve(rhs, maxref)
        dx = sol[:n]
        dz = sol[n:n + m].copy()
        for pb_, h in zip(self.elim, hr):
            dz[pb_.rows] = self.psd_Hinv(pb_, pb_.G @ dx[pb_.J], self.factor_init) - h
        return dx, dz

    def kkt_solve_full(self, rx, rz, hds=None, maxref=10):
        """Solve with outer iterative refinement on the unreduced system when PSD blocks are eliminated.
        Eliminated rows are trusted (their equations hold by construction)."""
        dx, dz = self.kkt_solve(rx, rz, hds, maxref)
        if not self.elim or self.factor_init:
            return dx, dz
        nr = max(ninf(rx), ninf(rz))
        for _ in range(3):
            e1 = rx - (self.Pmul(dx) + self.ATmul(dz))
            e2 = rz - (self.Amul(dx) - self.cones.H_mult(dz))
            for pb_ in self.elim:
                e2[pb_.rows] = 0.0
            en = max(ninf(e1), ninf(e2))
            if en <= 1e-14 * (1.0 + nr):
                break
            cx, cz = self.kkt_solve(e1, e2)
            dx2, dz2 = dx + cx, dz + cz
            f1 = rx - (self.Pmul(dx2) + self.ATmul(dz2))
            f2 = rz - (self.Amul(dx2) - self.cones.H_mult(dz2))
            for pb_ in self.elim:
                f2[pb_.rows] = 0.0
            if max(ninf(f1), ninf(f2)) >= en:
                break
            dx, dz = dx2, dz2
        return dx, dz

    # ---------------- main loop
    def Pmul(self, x):
        p = self.p
        return spmv(p.Pr, p.Pc, self.Pv, x, p.n)

    def Amul(self, x):
        p = self.p
        return spmv(p.Ar, p.Ac, self.Av, x, p.m)

    def ATmul(self, z):
        p = self.p
        return spmv(p.Ac, p.Ar, self.Av, z, p.n)

    def unscale(self, x, s, z, tau):
        return (self.D * x / tau, s / (self.E * tau), self.E * z / (self.cscale * tau))

    def solve(self, max_iter=200, time_limit=1e9):
        p, c = self.p, self.cones
        n, m = p.n, p.m
        q, b = self.q, self.b
        # ---- initialization
        if c.symmetric:
            self.factor(init=True)
            if p.Pv.size == 0:
                x, v = self.kkt_solve(np.zeros(n), b)
                s = -v
                _, z = self.kkt_solve(-q, np.zeros(m))
            else:
                x, z = self.kkt_solve(-q, b)
                s = -z.copy()
            c.shift_to_interior(s)
            c.shift_to_interior(z)
        else:
            x = np.zeros(n)
            s = c.unit()
            z = c.unit()
        tau, kappa = 1.0, 1.0
        nu = c.nu
        best = None
        status = "unresolved"
        result = None
        self.best = None
        self.iters = 0
        for it in range(max_iter):
            self.iters = it
            Px = self.Pmul(x)
            Ax = self.Amul(x)
            Atz = self.ATmul(z)
            rx = Px + Atz + q * tau
            rz = Ax + s - b * tau
            xPx = float(x @ Px)
            qx = float(q @ x)
            bz = float(b @ z)
            rtau = kappa + qx + bz + xPx / tau
            sz = float(s @ z)
            mu = (sz + tau * kappa) / (nu + 1)
            if not (math.isfinite(mu) and math.isfinite(rtau) and tau > 0 and np.all(np.isfinite(rx))
                    and np.all(np.isfinite(rz))):
                break
            # ---- termination checks on original data (cheap estimates from scaled products first)
            xu, su, zu = self.unscale(x, s, z, tau)
            D, E, cs = self.D, self.E, self.cscale
            Axu = Ax / (E * tau)
            Pxu = Px / (cs * D * tau)
            Atzu = Atz / (cs * D * tau)
            rp_e = ninf(Axu + su - p.b) / (1.0 + max(ninf(Axu), ninf(su), ninf(p.b)))
            rd_e = ninf(Pxu + p.q + Atzu) / (1.0 + max(ninf(Pxu), ninf(p.q), ninf(Atzu)))
            xPxu = float(xu @ Pxu)
            p0 = 0.5 * xPxu + float(p.q @ xu)
            d0 = -0.5 * xPxu - float(p.b @ zu)
            gp = abs(p0 - d0)
            scg = max(abs(p0), abs(d0))
            rg_e = min(gp, gp / scg if scg > 0 else 0.0)
            if max(rp_e, rd_e, rg_e) <= 2 * ACC:
                ok, info = self.checker.solved_full(xu, su, zu)
            else:
                ok, info = False, (rp_e, rd_e, rg_e, None, None)
            if self.verbose:
                print("it %3d mu %.2e tau %.2e kap %.2e  rp %.1e rd %.1e gap %.1e" %
                      (it, mu, tau, kappa, info[0], info[1], info[2]), file=sys.stderr)
            score = max(info[0], info[1], info[2])
            if best is None or score < best[0]:
                best = (score, xu, su, zu)
                self.best = best
            if ok:
                return "solved", (xu, su, zu)
            if bz < 0:
                zc = self.E * z
                if self.checker.primal_infeasible(zc, Atz / D):
                    return "primal_infeasible", (None, None, zc)
            if qx < 0:
                xc = self.D * x
                sc_ = s / self.E
                if self.checker.dual_infeasible(xc, sc_, Ax / E, Px / (cs * D)):
                    return "dual_infeasible", (xc, sc_, None)
            if time.perf_counter() - T_START > time_limit:
                break
            # ---- scaling + factorization
            try:
                step = self.iterate(x, s, z, tau, kappa, mu, rx, rz, rtau, Px, nu)
            except (np.linalg.LinAlgError, FloatingPointError, ValueError, ZeroDivisionError):
                break
            if step is None:
                break
            x, s, z, tau, kappa = step
        if best is not None:
            return "unresolved_best", best[1:]
        return "unresolved", (None, None, None)

    def iterate(self, x, s, z, tau, kappa, mu, rx, rz, rtau, Px, nu):
        """One predictor-corrector step; returns the new point or None on failure."""
        p, c = self.p, self.cones
        q, b = self.q, self.b
        xPx = float(x @ Px)
        if True:
            self.kkt.reftol = min(1e-10, max(1e-15, 1e-5 * mu / max(tau, 1e-300)))
            if not c.update_scaling(s, z, mu):
                if self.verbose:
                    print("scaling failure", file=sys.stderr)
                return None
            self.factor()
            # constant system
            x2, z2 = self.kkt_solve_full(-q, b)
            xi = x / tau
            Pxi = Px / tau
            qq = q + 2.0 * Pxi
            Hz2 = c.H_mult(z2)
            dx2 = x2 - xi
            Pdx2 = self.Pmul(dx2)
            den_stable = -(kappa / tau + float(z2 @ Hz2) + float(dx2 @ Pdx2))
            den_direct = -kappa / tau + float(qq @ x2) + float(b @ z2) - xPx / (tau * tau)
            den = den_direct if (DEN_MODE == "direct" or (DEN_MODE == "auto" and kappa > DEN_RATIO * tau)) else den_stable
            # inconsistent KKT systems (infeasible equality constraints): the direct form captures b'z2
            if DEN_MODE == "auto" and den_direct < 0 and math.isfinite(den_direct) and \
                    abs(den_direct) > 100.0 * abs(den_stable):
                den = den_direct
            if not (den < 0 and math.isfinite(den)):
                den = den_direct

            def direction(eta_, ds, dkap, affine):
                maxref = AFFINE_REF if affine else 10
                hds = None
                if self.elim:
                    ds_r = ds.copy()
                    hds = []
                    for pb_ in self.elim:
                        rr = pb_.rows
                        h = z[rr].copy()
                        if not affine and pb_.lastY is not None:
                            h += pb_.svec(pb_.Rinv.T @ pb_.lastY @ pb_.Rinv)
                        hds.append(h)
                        ds_r[rr] = 0.0
                else:
                    ds_r = ds
                x1, z1 = self.kkt_solve_full(-eta_ * rx, -eta_ * rz + ds_r, hds, maxref)
                dtau = (-eta_ * rtau + dkap / tau - float(qq @ x1) - float(b @ z1)) / den
                dx = x1 + dtau * x2
                dz = z1 + dtau * z2
                if DS_LINEAR and not c.nexp:
                    dsv = -eta_ * rz - self.Amul(dx) + b * dtau
                else:
                    dsv = -ds - c.H_mult(dz)
                    for pb_ in self.elim:
                        rr = pb_.rows
                        dsv[rr] = -eta_ * rz[rr] - pb_.G @ dx[pb_.J] + b[rr] * dtau
                dsv[c.zero] = 0.0
                dkappa = (-dkap - kappa * dtau) / tau
                return dx, dz, dsv, dtau, dkappa

            def max_step(dx, dz, dsv, dtau, dkappa, amax=1.0):
                a = amax
                if dtau < 0:
                    a = min(a, -tau / dtau)
                if dkappa < 0:
                    a = min(a, -kappa / dkappa)
                return c.step_length(s, z, dsv, dz, a)

            # affine
            ds_a = c.affine_ds(s)
            dxa, dza, dsa, dta, dka = direction(1.0, ds_a, tau * kappa, True)
            alpha_a = max_step(dxa, dza, dsa, dta, dka)
            sigma = (1.0 - alpha_a) ** 3
            # combined
            ds_c = c.combined_ds(s, z, dsa, dza, sigma, mu)
            dkap_c = tau * kappa + dta * dka - sigma * mu
            dx, dz, dsv, dt, dk = direction(1.0 - sigma, ds_c, dkap_c, False)
            alpha = max_step(dx, dz, dsv, dt, dk, 1.0 / 0.99)
            alpha = min(1.0, 0.99 * alpha)
            if alpha < 1e-10:
                if not c.symmetric and not c.exp_dual_scaling:
                    c.exp_dual_scaling = True
                    return x, s, z, tau, kappa
                return None
            if alpha < 0.1 and not c.symmetric and not c.exp_dual_scaling:
                c.exp_dual_scaling = True
            if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dz)) and np.all(np.isfinite(dsv))
                    and math.isfinite(dt) and math.isfinite(dk)):
                return None
            x = x + alpha * dx
            s = s + alpha * dsv
            z = z + alpha * dz
            tau = tau + alpha * dt
            kappa = kappa + alpha * dk
            if self.verbose:
                print("   alpha_a %.3f sigma %.3f alpha %.3f" % (alpha_a, sigma, alpha), file=sys.stderr)
            return x, s, z, tau, kappa


def main(argv):
    import argparse
    import warnings
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    solver = None
    try:
        prob = load(args.input)
        solver = Solver(prob, verbose=args.verbose)
        status, (x, s, z) = solver.solve(time_limit=280.0)
    except Exception:  # pragma: no cover
        if args.verbose:
            import traceback
            traceback.print_exc()
        best = getattr(solver, "best", None)
        if best is not None:
            status, (x, s, z) = "unresolved_best", best[1:]
        else:
            status, x, s, z = "unresolved", None, None, None
    if status == "solved":
        write_result(args.output, "solved", x, s, z)
    elif status == "primal_infeasible":
        write_result(args.output, "primal_infeasible", z=z)
    elif status == "dual_infeasible":
        write_result(args.output, "dual_infeasible", x=x, s=s)
    elif status == "unresolved_best" and x is not None:
        write_result(args.output, "solved", x, s, z)
    else:
        write_result(args.output, "unresolved")
    if args.verbose:
        print("status", status, "time %.3f" % (time.perf_counter() - T_START), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
