#!/usr/bin/env python3
"""Conic solver: primal-dual interior point method.

Problem:  min 1/2 x'Px + q'x + c0   s.t.  A x + s = b,  s in K
Cones: zero, nonnegative, second-order, psd, exponential.

Symmetric cones use Nesterov-Todd scaling; the exponential cone uses the
primal barrier Hessian as scaling.  Pure LPs (zero + nonnegative, P = 0) are
routed to HiGHS through scipy.optimize.linprog, including LP based
infeasibility certificates.
"""
import sys
import os
import json
import time

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from scipy.sparse.linalg import splu

T0 = time.time()
SQ2 = float(np.sqrt(2.0))
EPS = 1e-8
DEBUG = bool(os.environ.get('CONIC_DEBUG'))


def dbg(*a):
    if DEBUG:
        sys.stderr.write(' '.join(str(x) for x in a) + '\n')
        sys.stderr.flush()


def norm_inf(v):
    return float(np.max(np.abs(v))) if v.size else 0.0


# ----------------------------------------------------------------- svec utils
def tri_idx(d):
    ii = np.empty(d * (d + 1) // 2, dtype=np.int64)
    jj = np.empty_like(ii)
    p = 0
    for j in range(d):
        for i in range(j + 1):
            ii[p] = i
            jj[p] = j
            p += 1
    sc = np.where(ii < jj, SQ2, 1.0)
    return ii, jj, sc


def v2m(V, ii, jj, sc, d):
    """(N,k) svec rows -> (k,d,d) symmetric matrices."""
    k = V.shape[1]
    M = np.zeros((k, d, d))
    T = (V / sc[:, None]).T
    M[:, ii, jj] = T
    M[:, jj, ii] = T
    return M


def m2v(M, ii, jj, sc):
    return (M[:, ii, jj] * sc).T


# ------------------------------------------------------------------- checks
def cone_defect(v, cones, dual):
    """Max block defect as defined by the task (original row order)."""
    out = 0.0
    pos = 0
    for c in cones:
        t = c['type']
        d = int(c['dim'])
        size = d * (d + 1) // 2 if t == 'psd' else (3 if t == 'exponential' else d)
        blk = v[pos:pos + size]
        pos += size
        nb = norm_inf(blk)
        u = blk / max(1.0, nb)
        if t == 'zero':
            val = 0.0 if dual else norm_inf(u)
        elif t == 'nonnegative':
            val = max(0.0, float(-u.min()))
        elif t == 'soc':
            val = max(0.0, float(np.linalg.norm(u[1:]) - u[0]))
        elif t == 'psd':
            ii, jj, sc = tri_idx(d)
            M = v2m(u[:, None], ii, jj, sc, d)[0]
            val = max(0.0, float(-np.linalg.eigvalsh(M)[0]))
        else:
            if dual:
                a, b, cc = -u[1], -u[0], np.e * u[2]
            else:
                a, b, cc = u[0], u[1], u[2]
            B = max(abs(b), max(a, 0.0), max(-cc, 0.0))
            if b > 0 and cc > 0:
                val = min(B, max(0.0, a - b * (np.log(cc) - np.log(b))))
            else:
                val = B
        if val > out:
            out = val
    return out


def verify_solved(q, b, A, P, cones, x, s, z, tol):
    """Exact acceptance conditions of the task."""
    Ax = A @ x
    Px = P @ x if P.nnz else np.zeros_like(x)
    Atz = A.T @ z
    rp = norm_inf(Ax + s - b) / (1.0 + max(norm_inf(Ax), norm_inf(s), norm_inf(b)))
    rd = norm_inf(Px + q + Atz) / (1.0 + max(norm_inf(Px), norm_inf(q), norm_inf(Atz)))
    if not np.isfinite(rp) or not np.isfinite(rd):
        return False
    if rp > tol or rd > tol:
        return False
    ck = cone_defect(s, cones, False)
    ckz = cone_defect(z, cones, True)
    if ck > tol or ckz > tol:
        return False
    p0 = 0.5 * float(x @ Px) + float(q @ x)
    d0 = -0.5 * float(x @ Px) - float(b @ z)
    gap = abs(p0 - d0)
    if not (gap <= tol or gap <= tol * max(abs(p0), abs(d0))):
        return False
    return True


def _amat_scale(A):
    return float(np.max(np.abs(A.data))) if A.nnz else 1.0


def check_primal_infeasible(b, A, cones, z, tol=2e-9):
    nz = norm_inf(z)
    nb = norm_inf(b)
    if nz <= 0 or nb <= 0 or not np.isfinite(nz):
        return False
    zh = z / nz
    beta = -float((b / nb) @ zh)
    if not (beta > 1e-7):
        return False
    a = _amat_scale(A)
    r = norm_inf(A.T @ zh) / a
    if r / beta > tol:
        return False
    if cone_defect(zh, cones, True) / beta > tol:
        return False
    return True


def check_dual_infeasible(q, b, A, P, cones, x, s, tol=2e-9):
    nx = norm_inf(x)
    nq = norm_inf(q)
    if nx <= 0 or nq <= 0 or not np.isfinite(nx):
        return False
    xh = x / nx
    sh = s / nx
    alpha = -float((q / nq) @ xh)
    if not (alpha > 1e-7):
        return False
    h = _amat_scale(P)
    a = _amat_scale(A)
    if P.nnz and norm_inf(P @ xh) / h / alpha > tol:
        return False
    if norm_inf(A @ xh + sh / a) / alpha > tol:
        return False
    if cone_defect(sh / a, cones, False) / alpha > tol:
        return False
    return True


# --------------------------------------------------------------------- io
def load_input(path):
    d = np.load(path, allow_pickle=False)
    q = np.asarray(d['q'], dtype=float).ravel()
    b = np.asarray(d['b'], dtype=float).ravel()
    A = sp.csc_matrix((np.asarray(d['A_data'], dtype=float),
                       np.asarray(d['A_indices']),
                       np.asarray(d['A_indptr'])),
                      shape=tuple(int(v) for v in d['A_shape']))
    P = sp.csc_matrix((np.asarray(d['P_data'], dtype=float),
                       np.asarray(d['P_indices']),
                       np.asarray(d['P_indptr'])),
                      shape=tuple(int(v) for v in d['P_shape']))
    md = json.loads(str(d['metadata_json']))
    return q, b, A, P, md


def write_output(path, status, x=None, s=None, z=None, c0=0.0):
    md = {"schema_version": 1, "status": status}
    arr = {}
    if status == 'solved':
        arr['x'] = np.asarray(x, dtype=float)
        arr['s'] = np.asarray(s, dtype=float)
        arr['z'] = np.asarray(z, dtype=float)
    elif status == 'primal_infeasible':
        arr['z'] = np.asarray(z, dtype=float)
    elif status == 'dual_infeasible':
        arr['x'] = np.asarray(x, dtype=float)
        arr['s'] = np.asarray(s, dtype=float)
    arr['metadata_json'] = np.array(json.dumps(md))
    with open(path, 'wb') as f:
        np.savez(f, **arr)


# ------------------------------------------------------------- LP via HiGHS
def solve_lp(q, b, A, P, cones, deadline):
    """Pure LP (zero + nonnegative cones, P = 0) with HiGHS."""
    from scipy.optimize import linprog
    import warnings
    warnings.filterwarnings('ignore')
    m, n = A.shape
    zero_rows = []
    nn_rows = []
    pos = 0
    for c in cones:
        d = int(c['dim'])
        if c['type'] == 'zero':
            zero_rows.extend(range(pos, pos + d))
        else:
            nn_rows.extend(range(pos, pos + d))
        pos += d
    zr = np.array(zero_rows, dtype=int)
    nr = np.array(nn_rows, dtype=int)
    Acsr = A.tocsr()
    Aub = Acsr[nr]
    Aeq = Acsr[zr]
    bub = b[nr]
    beq = b[zr]
    opts = {'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10,
            'ipm_optimality_tolerance': 1e-12, 'presolve': True}
    res = linprog(q, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=(None, None),
                  method='highs', options=opts)
    dbg('highs status', res.status, res.message)
    if res.status == 0 and res.x is not None and np.all(np.isfinite(res.x)):
        x = np.asarray(res.x, dtype=float)
        s = b - A @ x
        s[zr] = 0.0
        z = np.zeros(m)
        if nr.size:
            z[nr] = -np.asarray(res.ineqlin.marginals, dtype=float)
        if zr.size:
            z[zr] = -np.asarray(res.eqlin.marginals, dtype=float)
        if verify_solved(q, b, A, P, cones, x, s, z, 3e-9):
            return ('solved', x, s, z)
        dbg('highs solution failed verification')
    # ---- certificates
    if res.status in (2, 3, 4) or res.status == 0:
        zc = lp_primal_certificate(b, A, nr, zr, cones, q)
        if zc is not None:
            return ('primal_infeasible', None, None, zc)
        xc, sc = lp_dual_certificate(q, b, A, P, nr, zr, cones)
        if xc is not None:
            return ('dual_infeasible', xc, sc, None)
    return None


def lp_primal_certificate(b, A, nr, zr, cones, q):
    from scipy.optimize import linprog
    m, n = A.shape
    Acsr = A.tocsr()
    mn, mz = nr.size, zr.size
    Aeq = sp.hstack([Acsr[nr].T.tocsr(), Acsr[zr].T.tocsr()], format='csc')
    c = np.concatenate([b[nr], b[zr]])
    bounds = [(0.0, 1.0)] * mn + [(-1.0, 1.0)] * mz
    try:
        res = linprog(c, A_eq=Aeq, b_eq=np.zeros(n), bounds=bounds, method='highs',
                      options={'primal_feasibility_tolerance': 1e-10,
                               'dual_feasibility_tolerance': 1e-10, 'presolve': False})
    except Exception:
        return None
    if res.status != 0 or res.x is None:
        return None
    z = np.zeros(m)
    z[nr] = res.x[:mn]
    z[zr] = res.x[mn:]
    if check_primal_infeasible(b, A, cones, z):
        return z
    return None


def lp_dual_certificate(q, b, A, P, nr, zr, cones):
    from scipy.optimize import linprog
    m, n = A.shape
    Acsr = A.tocsr()
    blocks = [Acsr[zr]]
    if P.nnz:
        blocks.append(P.tocsr())
    Aeq = sp.vstack(blocks, format='csc')
    try:
        res = linprog(q, A_ub=Acsr[nr], b_ub=np.zeros(nr.size), A_eq=Aeq,
                      b_eq=np.zeros(Aeq.shape[0]), bounds=(-1.0, 1.0), method='highs',
                      options={'primal_feasibility_tolerance': 1e-10,
                               'dual_feasibility_tolerance': 1e-10, 'presolve': False})
    except Exception:
        return None, None
    if res.status != 0 or res.x is None:
        return None, None
    x = np.asarray(res.x, dtype=float)
    s = -A @ x
    s[zr] = 0.0
    if check_dual_infeasible(q, b, A, P, cones, x, s):
        return x, s
    return None, None


# ---------------------------------------------------------------------- IPM
class IPM(object):
    def __init__(self, q, b, A, P, cones):
        self.q, self.b, self.A, self.P, self.cones = q, b, A, P, cones
        m, n = A.shape
        self.m, self.n = m, n
        TYPES = {'zero': 0, 'nonnegative': 1, 'soc': 2, 'psd': 3, 'exponential': 4}
        types = [c['type'] for c in cones]
        dims = [int(c['dim']) for c in cones]
        sizes = [d * (d + 1) // 2 if t == 'psd' else (3 if t == 'exponential' else d)
                 for t, d in zip(types, dims)]
        pos = np.concatenate([[0], np.cumsum(sizes)]) if sizes else np.zeros(1, dtype=int)
        keys = np.array([TYPES[t] for t in types])
        order = np.argsort(keys, kind='stable')
        perm = np.concatenate([np.arange(pos[i], pos[i + 1]) for i in order]) \
            if len(order) else np.zeros(0, dtype=int)
        self.perm = perm
        self.inv_perm = np.empty(m, dtype=np.int64)
        self.inv_perm[perm] = np.arange(m)
        self.Ai = A.tocsr()[perm] if m else A.tocsr()
        self.bi = b[perm]
        off = 0
        blocks = {0: [], 1: [], 2: [], 3: [], 4: []}
        for i in order:
            blocks[keys[i]].append((off, sizes[i], dims[i]))
            off += sizes[i]
        self.m_e = sum(x[1] for x in blocks[0])
        self.m_nn = sum(x[1] for x in blocks[1])
        self.nn0 = self.m_e
        self.nn1 = self.nn0 + self.m_nn
        self.soc_blocks = [(o, k) for o, k, d in blocks[2]]
        self.soc0 = self.nn1
        self.soc1 = self.soc0 + sum(k for o, k in self.soc_blocks)
        self.psd_blocks = [(o, d) for o, k, d in blocks[3]]
        self.psd0 = self.soc1
        self.psd1 = self.psd0 + sum(k for o, k, d in blocks[3])
        self.exp_starts = np.array([o for o, k, d in blocks[4]], dtype=np.int64)
        self.n_e = len(self.exp_starts)
        self.exp_idx = (self.exp_starts[:, None] + np.arange(3)[None, :]) if self.n_e else np.zeros((0, 3), dtype=np.int64)
        self.exp0 = self.psd1
        self.exp1 = self.exp0 + 3 * self.n_e
        Ai = self.Ai
        self.A_nn = Ai[self.nn0:self.nn1]
        self.At_nn = self.A_nn.T.tocsr()
        self.A_soc = Ai[self.soc0:self.soc1]
        self.At_soc = self.A_soc.T.tocsr()
        self.AtA_soc = (self.At_soc @ self.A_soc).tocsc() if self.soc_blocks else None
        self.A_exp = Ai[self.exp0:self.exp1]
        self.At_exp = self.A_exp.T.tocsr()
        self.A_e = Ai[:self.m_e]
        self.At_e = self.A_e.T.tocsr()
        # psd dense blocks
        self.psd_A = []
        self.psd_At = []
        self.psd_idx = {}
        for (o, d) in self.psd_blocks:
            N = d * (d + 1) // 2
            self.psd_idx[d] = tri_idx(d)
            Ad = Ai[o:o + N].toarray()
            self.psd_A.append(Ad)
            self.psd_At.append(sp.csr_matrix(Ad.T))
        # soc sparse structure for U (columns: [e0, w1] per block) and D blocks
        nb = len(self.soc_blocks)
        self.n_soc_blocks = nb
        if nb:
            indptr = np.zeros(2 * nb + 1, dtype=np.int64)
            idx = []
            p = 0
            for b_i, (o, k) in enumerate(self.soc_blocks):
                loc = o - self.soc0
                indptr[2 * b_i] = p
                idx.append(loc)
                p += 1
                indptr[2 * b_i + 1] = p
                idx.extend(range(loc + 1, loc + k))
                p += k - 1
            indptr[2 * nb] = p
            self.u_idx = np.array(idx, dtype=np.int64)
            self.u_indptr = indptr
            self.d_idx = np.repeat(np.arange(2 * nb) // 2 * 2, 2) + np.tile([0, 1], 2 * nb)
            self.d_indptr = np.arange(2 * nb + 1, dtype=np.int64) * 2
        ne = self.n_e
        if ne:
            cols = np.repeat(np.arange(3 * ne), 3)
            self.hexp_idx = (cols // 3) * 3 + np.tile([0, 1, 2], 3 * ne)
            self.hexp_indptr = np.arange(3 * ne + 1, dtype=np.int64) * 3
        self.m_sym = self.m_nn + (self.soc1 - self.soc0) + (self.psd1 - self.psd0)

    # ---------------------------------------------------------------- setup
    def init_point(self):
        m, n = self.m, self.n
        self.x = np.zeros(n)
        s = np.zeros(m)
        z = np.zeros(m)
        if self.m_nn:
            s[self.nn0:self.nn1] = 1.0
            z[self.nn0:self.nn1] = 1.0
        for (o, k) in self.soc_blocks:
            s[o] = 1.0
            z[o] = 1.0
        for (o, d) in self.psd_blocks:
            N = d * (d + 1) // 2
            ii, jj, sc = self.psd_idx[d]
            e = np.zeros(N)
            e[ii == jj] = 1.0
            s[o:o + N] = e
            z[o:o + N] = e
        if self.n_e:
            idx = self.exp_starts[:, None] + np.arange(3)[None, :]
            s[idx] = np.array([-1.0, 1.0, 2.0])
            z[idx] = np.array([-1.0, 0.0, 1.0])
        self.s = s
        self.z = z
        self.dls = np.zeros(m)
        self.dlz = np.zeros(m)
        self.psd_dls = [None] * len(self.psd_blocks)
        self.psd_dlz = [None] * len(self.psd_blocks)

    # -------------------------------------------------------------- scaling
    def update_scaling(self):
        s, z = self.s, self.z
        if self.m_nn:
            sn = s[self.nn0:self.nn1]
            zn = z[self.nn0:self.nn1]
            w = np.sqrt(sn / zn)
            self.w_nn = w
            self.lam_nn = w * sn
            self.hinv_nn = w * w
        self.soc_data = []
        for (o, k) in self.soc_blocks:
            sb = s[o:o + k]
            zb = z[o:o + k]
            d_s = sb[0] * sb[0] - float(sb[1:] @ sb[1:])
            d_z = zb[0] * zb[0] - float(zb[1:] @ zb[1:])
            if d_s <= 0 or d_z <= 0:
                raise RuntimeError('soc iterate not interior')
            rs = np.sqrt(d_s)
            rz = np.sqrt(d_z)
            sbn = sb / rs
            zbn = zb / rz
            gam = np.sqrt(max(1e-300, (1.0 + float(sbn @ zbn)) / 2.0))
            w0 = (zbn[0] + sbn[0]) / (2.0 * gam)
            w1 = (zbn[1:] - sbn[1:]) / (2.0 * gam)
            c = rz / rs
            sc = np.sqrt(c)
            C = np.array([[w0 - 1.0, 1.0], [1.0, 1.0 / (1.0 + w0)]])
            Uu = np.array([[1.0, 0.0], [0.0, float(w1 @ w1)]])
            D = 2.0 * C + C @ Uu @ C
            lam = sc * self._lam_apply(sb, w1, C)
            self.soc_data.append((w0, w1, C, D, c, sc, lam))
        self.psd_data = []
        for (o, d) in self.psd_blocks:
            N = d * (d + 1) // 2
            ii, jj, sc = self.psd_idx[d]
            S = v2m(s[o:o + N][:, None], ii, jj, sc, d)[0]
            Z = v2m(z[o:o + N][:, None], ii, jj, sc, d)[0]
            S = 0.5 * (S + S.T)
            Z = 0.5 * (Z + Z.T)
            es, Us = np.linalg.eigh(S)
            es = np.maximum(es, 1e-14 * max(1.0, es[-1]))
            Ssq = (Us * np.sqrt(es)) @ Us.T
            Sinv = (Us / np.sqrt(es)) @ Us.T
            M = Ssq @ Z @ Ssq
            M = 0.5 * (M + M.T)
            em, Um = np.linalg.eigh(M)
            em = np.maximum(em, 1e-14 * max(1.0, em[-1]))
            Msq = (Um * np.sqrt(em)) @ Um.T
            X = Sinv @ Msq @ Sinv
            X = 0.5 * (X + X.T)
            ex, Ux = np.linalg.eigh(X)
            ex = np.maximum(ex, 1e-14 * max(1.0, ex[-1]))
            R = (Ux * np.sqrt(ex)) @ Ux.T
            Rinv = (Ux / np.sqrt(ex)) @ Ux.T
            lam = R @ S @ R
            lam = 0.5 * (lam + lam.T)
            el, Ul = np.linalg.eigh(lam)
            el = np.maximum(el, 1e-14 * max(1.0, el[-1]))
            laminv = (Ul / el) @ Ul.T
            self.psd_data.append((R, Rinv, X, lam, laminv))
        if self.n_e:
            S3 = s[self.exp_idx]
            Z3 = z[self.exp_idx]
            u = S3[:, 0]
            v = S3[:, 1]
            w = S3[:, 2]
            lw = np.log(w / v)
            g = v * lw - u
            g = np.maximum(g, 1e-300)
            gg = np.stack([-np.ones_like(u), lw - 1.0, v / w], axis=1)
            G2 = np.zeros((self.n_e, 3, 3))
            G2[:, 1, 1] = -1.0 / v
            G2[:, 1, 2] = 1.0 / w
            G2[:, 2, 1] = 1.0 / w
            G2[:, 2, 2] = -v / (w * w)
            grad = -gg / g[:, None]
            grad[:, 1] -= 1.0 / v
            Hess = gg[:, :, None] * gg[:, None, :] / (g * g)[:, None, None] - G2 / g[:, None, None]
            Hess[:, 1, 1] += 1.0 / (v * v)
            Hess = 0.5 * (Hess + np.swapaxes(Hess, 1, 2))
            tr = Hess[:, 0, 0] + Hess[:, 1, 1] + Hess[:, 2, 2]
            Hess[:, 0, 0] += 1e-13 * tr
            Hess[:, 1, 1] += 1e-13 * tr
            Hess[:, 2, 2] += 1e-13 * tr
            self.exp_H = Hess
            self.exp_grad = grad
            self.exp_Z = Z3
            self.exp_S = S3

    @staticmethod
    def _lam_apply(v, w1, C):
        """Lambda(w) v = v + U C U' v with U = [e0, w1]."""
        uv = np.array([v[0], float(w1 @ v[1:])])
        y = C @ uv
        out = v.copy()
        out[0] += y[0]
        out[1:] += y[1] * w1
        return out

    @staticmethod
    def _lam_inv_apply(v, w1, C):
        """J Lambda(w) J v = v + (JU) C (JU)' v with U = [e0, w1]."""
        uv = np.array([v[0], -float(w1 @ v[1:])])
        y = C @ uv
        out = v.copy()
        out[0] += y[0]
        out[1:] -= y[1] * w1
        return out

    @staticmethod
    def _w2_apply(v, w1, D):
        uv = np.array([v[0], float(w1 @ v[1:])])
        y = D @ uv
        out = v.copy()
        out[0] += y[0]
        out[1:] += y[1] * w1
        return out

    # ------------------------------------------------- H^{-1} applications
    def Hinv_vec(self, v):
        out = np.zeros_like(v)
        if self.m_nn:
            out[self.nn0:self.nn1] = self.hinv_nn * v[self.nn0:self.nn1]
        for (o, k), (w0, w1, C, D, c, sc, lam) in zip(self.soc_blocks, self.soc_data):
            out[o:o + k] = c * self._w2_apply(v[o:o + k], w1, D)
        for (o, d), (R, Rinv, X, lam, laminv) in zip(self.psd_blocks, self.psd_data):
            N = d * (d + 1) // 2
            ii, jj, sc_ = self.psd_idx[d]
            M = v2m(v[o:o + N][:, None], ii, jj, sc_, d)[0]
            Y = X @ M @ X
            out[o:o + N] = m2v(Y[None, :, :], ii, jj, sc_)[0]
        if self.n_e:
            V = v[self.exp_idx]
            out[self.exp_idx] = self.mu * np.einsum('bij,bj->bi', self.exp_H, V)
        return out

    def Hinv_psd_mat(self, Ad, X, d):
        ii, jj, sc_ = self.psd_idx[d]
        M = v2m(Ad, ii, jj, sc_, d)
        Y = X @ M @ X
        return m2v(Y, ii, jj, sc_)

    # --------------------------------------------------------- residuals
    def rc(self, sigmu, use_corr):
        m = self.m
        out = np.zeros(m)
        if self.m_nn:
            c = self.dls[self.nn0:self.nn1] * self.dlz[self.nn0:self.nn1] if use_corr else 0.0
            out[self.nn0:self.nn1] = (sigmu / self.lam_nn - self.lam_nn - c) / self.w_nn
        for (o, k), (w0, w1, C, D, c, sc, lam) in zip(self.soc_blocks, self.soc_data):
            det = lam[0] * lam[0] - float(lam[1:] @ lam[1:])
            laminv = np.concatenate([[lam[0]], -lam[1:]]) / det
            rl = sigmu * laminv - lam
            if use_corr:
                a = self.dls[o:o + k]
                b = self.dlz[o:o + k]
                rl = rl - np.concatenate([[a[0] * b[0] + float(a[1:] @ b[1:])],
                                          a[0] * b[1:] + b[0] * a[1:]])
            out[o:o + k] = self._lam_inv_apply(rl, w1, C) / sc
        for bi, ((o, d), (R, Rinv, X, lam, laminv)) in enumerate(zip(self.psd_blocks, self.psd_data)):
            N = d * (d + 1) // 2
            ii, jj, sc_ = self.psd_idx[d]
            rl = sigmu * laminv - lam
            if use_corr:
                a = self.psd_dls[bi]
                b = self.psd_dlz[bi]
                rl = rl - 0.5 * (a @ b + b @ a)
            Y = Rinv @ rl @ Rinv
            out[o:o + N] = m2v(Y[None, :, :], ii, jj, sc_)[0]
        if self.n_e:
            rhs = self.exp_Z + sigmu * self.exp_grad
            sol = np.linalg.solve(self.exp_H, rhs[:, :, None])[:, :, 0]
            out[self.exp_idx] = -sol / self.mu
        return out

    # ------------------------------------------------------ linear system
    def factor(self):
        n, me = self.n, self.m_e
        Q = self.P
        if self.m_nn:
            Q = Q + (self.At_nn.multiply(self.hinv_nn)) @ self.A_nn
        nb = self.n_soc_blocks
        if nb:
            ud = np.empty(len(self.u_idx))
            dd = np.empty(4 * nb)
            for bi, (o, k) in enumerate(self.soc_blocks):
                w0, w1, C, D, c, sc, lam = self.soc_data[bi]
                p = self.u_indptr[2 * bi]
                ud[p] = 1.0
                ud[p + 1:p + k] = w1
                dd[4 * bi:4 * bi + 4] = [c * D[0, 0], c * D[1, 0], c * D[0, 1], c * D[1, 1]]
            Ut = sp.csc_matrix((ud, self.u_idx, self.u_indptr),
                               shape=(2 * nb, self.soc1 - self.soc0))
            Dall = sp.csc_matrix((dd, self.d_idx, self.d_indptr), shape=(2 * nb, 2 * nb))
            V = Ut @ self.A_soc
            Q = Q + self.AtA_soc + (V.T @ (Dall @ V))
        if self.n_e:
            hd = (self.mu * self.exp_H.transpose(0, 2, 1)).reshape(-1)
            Hexp = sp.csc_matrix((hd, self.hexp_idx, self.hexp_indptr),
                                 shape=(3 * self.n_e, 3 * self.n_e))
            Q = Q + self.At_exp @ (Hexp @ self.A_exp)
        if self.psd_blocks:
            Qd = np.zeros((n, n))
            for bi, (o, d) in enumerate(self.psd_blocks):
                X = self.psd_data[bi][2]
                B = self.Hinv_psd_mat(self.psd_A[bi], X, d)
                Qd += self.psd_At[bi] @ B
            Q = Q + sp.csc_matrix(Qd)
        qmax = float(np.max(np.abs(Q.data))) if Q.nnz else 1.0
        eps = 1e-11 * max(1.0, qmax)
        Q = Q + eps * sp.eye(n, format='csc')
        if me:
            M = sp.bmat([[Q, self.At_e], [self.A_e, -eps * sp.eye(me, format='csc')]],
                        format='csc')
        else:
            M = Q.tocsc()
        N = n + me
        self.M = M
        if N <= 700:
            try:
                self.lu = ('dense', sla.lu_factor(M.toarray()))
            except Exception:
                self.lu = ('dense', sla.lu_factor(M.toarray() + 1e-12 * np.eye(N)))
        else:
            try:
                self.lu = ('sparse', splu(M, permc_spec='MMD_AT_PLUS_A'))
            except Exception:
                self.lu = ('dense', sla.lu_factor(M.toarray() + 1e-12 * np.eye(N)))

    def solve(self, rhs):
        kind, lu = self.lu
        if kind == 'dense':
            return sla.lu_solve(lu, rhs)
        return lu.solve(rhs)

    def newton(self, r_p, r_d, sigmu, use_corr):
        n, me = self.n, self.m_e
        rc = self.rc(sigmu, use_corr)
        t = rc - r_p
        t[:me] = 0.0
        u = self.Hinv_vec(t)
        rhs1 = r_d - self.Ai.T @ u
        rhs = np.concatenate([rhs1, r_p[:me]]) if me else rhs1
        sol = self.solve(rhs)
        dx = sol[:n]
        Adx = self.Ai @ dx
        ds = r_p - Adx
        ds[:me] = 0.0
        dz = self.Hinv_vec(t + Adx)
        dz[:me] = sol[n:]
        return dx, ds, dz

    # ------------------------------------------------------- step lengths
    @staticmethod
    def _soc_step(lam, d):
        l0 = lam[0]
        l1 = lam[1:]
        d0 = d[0]
        d1 = d[1:]
        a = d0 * d0 - float(d1 @ d1)
        b = l0 * d0 - float(l1 @ d1)
        c = l0 * l0 - float(l1 @ l1)
        if c <= 0:
            return 0.0
        disc = b * b - a * c
        if disc < 0:
            return np.inf
        r = np.sqrt(disc)
        if a > 0 and b >= 0:
            return np.inf
        if -b + r > 0:
            al = c / (-b + r)
        elif -b - r < 0:
            al = c / (-b - r)
        else:
            return np.inf
        return al if al > 0 else np.inf

    @staticmethod
    def _nn_step(v, d):
        neg = d < 0
        if neg.any():
            return float(np.min(-v[neg] / d[neg]))
        return np.inf

    def _exp_ok(self, S, Z, alpha, dS, dZ):
        Sa = S + alpha * dS
        u, v, w = Sa[:, 0], Sa[:, 1], Sa[:, 2]
        if (v <= 1e-300).any() or (w <= 1e-300).any():
            return False
        if ((v * np.log(w / v) - u) <= 0).any():
            return False
        Za = Z + alpha * dZ
        a, b, c = Za[:, 0], Za[:, 1], Za[:, 2]
        if (a >= -1e-300).any() or (c <= 1e-300).any():
            return False
        if ((b - a * (1.0 + np.log(c) - np.log(-a))) <= 0).any():
            return False
        return True

    def _exp_steps(self, dS, dZ):
        S, Z = self.exp_S, self.exp_Z
        if self._exp_ok(S, Z, 1.0, dS, dZ):
            return 1.0, 1.0
        res = []
        for (T, dT) in ((S, dS), (Z, dZ)):
            lo, hi = 0.0, 1.0
            if self._exp_ok_one(T, 1.0, dT):
                res.append(1.0)
                continue
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                if self._exp_ok_one(T, mid, dT):
                    lo = mid
                else:
                    hi = mid
            res.append(lo)
        return res[0], res[1]

    def _exp_ok_one(self, T, alpha, dT):
        Ta = T + alpha * dT
        if T is self.exp_S:
            u, v, w = Ta[:, 0], Ta[:, 1], Ta[:, 2]
            if (v <= 1e-300).any() or (w <= 1e-300).any():
                return False
            return bool(((v * np.log(w / v) - u) > 0).all())
        a, b, c = Ta[:, 0], Ta[:, 1], Ta[:, 2]
        if (a >= -1e-300).any() or (c <= 1e-300).any():
            return False
        return bool(((b - a * (1.0 + np.log(c) - np.log(-a))) > 0).all())

    def scaled_dirs(self, ds, dz, store):
        """Compute scaled directions and max step lengths."""
        m = self.m
        ap = 1.0
        ad = 1.0
        dls = self.dls
        dlz = self.dlz
        if self.m_nn:
            a = self.w_nn * ds[self.nn0:self.nn1]
            b = dz[self.nn0:self.nn1] / self.w_nn
            if store:
                dls[self.nn0:self.nn1] = a
                dlz[self.nn0:self.nn1] = b
            ap = min(ap, self._nn_step(self.lam_nn, a))
            ad = min(ad, self._nn_step(self.lam_nn, b))
        for (o, k), (w0, w1, C, D, c, sc, lam) in zip(self.soc_blocks, self.soc_data):
            a = sc * self._lam_apply(ds[o:o + k], w1, C)
            b = self._lam_inv_apply(dz[o:o + k], w1, C) / sc
            if store:
                dls[o:o + k] = a
                dlz[o:o + k] = b
            ap = min(ap, self._soc_step(lam, a))
            ad = min(ad, self._soc_step(lam, b))
        for bi, ((o, d), (R, Rinv, X, lam, laminv)) in enumerate(zip(self.psd_blocks, self.psd_data)):
            N = d * (d + 1) // 2
            ii, jj, sc_ = self.psd_idx[d]
            Ms = v2m(ds[o:o + N][:, None], ii, jj, sc_, d)[0]
            Mz = v2m(dz[o:o + N][:, None], ii, jj, sc_, d)[0]
            a = R @ Ms @ R
            b = Rinv @ Mz @ Rinv
            if store:
                self.psd_dls[bi] = a
                self.psd_dlz[bi] = b
            ea = np.linalg.eigvalsh(0.5 * (a + a.T))[0]
            eb = np.linalg.eigvalsh(0.5 * (b + b.T))[0]
            if ea < 0:
                ap = min(ap, -1.0 / ea)
            if eb < 0:
                ad = min(ad, -1.0 / eb)
        if self.n_e:
            dS = ds[self.exp_idx]
            dZ = dz[self.exp_idx]
            ep, ed = self._exp_steps(dS, dZ)
            ap = min(ap, ep)
            ad = min(ad, ed)
        return ap, ad

    # ----------------------------------------------------------- main loop
    def run(self, deadline, max_iter=120):
        self.init_point()
        m, n = self.m, self.n
        q, bi = self.q, self.bi
        best = None
        for it in range(max_iter):
            if time.time() > deadline:
                break
            try:
                self.update_scaling()
            except Exception as e:
                dbg('scaling failed', repr(e))
                break
            Ax = self.Ai @ self.x
            r_p = bi - Ax - self.s
            Px = self.P @ self.x if self.P.nnz else np.zeros(n)
            Atz = self.Ai.T @ self.z
            r_d = -(Px + q + Atz)
            # duality measure
            sz = 0.0
            if self.m_sym:
                sz += float(self.s[self.nn0:self.psd1] @ self.z[self.nn0:self.psd1])
            if self.n_e:
                sz += float(self.exp_S.reshape(-1) @ self.exp_Z.reshape(-1))
            den = self.m_sym + 3 * self.n_e
            self.mu = sz / den if den > 0 else 1e-8
            if not np.isfinite(self.mu) or self.mu <= 0:
                break
            # ---- convergence test
            rp = norm_inf(r_p) / (1.0 + max(norm_inf(Ax), norm_inf(self.s), norm_inf(bi)))
            rd = norm_inf(r_d) / (1.0 + max(norm_inf(Px), norm_inf(q), norm_inf(Atz)))
            p0 = 0.5 * float(self.x @ Px) + float(q @ self.x)
            d0 = -0.5 * float(self.x @ Px) - float(bi @ self.z)
            gap = abs(p0 - d0)
            gok = gap <= 1e-10 or gap <= 1e-10 * max(abs(p0), abs(d0))
            if rp <= 1e-10 and rd <= 1e-10 and gok:
                res = self.finish(3e-9)
                if res is not None:
                    return res
            try:
                self.factor()
                dx, ds, dz = self.newton(r_p, r_d, 0.0, False)
                ap, ad = self.scaled_dirs(ds, dz, True)
                mu_aff = 0.0
                if ap > 0 and ad > 0:
                    sa = self.s + min(1.0, ap) * ds
                    za = self.z + min(1.0, ad) * dz
                    mu_aff = float(sa[self.nn0:self.psd1] @ za[self.nn0:self.psd1]) \
                        if self.m_sym else self.mu
                    if self.n_e:
                        mu_aff += float(sa[self.exp_idx].reshape(-1) @
                                        za[self.exp_idx].reshape(-1))
                    mu_aff = mu_aff / den if den > 0 else self.mu
                sigma = (mu_aff / self.mu) ** 3 if self.mu > 0 else 1.0
                sigma = min(max(sigma, 0.0), 0.999)
                dx, ds, dz = self.newton(r_p, r_d, sigma * self.mu, True)
                ap, ad = self.scaled_dirs(ds, dz, False)
            except Exception as e:
                dbg('iteration failed', it, repr(e))
                break
            if not np.isfinite(ap) or not np.isfinite(ad):
                break
            tau = 0.99
            ap = min(1.0, tau * ap)
            ad = min(1.0, tau * ad)
            dbg('it', it, 'mu %.3e' % self.mu, 'rp %.2e' % rp, 'rd %.2e' % rd,
                'gap %.2e' % gap, 'ap %.3f' % ap, 'ad %.3f' % ad, 'sig %.2f' % sigma)
            self.x = self.x + ap * dx
            self.s = self.s + ap * ds
            self.z = self.z + ad * dz
            if it % 5 == 4 or it > 25:
                res = self.try_certificates()
                if res is not None:
                    return res
        res = self.finish(2e-9)
        if res is not None:
            return res
        return self.try_certificates()

    def finish(self, tol):
        x = self.x
        s = self.b - self.A @ x
        z = self.z[self.inv_perm]
        # zero cone rows must be exactly zero
        s[self.perm[:self.m_e]] = 0.0
        if verify_solved(self.q, self.b, self.A, self.P, self.cones, x, s, z, tol):
            return ('solved', x, s, z)
        return None

    def try_certificates(self):
        z = self.z[self.inv_perm]
        if check_primal_infeasible(self.b, self.A, self.cones, z):
            return ('primal_infeasible', None, None, z)
        x = self.x
        s = -self.A @ x
        s[self.perm[:self.m_e]] = 0.0
        if check_dual_infeasible(self.q, self.b, self.A, self.P, self.cones, x, s):
            return ('dual_infeasible', x, s, None)
        return None


# ---------------------------------------------------------------- dispatch
def solve(q, b, A, P, cones, deadline):
    only_lin = all(c['type'] in ('zero', 'nonnegative') for c in cones)
    if only_lin and P.nnz == 0 and time.time() < deadline - 1.0:
        try:
            res = solve_lp(q, b, A, P, cones, deadline)
        except Exception as e:
            dbg('lp path failed', repr(e))
            res = None
        if res is not None:
            return res
    try:
        ipm = IPM(q, b, A, P, cones)
        res = ipm.run(deadline)
        if res is not None:
            return res
    except Exception as e:
        dbg('ipm failed', repr(e))
        if DEBUG:
            import traceback
            traceback.print_exc()
    return ('unresolved', None, None, None)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    res = ('unresolved', None, None, None)
    try:
        q, b, A, P, md = load_input(args.input)
        cones = md['cones']
        budget = float(os.environ.get('CONIC_BUDGET', '25'))
        deadline = T0 + budget
        res = solve(q, b, A, P, cones, deadline)
    except Exception as e:
        sys.stderr.write('solver error: %r\n' % (e,))
        if DEBUG:
            import traceback
            traceback.print_exc()
        res = ('unresolved', None, None, None)
    try:
        write_output(args.output, res[0], res[1], res[2], res[3])
    except Exception as e:
        sys.stderr.write('write error: %r\n' % (e,))
        sys.exit(1)


if __name__ == '__main__':
    main()
