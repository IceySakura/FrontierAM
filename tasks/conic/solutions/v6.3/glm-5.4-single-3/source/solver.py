#!/usr/bin/env python3
"""Primal-dual interior point conic solver.

  min 0.5 x'Px + q'x + c0   s.t.  Ax + s = b,  s in K

Cones: zero, nonnegative, soc, exponential, psd (svec with sqrt(2) scaling).

Method: infeasible-start primal-dual Newton (Mehrotra predictor-corrector).
Symmetric cones use the Jordan-algebra scaling G = L_S^{-1} L_Z so that the
Newton system reduces to a Schur complement M = P + A_ineq' G A_ineq coupled
with the equality (zero cone) rows.  The exponential cone uses the Hessian of
its barrier, G = mu * H(s), which is symmetric positive definite.
"""
import time

_START = time.monotonic()

import json
import math
import os
import sys

import numpy as np

SQ2 = math.sqrt(2.0)
DEBUG = bool(os.environ.get("CONIC_DEBUG"))


def elapsed():
    return time.monotonic() - _START


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------
def load_input(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["metadata_json"]))
        q = np.ascontiguousarray(d["q"], dtype=np.float64).reshape(-1)
        b = np.ascontiguousarray(d["b"], dtype=np.float64).reshape(-1)
        mats = {}
        for pre in ("P", "A"):
            mats[pre] = (
                np.ascontiguousarray(d[pre + "_data"], dtype=np.float64).reshape(-1),
                np.ascontiguousarray(d[pre + "_indices"], dtype=np.int64).reshape(-1),
                np.ascontiguousarray(d[pre + "_indptr"], dtype=np.int64).reshape(-1),
                tuple(int(v) for v in d[pre + "_shape"]),
            )
    return meta, q, b, mats["P"], mats["A"]


def write_output(path, status, **vecs):
    arrays = {}
    for k, v in vecs.items():
        arrays[k] = np.ascontiguousarray(np.asarray(v, dtype=np.float64).reshape(-1))
    arrays["metadata_json"] = np.array(json.dumps(
        {"schema_version": 1, "status": status}))
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "wb") as fh:
        np.savez(fh, **arrays)


# --------------------------------------------------------------------------
# sparse (CSC -> CSR) with numpy only
# --------------------------------------------------------------------------
class CSR:
    def __init__(self, data, indices, indptr, shape):
        self.shape = shape
        m, n = shape
        self.m, self.n = m, n
        cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        order = np.argsort(indices, kind="stable")
        self.r = indices[order]
        self.c = cols[order]
        self.v = data[order]
        self.nnz = self.v.size
        counts = np.bincount(self.r, minlength=m) if m else np.zeros(0, np.int64)
        self.ptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        self.counts = counts.astype(np.int64)

    def matvec(self, x):
        if self.nnz == 0:
            return np.zeros(self.m)
        return np.bincount(self.r, weights=self.v * x[self.c], minlength=self.m)

    def rmatvec(self, y):
        if self.nnz == 0:
            return np.zeros(self.n)
        return np.bincount(self.c, weights=self.v * y[self.r], minlength=self.n)

    def dense_rows(self, rows):
        """dense A[rows, :] -> (len(rows), n)"""
        out = np.zeros((len(rows), self.n))
        if self.nnz == 0 or len(rows) == 0:
            return out
        loc = np.full(self.m, -1, dtype=np.int64)
        loc[rows] = np.arange(len(rows))
        lr = loc[self.r]
        sel = lr >= 0
        if not np.any(sel):
            return out
        np.add.at(out, (lr[sel], self.c[sel]), self.v[sel])
        return out


def dense_from_csc(t, shape):
    data, indices, indptr = t
    m, n = shape
    out = np.zeros((m, n))
    if data.size:
        cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        np.add.at(out, (indices, cols), data)
    return out


# --------------------------------------------------------------------------
# psd svec / smat  (sqrt(2) convention: <svec X, svec Y> = tr(XY))
# --------------------------------------------------------------------------
_SQ2 = SQ2


def svec_batch(M, d):
    k = d * (d + 1) // 2
    out = np.zeros(M.shape[:-2] + (k,))
    pos = 0
    for c in range(d):
        blk = M[..., :c + 1, c]
        out[..., pos:pos + c + 1] = blk
        if c:
            out[..., pos:pos + c] *= _SQ2
        pos += c + 1
    return out


def smat_batch(V, d):
    shp = V.shape[:-1]
    M = np.zeros(shp + (d, d))
    pos = 0
    for c in range(d):
        vals = V[..., pos:pos + c + 1].copy()
        if c:
            vals[..., :c] /= _SQ2
        M[..., :c + 1, c] = vals
        M[..., c, :c + 1] = vals
        pos += c + 1
    return M


def psd_eig(Sm):
    """Sm: (B,d,d) symmetric -> U, lam with S = U diag(lam) U'"""
    lam, U = np.linalg.eigh(Sm)
    return lam, U


def psd_Linv_apply(U, lam, R):
    """apply L_S^{-1} to symmetric batch R (B,d,d) -> (B,d,d)"""
    denom = 0.5 * (lam[:, :, None] + lam[:, None, :])
    Rt = np.matmul(np.matmul(U.transpose(0, 2, 1), R), U)
    Xt = Rt / denom
    return np.matmul(np.matmul(U, Xt), U.transpose(0, 2, 1))


def psd_G_apply(U, lam, Zb, V):
    """V: (B,k,ncols) -> G V, G = L_S^{-1} L_Z"""
    d = U.shape[1]
    ncols = V.shape[2]
    Vm = smat_batch(V.transpose(0, 2, 1), d)              # (B,ncols,d,d)
    W = 0.5 * (np.matmul(Zb, Vm) + np.matmul(Vm, Zb))     # (B,ncols,d,d)
    Ue = U[:, None, :, :]
    le = lam[:, None, :]
    denom = 0.5 * (le[:, :, None] + le[:, None, :])
    Wt = np.matmul(np.matmul(Ue.transpose(0, 1, 3, 2), W), Ue)
    Xt = Wt / denom
    X = np.matmul(np.matmul(Ue, Xt), Ue.transpose(0, 1, 3, 2))
    return svec_batch(X, d).transpose(0, 2, 1)            # (B,k,ncols)


# --------------------------------------------------------------------------
# soc helpers
# --------------------------------------------------------------------------
def soc_Linv(a, Y):
    """solve L(a) X = Y ; a: (B,d), Y: (B,d,k)"""
    a1 = a[:, 0:1]
    a2 = a[:, 1:]
    w = (a1[:, 0] ** 2 - np.sum(a2 * a2, axis=1))[:, None]
    b1 = Y[:, 0, :]
    b2 = Y[:, 1:, :]
    x1 = (a1 * b1 - np.einsum("bi,bik->bk", a2, b2)) / w
    x2 = (b2 - x1[:, None, :] * a2[:, :, None]) / a1[:, :, None]
    return np.concatenate([x1[:, None, :], x2], axis=1)


def soc_jord(x, y):
    out = np.empty_like(x)
    out[:, 0] = np.sum(x * y, axis=1)
    if x.shape[1] > 1:
        out[:, 1:] = x[:, 0:1] * y[:, 1:] + y[:, 0:1] * x[:, 1:]
    return out


def soc_G(a, b, V):
    """G = L_a^{-1} L_b applied to V: (B,d,k)"""
    return soc_Linv(a, soc_jord_batch(b, V))


def soc_jord_batch(x, V):
    """x o V ; x: (B,d), V: (B,d,k) -> (B,d,k)"""
    out = np.empty_like(V)
    out[:, 0, :] = np.einsum("bi,bik->bk", x, V)
    if V.shape[1] > 1:
        out[:, 1:, :] = x[:, 0:1, None] * V[:, 1:, :] + V[:, 0:1, :] * x[:, 1:, None]
    return out


# --------------------------------------------------------------------------
# exponential cone barrier
# --------------------------------------------------------------------------
def exp_barrier(s):
    """s: (B,3) interior points. returns g (B,3), H (B,3,3), psi, E, r"""
    a = s[:, 0]
    b = s[:, 1]
    c = s[:, 2]
    r = a / b
    E = np.exp(r)
    psi = c - b * E
    ip = 1.0 / psi
    g = np.empty((s.shape[0], 3))
    g[:, 0] = E * ip
    g[:, 1] = E * (1.0 - r) * ip - 1.0 / b
    g[:, 2] = -ip
    H = np.empty((s.shape[0], 3, 3))
    ip2 = ip * ip
    H[:, 0, 0] = E / (b * psi) + E * E * ip2
    t = -E * a / (b * b * psi) - E * E * (r - 1.0) * ip2
    H[:, 0, 1] = t
    H[:, 1, 0] = t
    H[:, 0, 2] = -E * ip2
    H[:, 2, 0] = -E * ip2
    H[:, 1, 1] = 1.0 / (b * b) + E * a * a / (b ** 3 * psi) \
        + E * E * (r - 1.0) ** 2 * ip2
    u = E * (r - 1.0) * ip2
    H[:, 1, 2] = u
    H[:, 2, 1] = u
    H[:, 2, 2] = ip2
    return g, H, psi, E, r


def exp_inside(v):
    """v: (B,3) -> bool array, v in int K_exp"""
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = a / b
        E = np.exp(r)
        psi = c - b * E
    return (b > 0) & (psi > 0) & np.isfinite(psi) & np.isfinite(E) & np.isfinite(r)


# --------------------------------------------------------------------------
# cone groups
# --------------------------------------------------------------------------
class Group:
    __slots__ = ("kind", "dim", "rows", "nu", "Ad", "cnt")

    def __init__(self, kind, dim, rows, nu):
        self.kind = kind
        self.dim = dim
        self.rows = rows
        self.nu = nu
        self.Ad = None
        self.cnt = 0


class Solver:
    def __init__(self, meta, q, b, Pt, At):
        self.n = q.size
        self.m = b.size
        self.q = q
        self.b = b
        self.Pt, self.At = Pt, At
        self.P = CSR(*Pt)
        self.A = CSR(*At)
        self.offset = float(meta.get("objective_offset", 0.0) or 0.0)
        blocks = []
        start = 0
        for c in meta["cones"]:
            kind = c["type"]
            dim = int(c["dim"])
            width = dim * (dim + 1) // 2 if kind == "psd" else dim
            blocks.append((kind, dim, start, width))
            start += width
        self.blocks = blocks

        eq = []
        lp = []
        soc = {}
        exp = []
        psd = {}
        for kind, dim, st, w in blocks:
            rr = np.arange(st, st + w)
            if kind == "zero":
                eq.append(rr)
            elif kind == "nonnegative":
                lp.append(rr)
            elif kind == "soc":
                soc.setdefault(dim, []).append(rr)
            elif kind == "exponential":
                exp.append(rr)
            elif kind == "psd":
                psd.setdefault(dim, []).append(rr)
        self.eq_rows = np.concatenate(eq) if eq else np.zeros(0, np.int64)
        self.ne = self.eq_rows.size
        self.groups = []
        self.lp_rows = np.concatenate(lp) if lp else np.zeros(0, np.int64)
        if self.lp_rows.size:
            g = Group("lp", 0, self.lp_rows, float(self.lp_rows.size))
            self.groups.append(g)
        for d, lst in soc.items():
            rows = np.stack(lst)                     # (B,d)
            g = Group("soc", d, rows, 2.0 * len(lst))
            self.groups.append(g)
        if exp:
            rows = np.stack(exp)                     # (B,3)
            g = Group("exp", 3, rows, 2.0 * len(exp))
            self.groups.append(g)
        for d, lst in psd.items():
            rows = np.stack(lst)                     # (B,k)
            k = d * (d + 1) // 2
            g = Group("psd", d, rows, float(k) * len(lst))
            self.groups.append(g)
        self.nu = sum(g.nu for g in self.groups)
        self.n_ineq = int(self.m - self.ne)
        # dense slices
        self.Aeq = self.A.dense_rows(self.eq_rows) if self.ne else np.zeros((0, self.n))
        for g in self.groups:
            if g.kind == "lp":
                continue
            g.Ad = self.A.dense_rows(g.rows.reshape(-1))
        self.Pd = dense_from_csc(Pt, Pt[3]) if Pt[0].size else np.zeros((self.n, self.n))
        self.has_lp = bool(self.lp_rows.size)
        self._lp_pairs = None
        self._lp_dense = None
        if self.has_lp:
            self._prepare_lp()

    # ---- lp Schur preparation -------------------------------------------
    def _prepare_lp(self):
        rows = self.lp_rows
        A = self.A
        counts = A.counts[rows]
        sq = counts.astype(np.int64) ** 2
        total = int(sq.sum())
        dense_cost = 2 * rows.size * self.n
        if total <= dense_cost and total <= 40_000_000:
            if total == 0:
                self._lp_pairs = (np.zeros(0, np.int64), np.zeros(0, np.int64),
                                  np.zeros(0), np.zeros(0, np.int64),
                                  np.zeros(0, np.int64), np.zeros(0, np.int64),
                                  np.zeros(0, np.int64), 0)
                return
            starts = A.ptr[rows]
            ridx = np.repeat(np.arange(rows.size), sq)
            cum = np.cumsum(sq) - sq
            off = np.arange(total, dtype=np.int64) - cum[ridx]
            ln = counts[ridx]
            ei = starts[ridx] + off // ln
            ej = starts[ridx] + off % ln
            PI, PJ = A.c[ei], A.c[ej]
            VV = A.v[ei] * A.v[ej]
            key = PI * self.n + PJ
            uk, inv = np.unique(key, return_inverse=True)
            self._lp_pairs = (PI, PJ, VV, ridx, uk // self.n, uk % self.n,
                              inv.astype(np.int64), uk.size)
        else:
            # dense or sparse path
            if rows.size * self.n <= 40_000_000:
                self._lp_dense = self.A.dense_rows(rows)
            else:
                self._lp_dense = "sparse"

    def _lp_schur(self, g, M):
        if self._lp_pairs is not None:
            PI, PJ, VV, ridx, UI, UJ, inv, nuk = self._lp_pairs
            if inv.size:
                vals = np.bincount(inv, weights=g[ridx] * VV, minlength=nuk)
                M[UI, UJ] += vals
            return
        Ad = self._lp_dense
        if isinstance(Ad, str):
            import scipy.sparse as sp
            Arb = sp.csr_matrix((self.A.v[self._lp_mask() == 0] if False else
                                 self.A.v, (self.A.r, self.A.c)),
                                shape=self.A.shape)[self.lp_rows]
            Arb = Arb.tocsr()
            Arb.data *= g[Arb.nonzero()[0]] if False else 1.0
            G = sp.diags(g)
            M += (Arb.T @ (G @ Arb)).toarray()
            return
        M += (Ad * g[:, None]).T @ Ad

    # ---- initial point ---------------------------------------------------
    def init_point(self):
        m = self.m
        s = np.zeros(m)
        z = np.zeros(m)
        for g in self.groups:
            rows = g.rows
            if g.kind == "lp":
                s[rows] = 1.0
                z[rows] = 1.0
            elif g.kind == "soc":
                s[rows[:, 0]] = 1.0
                z[rows[:, 0]] = 1.0
            elif g.kind == "exp":
                s[rows[:, 0]] = 0.0
                s[rows[:, 1]] = 1.0
                s[rows[:, 2]] = 2.0
                z[rows[:, 0]] = -1.0
                z[rows[:, 1]] = 0.0
                z[rows[:, 2]] = 1.0
            elif g.kind == "psd":
                d = g.dim
                idx = np.array([c * (c + 1) // 2 + c for c in range(d)])
                s[rows[:, idx]] = 1.0
                z[rows[:, idx]] = 1.0
        return s, z

    # ---- scaling ---------------------------------------------------------
    def compute_scaling(self, s, z, mu):
        sc = {}
        for g in self.groups:
            if g.kind == "lp":
                sc[id(g)] = z[g.rows] / s[g.rows]
            elif g.kind == "soc":
                sc[id(g)] = (s[g.rows], z[g.rows])
            elif g.kind == "exp":
                se = s[g.rows.reshape(-1)].reshape(-1, 3)
                gg, H, psi, E, r = exp_barrier(se)
                sc[id(g)] = (mu * H, gg)
            else:
                S = smat_batch(s[g.rows], g.dim)
                Zm = smat_batch(z[g.rows], g.dim)
                lam, U = psd_eig(S)
                lam = np.maximum(lam, 1e-300)
                sc[id(g)] = (lam, U, Zm)
        return sc

    def apply_G(self, sc, V, ncols):
        """V: (m, ncols) -> G V restricted to non-lp groups; returns list of
        (flat_rows, out) plus mutates nothing"""
        out = []
        for g in self.groups:
            if g.kind == "lp":
                continue
            data = sc[id(g)]
            B = g.rows.shape[0]
            if g.kind == "soc":
                a, bb = data
                Vb = V[g.rows.reshape(-1)].reshape(B, g.dim, ncols)
                W = soc_G(a, bb, Vb)
                out.append((g.rows.reshape(-1), W.reshape(B * g.dim, ncols)))
            elif g.kind == "exp":
                Hm, gg = data
                Vb = V[g.rows.reshape(-1)].reshape(B, 3, ncols)
                W = np.matmul(Hm, Vb)
                out.append((g.rows.reshape(-1), W.reshape(B * 3, ncols)))
            else:
                lam, U, Zm = data
                k = g.rows.shape[1]
                Vb = V[g.rows.reshape(-1)].reshape(B, k, ncols)
                W = psd_G_apply(U, lam, Zm, Vb)
                out.append((g.rows.reshape(-1), W.reshape(B * k, ncols)))
        return out

    # ---- rchat -----------------------------------------------------------
    def rchat_predictor(self, s, z):
        """rchat = -z for every inequality row (exact for all cones)"""
        return -z

    def rchat_corrector(self, sc, s, z, ds, dz, mu, sigma):
        out = np.zeros(self.m)
        for g in self.groups:
            rows = g.rows
            if g.kind == "lp":
                rr = rows
                sl = s[rr]
                out[rr] = -z[rr] - ds[rr] * dz[rr] / sl + sigma * mu / sl
            elif g.kind == "soc":
                a, bb = sc[id(g)]
                B = rows.shape[0]
                sl = s[rows]
                zl = z[rows]
                dsl = ds[rows]
                dzl = dz[rows]
                v = -soc_jord(sl, zl) - soc_jord(dsl, dzl)
                v[:, 0] += sigma * mu
                X = soc_Linv(a, v[:, :, None])[:, :, 0]
                out[rows.reshape(-1)] = X.reshape(-1)
            elif g.kind == "exp":
                Hm, gg = sc[id(g)]
                se = s[rows.reshape(-1)].reshape(-1, 3)
                # rchat = -z - sigma*mu*grad   (second order term omitted)
                val = -z[rows.reshape(-1)].reshape(-1, 3) - sigma * mu * gg
                out[rows.reshape(-1)] = val.reshape(-1)
            else:
                lam, U, Zm = sc[id(g)]
                d = g.dim
                S = smat_batch(s[rows], d)
                Zb = smat_batch(z[rows], d)
                dS = smat_batch(ds[rows], d)
                dZ = smat_batch(dz[rows], d)
                R = -0.5 * (np.matmul(S, Zb) + np.matmul(Zb, S)) \
                    - 0.5 * (np.matmul(dS, dZ) + np.matmul(dZ, dS))
                R = R + np.eye(d)[None, :, :] * (sigma * mu)
                X = psd_Linv_apply(U, lam, R)
                out[rows.reshape(-1)] = svec_batch(X, d).reshape(-1)
        return out

    # ---- Schur complement ------------------------------------------------
    def build_M(self, sc):
        n = self.n
        M = self.Pd.copy()
        for g in self.groups:
            if g.kind == "lp":
                self._lp_schur(sc[id(g)], M)
                continue
            Ad = g.Ad
            B = g.rows.shape[0]
            if g.kind == "soc":
                a, bb = sc[id(g)]
                d = g.dim
                GAd = soc_G(a, bb, Ad.reshape(B, d, n))
                M += Ad.T @ GAd.reshape(B * d, n)
            elif g.kind == "exp":
                Hm, gg = sc[id(g)]
                GAd = np.matmul(Hm, Ad.reshape(B, 3, n))
                M += Ad.T @ GAd.reshape(B * 3, n)
            else:
                lam, U, Zm = sc[id(g)]
                k = g.rows.shape[1]
                GAd = psd_G_apply(U, lam, Zm, Ad.reshape(B, k, n))
                M += Ad.T @ GAd.reshape(B * k, n)
        return M

    def factor(self, M):
        n = self.n
        if self.ne:
            K = np.zeros((n + self.ne, n + self.ne))
            K[:n, :n] = M
            K[:n, n:] = self.Aeq.T
            K[n:, :n] = self.Aeq
            return K
        return M

    def solve_K(self, K, rhs):
        try:
            return np.linalg.solve(K, rhs)
        except np.linalg.LinAlgError:
            return None

    # ---- newton ----------------------------------------------------------
    def newton(self, sc, rd, rp, rchat):
        n = self.n
        M = self.build_M(sc)
        w = np.zeros(self.m)
        w[self.lp_rows] = rchat[self.lp_rows]
        Grp = self.apply_G(sc, rp[:, None], 1)
        for rows, vec in Grp:
            w[rows] += rchat[rows] - vec[:, 0]
        rhs1 = rd - self.A.rmatvec(w)
        if self.ne:
            rhs = np.concatenate([rhs1, rp[self.eq_rows]])
        else:
            rhs = rhs1
        K = self.factor(M)
        sol = self.solve_K(K, rhs)
        if sol is None:
            return None
        dx = sol[:n]
        dze = sol[n:]
        ds = rp - self.A.matvec(dx)
        dz = np.zeros(self.m)
        if self.ne:
            dz[self.eq_rows] = dze
        if self.lp_rows.size:
            g = sc[id(self.groups[0])] if self.groups and self.groups[0].kind == "lp" else None
        for gg in self.groups:
            if gg.kind == "lp":
                dz[gg.rows] = rchat[gg.rows] - sc[id(gg)] * ds[gg.rows]
        Gds = self.apply_G(sc, ds[:, None], 1)
        for rows, vec in Gds:
            dz[rows] = rchat[rows] - vec[:, 0]
        return dx, ds, dz

    # ---- step length -----------------------------------------------------
    def max_step(self, s, ds, z, dz):
        alpha = 1.0
        if self.lp_rows.size:
            rr = self.lp_rows
            for vec, dv in ((s, ds), (z, dz)):
                v = vec[rr]
                d = dv[rr]
                neg = d < 0
                if np.any(neg):
                    alpha = min(alpha, float(np.min(-v[neg] / d[neg])))
        for g in self.groups:
            if g.kind == "soc":
                rows = g.rows
                for vec, dv in ((s, ds), (z, dz)):
                    a1 = vec[rows[:, 0]]
                    a2 = vec[rows[:, 1:]]
                    b1 = dv[rows[:, 0]]
                    b2 = dv[rows[:, 1:]]
                    A_ = b1 * b1 - np.sum(b2 * b2, axis=1)
                    B_ = a1 * b1 - np.sum(a2 * b2, axis=1)
                    C_ = a1 * a1 - np.sum(a2 * a2, axis=1)
                    disc = np.maximum(B_ * B_ - A_ * C_, 0.0)
                    sq = np.sqrt(disc)
                    safeA = np.where(A_ == 0, 1.0, A_)
                    r1 = (-B_ - sq) / safeA
                    r2 = (-B_ + sq) / safeA
                    # A>0 : valid (-inf, min] U [max, inf)  -> step = min root
                    # A<0 : valid [min, max]                -> step = max root
                    cand = np.where(A_ > 0, np.minimum(r1, r2),
                                    np.where(A_ < 0, np.maximum(r1, r2), np.inf))
                    lin = (A_ == 0) & (B_ < 0)
                    if np.any(lin):
                        cand = np.where(lin, -C_ / (2.0 * np.where(B_ == 0, 1.0, B_)),
                                        cand)
                    cand = np.where((cand > 0) & np.isfinite(cand), cand, np.inf)
                    if cand.size:
                        alpha = min(alpha, float(np.min(cand)))
            elif g.kind == "psd":
                rows = g.rows
                d = g.dim
                for vec, dv in ((s, ds), (z, dz)):
                    S = smat_batch(vec[rows], d)
                    dS = smat_batch(dv[rows], d)
                    B = S.shape[0]
                    for i in range(B):
                        try:
                            Lc = np.linalg.cholesky(S[i])
                        except np.linalg.LinAlgError:
                            return 0.0
                        T = np.linalg.solve(Lc, dS[i])
                        Mt = np.linalg.solve(Lc, T.T)
                        ev = np.linalg.eigvalsh(0.5 * (Mt + Mt.T))
                        if ev[0] < 0:
                            alpha = min(alpha, -1.0 / ev[0])
            elif g.kind == "exp":
                rows = g.rows
                for vec, dv in ((s, ds), (z, dz)):
                    V = vec[rows.reshape(-1)].reshape(-1, 3)
                    D = dv[rows.reshape(-1)].reshape(-1, 3)
                    alpha = min(alpha, exp_max_step(V, D))
        return alpha

    # ---- certificates ----------------------------------------------------
    def cert_primal(self, z):
        """normalize z and test the primal infeasibility certificate"""
        nz = float(np.max(np.abs(z))) if z.size else 0.0
        if nz <= 0:
            return None
        zh = z / nz
        bs = float(np.max(np.abs(self.b))) if self.b.size else 0.0
        if bs <= 0:
            return None
        beta = -float((self.b / bs) @ zh)
        if beta <= 1e-7:
            return None
        a_s = float(np.max(np.abs(self.At[0]))) if self.At[0].size else 1.0
        a_s = a_s if a_s > 0 else 1.0
        lin = float(np.max(np.abs(self.A.rmatvec(zh)))) / a_s
        cd = self.dual_cone_defect(zh)
        if lin / beta <= 1e-9 and cd / beta <= 1e-9:
            return zh
        return None

    def cert_dual(self, x, s):
        nx = float(np.max(np.abs(x))) if x.size else 0.0
        if nx <= 0:
            return None
        qs = float(np.max(np.abs(self.q))) if self.q.size else 0.0
        if qs <= 0:
            return None
        xh = x / nx
        al = -float((self.q / qs) @ xh)
        if al <= 1e-7:
            return None
        ps = float(np.max(np.abs(self.Pt[0]))) if self.Pt[0].size else 1.0
        ps = ps if ps > 0 else 1.0
        qv = float(np.max(np.abs(self.P.matvec(xh)))) / ps
        a_s = float(np.max(np.abs(self.At[0]))) if self.At[0].size else 1.0
        a_s = a_s if a_s > 0 else 1.0
        sh = (self.A.matvec(xh) + s / nx) / a_s
        lv = float(np.max(np.abs(sh)))
        cd = self.primal_cone_defect(sh)
        if qv / al <= 1e-9 and lv / al <= 1e-9 and cd / al <= 1e-9:
            return (xh, s / nx)
        return None

    # ---- cone defects (for certificates only) ---------------------------
    def dual_cone_defect(self, v):
        worst = 0.0
        for kind, dim, st, w in self.blocks:
            blk = v[st:st + w]
            nm = float(np.max(np.abs(blk))) if blk.size else 0.0
            u = blk / max(1.0, nm)
            if kind == "zero":
                continue
            if kind == "nonnegative":
                worst = max(worst, max(0.0, -float(np.min(u))))
            elif kind == "soc":
                worst = max(worst, max(0.0, float(np.linalg.norm(u[1:])) - float(u[0])))
            elif kind == "exponential":
                t = np.array([-u[1], -u[0], math.e * u[2]])
                worst = max(worst, exp_violation(t))
            else:
                M = smat_batch(u, dim)
                ev = np.linalg.eigvalsh(M)
                worst = max(worst, max(0.0, -float(ev[0])))
        return worst

    def primal_cone_defect(self, v):
        worst = 0.0
        for kind, dim, st, w in self.blocks:
            blk = v[st:st + w]
            nm = float(np.max(np.abs(blk))) if blk.size else 0.0
            u = blk / max(1.0, nm)
            if kind == "zero":
                worst = max(worst, float(np.max(np.abs(u))) if u.size else 0.0)
            elif kind == "nonnegative":
                worst = max(worst, max(0.0, -float(np.min(u))))
            elif kind == "soc":
                worst = max(worst, max(0.0, float(np.linalg.norm(u[1:])) - float(u[0])))
            elif kind == "exponential":
                worst = max(worst, exp_violation(u))
            else:
                M = smat_batch(u, dim)
                ev = np.linalg.eigvalsh(M)
                worst = max(worst, max(0.0, -float(ev[0])))
        return worst

    # ---- main loop -------------------------------------------------------
    def solve(self, deadline):
        n, m = self.n, self.m
        s, z = self.init_point()
        x = np.zeros(n)
        best = None
        best_err = np.inf
        it = 0
        t_first = None
        stall = 0
        prev_mu = np.inf
        for it in range(200):
            Px = self.P.matvec(x)
            Ax = self.A.matvec(x)
            Atz = self.A.rmatvec(z)
            rp = self.b - Ax - s
            rd = -(Px + self.q + Atz)
            gap = float(s @ z) if m else 0.0
            mu = gap / max(self.nu, 1e-300)
            p0 = 0.5 * float(x @ Px) + float(self.q @ x)
            d0 = -0.5 * float(x @ Px) - float(self.b @ z)
            scp = 1.0 + max(float(np.max(np.abs(Ax))) if m else 0.0,
                            float(np.max(np.abs(s))) if m else 0.0,
                            float(np.max(np.abs(self.b))) if m else 0.0)
            scd = 1.0 + max(float(np.max(np.abs(Px))),
                            float(np.max(np.abs(self.q))),
                            float(np.max(np.abs(Atz))) if m else 0.0)
            rpr = (float(np.max(np.abs(rp))) if m else 0.0) / scp
            rdr = (float(np.max(np.abs(rd))) if n else 0.0) / scd
            sc = max(abs(p0), abs(d0))
            gr = gap / sc if sc > 0 else 0.0
            err = max(rpr, rdr, min(gr, 1.0) if sc > 0 else gap)
            if DEBUG:
                print(f"it={it:3d} rp={rpr:9.2e} rd={rdr:9.2e} gap={gap:11.4e} "
                      f"mu={mu:10.3e} p0={p0:12.6f} d0={d0:12.6f}", flush=True)
            if rpr <= 1e-9 and rdr <= 1e-9 and (gap <= 1e-9 or gr <= 1e-9):
                return ("solved", x, self.b - Ax, z)
            if err < best_err * 0.999:
                best_err = err
                best = (x, s, z)
            if elapsed() > deadline:
                break
            if t_first is None and it == 1:
                t_first = elapsed()
                deadline = min(deadline, max(0.80, 0.80 + 30.0 * t_first))
            # infeasibility detection
            if it >= 6:
                c = self.cert_primal(z)
                if c is not None:
                    return ("primal_infeasible", None, None, c)
                c = self.cert_dual(x, s)
                if c is not None:
                    return ("dual_infeasible", c[0], c[1], None)
                if mu > 1e4 * max(prev_mu, 1e-300) and it > 10:
                    break
                prev_mu = mu
            sc = self.compute_scaling(s, z, mu)
            # predictor
            rc = self.rchat_predictor(s, z)
            res = self.newton(sc, rd, rp, rc)
            if res is None:
                break
            dx, ds, dz = res
            if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(ds))
                    and np.all(np.isfinite(dz))):
                break
            a_aff = min(1.0, self.max_step(s, ds, z, dz))
            sa = s + a_aff * ds
            za = z + a_aff * dz
            mu_aff = float(sa @ za) / max(self.nu, 1e-300)
            sigma = (max(mu_aff, 0.0) / max(mu, 1e-300)) ** 3
            sigma = float(min(max(sigma, 0.0), 1.0))
            # corrector
            rc = self.rchat_corrector(sc, s, z, ds, dz, mu, sigma)
            res = self.newton(sc, rd, rp, rc)
            if res is None:
                break
            dx, ds, dz = res
            if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(ds))
                    and np.all(np.isfinite(dz))):
                break
            amax = self.max_step(s, ds, z, dz)
            tau = max(0.995, 1.0 - 10.0 * mu)
            alpha = min(1.0, tau * amax)
            if alpha <= 1e-13:
                stall += 1
                if stall > 2:
                    break
            else:
                stall = 0
            x = x + alpha * dx
            s = s + alpha * ds
            z = z + alpha * dz
        # failure: try certificates from the final iterate
        if best is not None:
            c = self.cert_primal(best[2])
            if c is not None:
                return ("primal_infeasible", None, None, c)
            c = self.cert_dual(best[0], best[1])
            if c is not None:
                return ("dual_infeasible", c[0], c[1], None)
        c = self.cert_primal(z)
        if c is not None:
            return ("primal_infeasible", None, None, c)
        c = self.cert_dual(x, s)
        if c is not None:
            return ("dual_infeasible", c[0], c[1], None)
        return None


def exp_violation(v):
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    boundary = max(abs(y), max(x, 0.0), max(-z, 0.0))
    if y > 0.0 and z > 0.0:
        interior = max(0.0, x - y * (math.log(z) - math.log(y)))
        return min(interior, boundary)
    return boundary


def exp_max_step(V, D):
    """largest alpha with V + alpha D in int K_exp for all rows"""
    B = V.shape[0]
    if B == 0:
        return 1.0
    ok = exp_inside(V)
    if not np.all(ok):
        return 0.0
    hi = np.ones(B)
    for _ in range(80):
        bad = ~exp_inside(V + hi[:, None] * D)
        if not np.any(bad):
            break
        hi[bad] *= 0.5
    else:
        return 0.0
    for _ in range(60):
        cand = hi * 2.0
        if not np.all(exp_inside(V + cand[:, None] * D)):
            break
        hi = cand
    lo = np.zeros(B)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ok = exp_inside(V + mid[:, None] * D)
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, mid, lo)
        if float(np.max(hi - lo)) < 1e-14 * max(1.0, float(np.max(hi))):
            break
    return float(np.min(hi))


# --------------------------------------------------------------------------
# HiGHS path for pure LPs
# --------------------------------------------------------------------------
def solve_lp_highs(n, m, q, b, Pt, At, cones):
    try:
        from scipy.optimize import linprog
        import scipy.sparse as sp
    except Exception:
        return None
    eq, inr = [], []
    for c in cones:
        kind, dim = c["type"], int(c["dim"])
        w = dim * (dim + 1) // 2 if kind == "psd" else dim
        st = 0
    # rebuild offsets
    start = 0
    for c in cones:
        kind, dim = c["type"], int(c["dim"])
        w = dim * (dim + 1) // 2 if kind == "psd" else dim
        rr = np.arange(start, start + w)
        if kind == "zero":
            eq.append(rr)
        elif kind == "nonnegative":
            inr.append(rr)
        else:
            return None
        start += w
    eq = np.concatenate(eq) if eq else np.zeros(0, np.int64)
    inr = np.concatenate(inr) if inr else np.zeros(0, np.int64)
    Am = sp.csc_matrix((At[0], At[1], At[2]), shape=At[3])
    Aub = Am[inr, :] if inr.size else None
    bub = b[inr] if inr.size else None
    Aeq = Am[eq, :] if eq.size else None
    beq = b[eq] if eq.size else None
    res = linprog(q, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq,
                  bounds=[(None, None)] * n, method="highs")
    if res.status == 0 and res.x is not None:
        x = np.asarray(res.x, dtype=np.float64)
        z = np.zeros(m)
        s = np.zeros(m)
        if inr.size:
            s[inr] = b[inr] - Am[inr, :] @ x
            z[inr] = -np.asarray(res.ineqlin.marginals, dtype=np.float64)
        if eq.size:
            z[eq] = -np.asarray(res.eqlin.marginals, dtype=np.float64)
        return ("solved", x, s, z)
    if res.status == 2:
        return ("infeasible",)
    if res.status == 3:
        return ("unbounded",)
    return None


def lp_certificate(n, m, q, b, Pt, At, cones, kind):
    try:
        from scipy.optimize import linprog
        import scipy.sparse as sp
    except Exception:
        return None
    eq, inr = [], []
    start = 0
    for c in cones:
        k, dim = c["type"], int(c["dim"])
        w = dim * (dim + 1) // 2 if k == "psd" else dim
        rr = np.arange(start, start + w)
        if k == "zero":
            eq.append(rr)
        elif k == "nonnegative":
            inr.append(rr)
        else:
            return None
        start += w
    eq = np.concatenate(eq) if eq else np.zeros(0, np.int64)
    inr = np.concatenate(inr) if inr else np.zeros(0, np.int64)
    Am = sp.csc_matrix((At[0], At[1], At[2]), shape=At[3])
    if kind == "primal":
        if float(np.max(np.abs(b), initial=0.0)) == 0:
            return None
        bounds = [(0.0, 1.0)] * m
        for i in eq.tolist():
            bounds[i] = (-1.0, 1.0)
        res = linprog(b, A_eq=Am.T, b_eq=np.zeros(n), bounds=bounds,
                      method="highs")
        if res.status == 0 and res.x is not None:
            z = np.asarray(res.x, dtype=np.float64)
            nz = float(np.max(np.abs(z)))
            if nz <= 0:
                return None
            zh = z / nz
            bs = float(np.max(np.abs(b)))
            if bs > 0 and -float(b @ zh) / bs > 1e-6:
                return ("primal_infeasible", None, None, zh)
        return None
    else:
        if float(np.max(np.abs(q), initial=0.0)) == 0:
            return None
        Aub = Am[inr, :] if inr.size else None
        Aeq = Am[eq, :] if eq.size else None
        rows = [(-1.0, 1.0)] * n
        Aextra = None
        bextra = None
        if Pt[0].size:
            Pm = sp.csc_matrix((Pt[0], Pt[1], Pt[2]), shape=Pt[3])
            Aextra = Pm
            bextra = np.zeros(n)
        A_ub = Aub
        if Aextra is not None:
            A_ub = sp.vstack([Aub, Aextra]) if Aub is not None else Aextra
        b_ub = (np.zeros(inr.size + n) if Aextra is not None
                else np.zeros(inr.size))
        A_eq = Aeq
        if Aextra is not None:
            A_eq = (sp.vstack([Aeq, Aextra]) if Aeq is not None else Aextra)
            b_eq = np.zeros(eq.size + n)
        else:
            b_eq = np.zeros(eq.size)
        res = linprog(q, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=rows, method="highs")
        if res.status == 0 and res.x is not None:
            x = np.asarray(res.x, dtype=np.float64)
            nx = float(np.max(np.abs(x)))
            if nx <= 0:
                return None
            xh = x / nx
            s = -Am @ xh
            qs = float(np.max(np.abs(q)))
            if -float(q @ xh) / qs > 1e-6:
                return ("dual_infeasible", xh, s, None)
        return None


# --------------------------------------------------------------------------
def main():
    argv = sys.argv[1:]
    inp = out = None
    i = 0
    while i < len(argv):
        if argv[i] == "--input" and i + 1 < len(argv):
            inp = argv[i + 1]
            i += 2
        elif argv[i] == "--output" and i + 1 < len(argv):
            out = argv[i + 1]
            i += 2
        else:
            i += 1
    if inp is None or out is None:
        sys.exit(2)
    meta, q, b, Pt, At = load_input(inp)
    n, m = q.size, b.size
    cones = meta["cones"]
    kinds = set(c["type"] for c in cones)
    deadline = 240.0
    result = None
    is_pure_lp = (Pt[0].size == 0 and kinds <= {"zero", "nonnegative"})
    if is_pure_lp:
        r = solve_lp_highs(n, m, q, b, Pt, At, cones)
        if r is not None:
            if r[0] == "solved":
                result = ("solved", r[1], r[2], r[3])
            elif r[0] == "infeasible":
                c = lp_certificate(n, m, q, b, Pt, At, cones, "primal")
                if c is not None:
                    result = c
            elif r[0] == "unbounded":
                c = lp_certificate(n, m, q, b, Pt, At, cones, "dual")
                if c is not None:
                    result = c
    if result is None:
        try:
            sv = Solver(meta, q, b, Pt, At)
            if sv.n_ineq == 0:
                K = np.zeros((n + m, n + m))
                K[:n, :n] = sv.Pd
                K[:n, n:] = sv.Aeq.T
                K[n:, :n] = sv.Aeq
                sol = np.linalg.solve(K, np.concatenate([-q, b]))
                result = ("solved", sol[:n], np.zeros(m), sol[n:])
            else:
                result = sv.solve(deadline)
        except Exception:
            result = None
    if result is None and kinds <= {"zero", "nonnegative"}:
        for kind in ("primal", "dual"):
            c = lp_certificate(n, m, q, b, Pt, At, cones, kind)
            if c is not None:
                result = c
                break
    if result is None:
        write_output(out, "unresolved")
        return
    st = result[0]
    if st == "solved":
        write_output(out, "solved", x=result[1], s=result[2], z=result[3])
    elif st == "primal_infeasible":
        write_output(out, "primal_infeasible", z=result[3])
    elif st == "dual_infeasible":
        write_output(out, "dual_infeasible", x=result[1], s=result[2])
    else:
        write_output(out, "unresolved")


if __name__ == "__main__":
    main()
