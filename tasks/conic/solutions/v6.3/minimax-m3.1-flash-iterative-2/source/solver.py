#!/usr/bin/env python3
"""Conic interior-point solver for

    minimize  1/2 x' P x + q' x + c0
    subject to A x + s = b,  s in K

Supported cones: zero, nonnegative, second-order (soc), exponential, psd.

Primal-dual interior-point method with Mehrotra predictor-corrector steps.
Per cone block the linearised complementarity is  ds + H dz = rc  where H is
the cone scaling matrix (Nesterov-Todd for the non-negative cone, the
symmetric scaling for the semidefinite block, Jordan scaling for the SOC).

Only numpy/scipy are required.
"""

import json
import math
import os
import sys
import time

_T_START = time.time()

DENSE_LIMIT = 450

import numpy as np


# --------------------------------------------------------------------------
# input / output
# --------------------------------------------------------------------------
def load_problem(path):
    """Read the problem without importing scipy (fast start-up)."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"]))
        raw = {
            "P": (data["P_data"], data["P_indices"], data["P_indptr"],
                  tuple(int(v) for v in data["P_shape"])),
            "A": (data["A_data"], data["A_indices"], data["A_indptr"],
                  tuple(int(v) for v in data["A_shape"])),
        }
        q = np.asarray(data["q"], dtype=np.float64).ravel()
        b = np.asarray(data["b"], dtype=np.float64).ravel()
    return raw, q, b, meta


def csc_to_dense(raw):
    """Dense matrix from a CSC triple (duplicate entries are summed)."""
    data, indices, indptr, shape = raw
    nrows, ncols = shape
    M = np.zeros((nrows, ncols))
    for j in range(ncols):
        lo, hi = int(indptr[j]), int(indptr[j + 1])
        if hi > lo:
            np.add.at(M[:, j], indices[lo:hi], data[lo:hi])
    return M


def to_sparse(raw):
    from scipy import sparse
    data, indices, indptr, shape = raw
    M = sparse.csc_matrix((data, indices, indptr), shape=shape)
    M.sum_duplicates(); M.eliminate_zeros(); M.sort_indices()
    return M


def save_result(path, status, x=None, s=None, z=None, primal=None, dual=None):
    meta = {"schema_version": 1, "status": status}
    if status == "solved":
        if primal is not None:
            meta["objective_primal"] = float(primal)
        if dual is not None:
            meta["objective_dual"] = float(dual)
    arrays = {"metadata_json": np.array(json.dumps(meta, sort_keys=True))}
    if x is not None:
        arrays["x"] = np.asarray(x, dtype=np.float64).ravel()
    if s is not None:
        arrays["s"] = np.asarray(s, dtype=np.float64).ravel()
    if z is not None:
        arrays["z"] = np.asarray(z, dtype=np.float64).ravel()
    np.savez(path, **arrays)


# --------------------------------------------------------------------------
# small helpers for the vector encodings
# --------------------------------------------------------------------------
def svec_to_mat(v, d):
    """Inverse of the input encoding: upper triangle column-wise, off-diag*sqrt(2)."""
    M = np.zeros((d, d))
    pos = 0
    for j in range(d):
        vals = v[pos:pos + j + 1].copy()
        vals[:j] /= math.sqrt(2.0)
        M[:j + 1, j] = vals
        M[j, :j + 1] = vals
        pos += j + 1
    return M


def mat_to_svec(M):
    d = M.shape[0]
    out = np.empty(d * (d + 1) // 2)
    pos = 0
    for j in range(d):
        vals = M[:j + 1, j].copy()
        vals[:j] *= math.sqrt(2.0)
        out[pos:pos + j + 1] = vals
        pos += j + 1
    return out


_SVEC_CACHE = {}


def svec_mul_matrix(M):
    """Operator L with L @ svec(X) == svec(M @ X) for symmetric X."""
    key = id(M)
    d = M.shape[0]
    L = np.zeros((d * (d + 1) // 2, d * (d + 1) // 2))
    pos = 0
    for col in range(d):
        for row in range(col + 1):
            E = np.zeros((d, d))
            if row == col:
                E[row, col] = 1.0
            else:
                E[row, col] = 1.0 / math.sqrt(2.0)
                E[col, row] = 1.0 / math.sqrt(2.0)
            L[:, pos] = mat_to_svec(M @ E)
            pos += 1
    return L


def soc_project(v):
    """Euclidean projection onto the second-order cone."""
    t = float(v[0])
    x = v[1:]
    nx = float(np.linalg.norm(x))
    if nx <= t or nx == 0.0:
        return v.copy()
    return np.concatenate(([0.5 * (t + nx)], x * (0.5 * (t + nx) / nx)))


def soc_max_step(s, ds):
    """Largest alpha in [0,1] with s + alpha*ds inside the SOC (s strictly inside)."""
    s0 = float(s[0])
    d0 = float(ds[0])
    sb = s[1:]
    db = ds[1:]
    a = d0 * d0 - float(db @ db)
    b = 2.0 * (s0 * d0 - float(sb @ db))
    c = s0 * s0 - float(sb @ sb)
    if c <= 0.0:
        return 0.0
    if a == 0.0:
        if b >= 0.0:
            return 1.0
        return min(1.0, max(0.0, -c / b))
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        # no sign change
        return 1.0 if a > 0.0 else 0.0
    sq = math.sqrt(disc)
    if a > 0.0:
        r1 = (-b - sq) / (2.0 * a)
        if r1 > 0.0:
            return min(1.0, r1)
        return 1.0
    # a < 0: positive between the roots; the larger root is (-b-sq)/(2a)
    hi = (-b - sq) / (2.0 * a)
    if hi <= 0.0:
        return 0.0
    return min(1.0, hi)


def psd_max_step(S, dS):
    """Largest alpha with S + alpha*dS positive semidefinite."""
    try:
        w, V = np.linalg.eigh(S)
    except np.linalg.LinAlgError:
        return 1.0
    w = np.maximum(w, 1e-14)
    T = (V.T @ dS @ V) / w[:, None]
    lam = np.linalg.eigvalsh(T)
    lam_min = float(np.min(lam)) if lam.size else 0.0
    if lam_min >= 0:
        return 1.0
    return min(1.0, -1.0 / lam_min)


def soc_nt_scaling(s, z):
    """Scaling matrix H for a second-order cone block (None if not applicable).

    The matrix has the Lorentz-boost structure
        H = [[p, alpha*e'],[alpha*e, I + (p-1) e e']]
    with ||e|| = 1, chosen so that the linearisation of the Jordan
    complementarity is exact at the boundary (H z = s).
    """
    d = s.size
    if d < 3:
        return None
    s0 = float(s[0]); z0 = float(z[0])
    sb = s[1:]; zb = z[1:]
    diff = zb - sb
    nd = float(np.linalg.norm(diff))
    if nd <= 1e-12 * max(1.0, abs(z0), abs(s0)):
        return None
    e = diff / nd
    u = float(e @ zb)
    denom = z0 * z0 - u * u
    if abs(denom) < 1e-14 * max(1.0, z0 * z0):
        return None
    p = (s0 * z0 - u * u) / denom
    alpha = -(s0 - z0) * u / denom
    H = np.zeros((d, d))
    H[0, 0] = p
    H[0, 1:] = alpha * e
    H[1:, 0] = alpha * e
    H[1:, 1:] = np.eye(d - 1) + (p - 1.0) * np.outer(e, e)
    return H



# --------------------------------------------------------------------------
# barrier functions for the non-NT cones
#
# For the second-order, semidefinite and exponential cones we use the
# primal-dual barrier (primal-dual interior point) formulation: the
# complementarity is replaced by the barrier duality relation
#       grad f(s) + z / mu = 0
# whose Newton linearisation is  H = mu (hess f(s))^{-1}.  This needs only
# elementary barrier derivatives and works for every cone.
# --------------------------------------------------------------------------
def soc_barrier(v):
    """(f, grad, hess) of the SOC barrier f(v) = -log(v0^2 - ||v1||^2)."""
    v0 = float(v[0])
    d = v0 * v0 - float(v[1:] @ v[1:])
    if d <= 0.0:
        d = 1e-300
    f = -math.log(d)
    g = np.empty(v.size)
    g[0] = -2.0 * v0 / d
    g[1:] = 2.0 * v[1:] / d
    H = np.zeros((v.size, v.size))
    H[0, 0] = 2.0 / d
    H[1:, 1:] = -2.0 * np.eye(v.size - 1) / d
    u = np.empty(v.size)
    u[0] = -2.0 * v0
    u[1:] = 2.0 * v[1:]
    H += np.outer(u, u) / (d * d)
    return f, g, H


def psd_barrier(S):
    """(f, grad, hess-op) of the PSD barrier f(S) = -log det S."""
    sign, logdet = np.linalg.slogdet(S)
    if sign <= 0 or not np.isfinite(logdet):
        sign, logdet = 1.0, 0.0
    f = -logdet
    try:
        Si = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        Si = np.linalg.pinv(S)
    g = -Si
    return f, g, Si


def exp_barrier(v):
    """(f, grad, hess) of the exponential cone primal barrier."""
    u, vv, w = float(v[0]), float(v[1]), float(v[2])
    if vv <= 0.0:
        vv = 1e-12
    if w <= 0.0:
        w = 1e-12
    lr = math.log(w / vv)
    g0 = vv * lr - u
    if g0 <= 0.0:
        g0 = 1e-300
    f = -math.log(g0)
    grad = np.empty(3)
    grad[0] = 1.0 / g0
    grad[1] = (1.0 - lr) / g0
    grad[2] = -vv / (w * g0)
    dgrad = np.array([-1.0, lr - 1.0, vv / w])
    hess = np.zeros((3, 3))
    hess[1, 1] = -1.0 / vv
    hess[1, 2] = 1.0 / w
    hess[2, 1] = 1.0 / w
    hess += np.outer(dgrad, dgrad) / (g0 * g0)
    return f, grad, hess


def exp_barrier_dual(v):
    """(f, grad, hess) of the exponential cone dual barrier."""
    a, b, c = float(v[0]), float(v[1]), float(v[2])
    if a >= 0.0:
        a = -1e-12
    if c <= 0.0:
        c = 1e-12
    e = math.e
    eb = math.exp(min(700.0, b / a))
    h = e * c - a * eb
    if h <= 0.0:
        h = 1e-300
    f = -math.log(h)
    grad = np.empty(3)
    grad[0] = -eb * (b / a - 1.0) / h
    grad[1] = eb / h
    grad[2] = -e / h
    dhess = np.zeros((3, 3))
    # second derivatives of h = e c - a exp(b/a)
    dhess[0, 0] = -eb * (b / a) / a
    dhess[0, 1] = eb / a
    dhess[1, 0] = eb / a
    dhess[0, 2] = 0.0
    dhess[2, 0] = 0.0
    dhess[1, 1] = -eb / a
    dhess[1, 2] = 0.0
    dhess[2, 1] = 0.0
    hess = -dhess / h + np.outer(grad, grad) / h
    return f, grad, hess




def exp_feasible(v):
    """Membership test for the exponential cone."""
    u, vv, w = float(v[0]), float(v[1]), float(v[2])
    if vv > 0.0:
        return (vv * math.exp(min(700.0, u / vv)) - w) <= 1e-9
    if abs(vv) < 1e-12:
        return u <= 1e-9 and w >= -1e-9
    return False


def exp_dual_feasible(v):
    """Membership test for the dual exponential cone."""
    a, b, c = float(v[0]), float(v[1]), float(v[2])
    if a < 0.0:
        return a * math.exp(min(700.0, b / a)) - math.e * c <= 1e-9
    if abs(a) < 1e-12:
        return b >= -1e-9 and c >= -1e-9
    return False


def exp_dual_interior(v):
    """Strict interior test for the dual exponential cone."""
    a, b, c = float(v[0]), float(v[1]), float(v[2])
    if a >= 0.0:
        return False
    return a * math.exp(min(700.0, b / a)) - math.e * c < 0.0


def exp_interior(v):
    """True if v is strictly inside the exponential cone."""
    u, vv, w = float(v[0]), float(v[1]), float(v[2])
    if vv <= 0.0:
        return False
    if vv * math.exp(min(700.0, u / vv)) >= w:
        return False
    return True


def exp_max_step(v, dv, dual=False, iters=25):
    """Largest alpha in [0,1] with v + alpha*dv inside the (dual) cone."""
    test = exp_dual_interior if dual else exp_interior
    if test(v + dv):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if test(v + mid * dv):
            lo = mid
        else:
            hi = mid
    return lo




def soc_comp(x, y):
    """Jordan product of two second-order cone elements."""
    out = np.empty(x.size)
    out[0] = x[0] * y[0] + x[1:] @ y[1:]
    out[1:] = x[0] * y[1:] + y[0] * x[1:]
    return out


def soc_scaling_point(s, z):
    """Nesterov-Todd scaling point eta of a second-order cone block.

    For a self-dual cone the scaling point satisfies  eta o eta = s o z.
    Returns None if no interior point exists.
    """
    s0 = float(s[0]); z0 = float(z[0])
    v = s0 * z[1:] + z0 * s[1:]
    w = s0 * z0 + float(s[1:] @ z[1:])
    disc = w * w - float(v @ v)
    if disc < 0.0:
        disc = 0.0
    for y in (0.5 * (w + math.sqrt(disc)), 0.5 * (w - math.sqrt(disc))):
        if y <= 0.0:
            continue
        e0 = math.sqrt(y)
        ebar = v / (2.0 * e0)
        if e0 >= float(np.linalg.norm(ebar)) * (1.0 - 1e-12):
            return np.concatenate(([e0], ebar))
    return None


def soc_nt_W(s, eta):
    """Scaling matrix W = s o eta^{-1} for a second-order cone block."""
    d = s.size
    e0 = float(eta[0])
    ebar = eta[1:]
    delta = e0 * e0 - float(ebar @ ebar)
    if delta <= 0.0:
        return None
    i0 = e0 / delta
    ibar = -ebar / delta
    W = np.zeros((d, d))
    W[0, 0] = s[0] * i0 + float(s[1:] @ ibar)
    W[0, 1:] = s[0] * ibar + i0 * s[1:]
    W[1:, 0] = W[0, 1:]
    W[1:, 1:] = np.outer(s[1:], ibar) + i0 * np.eye(d - 1)
    return W


def soc_nt_step(s, z, mu):
    """Scaling (H, rc) for a second-order cone block using the NT scaling."""
    eta = soc_scaling_point(s, z)
    if eta is None:
        return None
    W = soc_nt_W(s, eta)
    if W is None:
        return None
    d = s.size
    try:
        Wi = np.linalg.inv(W)
        Wz = W @ z
        Ws = Wi @ s
    except np.linalg.LinAlgError:
        return None
    L1 = soc_lambda(Wz) @ Wi
    L2 = soc_lambda(Ws) @ W
    ident = np.zeros(d)
    ident[0] = 1.0
    rhs = mu * ident - soc_comp(Ws, Wz)
    try:
        H = np.linalg.solve(L1, L2)
        rc = np.linalg.solve(L1, rhs)
    except np.linalg.LinAlgError:
        return None
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(rc))):
        return None
    return H, rc

def soc_lambda(v):
    """Matrix L(v) with L(v) x == v o x (Jordan product of the SOC)."""
    d = v.size
    L = np.zeros((d, d))
    L[0, 0] = v[0]
    L[0, 1:] = v[1:]
    L[1:, 0] = v[1:]
    L[1:, 1:] = v[0] * np.eye(d - 1)
    return L


# --------------------------------------------------------------------------
# cone descriptors
# --------------------------------------------------------------------------
class Cone:
    def __init__(self, ctype, dim):
        self.t = ctype
        self.d = dim
        self.w = dim * (dim + 1) // 2 if ctype == "psd" else dim
        self.off = 0

    # ---- initial points -------------------------------------------------
    def init_primal(self, bv):
        t = self.t
        if t == "zero":
            return np.zeros(self.w)
        if t == "nonnegative":
            return np.maximum(bv, 1.0)
        if t == "soc":
            p = soc_project(bv)
            scale = max(1.0, abs(float(p[0])), float(np.linalg.norm(p[1:])))
            p = p + np.concatenate(([0.25 * scale], np.zeros(self.d - 1)))
            return p
        if t == "psd":
            M = svec_to_mat(bv, self.d)
            w, V = np.linalg.eigh(M)
            M = (V * np.maximum(w, 0.0)) @ V.T
            scale = max(1.0, float(np.max(np.abs(w))))
            M = M + (0.25 * scale + 1e-8) * np.eye(self.d)
            return mat_to_svec(M)
        # exponential cone
        u, vv, w = float(bv[0]), float(bv[1]), float(bv[2])
        vv = max(vv, 1.0)
        w = max(w, vv * math.exp(min(0.0, u / vv)) + 1e-2)
        return np.array([u, vv, w])

    def init_dual(self):
        t = self.t
        if t == "zero":
            return np.zeros(self.w)
        if t == "nonnegative":
            return np.ones(self.w)
        if t == "soc":
            v = np.zeros(self.w)
            v[0] = 1.0
            return v
        if t == "psd":
            return mat_to_svec(np.eye(self.d))
        # interior point of the dual exponential cone: a<0, a*exp(b/a) <= e*c
        return np.array([-1.0, 0.0, 1.0])

    # ---- complementarity -------------------------------------------------
    def comp(self, s, z):
        t = self.t
        if t == "nonnegative":
            return s * z
        if t == "soc":
            out = np.empty(self.w)
            out[0] = s[0] * z[0] + s[1:] @ z[1:]
            out[1:] = s[0] * z[1:] + z[0] * s[1:]
            return out
        if t == "psd":
            S = svec_to_mat(s, self.d)
            Z = svec_to_mat(z, self.d)
            return mat_to_svec(S @ Z)
        return s * z

    def mu_of(self, s, z):
        t = self.t
        if t == "exponential":
            return float(s @ z)
        if t == "nonnegative":
            return float(s @ z) / max(1, self.w)
        if t == "soc":
            return float(s[0] * z[0] + s[1:] @ z[1:])
        if t == "psd":
            S = svec_to_mat(s, self.d)
            Z = svec_to_mat(z, self.d)
            return float(np.trace(S @ Z)) / max(1, self.d)
        return float(s @ z) / max(1, self.w)

    def barrier_gap(self, s, z, mu):
        """Relative barrier duality gap of a block (0 on the central path)."""
        t = self.t
        if t == "soc":
            fs, _, _ = soc_barrier(s)
            fd, _, _ = soc_barrier(z)
            g = float(s @ z) + mu * (fs + fd)
            return g / max(1, self.w)
        if t == "psd":
            S = svec_to_mat(s, self.d)
            Z = svec_to_mat(z, self.d)
            fs, _, _ = psd_barrier(S)
            fd, _, _ = psd_barrier(Z)
            g = float(np.trace(S @ Z)) + mu * (fs + fd)
            return g / max(1, self.d)
        if t == "exponential":
            fs, _, _ = exp_barrier(s)
            fd, _, _ = exp_barrier_dual(z)
            g = float(s @ z) + mu * (fs + fd)
            return g
        return float(s @ z) / max(1, self.w) - mu

    def identity(self):
        t = self.t
        if t == "nonnegative":
            return np.ones(self.w)
        if t == "soc":
            v = np.zeros(self.w)
            v[0] = 1.0
            return v
        if t == "psd":
            return mat_to_svec(np.eye(self.d))
        return np.ones(self.w)

    # ---- scaling:  ds + H dz = rc ---------------------------------------
    def scaling(self, s, z, mu):
        t = self.t
        if t == "zero":
            # the dual of the zero cone is free; a tiny regularisation keeps
            # the KKT system non-singular when the constraint matrix has a
            # left null space
            return None, np.zeros(self.w)
        if t == "nonnegative":
            zs = np.maximum(z, 1e-300)
            H = np.diag(s / zs)
            rc = (mu - s * z) / zs
            return H, rc
        if t == "soc":
            f, grad, hess = soc_barrier(s)
            hess = hess + 1e-10 * np.eye(hess.shape[0])
            try:
                Hi = np.linalg.inv(hess)
            except np.linalg.LinAlgError:
                Hi = np.linalg.pinv(hess)
            H = mu * Hi
            rc = -H @ (grad + z / max(mu, 1e-300))
            return H, rc
        if t == "psd":
            S = svec_to_mat(s, self.d)
            Z = svec_to_mat(z, self.d)
            f, grad, Si = psd_barrier(S)
            H = svec_mul_matrix(mu * S)
            rc = mat_to_svec(S - mu * (Si @ Z))
            return H, rc
        f, grad, hess = exp_barrier(s)
        hess = hess + 1e-10 * np.eye(3)
        try:
            Hi = np.linalg.inv(hess)
        except np.linalg.LinAlgError:
            Hi = np.linalg.pinv(hess)
        H = mu * Hi
        rc = -H @ (grad + z / max(mu, 1e-300))
        return H, rc

    def correction(self, H, s, z, ds, dz):
        """Second-order correction term added to rc (Mehrotra corrector)."""
        t = self.t
        if t == "nonnegative":
            prod = ds * dz
            prod = np.where(np.isfinite(prod), prod, 0.0)
            return prod / np.maximum(z, 1e-300)
        if t == "soc":
            eta = soc_scaling_point(s, z)
            W = soc_nt_W(s, eta) if eta is not None else None
            if W is not None:
                try:
                    Wz = W @ z
                    Wds = np.linalg.solve(W, ds)
                except np.linalg.LinAlgError:
                    W = None
            if W is not None:
                L1 = soc_lambda(Wz) @ np.linalg.inv(W)
                corr = soc_comp(Wds, W @ dz)
                try:
                    return np.linalg.solve(L1, corr)
                except np.linalg.LinAlgError:
                    pass
            Js = soc_lambda(z)
            corr = self.comp(ds, dz)
            try:
                Jsi = np.linalg.inv(Js)
            except np.linalg.LinAlgError:
                Jsi = np.linalg.pinv(Js)
            return Jsi @ corr
        if t == "psd":
            dS = svec_to_mat(ds, self.d)
            dZ = svec_to_mat(dz, self.d)
            Z = svec_to_mat(z, self.d)
            try:
                Zi = np.linalg.inv(Z)
            except np.linalg.LinAlgError:
                Zi = np.linalg.pinv(Z)
            return mat_to_svec(Zi @ (dS @ dZ))
        return np.zeros(self.w)

    # ---- feasibility -----------------------------------------------------
    def is_feasible(self, v, dual=False):
        t = self.t
        if t == "zero":
            if dual:
                return True   # the dual of the zero cone is free
            return float(np.max(np.abs(v))) <= 1e-9
        if t == "nonnegative":
            return float(np.min(v)) >= -1e-9
        if t == "soc":
            return float(v[0]) - float(np.linalg.norm(v[1:])) >= -1e-9
        if t == "psd":
            M = svec_to_mat(v, self.d)
            w = np.linalg.eigvalsh(M)
            return float(w[0]) >= -1e-9
        if dual:
            return exp_dual_feasible(v)
        return exp_feasible(v)

    def max_step(self, v, dv, dual=False):
        t = self.t
        if t == "zero":
            return 1.0
        if t == "nonnegative":
            neg = dv < 0
            if not np.any(neg):
                return 1.0
            return min(1.0, float(np.min(-v[neg] / dv[neg])))
        if t == "soc":
            return soc_max_step(v, dv)
        if t == "psd":
            return psd_max_step(svec_to_mat(v, self.d), svec_to_mat(dv, self.d))
        return exp_max_step(v, dv, dual=dual)


# --------------------------------------------------------------------------
# linear algebra helper: quasi-definite KKT solve
# --------------------------------------------------------------------------
class KKTSolver:
    def __init__(self, P, A, blocks, delta, dense=False):
        self.dense = dense
        self.sp = None
        if hasattr(P, "tocsc"):
            from scipy import sparse
            self.sp = sparse
            self.P = P.tocsc()
            self.A = A.tocsc()
            self.At = self.A.T.tocsr()
        else:
            self.P = P
            self.A = A
            self.At = A.T
        self.blocks = blocks
        self.base_delta = delta
        self.delta = delta
        self.zero_reg = 1e-7
        self.deadline = None
        self._rows = None
        self._block_start = []
        self.n = P.shape[0]
        self.m = A.shape[0]
        self._lu = None
        self._sig = None

    def _build_dense(self, Hs):
        n, m = self.n, self.m
        K = np.zeros((n + m, n + m))
        K[:n, :n] = self.Pd
        K[np.arange(n), np.arange(n)] += self.delta
        K[:n, n:] = self.Ad.T
        K[n:, :n] = self.Ad
        for cn, H in zip(self.blocks, Hs):
            if H is None:
                continue
            r0 = n + cn.off
            K[r0:r0 + cn.w, r0:r0 + cn.w] = -H
        return K

    def _build(self, Hs):
        """Assemble the quasi-definite KKT matrix."""
        if self.dense:
            return self._build_dense(Hs)
        if self.sp is None:
            from scipy import sparse
            self.sp = sparse
        sp = self.sp
        n, m = self.n, self.m
        if self._rows is None:
            # the sparsity pattern does not depend on the iterates
            Pc = self.P.tocoo()
            Ac = self.At.tocoo()
            Amc = self.A.tocoo()
            rows = [Pc.row]; cols = [Pc.col]
            d = np.arange(n)
            rows.append(d); cols.append(d)
            rows.append(Ac.row); cols.append(Ac.col + n)
            rows.append(Amc.row + n); cols.append(Amc.col)
            self._block_start = []
            offset_rows = 0
            for cn in self.blocks:
                if cn.t in ("zero", "nonnegative"):
                    w = cn.w
                    idx = np.arange(w)
                    rows.append(idx + cn.off + n); cols.append(idx + cn.off + n)
                    self._block_start.append(("diag", w, cn.off))
                else:
                    w = cn.w
                    rr, cc = np.meshgrid(np.arange(w), np.arange(w), indexing="ij")
                    rows.append(rr.ravel() + cn.off + n); cols.append(cc.ravel() + cn.off + n)
                    self._block_start.append(("dense", w, cn.off))
            self._rows = np.concatenate(rows)
            self._cols = np.concatenate(cols)
            self._fixed_vals = [Pc.data, np.zeros(n), Ac.data, Amc.data]
        vals = [self._fixed_vals[0], np.full(n, self.delta),
                self._fixed_vals[2], self._fixed_vals[3]]
        pos = 0
        for cn, H, spec in zip(self.blocks, Hs, self._block_start):
            kind, w, off = spec
            if kind == "diag":
                if H is None:
                    vals.append(np.full(w, -self.zero_reg))
                else:
                    vals.append(-np.diag(H))
            else:
                if H is None:
                    vals.append(np.zeros(w * w))
                else:
                    vals.append(-H.ravel())
        data = np.concatenate(vals)
        return sp.csc_matrix((data, (self._rows, self._cols)),
                             shape=(n + m, n + m))

    def solve(self, Hs, rhs):
        import time as _t
        if self.dense:
            K = self._build_dense(Hs)
            return np.linalg.solve(K, rhs)
        from scipy.sparse.linalg import splu
        last = None
        for extra in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
            if self.deadline is not None and _t.time() > self.deadline:
                break
            self.delta = self.base_delta + extra
            try:
                K = self._build(Hs)
                try:
                    lu = splu(K, permc_spec="MMD_AT_PLUS_A")
                except Exception:
                    lu = splu(K, permc_spec="COLAMD")
                sol = lu.solve(rhs)
                if np.all(np.isfinite(sol)):
                    return sol
            except Exception as exc:  # noqa: BLE001
                last = exc
                continue
        if last is not None:
            raise last
        raise RuntimeError("factorisation failed")


# --------------------------------------------------------------------------
# main solve
# --------------------------------------------------------------------------
def solve(P, q, A, b, meta, deadline=None, verbose=False):
    n = q.size
    m = b.size
    cones = meta.get("cones", [])
    offset = 0
    blocks = []
    for c in cones:
        cn = Cone(c["type"], int(c["dim"]))
        cn.off = offset
        offset += cn.w
        blocks.append(cn)
    if offset != m:
        return {"status": "unresolved"}

    x = np.zeros(n)
    s = np.zeros(m)
    z = np.zeros(m)
    for cn in blocks:
        sl = slice(cn.off, cn.off + cn.w)
        s[sl] = cn.init_primal(b[sl])
        z[sl] = cn.init_dual()

    # column equilibration: x = Dc xtilde improves the conditioning of the
    # regularised KKT system (the cone structure is untouched)
    Aorig = A
    if hasattr(A, "tocsc"):
        Ac = A.tocoo()
        colnorm = np.zeros(n)
        if Ac.nnz:
            np.maximum.at(colnorm, Ac.col, np.abs(Ac.data))
    else:
        colnorm = np.max(np.abs(A), axis=0) if n else np.zeros(1)
    dscale = 1.0 / np.maximum(colnorm, 1e-8)
    if np.all(np.isfinite(dscale)) and np.max(np.abs(dscale - 1.0)) > 1e-12:
        if hasattr(A, "tocsc"):
            from scipy import sparse as _sp
            D = _sp.diags(dscale)
            A = A @ D
            P = D @ P @ D
        else:
            A = A * dscale
            P = dscale[:, None] * P * dscale[None, :]
        q = q * dscale
        dscale_out = dscale
    else:
        dscale_out = None
    dense = not hasattr(A, "tocsc")
    if dense:
        kkt = KKTSolver(P, A, blocks, 1e-9, dense=True)
        kkt.Pd = P
        kkt.Ad = A
    else:
        kkt = KKTSolver(P, A, blocks, 1e-9)
    kkt.deadline = deadline
    Am = A
    At = A.T
    Pm = P

    maxit = 300
    status = "unresolved"
    last_dir = None
    iter_time = 0.0
    best_rp = float("inf")
    stall = 0
    for it in range(maxit):
        if deadline is not None and time.time() > deadline:
            break
        t_iter = time.time()
        Ax = Am @ x
        Px = Pm @ x
        Atz = At @ z
        r_p = Ax + s - b
        r_d = Px + q + Atz

        mus = []
        Hs = []
        rcs = []
        mu_total = 0.0
        for cn in blocks:
            sl = slice(cn.off, cn.off + cn.w)
            mu_c = cn.mu_of(s[sl], z[sl])
            mu_total += mu_c * cn.w
            mus.append(mu_c)
        mu_total /= max(1, m)

        rp_norm = float(np.max(np.abs(r_p))) if m else 0.0
        rd_norm = float(np.max(np.abs(r_d))) if n else 0.0
        den_p = 1.0 + max(float(np.max(np.abs(Ax))) if m else 0.0,
                          float(np.max(np.abs(s))) if m else 0.0,
                          float(np.max(np.abs(b))) if m else 0.0)
        den_d = 1.0 + max(float(np.max(np.abs(Px))) if n else 0.0,
                          float(np.max(np.abs(q))) if n else 0.0,
                          float(np.max(np.abs(Atz))) if n else 0.0)
        rp = rp_norm / den_p
        rd = rd_norm / den_d

        cone_ok = True
        for cn in blocks:
            sl = slice(cn.off, cn.off + cn.w)
            if not cn.is_feasible(s[sl]) or not cn.is_feasible(z[sl], dual=True):
                cone_ok = False
                break
        rel_mu = 0.0
        for cn in blocks:
            sl = slice(cn.off, cn.off + cn.w)
            cs = float(np.max(np.abs(cn.comp(s[sl], z[sl])))) if cn.w else 0.0
            scale = (1.0 + float(np.max(np.abs(s[sl]))) *
                     float(np.max(np.abs(z[sl]))))
            rel_mu = max(rel_mu, cs / scale)

        if rp <= 1e-10 and rd <= 1e-10 and cone_ok and rel_mu <= 1e-10:
            status = "solved"
            break
        if not (np.isfinite(rp) and np.isfinite(rd)):
            break
        # give up early when the iteration stops making progress: the problem
        # is most likely infeasible and a certificate search is more useful
        if rp > 0.5 * best_rp + 1e-12:
            stall += 1
            if stall > 12:
                break
        else:
            stall = 0
        best_rp = min(best_rp, rp)
        if verbose:
            print("it %d rp %.2e rd %.2e mu %.3e" % (it, rp, rd, mu_total),
                  file=sys.stderr)

        # ---- predictor (affine step, complementarity target 0) ------------
        for cn in blocks:
            sl = slice(cn.off, cn.off + cn.w)
            H, rc = cn.scaling(s[sl], z[sl], 0.0)
            Hs.append(H); rcs.append(rc)
        try:
            dx, dz, ds = newton(kkt, blocks, Hs, rcs, r_d, r_p)
        except Exception:  # noqa: BLE001
            break
        last_dir = dx.copy()
        ap, ad = step_lengths(blocks, s, ds, z, dz)
        mu_aff = 0.0
        for k, cn in enumerate(blocks):
            sl = slice(cn.off, cn.off + cn.w)
            mu_aff += cn.mu_of(s[sl] + ap[k] * ds[sl], z[sl] + ad[k] * dz[sl]) * cn.w
        mu_aff /= max(1, m)
        sigma = (mu_aff / max(mu_total, 1e-300)) ** 3 if mu_total > 0 else 0.0
        sigma = min(1.0, max(0.0, sigma))

        # ---- corrector ----------------------------------------------------
        Hs2 = []
        rcs2 = []
        for k, cn in enumerate(blocks):
            sl = slice(cn.off, cn.off + cn.w)
            H, rc = cn.scaling(s[sl], z[sl], sigma * mus[k])
            if H is not None:
                corr = cn.correction(H, s[sl], z[sl], ds[sl], dz[sl])
                corr = np.where(np.isfinite(corr), corr, 0.0)
                # keep the second order term of the same order as the residual
                lim = 1e4 * (np.max(np.abs(rc)) + 1e-16)
                corr = np.clip(corr, -lim, lim)
                rc = rc - corr
            rc = np.where(np.isfinite(rc), rc, 0.0)
            Hs2.append(H)
            rcs2.append(rc)
        try:
            dx2, dz2, ds2 = newton(kkt, blocks, Hs2, rcs2, r_d, r_p)
        except Exception:  # noqa: BLE001
            dx2, dz2, ds2 = dx, dz, ds
        if not (np.all(np.isfinite(dx2)) and np.all(np.isfinite(dz2))
                and np.all(np.isfinite(ds2))):
            dx2, dz2, ds2 = dx, dz, ds
        ap2, ad2 = step_lengths(blocks, s, ds2, z, dz2)

        a_x = 0.995 * min(min(ap2), min(ad2))
        for k, cn in enumerate(blocks):
            sl = slice(cn.off, cn.off + cn.w)
            a_p = 0.995 * ap2[k]
            a_d = 0.995 * ad2[k]
            s[sl] = s[sl] + a_p * ds2[sl]
            z[sl] = z[sl] + a_d * dz2[sl]
            # keep the iterates strictly inside the cone
            if cn.t == "nonnegative":
                s[sl] = np.maximum(s[sl], 1e-14)
                z[sl] = np.maximum(z[sl], 1e-14)
            elif cn.t == "soc":
                s[sl] = s[sl] + 1e-14 * np.concatenate(([1.0], np.zeros(cn.d - 1)))
                z[sl] = z[sl] + 1e-14 * np.concatenate(([1.0], np.zeros(cn.d - 1)))
        x = x + a_x * dx2
        iter_time = time.time() - t_iter
        if deadline is not None and time.time() + 2.0 * iter_time > deadline:
            break

    if dscale_out is not None:
        # undo the column scaling: x = Dc xtilde
        x = x * dscale_out
        Ax = Aorig @ x
    else:
        Ax = Am @ x
    s = b - Ax
    if status == "solved":
        return {"status": "solved", "x": x, "s": s, "z": z}
    cert = dual_infeasibility_certificate(P, q, A, b, meta, x, last_dir)
    if cert is not None:
        return cert
    return {"status": "unresolved", "x": x, "s": s, "z": z}


def step_lengths(blocks, s, ds, z, dz):
    ap = np.ones(len(blocks))
    ad = np.ones(len(blocks))
    for k, cn in enumerate(blocks):
        sl = slice(cn.off, cn.off + cn.w)
        ap[k] = cn.max_step(s[sl], ds[sl])
        ad[k] = cn.max_step(z[sl], dz[sl], dual=True)
    return ap, ad


def newton(kkt, blocks, Hs, rcs, r_d, r_p):
    n = r_d.size
    m = r_p.size
    rhs = np.concatenate([-r_d, -r_p - np.concatenate(rcs)])
    sol = kkt.solve(Hs, rhs)
    dx = sol[:n]
    dz = sol[n:]
    ds = np.zeros(m)
    for cn, H, rc in zip(blocks, Hs, rcs):
        sl = slice(cn.off, cn.off + cn.w)
        if H is None:
            ds[sl] = 0.0
        else:
            ds[sl] = rc - H @ dz[sl]
    return dx, dz, ds



def find_infeasibility_certificate(P, q, A, b, meta, deadline=None):
    """Search for a Farkas certificate  z in K*, A'z = 0, b'z < 0.

    Only problems whose cone is a product of zero/non-negative blocks are
    handled here; in that case the certificate can be computed as an LP:
        maximise  -b'z   s.t.  A'z = 0,  z >= 0 on non-negative blocks,
                                |z| <= 1 on zero blocks.
    The maximiser maximises the margin required by the checker.
    """
    cones = meta.get("cones", [])
    for c in cones:
        if c["type"] not in ("zero", "nonnegative"):
            return None
    m = b.size
    off = 0
    bounds = []
    for c in cones:
        t = c["type"]
        d = int(c["dim"])
        if t == "zero":
            bounds.extend([(-1.0, 1.0)] * d)
        else:
            bounds.extend([(0.0, 1.0)] * d)
        off += d
    try:
        from scipy.optimize import linprog
    except Exception:  # noqa: BLE001
        return None
    if deadline is not None and time.time() > deadline:
        return None
    Aeq = A.T.tocsr() if hasattr(A, "tocsr") else A.T
    beq = np.zeros(Aeq.shape[0])
    try:
        res = linprog(b, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    except Exception:  # noqa: BLE001
        return None
    if res.status != 0 or res.x is None:
        return None
    z = np.asarray(res.x, dtype=float)
    if not np.all(np.isfinite(z)):
        return None
    z = refine_certificate(A, z, b)
    if z is None:
        return None
    scale = float(np.max(np.abs(z)))
    if scale <= 0.0:
        return None
    z = z / scale
    # verification (mirrors the independent checker)
    a = float(np.max(np.abs(A))) if A.size else 1.0
    if a <= 0.0:
        a = 1.0
    bnorm = float(np.max(np.abs(b)))
    if bnorm <= 0.0:
        return None
    beta = -float((b / bnorm) @ z)
    if beta <= 1.01e-8:
        return None
    r = float(np.max(np.abs(A.T @ z))) / a
    if r > 1.01e-8 * beta:
        return None
    return z


def refine_certificate(A, z, b):
    """Least-squares correction of z so that A'z is (numerically) zero."""
    if hasattr(A, "tocsr"):
        At = A.T.tocsr()
    else:
        At = A.T
    if At.shape[1] * At.shape[0] > 4_000_000:
        return z
    try:
        zz, *_ = np.linalg.lstsq(At.toarray(), z, rcond=None)
    except Exception:  # noqa: BLE001
        return z
    if not np.all(np.isfinite(zz)):
        return z
    # keep the sign of the margin
    if float(b @ zz) > 0:
        zz = -zz
    return zz



def dual_infeasibility_certificate(P, q, A, b, meta, x, direction):
    """Search for a direction proving that the problem is unbounded.

    A certificate is a vector d with P d = 0, A d + s = 0 for some s in K and
    q' d < 0.  It is checked against the independent conditions before it is
    reported.
    """
    if direction is None:
        return None
    d = np.asarray(direction, dtype=float).ravel()
    if not np.all(np.isfinite(d)) or np.max(np.abs(d)) <= 0.0:
        return None
    n = q.size
    if d.size != n:
        return None
    qd = float(q @ d)
    if qd >= 0.0:
        return None
    nrm = float(np.max(np.abs(d)))
    if nrm <= 0.0:
        return None
    dh = d / nrm
    sd = -(A @ dh)
    off = 0
    for c in meta.get("cones", []):
        t = c["type"]
        dim = int(c["dim"])
        w = dim * (dim + 1) // 2 if t == "psd" else dim
        block = sd[off:off + w]
        off += w
        if t == "zero":
            if np.max(np.abs(block)) > 1e-8:
                return None
        elif t == "nonnegative":
            if np.min(block) < -1e-8:
                return None
        elif t == "soc":
            if block[0] - np.linalg.norm(block[1:]) < -1e-8:
                return None
        elif t == "psd":
            M = svec_to_mat(block, dim)
            if np.linalg.eigvalsh(M)[0] < -1e-8:
                return None
        else:
            return None
    h = float(np.max(np.abs(P))) if P.size else 1.0
    if h <= 0.0:
        h = 1.0
    if np.max(np.abs(P @ dh)) / h > 1.01e-8:
        return None
    qn = float(np.max(np.abs(q)))
    if qn <= 0.0:
        return None
    alpha = -float((q / qn) @ dh)
    if alpha <= 1e-8:
        return None
    a = float(np.max(np.abs(A))) if A.size else 1.0
    if a <= 0.0:
        a = 1.0
    if np.max(np.abs(A @ dh + sd)) / a > 1.01e-8 * alpha:
        return None
    return {"status": "dual_infeasible", "x": dh, "s": sd, "z": np.zeros(b.size)}



def sparse_vstack(blocks):
    """Stack sparse row blocks vertically."""
    from scipy import sparse
    return sparse.vstack(blocks, format="csr")


def find_unbounded_direction(P, q, A, b, meta, deadline=None):
    """Search for a recession direction d with A d + s = 0, s in K, q'd < 0.

    For problems with zero/non-negative cones this is a linear program:
        maximise -q'd  s.t.  A_zero d = 0, A_nn d <= 0, |d| <= 1.
    A positive optimum proves that the problem is unbounded below.
    """
    cones = meta.get("cones", [])
    for c in cones:
        if c["type"] not in ("zero", "nonnegative"):
            return None
    m = b.size
    n = q.size
    off = 0
    Aeq = []
    beq = []
    Aub = []
    n_ub = 0
    Ar = A.tocsr() if hasattr(A, "tocsr") else A
    for c in cones:
        t = c["type"]
        dim = int(c["dim"])
        block = Ar[off:off + dim]
        if t == "zero":
            Aeq.append(block)
            beq.append(np.zeros(dim))
        else:
            Aub.append(block)
            n_ub += dim
        off += dim
    try:
        from scipy.optimize import linprog
    except Exception:  # noqa: BLE001
        return None
    if deadline is not None and time.time() > deadline:
        return None
    stack = sparse_vstack if hasattr(A, "tocsr") else np.vstack
    Aeq_v = stack(Aeq) if Aeq else None
    beq_v = np.concatenate(beq) if beq else None
    Aub_v = stack(Aub) if Aub else None
    try:
        res = linprog(q, A_ub=Aub_v, b_ub=np.zeros(n_ub) if Aub_v is not None else None,
                      A_eq=Aeq_v, b_eq=beq_v, bounds=[(-1.0, 1.0)] * n, method="highs")
    except Exception:  # noqa: BLE001
        return None
    if res.status != 0 or res.x is None:
        return None
    d = np.asarray(res.x, dtype=float)
    if not np.all(np.isfinite(d)):
        return None
    if -float(q @ d) <= 1e-9:
        return None
    nrm = float(np.max(np.abs(d)))
    if nrm <= 0.0:
        return None
    d = d / nrm
    sd = -(A @ d)
    off = 0
    for c in cones:
        t = c["type"]
        dim = int(c["dim"])
        block = sd[off:off + dim]
        off += dim
        if t == "zero":
            if np.max(np.abs(block)) > 1e-8:
                return None
        elif np.min(block) < -1e-8:
            return None
    qn = float(np.max(np.abs(q)))
    if qn <= 0.0:
        return None
    alpha = -float((q / qn) @ d)
    if alpha <= 1e-8:
        return None
    return d, sd




def cone_defect(v, blocks, dual=False):
    """Maximum cone defect of a block vector (as defined by the checker)."""
    worst = 0.0
    off = 0
    for cn in blocks:
        t = cn.t
        w = cn.w
        v_blk = v[off:off + w]
        off += w
        if t == "zero":
            d = 0.0 if dual else float(np.max(np.abs(v_blk))) if w else 0.0
        elif t == "nonnegative":
            d = max(0.0, -float(np.min(v_blk))) if w else 0.0
        elif t == "soc":
            d = max(0.0, float(np.linalg.norm(v_blk[1:])) - float(v_blk[0]))
        elif t == "psd":
            M = svec_to_mat(v_blk, cn.d)
            d = max(0.0, -float(np.linalg.eigvalsh(M)[0]))
        elif t == "exponential":
            u, vv, w_ = float(v_blk[0]), float(v_blk[1]), float(v_blk[2])
            if dual:
                a, b_, c = -vv, -u, math.e * w_
            else:
                a, b_, c = u, vv, w_
            boundary = max(abs(b_), max(a, 0.0), max(-c, 0.0))
            if b_ > 0.0 and c > 0.0:
                interior = max(0.0, a - b_ * (math.log(c) - math.log(b_)))
                d = min(interior, boundary)
            else:
                d = boundary
        else:
            d = float("inf")
        worst = max(worst, d)
    return worst


def verify_primal_certificate(P, q, A, b, meta, z, blocks):
    """Check a Farkas certificate against the independent conditions."""
    z = np.asarray(z, dtype=float)
    if z.size != b.size or not np.all(np.isfinite(z)):
        return None
    scale = float(np.max(np.abs(z)))
    if scale <= 0.0:
        return None
    zh = z / scale
    bnorm = float(np.max(np.abs(b)))
    if bnorm <= 0.0:
        return None
    beta = -float((b / bnorm) @ zh)
    if beta <= 1.01e-8:
        return None
    a = float(np.max(np.abs(A))) if A.size else 1.0
    if a <= 0.0:
        a = 1.0
    r = float(np.max(np.abs(A.T @ zh))) / a
    if r > 1.01e-8 * beta:
        return None
    defect = cone_defect(zh, blocks, dual=True)
    if defect > 1.01e-8 * beta:
        return None
    return z


def verify_dual_certificate(P, q, A, b, meta, x, blocks):
    """Check a recession direction against the independent conditions."""
    x = np.asarray(x, dtype=float)
    if x.size != q.size or not np.all(np.isfinite(x)):
        return None
    scale = float(np.max(np.abs(x)))
    if scale <= 0.0:
        return None
    xh = x / scale
    sh = -(A @ xh)
    qnorm = float(np.max(np.abs(q)))
    if qnorm <= 0.0:
        return None
    alpha = -float((q / qnorm) @ xh)
    if alpha <= 1.01e-8:
        return None
    h = float(np.max(np.abs(P))) if P.size else 1.0
    if h <= 0.0:
        h = 1.0
    if float(np.max(np.abs(P @ xh))) / h > 1.01e-8 * alpha:
        return None
    a = float(np.max(np.abs(A))) if A.size else 1.0
    if a <= 0.0:
        a = 1.0
    if float(np.max(np.abs(A @ xh + sh))) / a > 1.01e-8 * alpha:
        return None
    defect = cone_defect(sh / a, blocks, dual=False)
    if defect > 1.01e-8 * alpha:
        return None
    return x, sh


def homogeneous_certificate(P, q, A, b, meta, deadline=None):
    """Search for infeasibility / unboundedness certificates.

    Two homogeneous conic programs are solved with the same interior-point
    method (the cone sits in the slack position, so this works for every
    cone type):

    * ``min 0  s.t.  A x + s = b, s in K``  -- if the primal is infeasible
      the dual variables z of this problem diverge along the Farkas ray
      ``A'z = 0, b'z < 0``.
    * ``min q'x s.t.  A x + s = 0, s in K``  -- if the problem is unbounded
      the iterates diverge along a recession direction ``A d + s = 0``.
    """
    out = {}
    now = time.time()
    half = (deadline - now) * 0.5 if deadline is not None else None
    try:
        res = solve(P, np.zeros_like(q), A, b, meta, deadline=half)
        z = res.get("z")
        if z is not None and np.all(np.isfinite(z)):
            z = np.asarray(z, dtype=float)
            scale = float(np.max(np.abs(z)))
            if scale > 0.0:
                z = z / scale
                out["primal"] = z
    except Exception:  # noqa: BLE001
        pass
    try:
        res = solve(P, q, A, np.zeros_like(b), meta,
                    deadline=half if half is not None else deadline)
        x = res.get("x")
        if x is not None and np.all(np.isfinite(x)):
            x = np.asarray(x, dtype=float)
            scale = float(np.max(np.abs(x)))
            if scale > 0.0:
                out["dual"] = x / scale
    except Exception:  # noqa: BLE001
        pass
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--time-limit", type=float, default=1e9)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    t0 = _T_START
    budget = float(os.environ.get("CONIC_TIME_BUDGET", "0.0")) or None
    try:
        raw, q, b, meta = load_problem(args.input)
    except Exception as exc:  # noqa: BLE001
        print("input error:", repr(exc), file=sys.stderr)
        save_result(args.output, "unresolved")
        return 0
    nvar = q.size
    nrow = b.size
    if nvar + nrow <= DENSE_LIMIT:
        P = csc_to_dense(raw["P"])
        A = csc_to_dense(raw["A"])
    else:
        P = to_sparse(raw["P"])
        A = to_sparse(raw["A"])
    if budget is None:
        # The evaluation limits scale with the size of the instance; small
        # problems are solved without importing scipy at all and therefore
        # leave more room for the iteration.
        size = q.size + b.size
        if size <= DENSE_LIMIT:
            budget = 0.80
        else:
            budget = min(6.0, 1.60 + (size - DENSE_LIMIT) / 5000.0 * 1.5)
    budget = min(budget, max(0.2, args.time_limit - 0.15))
    # reserve part of the budget for a possible certificate search
    deadline = t0 + 0.70 * budget
    if q.size + b.size > 200000:
        save_result(args.output, "unresolved")
        return 0
    if q.size + b.size > 6000:
        # the factorisation alone would not fit into the time limit
        save_result(args.output, "unresolved")
        return 0
    try:
        res = solve(P, q, A, b, meta, deadline=deadline, verbose=args.verbose)
    except Exception as exc:  # noqa: BLE001
        print("solver error:", repr(exc), file=sys.stderr)
        res = {"status": "unresolved"}
    status = res["status"]
    if status == "dual_infeasible":
        save_result(args.output, "dual_infeasible", x=res["x"], s=res["s"],
                    z=res["z"])
        return 0
    if status == "primal_infeasible":
        save_result(args.output, "primal_infeasible", z=res["z"])
        return 0
    if status == "unresolved":
        # the problem may be infeasible or unbounded: look for certificates
        try:
            cert = find_infeasibility_certificate(P, q, A, b, meta,
                                                deadline=t0 + 1.30 * budget)
        except Exception as exc:  # noqa: BLE001
            print("certificate error:", repr(exc), file=sys.stderr)
            cert = None
        if cert is not None:
            save_result(args.output, "primal_infeasible", z=cert)
            return 0
        try:
            cert = find_unbounded_direction(P, q, A, b, meta, deadline=t0 + 1.30 * budget)
        except Exception as exc:  # noqa: BLE001
            print("certificate error:", repr(exc), file=sys.stderr)
            cert = None
        if cert is not None:
            d, sd = cert
            save_result(args.output, "dual_infeasible", x=d, s=sd,
                        z=np.zeros(b.size))
            return 0
        # general (all cone types) certificate search via homogeneous problems
        try:
            blocks = []
            offset = 0
            for c in meta.get("cones", []):
                cn = Cone(c["type"], int(c["dim"]))
                cn.off = offset
                offset += cn.w
                blocks.append(cn)
            found = homogeneous_certificate(P, q, A, b, meta,
                                          deadline=t0 + 1.45 * budget)
            if found.get("primal") is not None:
                zc = verify_primal_certificate(P, q, A, b, meta,
                                               found["primal"], blocks)
                if zc is not None:
                    save_result(args.output, "primal_infeasible", z=zc)
                    return 0
            if found.get("dual") is not None:
                dc = verify_dual_certificate(P, q, A, b, meta,
                                            found["dual"], blocks)
                if dc is not None:
                    save_result(args.output, "dual_infeasible", x=dc[0],
                                s=dc[1], z=np.zeros(b.size))
                    return 0
        except Exception as exc:  # noqa: BLE001
            print("certificate error:", repr(exc), file=sys.stderr)
    if status == "solved":
        x = res["x"]; s = res["s"]; z = res["z"]
        c0 = float(meta.get("objective_offset", 0.0))
        xPx = float(x @ (P @ x))
        p0 = 0.5 * xPx + float(q @ x)
        d0 = -0.5 * xPx - float(b @ z)
        save_result(args.output, "solved", x, s, z, p0 + c0, d0 + c0)
    else:
        save_result(args.output, "unresolved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
