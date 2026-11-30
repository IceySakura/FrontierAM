"""Original-coordinate data and acceptance tests."""
import ctypes as ct
import json
import math
import os
import sys

import numpy as np


ZERO, NONNEG, SOC, EXP, PSD = range(5)
TYPES = {"zero": ZERO, "nonnegative": NONNEG, "soc": SOC, "exponential": EXP, "psd": PSD}
ROOT2 = math.sqrt(2.0)
TOL = 9.4e-9
DEBUG = int(os.environ.get("CONIC_DEBUG", "0"))


def log(*args, level=1):
    if DEBUG >= level:
        print(*args, file=sys.stderr, flush=True)


def norm(a):
    return float(np.max(np.abs(a), initial=0.0))


def ip(x):
    return x.ctypes.data


_lib = ct.CDLL(os.path.join(os.path.dirname(__file__), "libconic.so"))
I, D, V = ct.c_int, ct.c_double, ct.c_void_p


def bind(name, args, ret=None):
    f = getattr(_lib, name)
    f.argtypes = args
    f.restype = ret
    return f


cone_err = bind("cone_error", [I, V, V, I], D)
_canonical_csc = bind("canonical_csc", [I,V,V,V])
_csc_mv = bind("csc_mv", [I,I,V,V,V,V,V,I])
_csc_transpose = bind("csc_transpose", [I,I,V,V,V,V,V,V])
_csc_tril = bind("csc_tril", [I,V,V,V,V,V,V])
_csc_diag = bind("csc_diag", [I,V,V,V,V])
_filter_csc = bind("filter_csc", [I,I,I,V,V,V,V,V,V,V])
_box_rows = bind("box_rows", [I,I,V,V,V,V,V,V,V,V,V,V,V,V], I)


class Matrix:
    """Canonical compressed sparse columns with a no-SciPy fast path."""
    def __init__(self, data, indices, indptr, shape, canonical=False):
        self.shape = shape
        self.data = np.ascontiguousarray(data, dtype=np.float64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        if not canonical:
            _canonical_csc(shape[1], ip(self.indptr), ip(self.indices), ip(self.data))
            self.data = self.data[:self.indptr[-1]]
            self.indices = self.indices[:self.indptr[-1]]
        self.nnz = len(self.data)
        self.T = Transpose(self)

    def mul(self, x, transpose=False):
        m, n = self.shape
        y = np.empty(n if transpose else m)
        x = np.ascontiguousarray(x,dtype=np.float64)
        _csc_mv(n,m,ip(self.indptr),ip(self.indices),ip(self.data),ip(x),ip(y),int(transpose))
        return y

    __matmul__ = mul

    def copy(self):
        return Matrix(self.data.copy(), self.indices, self.indptr, self.shape, canonical=True)

    def diag(self):
        d = np.empty(min(self.shape))
        _csc_diag(len(d),ip(self.indptr),ip(self.indices),ip(self.data),ip(d))
        return d

    diagonal = diag

    def tril(self):
        v,i,p = np.empty_like(self.data),np.empty_like(self.indices),np.empty_like(self.indptr)
        _csc_tril(self.shape[1],ip(self.indptr),ip(self.indices),ip(self.data),ip(p),ip(i),ip(v))
        r = p[-1]
        return Matrix(v[:r],i[:r],p,self.shape,canonical=True)

    def select_rows(self, keep):
        m,n = self.shape
        if len(keep)==m:
            return self
        v,i,p = np.empty_like(self.data),np.empty_like(self.indices),np.empty_like(self.indptr)
        n = self.shape[1]
        _filter_csc(n,m,len(keep),ip(keep),ip(self.indptr),ip(self.indices),ip(self.data),ip(p),ip(i),ip(v))
        r = p[-1]
        return Matrix(v[:r],i[:r],p,(len(keep),n),canonical=True)

    def scipy(self):
        from scipy import sparse
        C = sparse.csc_matrix((self.data.copy(),self.indices,self.indptr),shape=self.shape)
        C.has_canonical_format = True
        return C


class Transpose:
    def __init__(self, A):
        self.A = A

    def __matmul__(self, x):
        return self.A.mul(x, transpose=True)

    def tocsc(self):
        A = self.A
        m,n = A.shape
        v,i,p = np.empty_like(A.data),np.empty_like(A.indices),np.empty(m+1, dtype=np.int32)
        _csc_transpose(n,m,ip(A.indptr),ip(A.indices),ip(A.data),ip(p),ip(i),ip(v))
        return Matrix(v,i,p,(n,m),canonical=True)


class BoxRows:
    def __init__(self, p):
        n,m,A = p.n,p.m,p.A
        self.lo, self.hi, self.lc, self.uc = (np.empty(n) for i in range(4))
        self.li, self.ui, keep = (np.empty(k,np.int32) for k in (n,n,m))
        nk = _box_rows(n,m,ip(A.indptr),ip(A.indices),ip(A.data),ip(p.b),ip(p.eq),
                       ip(self.lo),ip(self.hi),ip(self.li),ip(self.ui),ip(self.lc),ip(self.uc),ip(keep))
        self.p = p
        self.keep = keep[:nk]
        self.inconsistent = self.lo>self.hi

    def certificate(self):
        p = self.p
        for idx in np.flatnonzero(self.inconsistent)[:32]:
            z = np.zeros(p.m)
            k,l = self.li[idx],self.ui[idx]
            # Equalities, if on the lower/upper side, may carry either sign.
            a,c = self.lc[idx],self.uc[idx]
            t = max(abs(a),abs(c))
            z[k] = math.copysign(abs(c)/t,-a) if p.eq[k] else abs(c)/t
            z[l] = math.copysign(abs(a)/t,c) if p.eq[l] else abs(a)/t
            res = p.certificate_p(z)
            if res:
                return res
        return None

    def lifts(self, x, zkeep):
        p = self.p
        z = np.zeros(p.m)
        z[self.keep] = zkeep
        g = (p.P@x) + p.q + (p.A.T@z)
        l = (g>0) & (self.li>=0)
        u = (g<0) & (self.ui>=0)
        z[self.li[l]] = -g[l]/self.lc[l]
        z[self.ui[u]] = -g[u]/self.uc[u]
        return z

    def separable(self):
        p = self.p
        if len(self.keep) or np.any(self.inconsistent):
            return None
        d = p.P.diagonal() if p.P.nnz else np.zeros(p.n)
        if p.P.nnz != np.count_nonzero(d) or np.min(d,initial=0)<0.:
            return None
        quad = d>0.
        x = np.zeros(p.n)
        np.divide(-p.q,d,out=x,where=quad)
        lm = (~quad) & (p.q > 0)
        um = (~quad) & (p.q < 0)
        x[lm] = self.lo[lm]
        x[um] = self.hi[um]
        u = ~np.isfinite(x)
        if np.any(u):
            i = np.argmax(np.abs(p.q)*u)
            v = np.zeros(p.n)
            v[i] = -np.sign(p.q[i])
            return p.certificate_d(v)
        np.clip(x,self.lo,self.hi,out=x)
        return p.verify(x,None,self.lifts(x,np.empty(0)))


class MatrixEncoding:
    def __init__(self, d):
        self.d = d
        self.col = np.repeat(np.arange(d, dtype=np.int32), np.arange(1, d + 1))
        self.row = np.arange(d * (d + 1) // 2, dtype=np.int32) - (self.col * (self.col + 1) // 2)
        self.diag = self.row == self.col
        self.factor = np.where(self.diag, 1., ROOT2)
        self.ifactor = 1 / self.factor
        self._tri = (self.row, self.col)
        self._trit = (self.col, self.row)

    def mat(self, v):
        a = np.empty((self.d, self.d), dtype=np.float64, order="F")
        w = v * self.ifactor
        a[self._tri] = w
        a[self._trit] = w
        return a

    def vec(self, a):
        return a[self._tri] * self.factor

    def batch_mat(self, v):
        a = np.empty((v.shape[0], self.d, self.d))
        w = v * self.ifactor
        a[:, self.row, self.col] = w
        a[:, self.col, self.row] = w
        return a

    def batch_vec(self, a):
        return a[:, self.row, self.col] * self.factor


class Problem:
    def __init__(self, P, q, A, b, kinds):
        self.n, self.m = len(q), len(b)
        self.P, self.q, self.A, self.b = P, q, A, b
        self.h, self.a = norm(P.data) or 1., norm(A.data) or 1.
        self.bmax, self.qmax = norm(b), norm(q)
        self.spec = kinds
        blocks, psd, off = [], [], 0
        self.psd = psd
        deg = 0
        self.eq = np.zeros(self.m, dtype=bool)
        for t, d in kinds:
            w = d * (d+1)//2 if t == PSD else d
            blocks.append([t, off, w, 0, 0])
            if t == PSD:
                psd.append((slice(off, off+w), MatrixEncoding(d)))
                deg += d
            elif t == SOC:
                deg += 1
            elif t == ZERO:
                self.eq[off:off+w] = True
            else:
                deg += w
            off += w
        self.blocks = np.array(blocks, dtype=np.int32).reshape(-1, 5)
        self.degree = deg
        self.polyhedral = all(t <= NONNEG or (t == PSD and d == 1) for t, d in kinds)
        self.has_exp = any(t == EXP for t, _ in kinds)

    def cone(self, v, dual=False, limit=np.inf):
        err = cone_err(len(self.blocks), ip(self.blocks), ip(v), int(dual))
        if self.psd and err <= limit:
            from scipy.linalg import eigvalsh
            for sl, enc in self.psd:
                w = v[sl]
                if enc.d == 1:
                    err = max(err, -float(w[0]) / max(1., abs(float(w[0]))))
                else:
                    u = enc.mat(w / max(1., norm(w)))
                    lam = eigvalsh(u, subset_by_index=(0, 0), check_finite=False, overwrite_a=True)[0]
                    err = max(err, -float(lam))
                if err > limit:
                    break
        return err

    def verify(self, x, s, z, report=False, tol=TOL, fix_gap=True):
        if not all(np.isfinite(v).all() for v in (x, z)):
            return None
        Ax, Px, ATz = self.A @ x, self.P @ x, self.A.T @ z
        if not all(np.isfinite(v).all() for v in (Ax,Px,ATz)):
            return None
        nx, npx, naz = norm(Ax), norm(Px), norm(ATz)
        rd = norm(Px + self.q + ATz) / (1+max(npx, self.qmax, naz))
        if not rd <= tol and not report:
            return None
        xPx, qx, bz = float(x @ Px), float(self.q @ x), float(self.b @ z)
        pp, dd = .5*xPx+qx, -.5*xPx-bz
        gap = abs(pp-dd) / max(1., abs(pp), abs(dd))
        if tol < gap < .02 and bz and fix_gap and rd <= tol:
            mult = -(xPx+qx)/bz
            if 0.5 < mult < 2. and abs(mult-1.)*naz < 4*tol*(1+max(npx,self.qmax,naz)):
                zz = z * mult
                aa = self.A.T @ zz
                nd = norm(Px + self.q + aa) / (1+max(npx,self.qmax,norm(aa)))
                gg = abs(pp + .5*xPx + float(self.b @ zz)) / max(1.,abs(pp))
                if nd <= tol and gg < gap:
                    z, rd, gap = zz, nd, gg
        if not gap <= tol and not report:
            return None
        v = self.b - Ax
        cv = self.cone(v, limit=tol) if np.isfinite(v).all() else np.inf
        if cv <= tol:
            s = v
            rp = norm(Ax+s-self.b)/(1+max(nx,norm(s),self.bmax))
        elif s is None or not np.isfinite(s).all():
            rp = 0.
            s = v
        else:
            cv = self.cone(s, limit=tol)
            rp = norm(Ax+s-self.b)/(1+max(nx,norm(s),self.bmax))
        cz = self.cone(z, True, limit=tol) if cv <= tol or report else np.inf
        if report:
            log("original rp/rd/gap/cones:", *(f"{v:.2e}" for v in (rp,rd,gap,cv,cz)), level=2)
        if max(rp,rd,gap,cv,cz) <= tol and math.isfinite(float(s @ z)) and math.isfinite(pp) and math.isfinite(dd):
            return {"status": "solved", "x": x, "s": s, "z": z}
        return None

    def certificate_p(self, z, tol=TOL):
        if not self.bmax or not np.isfinite(z).all():
            return None
        nz = norm(z)
        if nz == 0.:
            return None
        v = z / nz
        gamma = -float((self.b / self.bmax) @ v)
        if gamma <= 1e-8 or not math.isfinite(gamma):
            return None
        a = self.A.copy()
        a.data /= self.a
        e = norm(a.T @ v)
        if e > tol * gamma:
            return None
        if self.cone(v, True, limit=tol*gamma) <= tol*gamma:
            return {"status": "primal_infeasible", "z": v}
        return None

    def certificate_d(self, x, s=None, tol=TOL):
        if not self.qmax or not np.isfinite(x).all():
            return None
        nx = norm(x)
        if nx == 0.:
            return None
        xx = x / nx
        gamma = -float((self.q / self.qmax) @ xx)
        if gamma <= 1e-8 or not math.isfinite(gamma):
            return None
        if self.P.nnz:
            p = self.P.copy()
            p.data /= self.h
            if norm(p @ xx) > tol * gamma:
                return None
        a = self.A.copy()
        a.data /= self.a
        v = -(a @ xx)
        if not np.isfinite(v).all():
            return None
        vv = v * self.a
        if np.isfinite(vv).all() and self.cone(v, limit=tol*gamma) <= tol*gamma:
            return {"status": "dual_infeasible", "x": xx, "s": vv}
        if s is not None:
            ss = s / nx
            u = ss / self.a
            if (np.isfinite(u).all() and norm(u-v) <= tol*gamma and
                    self.cone(u, limit=tol*gamma) <= tol*gamma):
                return {"status": "dual_infeasible", "x": xx, "s": ss}
        return None


def load_problem(path):
    with np.load(path, allow_pickle=False) as f:
        oj = json.loads(str(f["metadata_json"]))
        q, b = [np.ascontiguousarray(f[k],dtype=np.float64) for k in ("q","b")]

        def matrix(prefix, shape):
            return Matrix(f[prefix+"_data"], f[prefix+"_indices"], f[prefix+"_indptr"], shape)

        A = matrix("A", (len(b), len(q)))
        P = matrix("P", (len(q), len(q)))
    kinds = [(TYPES[c["type"]], int(c["dim"])) for c in oj["cones"]]
    return Problem(P, q, A, b, kinds)


def save_result(path, result):
    if result is None:
        result = {"status": "unresolved"}
    meta = np.array(json.dumps({"schema_version": 1, "status": result["status"]}))
    with open(path, "wb") as f:
        np.savez(f, metadata_json=meta, **{k: result[k] for k in ("x","s","z") if k in result})
