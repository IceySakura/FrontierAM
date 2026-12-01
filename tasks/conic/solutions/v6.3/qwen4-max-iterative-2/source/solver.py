#!/usr/bin/env python3
import argparse, glob, importlib.util, json, math, os, struct, subprocess, sys, time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")
for _sp in glob.glob("/usr/local/lib/python*/site-packages") + glob.glob("/usr/lib/python*/site-packages"):
    if _sp not in sys.path: sys.path.insert(0, _sp)
import numpy as np

def load_highs():
    pats = ["/usr/local/lib/python*/site-packages/scipy/optimize/_highspy/_core*.so",
            "/usr/lib/python*/site-packages/scipy/optimize/_highspy/_core*.so"]
    for pat in pats:
        for path in glob.glob(pat):
            try:
                spec = importlib.util.spec_from_file_location("_core", path)
                mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
                return mod
            except Exception:
                pass
    import scipy.optimize._highspy._core as mod
    return mod

h = load_highs()
INF = h.kHighsInf
SQRT2 = math.sqrt(2.0)

class Problem:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata_json"]))
            self.cones = meta["cones"]; self.offset = float(meta.get("objective_offset", 0.0))
            self.q = np.asarray(d["q"], dtype=np.float64).reshape(-1)
            self.b = np.asarray(d["b"], dtype=np.float64).reshape(-1)
            self.n = self.q.size; self.m = self.b.size
            self.P = self.read_csc(d, "P", self.n, self.n)
            self.A = self.read_csc(d, "A", self.m, self.n)
        self.types = {c["type"] for c in self.cones}
        self.blocks = []; off = 0
        for c in self.cones:
            k = c["type"]; dim = c["dim"]; w = dim*(dim+1)//2 if k == "psd" else dim
            self.blocks.append((k, dim, off, w)); off += w
        self.Ascale = max(1.0, float(np.max(np.abs(self.A[2]))) if self.A[2].size else 1.0)
        self.Pscale = max(1.0, float(np.max(np.abs(self.P[2]))) if self.P[2].size else 1.0)
    @staticmethod
    def read_csc(d, prefix, rows, cols):
        ptr = np.asarray(d[prefix+"_indptr"], dtype=np.int64)
        idx = np.asarray(d[prefix+"_indices"], dtype=np.int64)
        val = np.asarray(d[prefix+"_data"], dtype=np.float64)
        return (ptr, idx, val, rows, cols)

def matvec(A, x):
    ptr, idx, val, m, n = A
    if val.size == 0: return np.zeros(m)
    prod = val * np.repeat(x, np.diff(ptr))
    y = np.zeros(m)
    np.add.at(y, idx, prod)
    return y

def tmatvec(A, z):
    ptr, idx, val, m, n = A
    if val.size == 0: return np.zeros(n)
    prod = val * z[idx]
    cols = np.repeat(np.arange(n), np.diff(ptr))
    return np.bincount(cols, weights=prod, minlength=n)

def csc_to_csr(A):
    ptr, idx, val, m, n = A
    rr = np.repeat(np.arange(n), np.diff(ptr))
    order = np.argsort(idx, kind="stable")
    rows = idx[order]; cols = rr[order]; vals = val[order]
    cnt = np.bincount(rows, minlength=m)
    ptr2 = np.concatenate(([0], np.cumsum(cnt)))
    return (ptr2, cols, vals, m, n)

def infnorm(v):
    return float(np.max(np.abs(v))) if v.size else 0.0

def exp_defect(a, b, c):
    boundary = max(abs(b), max(a, 0.0), max(-c, 0.0))
    if b > 0.0 and c > 0.0:
        interior = max(0.0, a - b*(math.log(c)-math.log(b)))
        return min(interior, boundary)
    return boundary

def cone_defect(p, v, dual):
    worst = 0.0
    for k, d, o, w in p.blocks:
        block = v[o:o+w]
        sc = max(1.0, infnorm(block))
        u = block/sc
        if k == "zero":
            df = 0.0 if dual else infnorm(u)
        elif k == "nonnegative":
            df = max(0.0, -float(np.min(u))) if u.size else 0.0
        elif k == "soc":
            df = max(0.0, float(np.linalg.norm(u[1:])) - float(u[0]))
        elif k == "exponential":
            if dual:
                df = exp_defect(-u[1], -u[0], math.e*u[2])
            else:
                df = exp_defect(float(u[0]), float(u[1]), float(u[2]))
        else:
            from scipy.linalg import eigh
            M = np.zeros((d, d)); pos = 0
            for j in range(d):
                vals = u[pos:pos+j+1].copy(); vals[:j] /= SQRT2
                M[:j+1, j] = vals; M[j, :j+1] = vals; pos += j+1
            df = max(0.0, -float(eigh(M, subset_by_index=[0, 0], eigvals_only=True)[0]))
        worst = max(worst, df)
    return worst

def verified(p, status, x=None, s=None, z=None, tol=1e-8):
    try:
        if status == "solved":
            Ax = matvec(p.A, x); Px = matvec(p.P, x); Atz = tmatvec(p.A, z)
            rp = infnorm(Ax+s-p.b)/(1.0+max(infnorm(Ax), infnorm(s), infnorm(p.b)))
            rd = infnorm(Px+p.q+Atz)/(1.0+max(infnorm(Px), infnorm(p.q), infnorm(Atz)))
            xPx = float(x@Px); qx = float(p.q@x); bz = float(p.b@z)
            p0 = 0.5*xPx+qx; d0 = -0.5*xPx-bz; gap = abs(p0-d0); sc = max(abs(p0), abs(d0))
            if rp > tol or rd > tol: return False
            if cone_defect(p, s, False) > tol or cone_defect(p, z, True) > tol: return False
            if not (gap <= tol or (sc > 0 and gap/sc <= tol)): return False
            return True
        if status == "primal_infeasible":
            zn = infnorm(z); bn = infnorm(p.b)
            if zn <= 0 or bn <= 0: return False
            zh = z/zn; beta = -float((p.b/bn)@zh)
            if beta <= tol: return False
            lin = infnorm(tmatvec(p.A, zh))/p.Ascale/beta
            cd = cone_defect(p, zh, True)/beta
            return lin <= tol and cd <= tol
        if status == "dual_infeasible":
            xn = infnorm(x); qn = infnorm(p.q)
            if xn <= 0 or qn <= 0: return False
            xh = x/xn; sh = s/xn; alpha = -float((p.q/qn)@xh)
            if alpha <= tol: return False
            quad = infnorm(matvec(p.P, xh))/p.Pscale/alpha
            lin = infnorm(matvec(p.A, xh)/p.Ascale + sh/p.Ascale)/alpha
            cd = cone_defect(p, sh/p.Ascale, False)/alpha
            return quad <= tol and lin <= tol and cd <= tol
    except Exception:
        return False
    return False

def save_result(path, status, x=None, s=None, z=None):
    meta = {"schema_version": 1, "status": status}
    arrays = {"metadata_json": np.array(json.dumps(meta, allow_nan=False))}
    if x is not None: arrays["x"] = np.asarray(x, dtype=np.float64).reshape(-1)
    if s is not None: arrays["s"] = np.asarray(s, dtype=np.float64).reshape(-1)
    if z is not None: arrays["z"] = np.asarray(z, dtype=np.float64).reshape(-1)
    np.savez(path, **arrays)

def make_highs_lp(n, rows, col_cost, col_lower, col_upper, row_lower, row_upper, offset=0.0):
    lp = h.HighsLp(); lp.num_col_ = n; lp.num_row_ = len(row_lower)
    lp.col_cost_ = list(col_cost); lp.col_lower_ = list(col_lower); lp.col_upper_ = list(col_upper)
    lp.offset_ = offset; lp.row_lower_ = list(row_lower); lp.row_upper_ = list(row_upper)
    return lp

def set_csc(lp, A):
    ptr, idx, val, m, n = A
    mat = lp.a_matrix_; mat.format_ = h.MatrixFormat.kColwise
    mat.num_col_ = n; mat.num_row_ = m
    mat.start_ = ptr.astype(np.int32).tolist(); mat.index_ = idx.astype(np.int32).tolist()
    mat.value_ = val.tolist()

def dense_to_csc(M):
    m, n = M.shape
    rr, cc = np.nonzero(M)
    if rr.size == 0:
        return (np.zeros(n+1, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), m, n)
    vals = M[rr, cc]
    order = np.argsort(cc, kind="stable")
    cc = cc[order]; rr = rr[order]; vals = vals[order]
    cnt = np.bincount(cc, minlength=n)
    ptr = np.concatenate(([0], np.cumsum(cnt)))
    return (ptr, rr, vals, m, n)

def coo_to_csc(rr, cc, vals, m, n):
    rr = np.asarray(rr, dtype=np.int64); cc = np.asarray(cc, dtype=np.int64); vals = np.asarray(vals, dtype=np.float64)
    order = np.lexsort((rr, cc))
    rr = rr[order]; cc = cc[order]; vals = vals[order]
    cnt = np.bincount(cc, minlength=n)
    ptr = np.concatenate(([0], np.cumsum(cnt)))
    return (ptr, rr, vals, m, n)

def csc_rows(A, rows):
    ptr, idx, val, m, n = A
    rows = list(rows)
    rset = set(rows); rmap = {r: i for i, r in enumerate(rows)}
    out_idx = []; out_val = []; out_ptr = [0]
    for j in range(n):
        for k in range(ptr[j], ptr[j+1]):
            if idx[k] in rset:
                out_idx.append(rmap[idx[k]]); out_val.append(val[k])
        out_ptr.append(len(out_idx))
    return (np.array(out_ptr, dtype=np.int64), np.array(out_idx, dtype=np.int64), np.array(out_val), len(rows), n)

def csc_transpose(A):
    ptr, idx, val, m, n = A
    rr = np.repeat(np.arange(n), np.diff(ptr))
    cc = idx
    order = np.argsort(cc, kind="stable")
    cc2 = cc[order]; rr2 = rr[order]; vals = val[order]
    cnt = np.bincount(cc2, minlength=m)
    ptr2 = np.concatenate(([0], np.cumsum(cnt)))
    return (ptr2, rr2, vals, n, m)

def highs_solve(lp, P=None, time_limit=None):
    hs = h._Highs()
    hs.setOptionValue("output_flag", False)
    hs.setOptionValue("presolve", True)
    hs.setOptionValue("primal_feasibility_tolerance", 1e-10)
    hs.setOptionValue("dual_feasibility_tolerance", 1e-10)
    hs.setOptionValue("ipm_optimality_tolerance", 1e-12)
    if time_limit is not None:
        hs.setOptionValue("time_limit", float(time_limit))
    hs.passModel(lp)
    if P is not None and P[2].size:
        hess = h.HighsHessian(); hess.dim_ = P[4]; hess.format_ = h.HessianFormat.kTriangular
        ptr, idx, val, _, n = P
        ip = [0]; ii = []; vv = []
        for j in range(n):
            col = {}
            for k in range(ptr[j], ptr[j+1]):
                if idx[k] >= j:
                    col[idx[k]] = col.get(idx[k], 0.0) + val[k]
            col[j] = col.get(j, 0.0) + 1e-12
            for i in sorted(col):
                ii.append(i); vv.append(col[i])
            ip.append(len(ii))
        hess.start_ = ip; hess.index_ = ii; hess.value_ = vv
        hs.passHessian(hess)
    hs.run()
    return hs

def active_dual(p, x, rd, hs=None):
    s = p.b - matvec(p.A, x)
    row_status = None
    if hs is not None:
        try:
            basis = hs.getBasis()
            if basis.valid: row_status = list(basis.row_status)
        except Exception:
            row_status = None
    active = []; off = 0
    for k, d, o, w in p.blocks:
        if k == "zero":
            active.extend(range(o, o+w))
        elif k == "nonnegative":
            for i in range(w):
                st = row_status[o+i] if row_status is not None else None
                if abs(s[o+i]) <= 1e-6*(1.0+abs(p.b[o+i])) or abs(rd[o+i]) > 1e-7 or st == h.HighsBasisStatus.kUpper:
                    active.append(o+i)
        off += w
    z = np.zeros(p.m)
    if not active:
        return z
    rhs = -(matvec(p.P, x) + p.q)
    k = len(active)
    if p.n*k <= 4000000:
        B = np.zeros((p.n, k))
        ptr, idx, val, m, n = p.A
        amap = {r: j for j, r in enumerate(active)}
        for j in range(n):
            for t in range(ptr[j], ptr[j+1]):
                r = idx[t]
                if r in amap:
                    B[j, amap[r]] += val[t]
        sol = np.linalg.lstsq(B, rhs, rcond=None)[0]
    else:
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import lsmr
        Aact = csc_rows(p.A, active)
        B = csc_matrix((Aact[2], Aact[1], Aact[0]), shape=(k, p.n)).T.tocsc()
        sol = lsmr(B, rhs, atol=1e-12, btol=1e-12, maxiter=20000)[0]
    z[active] = sol
    return z

def polish_active(p, x, rd, hs=None):
    from scipy.linalg import solve
    s = p.b - matvec(p.A, x)
    row_status = None
    if hs is not None:
        try:
            basis = hs.getBasis()
            if basis.valid: row_status = list(basis.row_status)
        except Exception: pass
    active = []; off = 0
    for k, d, o, w in p.blocks:
        if k == "zero": active.extend(range(o, o+w))
        elif k == "nonnegative":
            for i in range(w):
                st = row_status[o+i] if row_status is not None else None
                if st == h.HighsBasisStatus.kUpper or abs(s[o+i]) <= 1e-5*(1.0+abs(p.b[o+i])) or abs(rd[o+i]) > 1e-7:
                    active.append(o+i)
        off += w
    k = len(active)
    if p.n+k > 1000: return None
    Aact = csc_rows(p.A, active)
    B = np.zeros((k, p.n))
    ptr, idx, val, _, _ = Aact
    for j in range(p.n):
        for t in range(ptr[j], ptr[j+1]): B[idx[t], j] += val[t]
    Pd = np.zeros((p.n, p.n))
    pp, pi, pv, _, _ = p.P
    for j in range(p.n):
        for t in range(pp[j], pp[j+1]): Pd[pi[t], j] += pv[t]
    K = np.zeros((p.n+k, p.n+k))
    K[:p.n, :p.n] = Pd
    K[:p.n, p.n:] = B.T; K[p.n:, :p.n] = B
    rhs = np.concatenate((-p.q, p.b[active]))
    try:
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
    except Exception:
        return None
    x2 = sol[:p.n]; z2 = np.zeros(p.m); z2[active] = sol[p.n:]
    s2 = p.b - matvec(p.A, x2)
    return x2, s2, z2

def qp_ipm_polish(p, x0):
    if p.n+p.m > 2000 or not p.types <= {"zero", "nonnegative"}:
        return None
    from scipy.linalg import lu_factor, lu_solve
    n = p.n; m = p.m
    Ad = np.zeros((m, n)); ptr, idx, val, _, _ = p.A
    for j in range(n):
        for t in range(ptr[j], ptr[j+1]): Ad[idx[t], j] += val[t]
    Pd = np.zeros((n, n)); pp, pi, pv, _, _ = p.P
    for j in range(n):
        for t in range(pp[j], pp[j+1]): Pd[pi[t], j] += pv[t]
    x = x0.copy(); s = p.b - Ad@x
    s = np.maximum(s, 1e-6)
    z = np.ones(m)
    zero_mask = np.zeros(m, bool)
    for k, d, o, w in p.blocks:
        if k == "zero": zero_mask[o:o+w] = True
    s[zero_mask] = 0.0
    delta = 1e-10
    t0 = time.perf_counter()
    for it in range(60):
        if time.perf_counter()-t0 > 1.5: break
        if verified(p, "solved", x, s, z): return x, s, z
        mu = float(s@z)/max(1, m-int(zero_mask.sum()))
        if mu <= 0: break
        r1 = Pd@x + p.q + Ad.T@z; r2 = Ad@x + s - p.b
        W = np.zeros(m); nz = ~zero_mask
        W[nz] = s[nz]/z[nz]
        K = np.zeros((n+m, n+m))
        K[:n, :n] = Pd + delta*np.eye(n)
        K[:n, n:] = Ad.T; K[n:, :n] = Ad
        K[n:, n:] = -np.diag(W) - delta*np.eye(m)
        lu = lu_factor(K)
        def solve(rhs):
            sol = lu_solve(lu, rhs)
            res = rhs - K@sol
            sol += lu_solve(lu, res)
            return sol
        rc0 = -s.copy(); rc0[zero_mask] = 0
        sa = solve(np.concatenate((-r1, -r2-rc0)))
        dxa = sa[:n]; dza = sa[n:]
        dsa = rc0 - W*dza; dsa[zero_mask] = 0
        def step(v, dv):
            al = 1.0
            for i in range(m):
                if not zero_mask[i] and dv[i] < 0: al = min(al, -v[i]/dv[i])
            return al
        aa = 0.99*min(1.0, step(s, dsa), step(z, dza))
        mu_aff = float((s+aa*dsa)@(z+aa*dza))/max(1, m-int(zero_mask.sum()))
        sigma = max(1e-3, min(0.5, (mu_aff/mu)**2))
        rc = sigma*mu/z - s; rc[zero_mask] = 0
        sc = solve(np.concatenate((-r1, -r2-rc)))
        dx = sc[:n]; dz = sc[n:]
        ds = rc - W*dz; ds[zero_mask] = 0
        alpha = 0.99*min(1.0, step(s, ds), step(z, dz))
        x += alpha*dx; s += alpha*ds; z += alpha*dz
        if os.environ.get("CONIC_DEBUG") and it % 10 == 0:
            print("qp", it, mu, alpha, infnorm(r1), infnorm(r2), file=sys.stderr)
    if verified(p, "solved", x, s, z): return x, s, z
    return None

def primal_certificate_linear(p):
    rows = []; bounds = []; off = 0
    for k, d, o, w in p.blocks:
        if k in ("zero", "nonnegative"):
            rows.extend(range(o, o+w))
            bounds.extend([(None, None) if k == "zero" else (0, None)]*w)
        off += w
    if not rows: return None
    Ar = csc_rows(p.A, rows)
    At = csc_transpose(Ar)
    br = p.b[rows]
    # add b^T z = -1 row
    ptr, idx, val, m, n = At
    rr = np.concatenate((idx, np.full(n, m)))
    cc = np.concatenate((np.repeat(np.arange(n), np.diff(ptr)), np.arange(n)))
    vv = np.concatenate((val, br))
    Aeq = coo_to_csc(rr, cc, vv, m+1, n)
    beq = np.concatenate((np.zeros(m), [-1.0]))
    lp = make_highs_lp(len(rows), Aeq, np.zeros(len(rows)),
                       [0.0 if b[0] == 0 else -INF for b in bounds], [INF]*len(rows),
                       beq, beq)
    set_csc(lp, Aeq)
    hs = highs_solve(lp, time_limit=2.0)
    if hs.getModelStatus() != h.HighsModelStatus.kOptimal: return None
    zz = np.array(hs.getSolution().col_value); z = np.zeros(p.m); z[rows] = zz
    return z

def dual_certificate_linear(p):
    n = p.n; m = p.m; nv = n+m
    rr = []; cc = []; vv = []
    ptr, idx, val, mm, nn = p.A
    for j in range(n):
        for k in range(ptr[j], ptr[j+1]):
            rr.append(idx[k]); cc.append(j); vv.append(val[k])
    for i in range(m):
        rr.append(i); cc.append(n+i); vv.append(1.0)
    row0 = m
    if p.P[2].size:
        pp, pi, pv, _, _ = p.P
        for j in range(n):
            for k in range(pp[j], pp[j+1]):
                rr.append(row0+pi[k]); cc.append(j); vv.append(pv[k])
        row0 += n
    for j in range(n):
        rr.append(row0); cc.append(j); vv.append(p.q[j])
    nrows = row0+1
    A = coo_to_csc(rr, cc, vv, nrows, nv)
    rl = [0.0]*nrows; ru = [0.0]*nrows; rl[-1] = -1.0; ru[-1] = -1.0
    lb = [-INF]*nv; ub = [INF]*nv
    off = 0
    for k, d, o, w in p.blocks:
        if k == "zero":
            for i in range(w): lb[n+o+i] = 0.0; ub[n+o+i] = 0.0
        elif k == "nonnegative":
            for i in range(w): lb[n+o+i] = 0.0
        off += w
    lp = make_highs_lp(nv, A, np.zeros(nv), lb, ub, rl, ru)
    set_csc(lp, A)
    hs = highs_solve(lp, time_limit=2.0)
    if hs.getModelStatus() != h.HighsModelStatus.kOptimal: return None
    v = np.array(hs.getSolution().col_value)
    return v[:n], v[n:]

def highs_lp_qp(p):
    rl = []; ru = []; off = 0
    for k, d, o, w in p.blocks:
        if k == "zero":
            rl.extend(p.b[o:o+w].tolist()); ru.extend(p.b[o:o+w].tolist())
        else:
            rl.extend([-INF]*w); ru.extend(p.b[o:o+w].tolist())
        off += w
    lp = make_highs_lp(p.n, p.A, p.q, [-INF]*p.n, [INF]*p.n, rl, ru, p.offset)
    set_csc(lp, p.A)
    hs = highs_solve(lp, p.P)
    st = hs.getModelStatus()
    if st == h.HighsModelStatus.kOptimal:
        sol = hs.getSolution(); x = np.array(sol.col_value); rd = np.array(sol.row_dual)
        s = p.b - matvec(p.A, x)
        for sz in (1, -1):
            for sn in (1, -1):
                z2 = np.zeros(p.m); off = 0
                for k, d, o, w in p.blocks:
                    z2[o:o+w] = (sz if k == "zero" else sn)*rd[o:o+w]; off += w
                if verified(p, "solved", x, s, z2): return "solved", x, s, z2
        z = active_dual(p, x, rd, hs)
        if verified(p, "solved", x, s, z): return "solved", x, s, z
        pol = polish_active(p, x, rd, hs)
        if pol is not None:
            x2, s2, z2 = pol
            if verified(p, "solved", x2, s2, z2): return "solved", x2, s2, z2
        if infnorm(x) > 1e4 or p.P[2].size == 0:
            xs = dual_certificate_linear(p)
            if xs is not None:
                xd, sd = xs
                if verified(p, "dual_infeasible", x=xd, s=sd):
                    return "dual_infeasible", xd, sd, None
        return "unresolved", None, None, None
    if st == h.HighsModelStatus.kInfeasible:
        z = primal_certificate_linear(p)
        if z is not None and verified(p, "primal_infeasible", z=z):
            return "primal_infeasible", None, None, z
    if st == h.HighsModelStatus.kUnbounded:
        xs = dual_certificate_linear(p)
        if xs is not None:
            x, s = xs
            if verified(p, "dual_infeasible", x=x, s=s):
                return "dual_infeasible", x, s, None
    if st in (h.HighsModelStatus.kUnbounded, h.HighsModelStatus.kUnboundedOrInfeasible):
        z = primal_certificate_linear(p)
        if z is not None and verified(p, "primal_infeasible", z=z):
            return "primal_infeasible", None, None, z
    return "unresolved", None, None, None

def conic_dual_certificate(p):
    if not p.types <= {"zero", "nonnegative", "soc", "exponential"}:
        return None
    Acsr = csc_to_csr(p.A)
    ptrc, idxc, valc, mc, nc = Acsr
    def row(i):
        r = np.zeros(p.n); r[idxc[ptrc[i]:ptrc[i+1]]] = valc[ptrc[i]:ptrc[i+1]]; return r
    br_cache = {}
    def block_rows(o, w):
        key = (o, w)
        if key not in br_cache: br_cache[key] = np.array([row(o+i) for i in range(w)])
        return br_cache[key]
    rows = []; rl = []; ru = []
    def add(r, lo, hi): rows.append(np.asarray(r).ravel()); rl.append(lo); ru.append(hi)
    add(p.q, -1.0, -1.0)
    if p.P[2].size:
        Pd = np.zeros((p.n, p.n)); pp, pi, pv, _, _ = p.P
        for j in range(p.n):
            for t in range(pp[j], pp[j+1]): Pd[pi[t], j] += pv[t]
        for i in range(p.n): add(Pd[i], 0.0, 0.0)
    for k, d, o, w in p.blocks:
        if k == "zero":
            for i in range(w): add(row(o+i), 0.0, 0.0)
        elif k == "nonnegative":
            for i in range(w): add(row(o+i), -INF, 0.0)
        elif k == "soc":
            add(row(o), -INF, 0.0)
            for j in range(d-1):
                for sign in (1.0, -1.0):
                    g = np.zeros(d); g[0] = -1.0; g[j+1] = sign
                    add(g @ block_rows(o, d), -INF, 0.0)
        elif k == "exponential":
            add(row(o+1), -INF, 0.0); add(row(o+2), -INF, 0.0)
            for r in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
                er = math.exp(r); c = np.array([er, er*(1-r), -1.0])
                add(c @ block_rows(o, 3), -INF, 0.0)
    t0 = time.perf_counter()
    for it in range(80):
        if time.perf_counter()-t0 > 1.5: break
        A = dense_to_csc(np.array(rows))
        lp = make_highs_lp(p.n, A, np.zeros(p.n), [-INF]*p.n, [INF]*p.n, rl, ru)
        set_csc(lp, A)
        hs = highs_solve(lp, time_limit=2.0)
        if hs.getModelStatus() != h.HighsModelStatus.kOptimal: return None
        x = np.array(hs.getSolution().col_value); s = -matvec(p.A, x)
        if verified(p, "dual_infeasible", x=x, s=s): return x, s
        added = 0
        for k, d, o, w in p.blocks:
            if k == "soc":
                t = s[o]; v = s[o+1:o+d]; nv = float(np.linalg.norm(v))
                if nv - t > 1e-9:
                    u = v/nv if nv > 1e-14 else np.zeros(d-1)
                    g = np.concatenate(([-1.0], u)); add(g @ block_rows(o, d), -INF, 0.0); added += 1
            elif k == "exponential":
                u, v, ww = s[o:o+3]
                if v > 1e-12 and ww > 0 and math.log(ww/v) < u/v - 1e-9:
                    r = max(-50.0, min(50.0, u/v)); er = math.exp(r); c = np.array([er, er*(1-r), -1.0])
                    add(c @ block_rows(o, 3), -INF, 0.0); added += 1
        if added == 0: return None
    return None

def conic_primal_certificate(p):
    if not p.types <= {"zero", "nonnegative", "soc"}:
        return None
    At = csc_transpose(p.A)
    rows = []; rl = []; ru = []
    def add(r, lo, hi): rows.append(np.asarray(r).ravel()); rl.append(lo); ru.append(hi)
    ptr, idx, val, n, m = At
    pcsr = csc_to_csr(At)
    pc_ptr, pc_idx, pc_val, _, _ = pcsr
    for i in range(n):
        r = np.zeros(m); r[pc_idx[pc_ptr[i]:pc_ptr[i+1]]] = pc_val[pc_ptr[i]:pc_ptr[i+1]]; add(r, 0.0, 0.0)
    add(p.b, -1.0, -1.0)
    for k, d, o, w in p.blocks:
        if k == "nonnegative":
            for i in range(w):
                r = np.zeros(m); r[o+i] = -1.0; add(r, -INF, 0.0)
        elif k == "soc":
            r = np.zeros(m); r[o] = -1.0; add(r, -INF, 0.0)
            for j in range(d-1):
                for sign in (1.0, -1.0):
                    r = np.zeros(m); r[o] = -1.0; r[o+j+1] = sign; add(r, -INF, 0.0)
        elif k == "exponential":
            r = np.zeros(m); r[o] = 1.0; add(r, -INF, -1e-9)
            r = np.zeros(m); r[o+2] = -1.0; add(r, -INF, -1e-9)
            for rr in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
                kk = math.exp(rr-1.0)
                r = np.zeros(m); r[o] = -kk*(1.0-rr); r[o+1] = -kk; r[o+2] = -1.0; add(r, -INF, 0.0)
    t0 = time.perf_counter()
    for it in range(80):
        if time.perf_counter()-t0 > 1.5: break
        A = dense_to_csc(np.array(rows))
        lp = make_highs_lp(p.m, A, np.zeros(p.m), [-INF]*p.m, [INF]*p.m, rl, ru)
        set_csc(lp, A)
        hs = highs_solve(lp, time_limit=2.0)
        if hs.getModelStatus() != h.HighsModelStatus.kOptimal:
            if os.environ.get("CONIC_DEBUG"): print("pcert status", hs.getModelStatus(), file=sys.stderr)
            return None
        z = np.array(hs.getSolution().col_value)
        if verified(p, "primal_infeasible", z=z): return z
        added = 0
        for k, d, o, w in p.blocks:
            if k == "soc":
                t = z[o]; v = z[o+1:o+d]; nv = float(np.linalg.norm(v))
                if nv - t > 1e-9:
                    u = v/nv if nv > 1e-14 else np.zeros(d-1)
                    r = np.zeros(p.m); r[o] = -1.0; r[o+1:o+d] = u; add(r, -INF, 0.0); added += 1
            elif k == "exponential":
                a, bb, c = z[o:o+3]
                if a >= 0:
                    r = np.zeros(p.m); r[o] = 1.0; add(r, -INF, -1e-9); added += 1
                elif c <= 0:
                    r = np.zeros(p.m); r[o+2] = -1.0; add(r, -INF, -1e-9); added += 1
                elif math.log(c/(-a)) < bb/a - 1.0 - 1e-9:
                    rr = max(-50.0, min(50.0, bb/a)); kk = math.exp(rr-1.0)
                    r = np.zeros(p.m); r[o] = -kk*(1.0-rr); r[o+1] = -kk; r[o+2] = -1.0; add(r, -INF, 0.0); added += 1
        if added == 0:
            if os.environ.get("CONIC_DEBUG"): print("pcert stall", z, cone_defect(p, z/max(1.0, infnorm(z)), True), file=sys.stderr)
            return None
    return None

def cutting_plane(p, kind):
    t0 = time.perf_counter()
    rows = []; rl = []; ru = []; info = []
    def add(row, lo, hi, cr, cn):
        rows.append(np.asarray(row, dtype=np.float64).ravel()); rl.append(lo); ru.append(hi); info.append((cr, cn))
    Acsr = csc_to_csr(p.A)
    ptrc, idxc, valc, mc, nc = Acsr
    def row(i):
        r = np.zeros(p.n)
        r[idxc[ptrc[i]:ptrc[i+1]]] = valc[ptrc[i]:ptrc[i+1]]
        return r
    br_cache = {}
    def block_rows(o, w):
        key = (o, w)
        if key not in br_cache: br_cache[key] = np.array([row(o+i) for i in range(w)])
        return br_cache[key]
    for k, d, o, w in p.blocks:
        if k == "zero":
            for i in range(w): add(row(o+i), p.b[o+i], p.b[o+i], [o+i], None)
        elif k == "nonnegative":
            for i in range(w): add(row(o+i), -INF, p.b[o+i], [o+i], [-1.0])
        elif k == "soc" and kind == "soc":
            add(row(o), -INF, p.b[o], [o], [-1.0])
            for j in range(d-1):
                for sign in (1.0, -1.0):
                    g = np.zeros(d); g[0] = -1.0; g[j+1] = sign
                    add(-g @ block_rows(o, d), -INF, -g @ p.b[o:o+d], list(range(o, o+d)), g.tolist())
        elif k == "exponential" and kind == "exp":
            add(row(o+1), -INF, p.b[o+1], [o+1], [-1.0])
            add(row(o+2), -INF, p.b[o+2], [o+2], [-1.0])
            for r in (-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20):
                er = math.exp(r); c = np.array([er, er*(1-r), -1.0])
                add(-c @ block_rows(o, 3), -INF, -c @ p.b[o:o+3], [o, o+1, o+2], c.tolist())
        else:
            return "unresolved", None, None, None
    for it in range(200):
        if time.perf_counter()-t0 > 25: break
        M = np.array(rows)
        A = dense_to_csc(M)
        lp = make_highs_lp(p.n, A, p.q, [-INF]*p.n, [INF]*p.n, rl, ru, p.offset)
        set_csc(lp, A)
        hs = highs_solve(lp, p.P if p.P[2].size else None, time_limit=2.0)
        st = hs.getModelStatus()
        if st == h.HighsModelStatus.kInfeasible:
            zc = conic_primal_certificate(p)
            if zc is not None and verified(p, "primal_infeasible", z=zc):
                return "primal_infeasible", None, None, zc
            z = primal_certificate_linear(p)
            if z is not None and verified(p, "primal_infeasible", z=z):
                return "primal_infeasible", None, None, z
            return "unresolved", None, None, None
        if st != h.HighsModelStatus.kOptimal:
            if st == h.HighsModelStatus.kUnbounded:
                try:
                    xr = np.array(hs.getSolution().col_value)
                    sr = -matvec(p.A, xr)
                    if verified(p, "dual_infeasible", x=xr, s=sr):
                        return "dual_infeasible", xr, sr, None
                except Exception:
                    pass
                cert = conic_dual_certificate(p)
                if cert is not None:
                    xd, sd = cert
                    if verified(p, "dual_infeasible", x=xd, s=sd):
                        return "dual_infeasible", xd, sd, None
            return "unresolved", None, None, None
        sol = hs.getSolution(); x = np.array(sol.col_value); rd = np.array(sol.row_dual)
        s = p.b - matvec(p.A, x)
        z = np.zeros(p.m)
        for ri, (cr, cn) in enumerate(info):
            if cn is None:
                for rr in cr: z[rr] = -rd[ri]
            else:
                for rr, cc in zip(cr, cn): z[rr] += rd[ri]*cc
        if verified(p, "solved", x, s, z):
            return "solved", x, s, z
        added = 0
        for k, d, o, w in p.blocks:
            if k == "soc" and kind == "soc":
                t = s[o]; v = s[o+1:o+d]; nv = float(np.linalg.norm(v))
                if nv - t > 1e-10:
                    u = v/nv if nv > 1e-14 else np.zeros(d-1)
                    g = np.concatenate(([-1.0], u))
                    add(-g @ block_rows(o, d), -INF, -g @ p.b[o:o+d], list(range(o, o+d)), g.tolist()); added += 1
            elif k == "exponential" and kind == "exp":
                u, v, ww = s[o:o+3]
                if v > 1e-12 and ww > 0 and math.log(ww/v) < u/v - 1e-10:
                    r = max(-50.0, min(50.0, u/v)); er = math.exp(r); c = np.array([er, er*(1-r), -1.0])
                    add(-c @ block_rows(o, 3), -INF, -c @ p.b[o:o+3], [o, o+1, o+2], c.tolist()); added += 1
                elif v <= 1e-12 and u > 1e-10:
                    add(row(o), -INF, p.b[o], [o], [-1.0]); added += 1
        if added == 0:
            if os.environ.get("CONIC_DEBUG"):
                Ax = matvec(p.A, x); Atz = tmatvec(p.A, z)
                p0 = float(q@x); d0 = -float(p.b@z)
                print("cutfail", it, infnorm(Ax+s-p.b), infnorm(p.q+Atz), abs(p0-d0),
                      cone_defect(p, s, False), cone_defect(p, z, True), file=sys.stderr)
            return "unresolved", None, None, None
    return "unresolved", None, None, None

def native_psd(p):
    exe = Path(__file__).resolve().parent / "psd_solver"
    if not exe.exists() or not p.types <= {"zero", "nonnegative", "psd"}:
        return "unresolved", None, None, None
    P = p.P; A = p.A
    parts = [struct.pack("<iiiii", p.n, p.m, P[2].size, A[2].size, len(p.cones))]
    for c in p.cones:
        code = {"zero": 0, "nonnegative": 1, "psd": 2}[c["type"]]
        parts.append(struct.pack("<ii", code, c["dim"]))
    parts.append(p.q.tobytes()); parts.append(p.b.tobytes())
    for M in (P, A):
        parts.append(M[0].astype(np.int32).tobytes()); parts.append(M[1].astype(np.int32).tobytes()); parts.append(M[2].tobytes())
    try:
        r = subprocess.run([str(exe)], input=b"".join(parts), capture_output=True, timeout=3)
        if r.returncode != 0 or len(r.stdout) < 4: return "unresolved", None, None, None
        status = struct.unpack("<i", r.stdout[:4])[0]; pos = 4
        def take(k):
            nonlocal pos
            a = np.frombuffer(r.stdout, dtype=np.float64, count=k, offset=pos).copy(); pos += 8*k
            return a
        if status == 1:
            x = take(p.n); s = take(p.m); z = take(p.m)
            if verified(p, "solved", x, s, z): return "solved", x, s, z
        elif status == 2:
            z = take(p.m)
            if verified(p, "primal_infeasible", z=z): return "primal_infeasible", None, None, z
        elif status == 3:
            x = take(p.n); s = take(p.m)
            if verified(p, "dual_infeasible", x=x, s=s): return "dual_infeasible", x, s, None
    except Exception:
        pass
    return "unresolved", None, None, None

def native_soc(p):
    exe = Path(__file__).resolve().parent / "soc_solver"
    if not exe.exists() or p.P[2].size or p.n+p.m+1 > 800 or not p.types <= {"zero", "nonnegative", "soc"}:
        return "unresolved", None, None, None
    P = p.P; A = p.A
    parts = [struct.pack("<iiiii", p.n, p.m, P[2].size, A[2].size, len(p.cones))]
    for c in p.cones:
        code = {"zero": 0, "nonnegative": 1, "soc": 3}[c["type"]]
        parts.append(struct.pack("<ii", code, c["dim"]))
    parts.append(p.q.tobytes()); parts.append(p.b.tobytes())
    for M in (P, A):
        parts.append(M[0].astype(np.int32).tobytes()); parts.append(M[1].astype(np.int32).tobytes()); parts.append(M[2].tobytes())
    try:
        r = subprocess.run([str(exe)], input=b"".join(parts), capture_output=True, timeout=3)
        if r.returncode != 0 or len(r.stdout) < 4: return "unresolved", None, None, None
        status = struct.unpack("<i", r.stdout[:4])[0]; pos = 4
        def take(k):
            nonlocal pos
            a = np.frombuffer(r.stdout, dtype=np.float64, count=k, offset=pos).copy(); pos += 8*k
            return a
        if status == 1:
            x = take(p.n); s = take(p.m); z = take(p.m)
            if verified(p, "solved", x, s, z): return "solved", x, s, z
        elif status == 2:
            z = take(p.m)
            if verified(p, "primal_infeasible", z=z): return "primal_infeasible", None, None, z
        elif status == 3:
            x = take(p.n); s = take(p.m)
            if verified(p, "dual_infeasible", x=x, s=s): return "dual_infeasible", x, s, None
    except Exception:
        pass
    return "unresolved", None, None, None

def soc_ipm(p):
    if p.P[2].size or not p.types <= {"zero", "nonnegative", "soc"} or p.n+p.m+1 > 6000:
        return None
    from scipy import sparse
    from scipy.sparse.linalg import splu
    n = p.n; m = p.m; N = n+m+1
    blocks = p.blocks
    nu = 1 + sum(d if k == "nonnegative" else 2 if k == "soc" else 0 for k, d, o, w in blocks)
    s = np.zeros(m); z = np.zeros(m); x = np.zeros(n); tau = 1.0; kappa = 1.0
    for k, d, o, w in blocks:
        if k == "nonnegative": s[o:o+w] = 1; z[o:o+w] = 1
        elif k == "soc": s[o] = 1; z[o] = 1
    def Pmat(wv):
        d = len(wv); a = wv[0]**2; bb = float(wv[1:]@wv[1:]); aa = a+bb; cc = a-bb
        M = np.zeros((d, d)); M[0, 0] = aa; M[0, 1:] = 2*wv[0]*wv[1:]; M[1:, 0] = M[0, 1:]
        M[1:, 1:] = cc*np.eye(d-1) + 2*np.outer(wv[1:], wv[1:]); return M
    def jsqrt(v):
        t = v[0]; bb = float(v[1:]@v[1:]); det = t*t-bb; rr = math.sqrt(max(det, 1e-30))
        return np.concatenate(([math.sqrt(max((t+rr)/2, 1e-30))], v[1:]/math.sqrt(max(2*(t+rr), 1e-30))))
    def jinv(v):
        det = max(v[0]**2 - float(v[1:]@v[1:]), 1e-30)
        return np.concatenate(([v[0]], -v[1:]))/det
    delta = 1e-10
    t0 = time.perf_counter()
    for it in range(80):
        if time.perf_counter()-t0 > 1.8: break
        mu = (float(s@z)+tau*kappa)/nu
        if mu <= 0: break
        if tau > 1e-12 and verified(p, "solved", x/tau, s/tau, z/tau): return x/tau, s/tau, z/tau
        if kappa > 1e-12:
            if float(p.b@z) < 0 and verified(p, "primal_infeasible", z=z): return None
            if float(p.q@x) < 0 and verified(p, "dual_infeasible", x=x, s=s): return None
        r1 = p.q*tau + tmatvec(p.A, z); r2 = matvec(p.A, x) + s - p.b*tau; r3 = -float(p.q@x)-float(p.b@z)-kappa
        Ws = []; rc0 = np.zeros(m); rc1 = np.zeros(m)
        for k, d, o, w in blocks:
            if k == "zero": Ws.append(None)
            elif k == "nonnegative":
                Ws.append(s[o:o+w]/z[o:o+w]); rc0[o:o+w] = -s[o:o+w]; rc1[o:o+w] = 1.0/z[o:o+w]
            else:
                sv = s[o:o+w]; zv = z[o:o+w]
                ss = jsqrt(sv); u = Pmat(ss); uz = u@zv; wpt = u@jsqrt(jinv(uz)); W = Pmat(wpt)
                Ws.append(W); inv = jinv(sv)
                rc0[o:o+w] = -W@zv; rc1[o:o+w] = W@inv
        rows = []; cols = []; vals = []
        def add(i, j, v): rows.append(i); cols.append(j); vals.append(v)
        pa, ia, va, _, _ = p.A
        for j in range(n):
            for t in range(pa[j], pa[j+1]):
                i = ia[t]; add(j, n+i, va[t]); add(n+i, j, va[t])
        for j in range(n): add(j, N-1, p.q[j]); add(N-1, j, -p.q[j])
        for i in range(m): add(n+i, N-1, -p.b[i]); add(N-1, n+i, -p.b[i])
        for bi, (k, d, o, w) in enumerate(blocks):
            if k == "nonnegative":
                for i in range(w): add(n+o+i, n+o+i, -Ws[bi][i])
            elif k == "soc":
                W = Ws[bi]
                for j in range(w):
                    for i in range(w): add(n+o+i, n+o+j, -W[i, j])
        for i in range(n): add(i, i, delta)
        for i in range(m): add(n+i, n+i, -delta)
        add(N-1, N-1, kappa/tau+delta)
        K = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
        try: lu = splu(K)
        except Exception: break
        def solve(rhs):
            sol = lu.solve(rhs)
            for _ in range(2):
                res = rhs - K@sol
                sol += lu.solve(res)
            return sol
        def applyW(y):
            out = np.zeros(m)
            for bi, (k, d, o, w) in enumerate(blocks):
                if k == "nonnegative": out[o:o+w] = Ws[bi]*y[o:o+w]
                elif k == "soc": out[o:o+w] = Ws[bi]@y[o:o+w]
            return out
        sa = solve(np.concatenate((-r1, -r2-rc0, [-r3-kappa])))
        dxa = sa[:n]; dza = sa[n:n+m]; dta = sa[-1]
        dsa = rc0 - applyW(dza); dka = -kappa - (kappa/tau)*dta
        def step(v, dv):
            al = 1.0
            for k, d, o, w in blocks:
                if k == "zero": continue
                if k == "nonnegative":
                    for i in range(w):
                        if dv[o+i] < 0: al = min(al, -v[o+i]/dv[o+i])
                else:
                    def ok(a):
                        t = v[o]+a*dv[o]
                        if t <= 1e-14: return False
                        vv = v[o+1:o+w]+a*dv[o+1:o+w]
                        return t*t - float(vv@vv) > 1e-14
                    if ok(1.0): continue
                    lo = 0.0; hi = 1.0
                    for _ in range(35):
                        mid = (lo+hi)/2
                        if ok(mid): lo = mid
                        else: hi = mid
                    al = min(al, lo)
            return al
        aa = 0.99*min(1.0, step(s, dsa), step(z, dza), 1.0 if dta >= 0 else -tau/dta, 1.0 if dka >= 0 else -kappa/dka)
        mu_aff = (float((s+aa*dsa)@(z+aa*dza)) + (tau+aa*dta)*(kappa+aa*dka))/nu
        sigma = max(1e-3, min(0.5, (mu_aff/mu)**2))
        rc = rc0 + sigma*mu*rc1; rctau = sigma*mu/tau - kappa
        sc = solve(np.concatenate((-r1, -r2-rc, [-r3+rctau])))
        dx = sc[:n]; dz = sc[n:n+m]; dt = sc[-1]
        ds = rc - applyW(dz); dk = rctau - (kappa/tau)*dt
        alpha = 0.99*min(1.0, step(s, ds), step(z, dz), 1.0 if dt >= 0 else -tau/dt, 1.0 if dk >= 0 else -kappa/dk)
        if alpha < 0.02:
            a2 = 0.99*min(1.0, step(s, dsa), step(z, dza), 1.0 if dta >= 0 else -tau/dta, 1.0 if dka >= 0 else -kappa/dka)
            if a2 > alpha: dx, dz, dt, ds, dk = dxa, dza, dta, dsa, dka; alpha = a2
        x += alpha*dx; s += alpha*ds; z += alpha*dz; tau += alpha*dt; kappa += alpha*dk
    if tau > 1e-12 and verified(p, "solved", x/tau, s/tau, z/tau): return x/tau, s/tau, z/tau
    return None

def python_psd(p):
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from scipy.linalg import cholesky, eigh, lu_factor, lu_solve
    n = p.n; m = p.m
    blocks = p.blocks
    nu = 1 + sum(d if k in ("nonnegative", "psd") else 0 for k, d, o, w in blocks)
    def smat(v, d):
        M = np.zeros((d, d)); pos = 0
        for j in range(d):
            vals = v[pos:pos+j+1].copy(); vals[:j] /= SQRT2
            M[:j+1, j] = vals; M[j, :j+1] = vals; pos += j+1
        return M
    def svec(M):
        d = M.shape[0]; out = []
        for j in range(d):
            for i in range(j+1): out.append(M[i, j]*(SQRT2 if i < j else 1.0))
        return np.array(out)
    s = np.zeros(m); z = np.zeros(m); x = np.zeros(n); tau = 1.0; kappa = 1.0
    for k, d, o, w in blocks:
        if k == "nonnegative": s[o:o+w] = 1; z[o:o+w] = 1
        elif k == "psd":
            for j in range(d): s[o+j*(j+1)//2+j] = 1
            z[o:o+w] = s[o:o+w]
    delta = 1e-12
    t0 = time.perf_counter()
    for it in range(80):
        if time.perf_counter()-t0 > 12: break
        mu = (float(s@z)+tau*kappa)/nu
        if mu <= 0: break
        Px = matvec(p.P, x); Ax = matvec(p.A, x); Atz = tmatvec(p.A, z)
        r1 = Px + p.q*tau + Atz; r2 = Ax + s - p.b*tau; r3 = -float(p.q@x)-float(p.b@z)-kappa
        Ws = []; rc0 = np.zeros(m); rc1 = np.zeros(m)
        for k, d, o, w in blocks:
            if k == "zero": Ws.append(None)
            elif k == "nonnegative":
                Ws.append(s[o:o+w]/z[o:o+w]); rc0[o:o+w] = -s[o:o+w]; rc1[o:o+w] = 1.0/z[o:o+w]
            else:
                S = smat(s[o:o+w], d); Z = smat(z[o:o+w], d)
                eig, U = eigh(S); Sh = U @ np.diag(np.sqrt(np.maximum(eig, 1e-14))) @ U.T
                Si = U @ np.diag(1.0/np.maximum(eig, 1e-14)) @ U.T
                M = Sh @ Z @ Sh
                eig2, U2 = eigh(M); Mh = U2 @ np.diag(1.0/np.sqrt(np.maximum(eig2, 1e-14))) @ U2.T
                Wm = Sh @ Mh @ Sh
                V = np.zeros((w, w)); col = 0
                di = np.arange(d)
                diag_pos = []; off_pos = []; off_i = []; off_j = []; pos = 0
                for jj in range(d):
                    for ii in range(jj+1):
                        if ii == jj: diag_pos.append(pos)
                        else: off_pos.append(pos); off_i.append(ii); off_j.append(jj)
                        pos += 1
                diag_pos = np.array(diag_pos); off_pos = np.array(off_pos); off_i = np.array(off_i); off_j = np.array(off_j)
                for j in range(d):
                    for i in range(j+1):
                        wi = Wm[:, i]; wj = Wm[:, j]
                        O = np.outer(wi, wi) if i == j else (np.outer(wi, wj)+np.outer(wj, wi))/SQRT2
                        V[diag_pos, col] = O[di, di]
                        V[off_pos, col] = SQRT2 * O[off_i, off_j]
                        col += 1
                Ws.append(V)
                rc0[o:o+w] = -svec(Wm @ Z @ Wm); rc1[o:o+w] = svec(Wm @ Si @ Wm)
        N = n+m+1
        Kd = np.zeros((N, N))
        Kd[:n, :n] = sparse.csc_matrix((p.P[2], p.P[1], p.P[0]), shape=(n, n)).toarray()
        Ad = sparse.csc_matrix((p.A[2], p.A[1], p.A[0]), shape=(m, n)).toarray()
        Kd[:n, n:n+m] = Ad.T; Kd[n:n+m, :n] = Ad
        Kd[:n, -1] = p.q; Kd[-1, :n] = -p.q
        Kd[n:n+m, -1] = -p.b; Kd[-1, n:n+m] = -p.b
        for bi, (k, d, o, w) in enumerate(blocks):
            if k == "nonnegative":
                idx = np.arange(n+o, n+o+w); Kd[idx, idx] = -Ws[bi]
            elif k == "psd":
                Kd[n+o:n+o+w, n+o:n+o+w] = -Ws[bi]
        Kd[np.arange(n), np.arange(n)] += delta
        Kd[np.arange(n, n+m), np.arange(n, n+m)] -= delta
        Kd[-1, -1] = kappa/tau + delta
        try:
            lu = splu(sparse.csc_matrix(Kd))
        except Exception:
            break
        def solve(rhs):
            sol = lu.solve(rhs)
            for _ in range(2):
                res = rhs - Kd @ sol
                sol += lu.solve(res)
            return sol
        def applyW(y):
            out = np.zeros(m)
            for bi, (k, d, o, w) in enumerate(blocks):
                if k == "nonnegative": out[o:o+w] = Ws[bi]*y[o:o+w]
                elif k == "psd": out[o:o+w] = Ws[bi] @ y[o:o+w]
            return out
        rhs0 = np.concatenate((-r1, -r2-rc0, [-r3-kappa]))
        sa = solve(rhs0)
        dxa = sa[:n]; dza = sa[n:n+m]; dta = sa[-1]
        dsa = rc0 - applyW(dza); dka = -kappa - (kappa/tau)*dta
        def step(v, dv, dual):
            al = 1.0
            for k, d, o, w in blocks:
                if k == "zero": continue
                if k == "nonnegative":
                    for i in range(w):
                        if dv[o+i] < 0: al = min(al, -v[o+i]/dv[o+i])
                else:
                    def ok(a):
                        try: cholesky(smat(v[o:o+w]+a*dv[o:o+w], d)); return True
                        except Exception: return False
                    if ok(1.0): continue
                    lo = 0.0; hi = 1.0
                    for _ in range(30):
                        mid = (lo+hi)/2
                        if ok(mid): lo = mid
                        else: hi = mid
                    al = min(al, lo)
            return al
        aa = 0.99*min(1.0, step(s, dsa, False), step(z, dza, True), 1.0 if dta >= 0 else -tau/dta, 1.0 if dka >= 0 else -kappa/dka)
        mu_aff = (float((s+aa*dsa)@(z+aa*dza)) + (tau+aa*dta)*(kappa+aa*dka))/nu
        sigma = max(1e-3, min(0.5, (mu_aff/mu)**2))
        rc = rc0 + sigma*mu*rc1; rctau = sigma*mu/tau - kappa
        rhs = np.concatenate((-r1, -r2-rc, [-r3+rctau]))
        sc = solve(rhs)
        dx = sc[:n]; dz = sc[n:n+m]; dt = sc[-1]
        ds = rc - applyW(dz); dk = rctau - (kappa/tau)*dt
        alpha = 0.99*min(1.0, step(s, ds, False), step(z, dz, True), 1.0 if dt >= 0 else -tau/dt, 1.0 if dk >= 0 else -kappa/dk)
        if alpha < 0.02:
            a2 = 0.99*min(1.0, step(s, dsa, False), step(z, dza, True), 1.0 if dta >= 0 else -tau/dta, 1.0 if dka >= 0 else -kappa/dka)
            if a2 > alpha: dx, dz, dt, ds, dk = dxa, dza, dta, dsa, dka; alpha = a2
        x += alpha*dx; s += alpha*ds; z += alpha*dz; tau += alpha*dt; kappa += alpha*dk
        if os.environ.get("CONIC_DEBUG") and it % 5 == 0:
            print(it, mu, alpha, tau, kappa, infnorm(r1), infnorm(r2), abs(r3), file=sys.stderr)
        if tau > 1e-12:
            xo = x/tau; so = s/tau; zo = z/tau
            if verified(p, "solved", xo, so, zo): return "solved", xo, so, zo
        if kappa > 1e-12:
            if float(p.b@z) < 0 and verified(p, "primal_infeasible", z=z): return "primal_infeasible", None, None, z
            if float(p.q@x) < 0 and verified(p, "dual_infeasible", x=x, s=s): return "dual_infeasible", x, s, None
    return "unresolved", None, None, None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    args = ap.parse_args()
    p = Problem(args.input)
    status = "unresolved"; x = s = z = None
    try:
        if p.types <= {"zero", "nonnegative"}:
            status, x, s, z = highs_lp_qp(p)
        elif p.types <= {"zero", "nonnegative", "exponential"}:
            status, x, s, z = cutting_plane(p, "exp")
        elif p.types <= {"zero", "nonnegative", "soc"}:
            status, x, s, z = native_soc(p)
            if status == "unresolved":
                status, x, s, z = cutting_plane(p, "soc")
        elif p.types <= {"zero", "nonnegative", "psd"}:
            maxd = max([d for k, d, o, w in p.blocks if k == "psd"] or [0])
            if maxd <= 10:
                status, x, s, z = native_psd(p)
                if status == "unresolved": status, x, s, z = python_psd(p)
            else:
                status, x, s, z = python_psd(p)
        else:
            status, x, s, z = "unresolved", None, None, None
    except Exception:
        status = "unresolved"; x = s = z = None
    save_result(args.output, status, x, s, z)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
