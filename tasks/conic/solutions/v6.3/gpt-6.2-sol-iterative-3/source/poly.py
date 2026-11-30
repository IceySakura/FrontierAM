"""Use the offline HiGHS backend for polyhedral models."""
import importlib.util
from pathlib import Path

import numpy as np

from problem import BoxRows, Problem, norm, log, bind, ip, I,V


def _load_highs():
    # The extension is self-contained; loading it directly avoids importing
    # the unrelated optimization frontends on every fresh process.
    root = Path(np.__file__).resolve().parent.parent
    paths = sorted((root/"scipy"/"optimize"/"_highspy").glob("_core.*.so"))
    if paths:
        spec = importlib.util.spec_from_file_location("_core", paths[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    from scipy.optimize._highspy import _core
    return _core


h = _load_highs()


def highs_call(A, q, low, high, *, P=None, bound=np.inf, seconds=0.5, algorithm="choose",
               presolve="on", tight=True, crossover="on", var_bounds=None, devex=False):
    n = q.size
    cols_lo,cols_hi = (np.full(n, -bound),np.full(n, bound)) if var_bounds is None else var_bounds
    highs = h._Highs()
    opt = highs.setOptionValue
    opt("output_flag", False)
    opt("threads", 1)
    opt("parallel", "off")
    opt("time_limit", float(seconds))
    if tight:
        opt("dual_feasibility_tolerance", 1e-9)
        opt("primal_feasibility_tolerance", 1e-9)
        opt("ipm_optimality_tolerance", 1e-10)
        opt("small_matrix_value", 1e-12)
        opt("infinite_bound", 1e100)
        opt("large_matrix_value", 1e18)
    opt("presolve", presolve)
    if algorithm != "choose":
        opt("solver", algorithm)
    if algorithm=="pdlp":
        opt("pdlp_d_gap_tol", 2e-9)
    if crossover != "on":
        opt("run_crossover", crossover)
    if devex:
        opt("simplex_dual_edge_weight_strategy", 1)

    a = highs.passModel(n, A.shape[0], A.nnz, 1, 1, 0., q, cols_lo, cols_hi, low, high,
                        A.indptr, A.indices, A.data, np.zeros(n, np.int32))
    if a == h.HighsStatus.kError:
        log("HiGHS model rejected", level=2)
        return None, None
    if P is not None and P.nnz:
        opt("qp_nullspace_limit", 5000)
        P = P.tril()
        a = highs.passHessian(n, P.nnz, 1, P.indptr, P.indices, P.data)
        if a == h.HighsStatus.kError:
            return None, None
    highs.run()
    status = highs.getModelStatus()
    log("HiGHS:", status, "time", f"{highs.getRunTime():.3g}", level=2)
    return highs, status


OPT = h.HighsModelStatus.kOptimal
INF = h.HighsModelStatus.kInfeasible
UNB = h.HighsModelStatus.kUnbounded
IOR = h.HighsModelStatus.kUnboundedOrInfeasible


def primal_cert(p, seconds):
    if not p.bmax:
        return None
    M = p.A.T.tocsc()
    M.data /= p.a
    rhs = np.zeros(p.n)
    cols_lo = np.where(p.eq, -1., 0.)
    highs = h._Highs()
    for key, value in (("output_flag", False), ("threads", 1), ("time_limit", float(seconds)),
                       ("dual_feasibility_tolerance", 1e-9), ("primal_feasibility_tolerance", 1e-9),
                       ("small_matrix_value", 1e-12)):
        highs.setOptionValue(key, value)
    a = highs.passModel(p.m, p.n, M.nnz, 1, 1, 0., p.b/p.bmax, cols_lo, np.ones(p.m),
                        rhs, rhs, M.indptr, M.indices, M.data, np.zeros(p.m, np.int32))
    if a != h.HighsStatus.kError:
        highs.run()
        sol = highs.getSolution()
        if sol.value_valid:
            z = np.asarray(sol.col_value)
            return p.certificate_p(z)
    return None


def dual_cert(p, seconds):
    if not p.qmax:
        return None
    M = p.A.copy()
    M.data /= p.a
    upper = np.zeros(p.m)
    lower = np.where(p.eq, 0., -np.inf)
    if p.P.nnz:
        from scipy import sparse
        Q = p.P.scipy()
        Q.data /= p.h
        # P x = 0 is needed only on its nonempty rows.
        ids = np.flatnonzero(np.diff(Q.tocsr().indptr))
        M = sparse.vstack((M.scipy(), Q[ids, :]), format="csc")
        lower = np.r_[lower, np.zeros(len(ids))]
        upper = np.r_[upper, np.zeros(len(ids))]
    highs, _ = highs_call(M, p.q/p.qmax, lower, upper, bound=1., seconds=seconds)
    if highs is not None:
        sol = highs.getSolution()
        if sol.value_valid:
            return p.certificate_d(np.asarray(sol.col_value))
    return None


def solve_poly(p, *, second=False, seconds=None, box=None, algorithm=None, crossover="on",
               polish_time=0., cross_retry=False, devex=False):
    if not p.n or not p.m:
        return None
    if box is None:
        box = BoxRows(p)
    if np.any(box.inconsistent):
        res = box.certificate()
        if res:
            return res
    res = box.separable()
    if res:
        return res
    is_qp = bool(p.P.nnz)
    use_bounds = len(box.keep)<p.m and not np.any(box.inconsistent)
    if use_bounds:
        a = p.A.select_rows(box.keep)
        b = p.b[box.keep]
        lo = np.where(p.eq[box.keep],b,-np.inf)
        ranges = box.lo,box.hi
    else:
        a,b,lo,ranges = p.A,p.b,np.where(p.eq,p.b,-np.inf),None
    if seconds is not None:
        run = seconds
    elif is_qp:
        run = min(.7,.13+3e-6*a.nnz)
    else:
        run = min(60.,.47+8e-7*a.nnz+6e-5*(p.n+a.shape[0]))
    if algorithm is None:
        algorithm = "ipm" if second and not is_qp else "choose"
    highs, status = highs_call(a,p.q,lo,b,P=p.P,seconds=run,algorithm=algorithm,
                               var_bounds=ranges,crossover=crossover,devex=devex)
    if highs is not None and status not in (INF, IOR, UNB):
        sol = highs.getSolution()
        if sol.value_valid and sol.dual_valid:
            x = np.asarray(sol.col_value)
            ya = -np.asarray(sol.row_dual)
            z = box.lifts(x,ya) if use_bounds else ya
            answer = p.verify(x, None, z)
            if answer:
                return answer
            if polish_time>0:
                from fast import polish
                answer = polish(p,x,z,seconds=polish_time)
                if answer:
                    return answer
            if np.any(z[~p.eq] < 0):
                z[~p.eq] = np.maximum(z[~p.eq],0)
                answer = p.verify(x, None, z)
                if answer:
                    return answer
            if norm(z):
                certificate = p.certificate_p(z)
                if certificate:
                    return certificate
        if (cross_retry and not is_qp and algorithm=="ipm" and crossover=="off" and
                status==OPT and sol.value_valid and a.nnz<=115000):
            highs.setOptionValue("time_limit",float(max(.1,run-highs.getRunTime())))
            highs.crossover(sol)
            sol=highs.getSolution()
            if sol.value_valid and sol.dual_valid:
                x=np.asarray(sol.col_value)
                za=-np.asarray(sol.row_dual)
                z=box.lifts(x,za) if use_bounds else za
                result=p.verify(x,None,z)
                if result:
                    return result
    if status == UNB:
        return dual_cert(p, run) or primal_cert(p, run)
    if status == INF:
        return primal_cert(p, run)
    if status == IOR:
        return primal_cert(p, run) or dual_cert(p, run)
    return None


_equilibrate = bind("equilibrate", [I,I,I,V,V,V,V,V,V,V,V,V,V,V,V,I])


def equilibrated_lp(p, seconds, algorithm):
    A,P=p.A.copy(),p.P.copy()
    q,b=p.q.copy(),p.b.copy()
    d,e,c=np.empty(p.n),np.empty(p.m),np.empty(1)
    _equilibrate(p.n,p.m,len(p.blocks),ip(p.blocks),ip(A.indices),ip(A.indptr),ip(A.data),
                 ip(P.indices),ip(P.indptr),ip(P.data),ip(b),ip(q),ip(d),ip(e),ip(c),10)
    local=Problem(P,q,A,b,p.spec)
    result=solve_poly(local,seconds=seconds,algorithm=algorithm,
                      crossover="off" if algorithm=="ipm" else "on",polish_time=.10)
    if result is None:
        return None
    status=result["status"]
    if status=="primal_infeasible":
        return p.certificate_p(e*result["z"])
    if status=="dual_infeasible":
        return p.certificate_d(d*result["x"], result["s"]/e)
    return p.verify(d*result["x"], result["s"]/e, e*result["z"]/c[0])
