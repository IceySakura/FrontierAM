#!/usr/bin/env python3
"""Offline entry point for the conic solver."""
import argparse
import os
import traceback
from time import perf_counter

NATIVE_TIME = float(os.environ.get("CONIC_NATIVE_TIME", "0"))
PRE_TIME = float(os.environ.get("CONIC_PRE_TIME", "0"))
STARTED = perf_counter() - max(PRE_TIME,NATIVE_TIME)

import numpy as np

from problem import BoxRows, DEBUG, log, load_problem, save_result, norm


def elementary(p):
    """Recognize constant problems, free columns, and simple zero solutions."""
    x0 = np.zeros(p.n)
    z0 = np.zeros(p.m)
    if not p.qmax or not p.n:
        v = p.verify(x0,p.b,z0)
        if v:
            return v
    if not p.A.nnz and p.cone(p.b, limit=1e-8) <= 1e-8:
        if not p.P.nnz:
            if p.qmax:
                x0[np.argmax(np.abs(p.q))] = -np.sign(p.q[np.argmax(np.abs(p.q))])
                cert = p.certificate_d(x0)
                if cert:
                    return cert
        elif p.P.nnz == np.count_nonzero(p.P.diagonal()):
            d = p.P.diagonal()
            ids = np.flatnonzero((d==0)&(p.q!=0))
            if ids.size:
                x0[ids[0]]=-np.sign(p.q[ids[0]])
                cert = p.certificate_d(x0)
                if cert:
                    return cert
            np.divide(-p.q,d,out=x0,where=d!=0)
            res = p.verify(x0,p.b,z0)
            if res:
                return res
    if p.n and p.qmax:
        unbounded = (np.diff(p.A.indptr)==0) & (np.diff(p.P.indptr)==0) & (p.q!=0)
        if np.any(unbounded):
            i = int(np.argmax(np.abs(p.q)*unbounded))
            x0.fill(0)
            x0[i] = -np.sign(p.q[i])
            return p.certificate_d(x0)
    return None


def solve(p, allow_psd_reduction=True, allow_faces=True):
    res = elementary(p)
    if res:
        return res
    if not p.n and not p.m:
        return None
    nz, size = p.A.nnz+p.P.nnz, p.n+p.m
    small = size<16000 and nz<160000
    longrun = min(60.,1.2 + 6e-6*nz + 8e-5*size)
    has_psd = any(enc.d>1 for _,enc in p.psd)
    if has_psd and allow_psd_reduction:
        from semidef import solve_line, solve_projection, reduce_psd
        result=solve_projection(p) or solve_line(p)
        if result:
            return result
        try:
            reduction, result=reduce_psd(p)
            if result:
                return result
            if reduction is not None:
                result=reduction.lift(solve(reduction.problem,allow_psd_reduction=False))
                if result:
                    return result
        except (ValueError,RuntimeError,FloatingPointError,MemoryError,np.linalg.LinAlgError) as err:
            log("PSD presolve:",err)
    box = BoxRows(p) if p.polyhedral and p.n else None
    if box is not None:
        res = box.certificate() if np.any(box.inconsistent) else box.separable()
        if res:
            return res
    lp_alg = "ipm" if p.A.nnz>=12_500 and p.n+p.m>=1800 and p.n<=250_000 else "choose"
    if PRE_TIME and p.polyhedral and p.P.nnz and p.n and p.m:
        from poly import solve_poly
        r=solve_poly(p,box=box,seconds=min(2.25,.32+8e-7*p.P.nnz),polish_time=.16)
        if r:
            return r
    if p.polyhedral and not p.P.nnz and p.n and p.m:
        from poly import solve_poly
        res = solve_poly(p,box=box,seconds=min(24.,.52+1.35e-6*p.A.nnz+4e-5*size),algorithm=lp_alg,
                         crossover="off" if lp_alg=="ipm" else "on",polish_time=.13,cross_retry=True)
        if res:
            return res
        if 20 <= p.n and p.A.nnz <= 6*p.n and np.count_nonzero(p.eq)>=6:
            from fast import solve_network
            r = solve_network(p, max(.065,.83-(perf_counter()-STARTED)) if small else min(3.,.2+8e-6*p.A.nnz))
            if r:
                return r
    cand = None
    if not has_psd and not NATIVE_TIME:
        from fast import solve_fast
        remain = max(.075,.84-(perf_counter()-STARTED))
        run = min(remain,.14 + 6e-6*nz + 1.5e-4*size) if small else longrun
        r,cand = solve_fast(p,seconds=run,reg=3e-12 if p.has_exp else 1e-8)
        if r:
            return r
        rem = .86-(perf_counter()-STARTED)
        if p.polyhedral and p.n:
            from poly import solve_poly
            # Active-set or LP crossover after the interior point attempt.
            r = solve_poly(p,box=box,second=not p.P.nnz,seconds=max(.12,rem) if small else longrun,
                           algorithm=("choose" if lp_alg=="ipm" or p.P.nnz else "ipm"),
                           crossover="off" if lp_alg=="choose" and not p.P.nnz else "on",
                           polish_time=.09,devex=(size>=18000 and not p.P.nnz))
            if r:
                return r
        elif rem>.07 or not small:
            r, alt = solve_fast(p, seconds=max(.05,rem*.44) if small else .7*longrun,
                                mode=1 if p.has_exp else 0, scl=5, delta=.975,
                                reg=1e-9 if p.has_exp else 1e-10)
            if r:
                return r
            if alt is not None:
                cand = alt
    if NATIVE_TIME and p.polyhedral and p.n and p.m:
        from poly import solve_poly
        r = solve_poly(p, box=box, seconds=longrun if not small else max(.11,.89-(perf_counter()-STARTED)))
        if r:
            return r
    if p.polyhedral and not p.P.nnz and p.n and p.m:
        used=perf_counter()-STARTED
        if used<.76 or (not small and used<12.):
            from poly import equilibrated_lp
            r=equilibrated_lp(p,max(.065,.87-used) if small else min(2.2,longrun*.32),"ipm")
            if r:
                return r
        used=perf_counter()-STARTED
        if size>22000 and used<13.:
            from poly import solve_poly
            r=solve_poly(p,box=box,seconds=min(2.0,13.5-used),algorithm="pdlp",polish_time=.19)
            if r:
                return r
    elapsed = perf_counter()-STARTED
    if elapsed > (4. if small else 40.) and not has_psd:
        return None
    if allow_faces and not has_psd and not p.polyhedral and elapsed<11.:
        from faces import reduce_faces
        try:
            reduction=reduce_faces(p)
            if reduction is not None:
                pp,lift=reduction
                r=lift(solve(pp,allow_psd_reduction=False,allow_faces=False))
                if r:
                    return r
        except (ValueError,RuntimeError,MemoryError,FloatingPointError,np.linalg.LinAlgError) as e:
            log("fixed-face reduction:",e)
    from ipm import solve_ipm
    run = max(.22,.89-(perf_counter()-STARTED)) if small and not has_psd else longrun
    if has_psd:
        dmax=max(f.d for _,f in p.psd)
        run = max(4.,run,min(15.,.4+2e-7*dmax**3+2e-4*p.n))
    try:
        r, cand = solve_ipm(p, seconds=run)
        if r:
            return r
    except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError, FloatingPointError) as e:
        log("primary:",e)
        cand = None
    if has_psd and cand is not None:
        from semidef import polish_psd
        try:
            r = polish_psd(p,cand,seconds=min(.95,.21+3e-6*nz))
            if r:
                return r
        except (ValueError,RuntimeError,MemoryError,np.linalg.LinAlgError,FloatingPointError) as e:
            log("PSD polishing:",e)
    left = .92-(perf_counter()-STARTED)
    if p.has_exp and (left>=.075 or not small or elapsed<1.):
        try:
            r, _ = solve_ipm(p, seconds=max(.08,left) if small else run, mode=1, delta=.975, exp_weight=.3)
            if r:
                return r
        except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError, FloatingPointError) as e:
            log("exponential retry:",e)
    if (left >= .08 and small) or (has_psd and perf_counter()-STARTED<13.):
        try:
            r,_ = solve_ipm(p, seconds=max(left,3. if has_psd else 0.), homogeneous=False, scl=5, max_iter=55,
                            psd_preference="full" if p.psd and p.n+p.m<1400 else "auto")
            if r:
                return r
        except (ValueError, RuntimeError, MemoryError, np.linalg.LinAlgError, FloatingPointError) as e:
            log("nonhomogeneous retry:",e)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        p = load_problem(args.input)
        log("n,m,A,P:",p.n,p.m,p.A.nnz,p.P.nnz,level=2)
        result = solve(p)
    except Exception as e:
        if DEBUG>=2:
            traceback.print_exc()
        else:
            log(type(e).__name__,str(e))
        result = None
    save_result(args.output,result)
    log("total",f"{perf_counter()-STARTED:.4f}",
        "status", result["status"] if result else "unresolved", level=1)


if __name__ == "__main__":
    main()
