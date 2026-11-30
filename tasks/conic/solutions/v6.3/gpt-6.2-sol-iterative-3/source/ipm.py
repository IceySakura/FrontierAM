"""Homogeneous primal-dual predictor-corrector method."""
import math
from time import perf_counter

import numpy as np
from scipy import linalg

from kkt import NewtonSystem, IndirectPSD
from problem import DEBUG, D, I, V, bind, ip, log, norm, TOL


equilibrate = bind("equilibrate", [I,I,I,V,V,V,V,V,V,V,V,V,V,V,V,I])
cone_init = bind("cone_init", [I,V,V,V])
cone_steps = bind("cone_steps", [I,V,V,V,V,V,V])


def scaling(problem, iterations):
    p = problem
    P = p.P.scipy()
    A = p.A.scipy()
    q, b = p.q.copy(), p.b.copy()
    e, d, c = np.empty_like(b), np.empty_like(q), np.empty(1)
    if P.nnz:
        m = P-P.T
        if m.nnz and norm(m.data):
            P = (P+P.T)*.5
    equilibrate(p.n,p.m,len(p.blocks),ip(p.blocks),ip(A.indices),ip(A.indptr),ip(A.data),
                ip(P.indices),ip(P.indptr),ip(P.data),ip(b),ip(q),ip(d),ip(e),ip(c),iterations)
    return P, q, A, b, d, e, float(c[0])


def initial_point(system):
    q, b = system.q, system.b
    x0 = np.zeros_like(q)
    b0 = np.zeros_like(b)
    if system.update(b0,b0,1.,0,initial=True):
        if system.P.nnz:
            x,z = system.solve(-q,b,initial=True)
        else:
            x,_ = system.solve(x0,b,initial=True)
            _,z = system.solve(-q,b0,initial=True)
        s = b-system.A@x
    else:
        x,s,z = x0, b.copy(), b0
    cone_init(len(system.blocks),ip(system.blocks),ip(s),ip(z))
    for blk in system.psd:
        blk.initialize(s,z)
    return x,s,z


def steps(system, s, z, ds, dz, max_step=1.):
    a = np.full(2,max_step)
    cone_steps(len(system.blocks),ip(system.blocks),ip(s),ip(z),ip(ds),ip(dz),ip(a))
    for blk in system.psd:
        blk.step(ds,dz,a)
    return float(a.min())


def solve_ipm(problem, *, mode=0, seconds=np.inf, max_iter=100, scl=8,
              delta=.99, exp_weight=.55, psd_preference="auto", homogeneous=True):
    t0 = perf_counter()
    p = problem
    P,q,A,b,D0,E0,c = scaling(p,scl)
    nzmax = max(norm(q),norm(b),1.)
    try:
        sys = NewtonSystem(q,P,A,b,p,psd_preference=psd_preference)
    except ValueError as err:
        if not p.psd or "semidefinite Schur complement" not in str(err):
            raise
        sys = IndirectPSD(q,P,A,b,p,t0+seconds)
    x,s,z = initial_point(sys)
    tau, kap = 1., 1.
    eta = p.degree + (1 if homogeneous else 0)
    eta = max(eta,1)
    bmax, qmax = norm(b), norm(q)
    best, stale = np.inf, 0
    candidate, quality = None,np.inf
    for k in range(max_iter+1):
        if k>0 and perf_counter()-t0 > seconds:
            log("IPM time budget", level=2)
            break
        Px, Ax, ATz = P@x, A@x, sys.Atr@z
        rp = Ax+s-b*tau
        rd = Px+ATz+q*tau
        qp = float(q@x)
        bz = float(b@z)
        xx = float(x@Px)
        rg = qp+bz+xx/tau+kap
        sz = float(s@z)
        mu = (sz+tau*kap)/eta if homogeneous else sz/eta
        pr_norm = norm(rp) / max(tau,norm(s),norm(Ax),tau*bmax)
        dr_norm = norm(rd) / max(tau,norm(ATz),norm(Px),tau*qmax)
        obj_max = max(tau*tau,abs(.5*xx+qp*tau),abs(.5*xx+bz*tau))
        gap = abs(xx+(qp+bz)*tau) / obj_max
        log(f"{k:3d}  mu={mu:.2g}  r={pr_norm:.2g},{dr_norm:.2g}  gap={gap:.2g}"
            f"  tau={tau:.3g} k/t={kap/tau:.3g}  p={(.5*xx/tau+qp)/tau/c:.10g}", level=2)
        if max(pr_norm,dr_norm,gap) < 4e-4 or (k>=3 and max(pr_norm,dr_norm) < 1e-5):
            x0, s0, z0 = (D0/tau)*x, (s/tau)/E0, (E0/(c*tau))*z
            if max(pr_norm,dr_norm,gap) < quality:
                quality = max(pr_norm,dr_norm,gap)
                candidate = x0,s0,z0
            result = p.verify(x0,s0,z0,report=DEBUG>=3)
            if result:
                return result, (x0,s0,z0)
        if homogeneous and k>=2 and (kap > 12*tau or (tau<1e-5 and kap>tau)):
            z0 = E0*z
            x0 = D0*x
            cert = None
            # Search both limiting rays; a problem can admit both certificates.
            if bz < 0:
                cert = p.certificate_p(z0)
            if not cert and qp < 0:
                cert = p.certificate_d(x0,s/E0)
            if cert:
                return cert, candidate
        merit = max(pr_norm,dr_norm,gap)
        if not np.isfinite(merit+mu) or mu < 0 or tau < 1e-100 or kap < 0:
            break
        if merit < best*.8:
            best, stale = merit, 0
        elif kap/tau < .2 or not homogeneous:
            stale += 1
        if stale>=15 or k==max_iter or mu < 1e-23:
            break
        try:
            if not sys.update(s,z,mu,mode):
                log("IPM scaling failed", level=2)
                break
        except (linalg.LinAlgError, RuntimeError, ValueError, FloatingPointError) as err:
            log("Newton factorization:", err, level=2)
            break
        if homogeneous:
            wx,wz = sys.solve(-q,b)
            xt = x/tau
            diff = wx-xt
            g = q+2*(Px/tau)
            den = kap/tau+float(diff@(P@diff))+float(wz@sys.hprod(wz))
            if not np.isfinite(den) or den<=0:
                den = xx/(tau*tau)+kap/tau-float(g@wx+b@wz)
                if not den > 0:
                    break
        def direction(v, smu, sc, rhs_scale, curvature=0.):
            dx,dz = sys.solve(-rhs_scale*rd, v-rhs_scale*rp)
            if homogeneous:
                r = (smu-sc)/tau
                dt = (float(g@dx+b@dz)+rhs_scale*rg-kap+r+curvature)/den
                dk = -kap + r - (kap/tau)*dt
                dx += dt*wx
                dz += dt*wz
            else:
                dt=dk=0.
            ds = -rhs_scale*rp-A@dx+b*dt
            return dx,ds,dz,dt,dk

        def allowable(direc):
            _,ds,dz,dt,dk = direc
            bound = min(1.,-tau/dt if dt<0 else 1.,-kap/dk if dk<0 else 1.)
            return steps(sys,s,z,ds,dz,bound)

        aff = direction(s,0.,0.,1.)
        ap = allowable(aff)
        sig = min(.95, max(0.,(1-ap)**3))
        if not homogeneous:
            sig = max(sig, .0001)
        if p.has_exp:
            sig = max(sig, .001 if mode < 2 else .025)
        dxa,dsa,dza,dta,dka = aff
        weight = min(1., 2.5*ap)
        v = sys.correction(s,z,dsa,dza,sig*mu,weight,exp_weight)
        curv = 0.
        if homogeneous and P.nnz:
            pv = dxa-xt*dta
            curv = weight*float(pv@(P@pv))/tau
        di = direction(v,sig*mu,weight*dta*dka,1-sig,curv)
        alpha = allowable(di)*delta
        if alpha < .12 or not np.isfinite(alpha):
            # A large affine correction can spoil a direction far from the central path.
            sig1 = max(.13,min(.7,sig))
            vv = sys.correction(s,z,dsa,dza,sig1*mu,0.,0.)
            di1=direction(vv,sig1*mu,0.,1-sig1)
            aa=allowable(di1)*delta
            if aa*(1-sig1)>1.15*alpha*(1-sig) or not np.isfinite(alpha):
                di,alpha=di1,aa
            if ap*(1.-sig)*.72 > alpha:
                di,alpha=aff,ap*.84
        if not alpha > 2e-8:
            log(f"step too small ({alpha:g})", level=2)
            break
        dx,ds,dz,dt,dk = di
        x += alpha*dx
        s += alpha*ds
        z += alpha*dz
        tau += alpha*dt
        kap += alpha*dk
        log(f"     aff={ap:.3f} step={alpha:.3f} centering={sig:.2g}", level=3)
    if candidate is not None:
        result = p.verify(*candidate,report=DEBUG>=2,tol=9.8e-9)
        if result:
            return result,candidate
    if homogeneous:
        cert = p.certificate_p(E0*z) or p.certificate_d(D0*x,s/E0)
        if cert:
            return cert,candidate
    return None,candidate
