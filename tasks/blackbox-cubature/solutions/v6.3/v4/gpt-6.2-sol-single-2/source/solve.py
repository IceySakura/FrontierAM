"""Black-box cubature on a unit hypercube."""

import math
import sys
import json
import time

import numpy as np

from design import Queries, BudgetError, lattice, interlaced, dyadic, axis_stratified
from interfaces import coarse_scan, discover
from adaptive import gauss2, gauss3, hp2, hp3, CorrectedQueries
from profile import slice2, anchored2, derivative_control, projected2, traced_tensor2
from structure import differential, candidates, joint_directions, precise_hessians
from regression import integration_model
from kernel import krige
from gates import axis_gate_models
from anchored import anchored_controls


def residual_solver(q, planes, diff=None, opt="", debug=None, scale=None):
    if diff is None:
        diff = differential(q)
    g,h,_,_ = diff
    imp = (g**2).mean(axis=0)**.5
    known = [p.normal for p in planes if p.strength]
    dirs,u,s = candidates(g,h,known)
    d = q.d
    gates=[]
    if "gate" in opt and q.left>=780:
        gates=axis_gate_models(q,planes,scale or max(1e-10,np.std(q.data()[1])),
                               max(0,min(400 if d<=3 else 230,q.left-960)))
    pc=[]
    if "der" in opt and len(h)>=3 and q.left>=970:
        rank=int(np.sum(s>max(s[0],1e-20)*8e-6))
        if 0<rank<=min(d,4) and rank<=len(h):
            w=u[:rank].T
            a0,err=joint_directions(w.T@h@w)
            if a0 is not None and err<.005:
                hr=precise_hessians(q,w,count=max(6,rank+1))
                dd,err2=joint_directions(hr)
                if dd is not None and err2<.006:
                    ad=(w@dd).T
                    ad[abs(ad)<3e-6]=0.
                    pcap=min(900 if rank<=2 else 755,max(0,q.left-(670 if rank<=2 else 736)))
                    pc=derivative_control(q,ad,g,planes,pcap)
                    dirs=np.vstack([ad,dirs])
                    if debug is not None:
                        debug.update(ridge_fit=(err,err2,np.round(ad,5),len(pc)))
    ac=[]
    if "anc" in opt and d>=3 and len(pc)==0 and q.left>=1130:
        ac=anchored_controls(q,g,h,planes,min(460,q.left-830),max(1e-10,scale or 1.))
    aux = q.used
    qw=None
    stratum=axis_stratified(q,planes,imp) if "strat" in opt else None
    if stratum is not None:
        main,qw=stratum
    elif "hyb" in opt and q.left>419:
        m=q.left
        n=1<<(m.bit_length()-1)
        rng=q.design_rng
        seed1,seed2=rng.integers(2**32,size=2)
        if n==m:
            n=n//2
        first=(interlaced(d,n,seed1) if d>=8 and not any(p.jump for p in planes) else dyadic(d,n,seed1))
        if m-n>=80 and not any(p.jump and p.variation>.03 for p in planes):
            second=lattice(q,m-n,imp,rng=rng)
            second=second[:,np.argsort(-imp)]
        else:
            second=dyadic(d,m-n,seed2)
        main=np.vstack([first,second])
        main[:,np.argsort(-imp)] = main.copy()
        q0=n**.43
        q1=(m-n)**.43
        qw=np.r_[np.full(n,q0),np.full(m-n,q1)]
        qw/=qw.sum()
    elif opt in {"lattice","lkernel"}:
        main = lattice(q,q.left,imp)
    else:
        main = interlaced(q.d,q.left,q.seed()) if opt in {"inter","ikernel"} else q.sobol(q.left)
        main[:,np.argsort(-imp)] = main.copy()
    ys = q(main)
    q.provisional=float(np.mean(ys,dtype=np.longdouble))
    xx, yy = q.data()
    fixed = [p for p in planes if p.jump]
    mc = np.arange(len(yy)) >= aux
    yc = yy-sum(p.control(xx) for p in fixed+gates)
    exact = sum(p.mean for p in fixed+gates)
    profiles=[]
    if pc:
        v=yc-sum(p.control(xx) for p in pc)
        ratio=np.std(v[mc])/max(np.std(yc[mc]),1e-20)
        if debug is not None:
            debug["ridge_remaining"]=ratio
        if ratio<.72:
            yc=v
            exact+=sum(p.mean for p in pc)
            if ratio<.10:
                profiles=[(p.a,p.prof.bounds) for p in pc]
    if ac:
        m=sum(p.control(xx) for p in ac)
        y0=yc[mc]-np.mean(yc[mc])
        m0=m[mc]-np.mean(m[mc])
        a=np.clip((m0@y0)/max(m0@m0,1e-25),0.,1.2)
        ratio=np.std(y0-a*m0)/max(np.std(y0),1e-20)
        if ratio<.75:
            yc=yc-a*m
            exact+=a*sum(p.mean for p in ac)
        if debug is not None:
            debug["anchored_remaining"]=(ratio,a,len(ac))
    if debug is not None:
        debug.update(used_aux=aux, qmc=np.mean(ys), after_jumps=np.mean(yc[mc])+exact,
                     gates=[(g.a,g.t,g.mean) for g in gates])
    if qw is not None and len(qw)!=np.sum(mc):
        qw=None
    raw=float(np.mean(yc[mc]) if qw is None else qw@yc[mc])
    q.provisional=raw+exact
    if np.ptp(ys)==0 and np.ptp(yy)==0:
        return float(ys[0])
    value, sigma, model = integration_model(xx,yc,mc,q.rng,planes,g,h,dirs,u,s,debug=debug,
                                             spectral="spec" in opt,qweights=qw,
                                             derivatives=q.grad_data if "slope" in opt else None,
                                             known_profiles=profiles,local="local" in opt)
    if profiles and math.isfinite(value):
        sd=float(np.std(yc[mc]))
        if sd>0:
            ratio=sigma/sd
            trust=np.clip((1.-ratio**2)*.76,.10,.80)
            value=raw+trust*(value-raw)
    if math.isfinite(value+exact):
        q.provisional=value+exact
    if "kernel" in opt and model is not None and time.monotonic()+3.0<q.deadline:
        value = krige(xx,yc,mc,q.rng,imp,model[1],value,sigma,debug=debug,
                      gradient=g if "rot" in opt and imp.max()>1e-12 else None,
                      deadline=q.deadline)
    return value+exact


def solve(q, opt="", debug=None):
    d = q.d
    if q.budget < 256:
        return float(np.mean(q(q.sobol(q.left))))
    cs, scale, pp, vv = coarse_scan(q)
    automatic=opt=="auto"
    if d == 2:
        planes = discover(q, min(780,q.budget//2-q.used), cs,scale,scan=(pp,vv))
        if debug is not None:
            debug.update(planes=planes, used_scan=q.used)
        if automatic:
            untraced=[]
            for where,axis,amp in q.crossings:
                nearby=any(p.jump and abs(p.cut(where)) <
                           max(6e-5, .00065*abs(p.normal[axis])) for p in planes)
                if not nearby and amp>scale*.065:
                    untraced.append(amp)
            if debug is not None:
                debug["untraced_jumps"]=untraced
            if q.left>=720 and len(untraced)>=2 and (
                    len(planes)==0 or np.hypot.reduce(untraced)>.55*scale):
                return residual_solver(q,planes,opt="lattice",debug=debug,scale=scale)
        if opt=="trace2":
            ans=traced_tensor2(q,planes,scale,debug)
            if ans is not None:
                return ans
        if automatic and all(not p.jump or p.variation<.002 for p in planes):
            jumps=[p for p in planes if p.jump]
            bends=[p for p in planes if not p.jump]
            if len(bends)>=2 or (not jumps and any(np.count_nonzero(p.normal)==1 for p in bends)):
                qq=CorrectedQueries(q,jumps) if jumps else q
                dom=max(bends,key=lambda t:t.strength)
                tilt=np.min(abs(dom.normal))/np.max(abs(dom.normal))
                if tilt>.46 or jumps:
                    ans=traced_tensor2(qq,bends,scale,debug)
                else:
                    ans=projected2(qq,bends,scale,debug)
                if ans is not None and math.isfinite(ans):
                    return ans+sum(p.mean for p in jumps)
        if opt=="project2" and not any(p.jump for p in planes):
            ans=projected2(q,planes,scale,debug)
            if ans is not None:
                return ans
        if opt == "slice":
            ans = slice2(q,planes,tangent=11)
            if ans is not None:
                return ans[0]
        if opt == "anchored":
            ans = anchored2(q,planes)
            if ans is not None:
                return ans
        if opt == "hp":
            ans = hp2(q,planes,scale)
            if ans is not None:
                return ans[0]
        elif opt not in {"sobol","lattice"}:
            ans = gauss2(q,planes)
            if ans is not None:
                return ans
        return residual_solver(q,planes,opt=opt,debug=debug)
    planes = discover(q, min((650 if d==3 else 475),q.budget//2-q.used),cs,scale,scan=(pp,vv))
    if debug is not None:
        debug.update(planes=planes, used_scan=q.used)
    if automatic:
        opt="dergatespecslopestratlocal"
        if d==3:
            if len(planes)>=2 and all(p.jump and p.variation<.004 for p in planes):
                residual=vv-sum(p.control(pp) for p in planes)
                variation=max(np.std(residual),scale*.01)
                roughness=np.max(abs(np.diff(residual,n=4,axis=-1)))/variation
                if debug is not None:
                    debug["roughness"]=roughness
                if roughness<.12:
                    opt="gauss3"
            if opt!="gauss3":
                opt+="kernelrot"
    if d==3 and opt=="hp":
        ans = hp3(q,planes,scale)
        if ans is not None:
            return ans[0]
    if d==3 and opt=="gauss3":
        diff=differential(q,count=8,second=5)
        gg=axis_gate_models(q,planes,scale,max(0,min(360,q.left-970)))
        ans=gauss3(q,planes,(diff[0]**2).mean(axis=0)**.5,gg)
        if ans is not None:
            return ans
        return residual_solver(q,planes,diff=diff,opt="derspecslope",debug=debug,scale=scale)
    return residual_solver(q,planes,opt=opt,debug=debug,scale=scale)


class ProtocolError(Exception):
    pass


def oracle(points):
    if not np.all(np.isfinite(points)):
        raise ValueError("Non-finite coordinates")
    sys.stdout.write(json.dumps({"type":"query","points":points.tolist()},allow_nan=False,
                                separators=(",",":"))+"\n")
    sys.stdout.flush()
    msg = sys.stdin.readline()
    if not msg:
        raise ProtocolError("Unexpected end of input")
    data = json.loads(msg)
    if data.get("type") != "values" or len(data["values"]) != len(points):
        raise ProtocolError("Incorrect values reply")
    return data["values"]


def main():
    init = json.loads(sys.stdin.readline())
    d,b = int(init["dimension"]),int(init["budget"])
    q = Queries(oracle,d,b,int(init["seed"]) % 2**64)
    try:
        estimate = solve(q,opt="auto")
        if not math.isfinite(estimate):
            raise FloatingPointError
    except Exception:
        # All paid evaluations remain usable even if optional model fitting fails.
        if q.provisional is not None and math.isfinite(q.provisional):
            estimate=q.provisional
        elif q.left:
            fallback = q(q.sobol(q.left))
            if len(fallback)>=128:
                estimate = finite_mean(fallback)
            else:
                z,f = q.data()
                estimate = finite_mean(f)
        else:
            z,f = q.data()
            estimate = finite_mean(f)
    print(json.dumps({"type":"result","estimate":float(estimate)},allow_nan=False,
                     separators=(",",":")),flush=True)


def finite_mean(f):
    v=np.asarray(f)
    v=v[np.isfinite(v)]
    return float(np.mean(v,dtype=np.longdouble)) if len(v) else 0.


if __name__ == "__main__":
    main()
