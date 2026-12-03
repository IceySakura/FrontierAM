"""Anisotropic kernel quadrature with analytically integrated kernels."""
from functools import lru_cache
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import erf, roots_hermitenorm

from regression import legendre_basis, poly_powers
from design import gauss, tensor


@lru_cache(maxsize=2)
def normal_rule(order):
    z,w=roots_hermitenorm(order)
    return z,w/np.sqrt(2*np.pi)


def rotated_cov(x, z, lens, metric, diag):
    c = np.linalg.cholesky(metric) / lens[:,None]
    a, b = (x-.5)@c, (z-.5)@c
    aa=np.sum(a*a,axis=1)
    bb=np.sum(b*b,axis=1)
    r=aa[:,None]+bb[None,:]-2*(a@b.T)
    a0=np.exp(-.5*np.maximum(0,r))
    if not diag:
        return a0
    q,w=tensor([gauss(21)]*x.shape[1])
    t=(q-.5)@c
    qq=np.sum(t*t,axis=1)
    out=np.empty(len(x))
    for j in range(0,len(x),192):
        zz=aa[j:j+192,None]+qq[None,:]-2*(a[j:j+192]@t.T)
        out[j:j+192]=np.exp(-.5*np.maximum(0,zz))@w
    return a0,out


def cov(x, z, lens, form, dirs, diag=False, metric=None):
    """Separable Gaussian and Matern terms and an optional ridge kernel."""
    n,d=x.shape
    use_dir=form in (2,3,5) and len(dirs)
    use_mat=form==3
    if form==4:
        return rotated_cov(x,z,lens,metric,diag)
    allprod=np.ones((len(x),len(z)))
    prod=np.ones_like(allprod)
    ma=np.ones(n)
    mb=np.ones(n)
    one=np.zeros_like(allprod)
    two=np.zeros_like(allprod)
    pm=np.ones(n)
    ak=np.zeros(n)
    ab=np.zeros(n)
    for j in range(d):
        s=lens[j]
        un=np.abs(x[:,j,None]-z[:,j])
        t=un/s
        w=np.exp(-.5*t*t)
        if diag:
            h=x[:,j]
            m=(erf((1-h)/(np.sqrt(2)*s))+erf(h/(np.sqrt(2)*s)))*(s*np.sqrt(np.pi/2))
            mu=2*(s*np.sqrt(np.pi/2)*erf(1/(np.sqrt(2)*s))-s*s*(-np.expm1(-.5/s**2)))
            pm*=m
        if form==5:
            pass
        elif not use_mat:
            allprod*=w
        else:
            tt=t*np.sqrt(3)
            allprod*=(1+tt)*np.exp(-tt)
            if diag:
                b=s/np.sqrt(3)
                f=lambda x: b*(2-(2+x/b)*np.exp(-x/b))
                ma*=f(h)+f(1-h)
        if form != 0:
            if diag:
                w -= (m[:,None]+m[None,:]-mu)
            else:
                # Centering does not change the Gaussian lengthscale: the same
                # input means must be used in the cross covariance.
                h=x[:,j]
                k=z[:,j]
                mult=s*np.sqrt(np.pi/2)
                df=np.sqrt(2)*s
                m=(erf((1-h)/df)+erf(h/df))*mult
                m2=(erf((1-k)/df)+erf(k/df))*mult
                mu=2*(mult*erf(1/df)-s*s*(-np.expm1(-.5/s**2)))
                w -= (m[:,None]+m2[None,:]-mu)
            two += one*w
            one += w
            prod *= (1+1.9*w)
    if form == 0:
        ans=allprod
        if diag:
            means=pm
    elif form == 1:
        ans=.63*allprod+one*(1.15/d)+two*(1.1/max(d*(d-1)/2,1))
        if diag:
            means=.63*pm
    else:
        if form==5:
            rr=rotated_cov(x,z,lens,metric,diag)
            if diag:
                allprod,pm=rr
            else:
                allprod=rr
        ans=(.48*allprod+(.26/d)*one+(.75/max(d*(d-1)/2,1))*two
             +(.20/d)*(prod-1))
        if diag:
            means=.48*(ma if use_mat else pm)
    if use_dir:
        rule, weight=normal_rule(110)
        for a in dirs:
            t=(x-.5)@a
            v=(z-.5)@a
            l0=np.clip(.76*np.mean(lens[abs(a)>.15*np.max(abs(a))]),.07,.70)
            lx=t[:,None]-v[None,:]
            ans+=(1.20/len(dirs))*np.exp(-.5*(lx/l0)**2)
            if diag:
                omega=rule/l0
                k=weight*np.prod(np.sinc(omega[:,None]*a[None,:]/(2*np.pi)),axis=1)
                means+=(1.20/len(dirs))*(np.cos(t[:,None]*omega)@k)
    if diag:
        return ans,means
    return ans


def krige(x, y, main, rng, importance, directions, baseline, base_error, aux=None,
          debug=None, gradient=None, deadline=float('inf')):
    """Select kernel complexity by held-out prediction, then integrate its posterior mean."""
    d=x.shape[1]
    mi=np.flatnonzero(main)
    if len(mi)<430 or not np.isfinite(base_error) or base_error<=1e-12:
        return baseline
    order=rng.permutation(mi)
    nv=int(min(260,len(mi)*.22))
    va=order[:nv]
    tr=np.r_[order[nv:nv+650], np.flatnonzero(~main)[::max(2,int(np.sum(~main)/100))]]
    tx,zx=x[tr],x[va]
    mean0=float(np.mean(y[mi]))
    scale=max(1e-15,float(np.std(y[mi])))
    fy=(y-mean0)/scale
    base_error=base_error/scale
    dirs=np.asarray(directions).reshape(-1,d)[:5]
    imp=np.sqrt(np.maximum(importance,1e-20)/max(np.max(importance),1e-20))
    adj=np.clip((imp+.12)**(-.62),.78,2.90)
    factors=[.105,.18,.285,.45] if d<=3 else [.12,.21,.34,.53]
    power=poly_powers(d,2,2,3)
    polys=legendre_basis(x,power)
    polyweight=.070*(.46**(power.sum(axis=1)-1))
    wt=1.+.9*(~main)
    _, gr, ct = np.unique(np.floor(x*2048).astype(np.int32),axis=0,
                          return_inverse=True,return_counts=True)
    wt=wt*ct[gr]**.60
    xp=polys[tr]
    zp=polys[va]
    yy=fy[tr]
    ones=np.ones(len(tr))
    resp=np.column_stack([ones,yy])
    base_c=(xp*polyweight)@xp.T
    base_p=(zp*polyweight)@xp.T
    results=[]
    metric=None
    if gradient is not None and d==3:
        gg=gradient/np.maximum(.17*np.max(importance),importance)
        gram=gg.T@gg/len(gg)
        metric=.42*np.eye(d)+.58*gram
    for f in factors:
        if time.monotonic()+2.7>deadline:
            return baseline
        ell=f*adj
        for form in ((0,1,2,3,4,5) if metric is not None else (0,1,2,3)):
            if form==2 and not len(dirs):
                continue
            C=cov(tx,tx,ell,form,dirs,metric=metric)+base_c
            P=cov(zx,tx,ell,form,dirs,metric=metric)+base_p
            for nug in (4e-8,9e-6,.00065,.015):
                try:
                    H=C.copy()
                    H.flat[::len(H)+1] += nug*wt[tr]
                    L=cho_factor(H,lower=True,overwrite_a=True,check_finite=False)
                    i0,iy=cho_solve(L,resp,check_finite=False).T
                    center=np.sum(iy)/np.sum(i0)
                    alpha=iy-center*i0
                    pred=center+P@alpha
                    e2=np.mean((fy[va]-pred)**2)
                    if np.isfinite(e2):
                        results.append((float(np.sqrt(e2)),f,form,nug))
                except np.linalg.LinAlgError:
                    continue
    if not results:
        return baseline
    results.sort()
    err=results[0][0]
    if debug is not None:
        debug["kernel_cv"]=(round(err,7),tuple(results[0][1:]),round(base_error,7))
    if err > max(1.16*base_error,1e-13):
        return baseline
    n=len(x)
    wts=wt
    rhs=np.column_stack([np.ones(n),fy])
    pc=(polys*polyweight)@polys.T
    output=[]
    errw=[]
    for vv,f,form,nug in results[:2]:
        if time.monotonic()+2.0>deadline:
            break
        if vv>1.14*err:
            break
        C,mu=cov(x,x,f*adj,form,dirs,diag=True,metric=metric)
        C += pc
        # The main design remains the anchor when probes are nonuniform.
        # A small variance-optimal adjustment uses the modeled covariance.
        C.flat[::n+1] += nug*wts
        try:
            L=cho_factor(C,lower=True,check_finite=False,overwrite_a=True)
            i0,iy=cho_solve(L,rhs,check_finite=False).T
        except np.linalg.LinAlgError:
            continue
        a0=np.sum(iy)/np.sum(i0)
        alpha=iy-a0*i0
        result=a0+mu@alpha
        residual=nug*wts[mi]*alpha[mi]
        result+=np.mean(residual)*(.25 if d==2 else .55)
        if np.isfinite(result) and abs(result)<.35+7*base_error:
            output.append(mean0+scale*result)
            errw.append(vv)
    if not output:
        return baseline
    raw=float(np.mean(output))
    trust=np.clip((1.18-err/max(base_error,1e-14))/.48,.035,.97)
    if debug is not None:
        debug["kernel_result"]=(raw,float(trust),baseline)
    return float(trust*raw+(1-trust)*baseline)
