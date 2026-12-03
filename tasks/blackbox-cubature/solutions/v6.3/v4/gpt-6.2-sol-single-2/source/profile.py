"""Piecewise polynomials on lines and cross-sections."""
import heapq
import itertools
import math
from functools import lru_cache

import numpy as np
from scipy.fft import dst

from design import BudgetError, fejer, gauss, subsets, halfspace_volume


class Panel:
    def __init__(self, f, a, b, n=7, prev=None):
        self.a, self.b, self.n = a,b,n
        x,w = fejer(n)
        self.pts = a+(b-a)*x
        yy = f(self.pts)
        self.y = np.asarray(yy)
        self.value = np.dot(w, yy)*(b-a)
        si = np.sin(np.pi*np.arange(1,n+1)/(n+1))
        self.coef = (dst(self.y*si,type=1)/(n+1))*((-1.)**np.arange(n))
        en = np.linalg.norm(self.coef[1:])
        tail = np.linalg.norm(self.coef[-3:])
        self.rel = tail/max(en,1e-50)
        hi = abs(self.value-np.dot(fejer((n-1)//2)[1],yy[1::2])*(b-a))
        self.err = max(hi*.60,tail*(b-a)/max(n,3)*.8)
        self.rate = self.err/max(prev.err,1e-50) if prev else 0.

    def __call__(self,t):
        z = 2*(t-self.a)/(self.b-self.a)-1
        b0 = np.zeros_like(z)
        b1 = b0.copy()
        for a in self.coef[::-1]:
            b1,b0 = b0,a+2*z*b0-b1
        return b0


class Profile:
    def __init__(self, cells):
        self.cells = sorted(cells,key=lambda z:z.a)
        self.bounds = np.array([c.a for c in self.cells]+[self.cells[-1].b])
        self.value = math.fsum(p.value for p in self.cells)
        self.error = math.fsum(p.err for p in self.cells)

    def __call__(self,t):
        form = np.asarray(t).shape
        t = np.clip(np.asarray(t).ravel(),self.bounds[0],self.bounds[-1])
        idx = np.searchsorted(self.bounds[1:-1],t)
        y = np.zeros(len(t))
        for i in np.unique(idx):
            ix = idx==i
            y[ix] = self.cells[i](t[ix])
        return y.reshape(form)

    def projection_mean(self, a):
        a = np.abs(a)
        a = a[a>=a.max()*1e-6]
        a = a/a.sum()
        d = len(a)
        if d==1:
            return self.value
        knots = np.asarray(subsets(d)@np.asarray(a,np.longdouble),dtype=np.longdouble)
        signs = 1-2*(subsets(d).sum(axis=1).astype(np.int64)%2)
        a = a.astype(np.longdouble)
        normalizer = math.factorial(d-1)*np.prod(a)
        val = np.longdouble(0)
        total = np.longdouble(0)
        for i,p in enumerate(self.cells):
            t = np.r_[p.a,knots[(knots>p.a)&(knots<p.b)],p.b]
            # Add the midpoint for stable reflection of the density.
            if p.a<.5<p.b:
                t=np.r_[t,.5]
            t = np.unique(t)
            lo,hi=t[:-1],t[1:]
            keep=hi-lo>1e-14
            lo,hi=lo[keep],hi[keep]
            x,w=gauss((p.n+d+1)//2)
            z=lo[:,None]+(hi-lo)[:,None]*x
            u=np.minimum(z,1-z)
            den=(np.maximum(u[:,:,None]-knots,0)**(d-1))@signs/normalizer
            weight=np.asarray((hi-lo)[:,None]*w*den)
            val+=np.sum(weight*p(np.asarray(z,float)))
            total+=np.sum(weight)
        if abs(total-1)>1e-5 or not np.isfinite(val):
            return None
        return float(val/total)

    def integrate(self):
        from numpy.polynomial.chebyshev import chebint,chebval

        class IntegratedPanel:
            def __init__(self,p,shift):
                n=p.n
                self.a,self.b,self.n=p.a,p.b,n+1
                c=np.zeros(n)
                for j in range(n):
                    c[j::-2] += 2*p.coef[j]
                c[0]*=.5
                self.co=chebint(c,lbnd=-1.,scl=(self.b-self.a)/2)
                self.co[0]+=shift
                self.value=(self.b-self.a)*float(
                    np.dot(fejer(self.n+1)[1],self( self.a+(self.b-self.a)*fejer(self.n+1)[0])))
                self.err=p.err

            def __call__(self,t):
                z=2*(t-self.a)/(self.b-self.a)-1
                return chebval(z,self.co)

        cells=[]
        acc=0.
        for p in self.cells:
            panel=IntegratedPanel(p,acc)
            acc=panel(panel.b)
            cells.append(panel)
        return Profile(cells)


def profile_fit(q, fun, knots, cap, unit=1, tol=1e-10, weights=None, min_n=7):
    knots = sorted(set(float(a) for a in knots))
    knots = [t for i,t in enumerate(knots) if i==0 or t-knots[i-1]>1e-11]
    if len(knots)<2:
        return None
    if (len(knots)-1)*min_n*unit>min(cap,q.left):
        min_n = 3
    if (len(knots)-1)*min_n*unit>min(cap,q.left):
        return None
    start=q.used
    cache={}
    def evaluate(z):
        v = np.empty(len(z))
        keep = [i for i,t in enumerate(z) if t not in cache]
        if keep:
            val=fun(z[keep])
            for i,t in enumerate(keep):
                cache[z[t]]=val[i]
        for i,t in enumerate(z):
            v[i]=cache[t]
        return v
    priority=[]
    ids=itertools.count()
    def push(p):
        imp = 1 if weights is None else weights((p.b+p.a)*.5)
        heapq.heappush(priority,(-p.err*imp,next(ids),p))
    for a,b in zip(knots[:-1],knots[1:]):
        push(Panel(evaluate,a,b,min_n))
    done=[]
    while priority:
        pe,_,p=heapq.heappop(priority)
        if -pe<tol or p.b-p.a < 1e-11:
            done.append(p)
            break
        left=min(q.left,cap-q.used+start)
        new=[]
        if (p.n<=3 or (p.n<=31 and p.rel<(.44 if p.n==7 else .20))
            or (p.n<=15 and p.rate<.20)) and left>=(p.n+1)*unit:
            new=[Panel(evaluate,p.a,p.b,2*p.n+1,prev=p)]
        elif left>=14*unit:
            mid=(p.a+p.b)*.5
            new=[Panel(evaluate,p.a,mid,7),Panel(evaluate,mid,p.b,7)]
        elif left>=6*unit and p.n>=7 and p.rel>.24:
            mid=(p.a+p.b)*.5
            new=[Panel(evaluate,p.a,mid,3),Panel(evaluate,mid,p.b,3)]
        if new:
            for c in new:
                push(c)
        else:
            done.append(p)
    return Profile(done+[p for _,_,p in priority])


def projected_points(a, t):
    v = np.sign(a)
    return .5+(np.asarray(t)[:,None]-.5)*v


def projection_rule(a, cuts, degree):
    """Integrate a piecewise polynomial against a projected box density."""
    w=np.abs(np.asarray(a,np.longdouble))
    w=w[w>max(w)*1e-6]
    w=w/np.sum(w)
    d=len(w)
    s=subsets(d)
    bins=s@w
    t=np.unique(np.clip(np.r_[cuts,bins,.5],0,1))
    lo,hi=t[:-1],t[1:]
    keep=hi-lo>1e-13
    lo,hi=lo[keep],hi[keep]
    x,v=gauss((degree+d+2)//2)
    xx=lo[:,None]+(hi-lo)[:,None]*x
    coeff=np.ones_like(xx)
    if d>1:
        xx0=np.minimum(xx,1-xx)
        ss=1-2*(s.sum(axis=1).astype(int)%2)
        coeff=((np.maximum(xx0[:,:,None]-bins[None,None,:],0)**(d-1))@ss)/(math.factorial(d-1)*np.prod(w))
    ww=np.asarray((hi-lo)[:,None]*v*coeff,float).ravel()
    wsum=np.sum(ww)
    if abs(wsum-1.)>5e-6 or np.min(ww)<-1e-7:
        return None
    return np.asarray(xx,float).ravel(),ww/wsum


def slice2(q, planes, cap=None, tangent=13):
    # Cross-section rule in the dominant verified direction.
    if not planes:
        return None
    score = np.array([p.strength*(min(1.,.33 if not p.jump else 2.)) for p in planes])
    p=planes[np.argmax(score)]
    normal=p.normal.copy()
    outer=int(np.argmax(abs(normal)))
    inner=1-outer
    n0=abs(normal[outer])
    signs=np.where(normal<0,-1.,1.)
    r=abs(normal[inner])/n0
    r=0. if r<1e-7 else r
    tmax=1+r
    lines=[(0.,0.), (0.,1.)]
    if r:
        lines.extend([(1/r,0.),(1/r,-1/r)])
    knots=[0.,tmax]
    for b in planes:
        n=b.normal*signs
        b0=b.offset+(n[outer]+n[inner])*.5
        c=n[inner]-r*n[outer]
        if abs(c)<2e-6*np.linalg.norm(n):
            if abs(n[outer])>0:
                t=b0/n[outer]
                if 0<t<tmax:
                    knots.append(t)
        else:
            lines.append((-n[outer]/c,b0/c))
    for (a,b),(c,d) in itertools.combinations(lines,2):
        if a!=c:
            s=(d-b)/(a-c)
            if 0<s<tmax:
                u=a*s+b
                if -.0000001<u<1.0000001 and -.0000001<s-r*u<1.0000001:
                    knots.append(s)
    knots=sorted(set(knots))
    knots=[t for j,t in enumerate(knots) if j==0 or t-knots[j-1]>1e-6]
    def cross(t):
        if r:
            lo=np.maximum(0.,(t-1)/r)
            hi=np.minimum(1.,t/r)
        else:
            lo,hi=np.zeros_like(t),np.ones_like(t)
        bounds=np.stack([lo,hi]+[np.clip(a*t+b,lo,hi) for a,b in lines[(4 if r else 2):]],axis=1)
        bounds.sort(axis=1)
        u,w=gauss(tangent)
        out=np.zeros(len(t))
        for j in range(bounds.shape[1]-1):
            width=bounds[:,j+1]-bounds[:,j]
            ii=np.flatnonzero(width>1e-11)
            if not len(ii):
                continue
            v=bounds[ii,j,None]+width[ii,None]*u
            zz=np.empty((len(ii),len(u),2))
            zz[:,:,inner]=v
            zz[:,:,outer]=t[ii,None]-r*v
            zz=.5+(zz-.5)*signs
            yy=q(zz)
            out[ii] += (yy@w)*width[ii]
        return out
    unit=tangent*max(1,len(lines)-(3 if r else 1))
    if cap is None:
        cap=q.left
    ans=profile_fit(q,cross,knots,cap,unit=unit,tol=4e-13)
    return None if ans is None else (ans.value,ans.error)


def anchored2(q, planes, cap=None):
    """Remove coordinate-only profiles, then apply a tensor rule to their residual."""
    center=np.array([.4321,.5317])
    base=q(center[None])[0]
    m=[]
    n=q.left if cap is None else min(cap,q.left)
    for a in range(2):
        knots=[0,1]
        for p in planes:
            if np.count_nonzero(p.normal)==1 and p.normal[a]:
                t=.5+p.offset/p.normal[a]
                if 0<t<1:
                    knots.append(t)
        def line(t):
            x=np.broadcast_to(center,(len(t),2)).copy()
            x[:,a]=t
            return q(x)-base
        pr=profile_fit(q,line,knots,min(int(n*.29),max(45,q.left-400)),tol=2e-12)
        if pr is None:
            return None
        m.append(pr)
    # Only take the residual where both coordinates are free.
    j=math.isqrt(q.left)
    x,w=gauss(j)
    z=np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1)
    vals=q(z)-base-m[0](z[...,0])-m[1](z[...,1])
    return float(base+sum(p.value for p in m)+w@vals@w)


def projected2(q, planes, scale, debug=None):
    """Integrate a rough trace and a smooth, pointwise-cancelled transverse residual."""
    if not planes or q.left < 550:
        return None
    priorities = [p.strength * (1. if p.jump else .21) for p in planes]
    p = planes[int(np.argmax(priorities))]
    normal = p.normal.copy()
    groups = [b for b in planes if abs(b.normal@normal)>.99997*np.linalg.norm(normal)*np.linalg.norm(b.normal)]
    if len(groups)<len(planes) and sum(b.strength for b in groups) < .73*sum(b.strength for b in planes):
        return None
    outer = int(np.argmax(abs(normal)))
    inner = 1-outer
    r=abs(normal[inner]/normal[outer])
    zmax=1+r
    v=np.sign(normal)
    reflections=np.where(normal<0,-1.,1.)
    fixed=[p for p in planes if p.jump and p.variation<.003]
    start=q.used
    available=q.left
    bias = sum(b.mean for b in fixed)
    def raw(x):
        return q(x)-sum(b.control(x) for b in fixed)
    def trace(s):
        return raw(.5+(s[:,None]/zmax-.5)*v)
    def lims(s):
        return (np.maximum(0.,(s-1)/r),np.minimum(1.,s/r)) if r>1e-10 else (np.zeros_like(s),np.ones_like(s))
    def trace_weighted(s):
        l,h=lims(s)
        return trace(s)*(h-l)
    breaks=[0.,zmax]
    if r>1e-10:
        breaks.extend([r,1.])
    retrace=breaks.copy()
    for b in planes:
        if any(b is bb for bb in groups):
            if any(b is bb for bb in fixed):
                continue
            tilt = b.normal@(v if r else np.eye(2)[outer]*v[outer])
            if abs(tilt)>1e-12:
                c= (b.offset/tilt+.5)*zmax
                if 0<c<zmax:
                    retrace.append(c)
    tracecap=min(900,int(available*(.50 if r>0 else .47)))
    prof = profile_fit(q,trace_weighted,retrace,tracecap,tol=scale*1e-11)
    if prof is None:
        return None
    # Intersections from other verified cuts are included only in the residual.
    nonparallel=[]
    for b in planes:
        if any(b is bb for bb in groups) or any(b is bb for bb in fixed):
            continue
        a=b.normal*reflections
        delta=a[inner]-r*a[outer]
        b0=b.offset+.5*np.sum(a)
        if abs(delta)>1e-15:
            nonparallel.append((-a[outer]/delta,b0/delta))
    limits=[(0.,0.),(0.,1.)]
    if r>1e-10:
        limits += [(1/r,0.),(1/r,-1/r)]
    for (a,b),(c,d) in itertools.combinations(limits+nonparallel,2):
        if a!=c:
            t=(d-b)/(a-c)
            if 0<t<zmax:
                u=a*t+b
                if 0<u<1 and 0<t-r*u<1:
                    breaks.append(t)
    breaks=sorted(set(breaks))
    charts=[]
    for lo,hi in zip(breaks[:-1],breaks[1:]):
        if hi-lo < 2e-8:
            continue
        s=(lo+hi)*.5
        l,h=lims(np.array([s]))
        fun=[(0.,0.),(0.,1.)] if r==0 else [
              (1/r,-1/r) if s>1 else (0.,0.), (1/r,0.) if s<r else (0.,1.)]
        fun.extend((a,b) for a,b in nonparallel if l[0]<a*s+b<h[0])
        fun=sorted(fun,key=lambda ab:ab[0]*s+ab[1])
        for f1,f2 in zip(fun[:-1],fun[1:]):
            thick=(f2[0]-f1[0])*s+f2[1]-f1[1]
            charts.append((lo,hi,f1,f2,thick))
    if not charts or len(charts)*20>q.left:
        return None
    mass=np.array([((b-a)*c)**.51 for a,b,_,_,c in charts])
    share=20+(q.left-20*len(charts))*mass/mass.sum()
    result=0.
    for kk,(lo,hi,fl,fh,thick) in enumerate(charts):
        slope=max(abs(fl[0]),abs(fh[0]))
        long=(hi-lo)*(1+min(slope,3)/2)
        nratio=np.clip((long/max(.02,thick))**.35,.61,1.6)
        m=share[kk]
        nx=max(3,math.isqrt(int(m*nratio)))
        ny=max(3,int(m/nx)-1)
        if nx*(ny+1)>q.left:
            nx=max(2,min(nx,q.left//(ny+1)))
            if nx*(ny+1)>q.left:
                return None
        u,wu=gauss(nx)
        w,ww=gauss(ny)
        s=lo+(hi-lo)*u
        l=fl[0]*s+fl[1]
        h=fh[0]*s+fh[1]
        yy=l[:,None]+(h-l)[:,None]*w
        cc=np.empty((nx,ny,2))
        cc[:,:,inner]=yy
        cc[:,:,outer]=s[:,None]-r*yy
        cc=.5+(cc-.5)*reflections
        val=(raw(cc)@ww)-trace(s)
        result+=(hi-lo)*(wu@((h-l)*val))
    if debug is not None:
        debug.update(trace_err=prof.error,trace_panels=len(prof.cells),trace_calls=q.used-start)
    return bias+prof.value+result


def traced_tensor2(q, planes, scale, debug=None):
    """Use a precisely integrated projected profile on an unwarped tensor rule."""
    if not planes or q.left<640 or any(p.jump for p in planes):
        return None
    p=max(planes,key=lambda t:t.strength)
    a=p.normal/np.sum(abs(p.normal))
    an=np.linalg.norm(a)
    compatible=[b for b in planes if abs(b.normal@a)>.99997*an*np.linalg.norm(b.normal)]
    if sum(b.strength for b in compatible)<.90*sum(b.strength for b in planes):
        return None
    cuts=[0.,1.]
    for b in compatible:
        s=np.sign(b.normal@a)
        u=.5+s*b.offset/np.sum(abs(b.normal))
        if 0<u<1:
            cuts.append(u)
    piv=np.abs(a)
    def weight(t):
        if piv.min()<1e-10:
            return 1.
        slope=np.clip(min(t,1-t)/piv.min(),0.,1.)
        return max(.08,slope)
    def trace(t):
        return q(projected_points(a,t))
    cap=min(750,int(q.left*.39))
    pr=profile_fit(q,trace,cuts,cap,tol=scale*1e-11,weights=weight)
    if pr is None:
        return None
    mu=pr.projection_mean(a)
    if mu is None:
        return None
    n=math.isqrt(q.left)
    if n<3:
        return None
    u,w=gauss(n)
    v,z=gauss(q.left//n)
    X=np.stack(np.meshgrid(u,v,indexing='ij'),axis=-1)
    r=q(X)-pr(.5+(X-.5)@a)
    est=float(mu+w@r@z)
    if debug is not None:
        debug.update(trace_err=pr.error,trace_panels=len(pr.cells),trace_nodes=n)
    return est


class ProjectionControl:
    def __init__(self, a, prof, mean, origin=0.):
        self.a=a/np.sum(abs(a))
        self.prof=prof
        self.mean=mean-origin
        self.origin=origin

    def control(self,x):
        t=.5+(x-.5)@self.a
        return self.prof(t)-self.origin


def derivative_control(q, dirs, grad, planes, limit):
    """For a nearly additive projection model, isolate each profile's derivative."""
    start=q.used
    rr,d=dirs.shape
    normal=dirs/np.sum(abs(dirs),axis=1)[:,None]
    dual=np.linalg.pinv(normal)
    if np.max(abs(dual))>20:
        return []
    importance=np.mean((grad@dual)**2,axis=0)**.23
    frac=(importance+.2*np.max(importance))
    frac=frac/max(1e-20,np.sum(frac))
    out=[]
    for j in range(rr):
        a=normal[j]
        v=dual[:,j]
        cap = min(int(frac[j]*limit)+int(.48*max(0,limit*sum(frac[:j])-(q.used-start))),q.left)
        if cap<22:
            continue
        def derivative(t):
            pts=projected_points(a,t)
            step=np.minimum(2.2e-5,.67*np.minimum(t,1-t)/np.max(abs(v)))
            ep=step[:,None]*v
            pm=np.stack([pts+ep,pts-ep])
            y=q(pm)
            for p in planes:
                if p.jump and p.variation<.3:
                    y-=p.control(pm)
            return (y[0]-y[1])/(2*step)
        # The observed plane positions are useful breakpoints even for a
        # continuous slope change in the derivative profile.
        cuts=[0.,1.]
        for p in planes:
            c=p.normal@a/(np.linalg.norm(p.normal)*np.linalg.norm(a))
            if abs(c)>.999999:
                t=.5+np.sign(c)*p.offset/np.sum(abs(p.normal))
                if 1e-7<t<1-1e-7:
                    cuts.append(t)
        def weight(t):
            return max(.0002,2*halfspace_volume(a,-abs(t-.5)))
        prof=profile_fit(q,derivative,cuts,cap,unit=2,tol=max(importance[j],1e-4)*1e-9,weights=weight)
        if prof is None:
            continue
        fi=prof.integrate()
        mv=fi.projection_mean(a)
        if mv is not None:
            out.append(ProjectionControl(a,fi,mv,float(fi(.5))))
    return out
