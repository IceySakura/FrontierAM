"""Controls built from a measured smooth jet and a rectified quadratic."""

import math
import warnings

import numpy as np
from scipy import integrate, linalg, optimize
from scipy.special import expit, ndtr

from common import Quadratic, basis, gaussian, log, main_net, nominal


def measured_jet(s,x,h=.044):
    d = s.d
    E = np.eye(d)
    i,j = np.triu_indices(d,1)
    zz = np.vstack((x[None,:],x+h*E,x-h*E,x+h*(E[i]+E[j])))
    y = s.query(zz)
    y0,yp,ym,off = y[0],y[1:d+1],y[d+1:2*d+1],y[2*d+1:]
    g = .5*(yp-ym)/h
    H = np.diag((yp+ym-2*y0)/h**2)
    w = (off-yp[i]-yp[j]+y0)/h**2
    H[i,j],H[j,i] = w,w
    return y0,g,H


def poly_hessian(bg):
    d = bg.d
    q = bg.coeff
    H = np.diag(q[d:2*d]*math.sqrt(2.))
    if bg.full:
        H[bg.tr] = q[2*d:]
        H += np.triu(H,1).T
    return H


def polynomial_abs_mean(H,b,c):
    """Integrate a rectified quadratic by its characteristic function."""
    ev,V = linalg.eigh(H,check_finite=False)
    b = b@V
    mu = c+.5*float(ev.sum())
    q2 = mu*mu+.5*float(ev@ev)+float(b@b)

    def cfpart(t):
        if not t:
            return .5*q2
        D = 1.-1j*t*ev
        z = -.5*np.log(D).sum()-.5*t*t*np.sum(b*b/D)+1j*t*c
        return -np.expm1(z).real/(t*t)

    peak = max(np.linalg.norm(ev),np.linalg.norm(b),abs(c),.013)
    total = 0.
    left,right = 0., min(800., 8./peak)
    error = 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",integrate.IntegrationWarning)
        for _ in range(15):
            value,err = integrate.quad(cfpart,left,right,epsabs=3.e-10,epsrel=3.e-9,limit=80)
            total += value
            error += err
            rr = (right*ev)**2
            strength = np.exp(-.25*np.log1p(rr).sum()-
                              .5*np.sum(right*right*b*b/(1.+rr)))
            if strength/right < 1.e-9 or right>1.e6:
                break
            left,right = right,right*2
    ans = .5*mu + (total+1/right)/math.pi
    return max(0.,float(ans)) if error<2.e-5 and np.isfinite(ans) else None


class QuadKink:
    def __init__(self,bg,H,b,c):
        self.bg,self.H,self.b,self.c = bg,H,b,c

    def component(self,x):
        return np.maximum(0.,self.c+x@self.b+.5*np.sum((x@self.H)*x,axis=1))

    def __call__(self,x):
        return self.bg(x)+self.component(x)


class TwoQuads:
    def __init__(self,bg,h1,b1,c1,h2,b2,c2):
        self.bg=bg
        self.parts=((h1,b1,c1),(h2,b2,c2))

    def component(self,x):
        p=[c+x@b+.5*np.sum((x@h)*x,axis=1) for h,b,c in self.parts]
        return np.maximum(0.,np.maximum(p[0],p[1]))

    def __call__(self,x):
        return self.bg(x)+self.component(x)

    def mean(self,s,V):
        p=[(V.T@H@V,b@V,c) for H,b,c in self.parts]

        def roots(a,b,c):
            beta=np.maximum(0.,b*b-4*a*c)
            w=-.5*(b+np.copysign(np.sqrt(beta),b))
            valid=b*b-4*a*c>=0
            l=w/np.where(abs(a)>1.e-8,a,1.e-8)
            u=c/np.where(abs(w)>1.e-12,w,1.e-12)
            lin=-c/np.where(abs(b)>1.e-10,b,1.e-10)
            return np.where(valid & (abs(a)>1.e-8),l,12.), \
                   np.where((abs(a)>1.e-8)&valid,u,np.where(abs(a)<=1.e-8,lin,12.))

        time=0.
        ns=0
        for _ in range(6):
            if s.seconds_left<9. and ns:
                break
            w=gaussian(main_net(s.rng,8192,s.d-1))
            q=[(np.full(len(w),.5*H[0,0]),b[0]+w@H[0,1:],
                c+w@b[1:]+.5*np.sum((w@H[1:,1:])*w,axis=1)) for H,b,c in p]
            a,b,c=q[0]; A,B,C=q[1]
            limits=np.sort(np.column_stack((np.full(len(w),-12.),np.full(len(w),12.),
                np.clip(np.column_stack((*roots(a,b,c),*roots(A,B,C),*roots(a-A,b-B,c-C))),-12.,12.))),axis=1)
            l,r=limits[:,:-1],limits[:,1:]
            t=.5*(l+r)
            f1=(a[:,None]*t+b[:,None])*t+c[:,None]
            f2=(A[:,None]*t+B[:,None])*t+C[:,None]
            m1=(f1>=f2)&(f1>0.)
            m2=(f2>f1)&(f2>0.)
            L=np.exp(-.5*l*l)/np.sqrt(2*np.pi)
            R=np.exp(-.5*r*r)/np.sqrt(2*np.pi)
            j0=np.where(l>0,ndtr(-l)-ndtr(-r),ndtr(r)-ndtr(l))
            j1=L-R
            j2=j0+l*L-r*R
            z1=a[:,None]*j2+b[:,None]*j1+c[:,None]*j0
            z2=A[:,None]*j2+B[:,None]*j1+C[:,None]*j0
            time+=float(np.sum(m1*z1+m2*z2))
            ns+=len(w)
        return self.bg.center+time/ns


def _adjust(_x,y,base,b0,c0,lo,hi,other=0.):
    # Fit the location, tilt, and common scale of a smooth jet. The value
    # criterion is softened only for fit optimization, not at integration.
    x = np.column_stack((np.ones(len(y)),_x,base))
    d = x.shape[1]
    start = np.r_[c0,b0,1.]
    scale = max(.009, min(.06,.09*np.std(y)))
    lam = np.r_[.008,np.full(d-2,.027),.020]

    def loss(p):
        a = x@p-other
        s = other+scale*np.logaddexp(0.,a/scale)
        r = s-y
        z = np.sqrt(1+r*r/lo**2)
        val = np.mean(lo**2*(z-1))+.5*np.sum(lam*(p-start)**2)
        g = (x.T@(r*expit(a/scale)/z))/len(y)+lam*(p-start)
        return val,g

    bds = [(None,None)]*(d-1)+[(.15,2.4)]
    out = optimize.minimize(loss,start,jac=True,method="L-BFGS-B",bounds=bds,
                            options={"maxiter":42,"ftol":1.e-9})
    return out.x[0],out.x[1:-1],out.x[-1]


def _ask_second(s,x,y,n,model,spread,risk,need,validate,truth):
    if risk<.054 or s.remaining<need+4200 or s.seconds_left<13.:
        return None
    H1,b1,c1=model.H,model.b,model.c
    E=linalg.eigvalsh(H1,check_finite=False)
    if np.linalg.norm(np.maximum(E,0))>.54*np.linalg.norm(E):
        return None
    dv=y-model(x)
    ids=np.flatnonzero((dv>.20*spread)&(y-model.bg(x)>.28*spread))
    if len(ids)<20:
        return None
    want=ids[dv[ids]>=np.quantile(dv[ids],.70)]
    j=want[np.argmin(np.linalg.norm(x[want],axis=1))]
    z=x[j]
    vv,g,H=measured_jet(s,z,h=.036)
    Hbg=poly_hessian(model.bg)
    H2=H-Hbg
    if np.linalg.norm(H2-H1)<.18*np.linalg.norm(H1) or np.linalg.norm(H2)>13*spread:
        return None
    b2=g-model.bg.coeff[:s.d]-H@z
    c2=vv-model.bg(z[None,:])[0]-z@b2-.5*z@H2@z
    B=model.bg
    for _ in range(2):
        base=.5*np.sum((x@H2)*x,axis=1)
        q1=model.component(x)
        c2,b2,mul=_adjust(x,y-B(x),base,b2,c2,max(.028,.24*spread),1.,other=q1)
        H2*=mul
        q2=c2+x@b2+.5*np.sum((x@H2)*x,axis=1)
        B=Quadratic(x,y-np.maximum(q1,q2),lam=.023)
    both=TwoQuads(B,H1,b1,c1,H2,b2,c2)
    g=truth-both(validate)
    p=float(np.var(g)/max(1.e-18,np.var(truth)))
    log("two quadratic pieces",round(p,5))
    return both if p<min(.54,risk*.70) else None


def try_quadratic(s,x,y,n,grad):
    d = s.d
    direct = x[:n]
    f = y[:n]
    need = 1+2*d+d*(d-1)//2
    if n<160 or s.remaining<need+5450 or s.seconds_left<12 or d<8:
        return None
    spread = max(.025,float(np.quantile(f,.87)-np.quantile(f,.18)))
    hit = np.quantile(f,.45)
    ii = y <= hit
    if np.sum(ii) < 70:
        return None
    B = Quadratic(x[ii],y[ii],lam=.028)
    Hbg = poly_hessian(B)
    pred = y-B(x)
    mx = np.quantile(pred[:n],.90)
    if mx<.12 or mx<.72*spread:
        return None
    cand = np.flatnonzero((pred[:n]>=mx)&(pred[:n] < max(1.35*mx,np.quantile(pred[:n],.97))))
    if len(cand)<2:
        return None
    jj = cand[np.argmin(np.linalg.norm(direct[cand],axis=1))]
    z = direct[jj]
    a,g,H = measured_jet(s,z)
    raw = H-Hbg
    if np.linalg.norm(raw)>10.*spread or np.linalg.norm(raw)<.012*spread:
        return None
    b = g-B.coeff[:d]-H@z
    c = a-B(z[None,:])[0]-z@b-.5*z@raw@z
    H = raw

    # Incorporate the already paid-for finite differences on reliably
    # positive points. A symmetric least-squares correction leaves unseen
    # directions at the local jet.
    zg,yg,dg = grad
    hitg = yg-B(zg)>.31*spread
    if np.sum(hitg)>=7:
        z1 = zg[hitg]
        G = dg[hitg]-B.coeff[:d]-z1@(Hbg+H)
        dev = np.linalg.norm(G-b,axis=1)
        ok = dev<=np.quantile(dev,.80)+0.04*spread
        if np.sum(ok)>=5:
            z1,G = z1[ok],G[ok]
            zz = z1-z1.mean(axis=0)
            gg = G-G.mean(axis=0)
            C = zz.T@zz + len(z1)*.46*np.eye(d)
            B1 = gg.T@zz
            ev,v = linalg.eigh(C,check_finite=False)
            adj = v@((v.T@(B1+B1.T)@v)/(ev[:,None]+ev[None,:]))@v.T
            if np.linalg.norm(adj)<max(.1,np.linalg.norm(H))*.80:
                H += .75*adj
    qx = .5*np.sum((x@H)*x,axis=1)
    c,b,mul = _adjust(x,y-B(x),qx,b,c,max(.04,.30*spread),1.0)
    H *= mul

    for _ in range(2):
        q = .5*np.sum((x@H)*x,axis=1)
        fv = q+c+x@b
        yb = y-np.maximum(0.,fv)
        # Fit the baseline everywhere, using greater weight in inactive regions.
        t = fv<.05*spread
        if np.sum(t)>90:
            B = Quadratic(np.vstack((x,x[t])),np.r_[yb,yb[t]],lam=.023)
        else:
            B = Quadratic(x,yb,lam=.029)
        c,b,mul = _adjust(x,y-B(x),q,b,c,max(.035,.22*spread),1.0)
        H *= mul
    model = QuadKink(B,H,b,c)
    qv = s.rng.standard_normal((224,d))
    actual = s.query(qv)
    res = actual-model(qv)
    risk = float(np.var(res)/max(1.e-18,np.var(actual)))
    log("quadratic hinge",round(risk,5))
    second=_ask_second(s,x,y,n,model,spread,risk,need,qv,actual)
    if second is not None:
        H2,b2,_=second.parts[1]
        W=basis(np.vstack((H,H2,b[None,:],b2[None,:])))
        mu=second.mean(s,W)
        return nominal(s,W,model=second,mean=mu,anti=False)
    if risk>.59:
        return None
    val = polynomial_abs_mean(H,b,c)
    if val is None:
        return None
    # Vectors from the two smooth parts put their important cross terms in
    # the front of the scrambled net.
    W = basis(np.vstack((H,Hbg,b[None,:]*.7,B.coeff[:d][None,:])))
    return nominal(s,W,model=model,mean=val+B.center,anti=False)
