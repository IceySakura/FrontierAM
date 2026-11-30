"""Log-payoff controls with an analytic normal-line moment."""

from itertools import combinations_with_replacement

import numpy as np
from scipy import linalg
from scipy.special import ndtr

from common import basis, block_average, gaussian, log, main_net, nominal, normal, ridge


def _hermite(x):
    x2 = x*x
    return np.stack((np.ones_like(x),x,(x2-1.)/np.sqrt(2.),
                     x*(x2-3.)/np.sqrt(6.),(x2*(x2-6.)+3.)/np.sqrt(24.)),axis=2)


def _tags(k):
    out = []
    for r in range(2,5):
        for tags in combinations_with_replacement(range(k),r):
            c = np.bincount(tags,minlength=k)
            if c[0] <= 2:
                out.append(c)
    return np.asarray(out)


def _tensor(x,tags):
    h = _hermite(x)
    res = h[:,0,tags[:,0]].copy()
    for j in range(1,x.shape[1]):
        res *= h[:,j,tags[:,j]]
    return res


def _estimate_hess(x,g,penalty):
    xc = x-x.mean(axis=0)
    gc = g-g.mean(axis=0)
    n,d = x.shape
    A = xc.T@xc
    A.flat[::d+1] += n*penalty
    C = gc.T@xc
    w,V = linalg.eigh(A,check_finite=False)
    E = (V.T@(C+C.T)@V)/(w[:,None]+w[None,:])
    H = (V@E)@V.T
    b = g.mean(axis=0)-H@x.mean(axis=0)
    return H,b


class CallControl:
    def __init__(self,V,H,b,c,D,k,tags,coef):
        self.V,self.H,self.b,self.c,self.D = V,H,b,c,D
        self.k,self.tags,self.coef = k,tags,coef
        self.by_power = []
        for o in range(3):
            jj = self.tags[:,0]==o
            self.by_power.append((self.tags[jj,1:], self.coef[jj]))

    def coefficients(self,w):
        a = np.full(len(w),.5*self.H[0,0])
        b = self.b[0]+w@self.H[0,1:]
        c = self.c+w@self.b[1:]+.5*np.sum((w@self.H[1:,1:])*w,axis=1)
        xy = w[:,:self.k-1]
        taper = np.exp(-.022*np.maximum(0.,np.sum(xy*xy,axis=1)-9.)**2)
        v0,v1,v2 = (_tensor(xy,tag)@beta*taper for tag,beta in self.by_power)
        a += v2/np.sqrt(2.)
        b += v1
        c += v0-v2/np.sqrt(2.)
        return np.clip(a,-.25,.14),np.clip(b,-.66,1.03),np.clip(c,-2.0,1.5)

    def __call__(self,z):
        t = z@self.V
        a,b,c = self.coefficients(t[:,1:])
        val = (a*t[:,0]+b)*t[:,0]+c
        return self.D*np.expm1(np.maximum(0., val))

    def line_means(self,w):
        a,b,c = self.coefficients(w)
        disc = b*b-4*a*c
        h = np.sqrt(np.maximum(0.,disc))
        r = -.5*(b+np.copysign(h,b))
        rr0 = r/np.where(np.abs(a)<1.e-12,1.e-12,a)
        rr1 = c/np.where(np.abs(r)<1.e-12,1.e-12,r)
        l,u = np.minimum(rr0,rr1),np.maximum(rr0,rr1)
        abs_a = np.abs(a)<1.e-10
        rt = -c/np.where(np.abs(b)<1.e-10,1.e-10,b)
        inv = 1.-2.*a
        tilt = b/inv
        sd = np.sqrt(inv)
        scale = np.exp(c+.5*b*tilt)/sd

        def prob(m,s):
            left, right = s*(l-m),s*(u-m)
            inside = ndtr(right)-ndtr(left)
            inside = np.where(left>0,ndtr(-left)-ndtr(-right),inside)
            ans = np.where(a<0,inside,ndtr(left)+ndtr(-right))
            ans = np.where(disc>=0,ans,(a>0).astype(float))
            hinge = ndtr(np.copysign(1.,b)*s*(m-rt))
            hinge = np.where(abs(b)>1.e-10,hinge,(c>0).astype(float))
            return np.where(abs_a,hinge,ans)
        return self.D*np.maximum(0.,scale*prob(tilt,sd)-prob(0.,1.))


def tail_residual(s,model,mu):
    d = s.d

    def run(u):
        w = gaussian(u[:,1:])
        a,b,c = model.coefficients(w)
        linear = -c/np.maximum(b,.04)
        disc = np.sqrt(np.maximum(0.,b*b-4*a*c))
        stable = -2*c/np.maximum(.03,b+disc)
        threshold = np.clip(np.where(b>.07,stable,linear)-.44,-2.6,2.65)
        low = ndtr(threshold)
        z = u[:,0]
        alpha = .18
        tm = alpha+(1-alpha)/np.maximum(1.e-6,1-low)
        bottom = z < alpha*low
        probs = np.where(bottom,z/alpha,low+(z-alpha*low)/tm)
        t = gaussian(probs)
        query = np.column_stack((t,w))@model.V.T
        f = s.query(query)
        surrogate=model.D*np.expm1(np.maximum(0.,(a*t+b)*t+c))
        vv=mu+(f-surrogate)/np.where(bottom,alpha,tm)
        s.backup=float(vv.mean())
        return vv

    return block_average(s,run,d,s.remaining)


def call_fit(s,x,y,n,V,points):
    """Try a global call surrogate; return None if held-out residuals are large."""
    zg,yg,gg = points
    if len(zg)<8 or s.remaining<8000:
        return None
    d = s.d
    nt = min(1152,s.remaining//11)
    aug = normal(s.rng,nt,d)
    aug[:,0] = 1.11*aug[:,0]+.85
    zt = aug@V.T
    ft = s.query(zt)
    valid = ft>0
    if np.sum(valid)<nt//3:
        return None
    D = 99.
    H,b = _estimate_hess(zg,gg/(D+yg[:,None]),.07)
    v = V[:,0]
    V = basis(H,first=v)
    H,b = V.T@H@V,b@V
    xg,g = zg@V,gg@V/(D+yg[:,None])
    x1 = np.vstack((zt[valid],x[y>0]))@V
    y1 = np.log1p(np.r_[ft[valid],y[y>0]]/D)
    dy = y1-x1@b-.5*np.sum((x1@H)*x1,axis=1)
    c = float(np.median(dy))
    k = min(d,6)
    tags = _tags(k)
    A = _tensor(x1[:,:k],tags)
    E = g-b-xg@H
    k1 = min(k,g.shape[1])
    U,W = [A],[dy-c]
    for i in range(k1):
        keep = tags[:,i]>0
        if not np.any(keep):
            continue
        tags1 = tags[keep].copy()
        tags1[:,i]-=1
        z = np.zeros((len(zg),len(tags)))
        z[:,keep] = _tensor(xg[:,:k],tags1)*np.sqrt(tags[keep,i])
        U.append(z*1.35)
        W.append(E[:,i]*1.35)
    coef = ridge(np.vstack(U),np.concatenate(W),.020*(1.+.40*(tags.sum(axis=1)-2)))
    model = CallControl(V,H,b,c,D,k,tags,coef)
    nt = min(256,s.remaining//30)
    z = s.rng.standard_normal((nt,d))
    f = s.query(z)
    pred = model(z)
    risk = (f-pred).var()/max(1.e-20,f.var())
    if risk > .40 or abs(float(np.mean(f-pred))) > .38*max(1.,np.mean(f)):
        log("call control rejected",float(risk))
        return None
    K = 1 << (17 if d<=32 else 16)
    sm = 0.
    for _ in range(K//16384):
        w = gaussian(main_net(s.rng,16384,d-1))
        sm += model.line_means(w).sum()
    mu = float(sm/K)
    log("call control",float(risk),"mean",mu)
    u = z@V
    a,bs,c = model.coefficients(u[:,1:])
    t0 = np.clip(-c/np.maximum(bs,.06)-.50,-2.6,2.65)
    residual = f-pred
    frac = np.sum((residual[u[:,0]<t0])**2)/max(1.e-20,np.sum(residual**2))
    if risk>.0006 and frac<.052 and np.mean(u[:,0]<t0)>.19:
        return tail_residual(s,model,mu)
    return nominal(s,V,model=model,mean=mu)
