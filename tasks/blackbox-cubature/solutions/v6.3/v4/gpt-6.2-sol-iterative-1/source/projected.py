"""Ridge-augmented kernel quadrature support."""

import math

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import roots_legendre


def rule(weights):
    """Gauss integration of the piecewise polynomial projection density."""
    ws = np.asarray(abs(weights),dtype=np.longdouble)
    ws /= ws.sum()
    ws = ws[ws>8e-6]
    ws /= ws.sum()
    d = len(ws)
    s = np.zeros(1,dtype=np.longdouble)
    c = np.ones(1,dtype=np.longdouble)
    for w in ws:
        s = np.r_[s,s+w]
        c = np.r_[c,-c]
    breaks = np.unique(np.r_[np.asarray(s,float), np.linspace(0,1,105)])
    a,b = breaks[:-1],breaks[1:]
    keep = b-a>2e-12
    a,b = a[keep],b[keep]
    t, w = roots_legendre(5)
    t = ((t[None,:]+1)*.5*(b-a)[:,None]+a[:,None]).ravel()
    w = ((b-a)[:,None]*w[None,:]*.5).ravel()
    if d==1:
        return t,w
    tau = np.minimum(t,1-t)
    v = np.asarray(tau[:,None],dtype=np.longdouble)-s[None,:]
    f = np.sum((np.maximum(0,v)**(d-1))*c[None,:],axis=1,dtype=np.longdouble)
    f /= math.factorial(d-1)*np.prod(ws,dtype=np.longdouble)
    f = np.maximum(0,np.asarray(f,float))
    wt = w*f
    m = wt.sum()
    if not np.isfinite(m) or abs(m-1) > 4e-5:
        # Moment-preserving convolution is stable for poorly scaled generators.
        from reduction import projected_gauss
        return projected_gauss(np.asarray(ws,dtype=float),68)
    return t,wt/m


class Projection:
    def __init__(self,axis,p):
        self.axis = axis
        self.r = axis.shape[1]
        self.p = p
        self.scale = np.exp(p[:self.r])
        self.var = np.exp(p[self.r:2*self.r])
        self.base = float(np.exp(p[-2]))
        self.nug = float(np.exp(p[-1]))

    def gram(self,x,y):
        a,b = x@self.axis,y@self.axis
        r = np.abs(a.T[:,:,None]-b.T[:,None,:])*self.scale[:,None,None]
        return np.einsum("k,kij->ij",self.var, np.exp(-r)*(1+r+r*r/3))

    def embedding(self,x):
        z = (x-.5)@self.axis+.5
        v = np.zeros(len(x))
        for j in range(self.r):
            t,w = rule(self.axis[:,j])
            if self.var[j] < 3e-8:
                continue
            for a in range(0,len(x),192):
                r = abs(z[a:a+192,j,None]-t[None,:])*self.scale[j]
                v[a:a+192] += self.var[j]*((np.exp(-r)*(1+r+r*r/3))@w)
        return v


class Likelihood:
    def __init__(self,x,y,k,axis,nugget):
        z = x@axis
        self.dist = abs(z.T[:,:,None]-z.T[:,None,:])
        self.r = axis.shape[1]
        self.data = np.c_[y,np.ones(len(y))]
        self.lo = np.tril_indices(len(y),-1)
        self.k = k.copy()
        self.k.flat[::len(y)+1] += nugget

    def __call__(self,p):
        nr = self.r
        d = self.dist*np.exp(p[:nr,None,None])
        var = np.exp(p[nr:2*nr])
        e = np.exp(-d)
        m = (1+d+d*d/3)*e
        u = np.exp(p[-2])*self.k
        k = u+np.einsum("k,kij->ij",var,m)
        n = len(k)
        reg = np.exp(p[-1])
        k.flat[::n+1] += reg
        try:
            l = cholesky(k,lower=True,check_finite=False)
        except np.linalg.LinAlgError:
            return 1.e30,np.zeros_like(p)
        a,b = cho_solve((l,True),self.data,check_finite=False).T
        bm = b.sum()
        a -= a.sum()/bm*b
        loss = .5*(self.data[:,0]@a) + np.log(l.diagonal()).sum() + .5*np.log(bm)
        z,_ = dpotri(l,lower=True,overwrite_c=True)
        i,j = self.lo
        z[j,i] = z[i,j]
        g = .5*(z-np.outer(a,a)-np.outer(b,b)/bm)
        grad = np.r_[var*np.einsum("ij,kij->k",g,-d*d*(1+d)*e/3),
                     var*np.einsum("ij,kij->k",g,m),np.einsum("ij,ij->",g,u),reg*np.trace(g)]
        return loss/n,grad/n


def fit(x,y,xt,yt,K,Kt,nugget,directions,gp_error):
    if not len(directions):
        return None
    unique = []
    ss = []
    for v,sc in directions:
        v = v/max(1e-18,np.linalg.norm(v))
        if all(abs(v@u)<.985 for u in unique):
            unique.append(v)
            ss.append(sc)
        if len(unique)>=7:
            break
    axis = np.asarray(unique).T
    axis /= np.sum(abs(axis),axis=0)
    nr = axis.shape[1]
    sc = np.log(np.clip(ss,2.5,55.))
    init = np.r_[sc,np.full(nr,np.log(.15/nr)),0.,-13.]
    obj = Likelihood(x,y,K,axis,nugget)
    lim = [(-.5,5.5)]*nr+[(-14.,4.)]*nr+[(-8.,2.5),(-24.,-1.2)]
    res = minimize(obj,init,method="L-BFGS-B",jac=True,bounds=lim,
                   options={"maxiter":31,"ftol":1.3e-5,"gtol":4e-5})
    pr = Projection(axis,res.x)
    k = pr.base*K+pr.gram(x,x)
    k.flat[::len(k)+1] += pr.nug+pr.base*nugget
    l = cholesky(k,lower=True,overwrite_a=True,check_finite=False)
    a,u = cho_solve((l,True),np.c_[y,np.ones(len(y))],check_finite=False).T
    mu = a.sum()/u.sum()
    cross = pr.base*Kt+pr.gram(xt,x)
    loss = np.sqrt(np.mean((mu+cross@(a-mu*u)-yt)**2))
    if loss >= .82*gp_error or not np.isfinite(loss):
        return None
    return pr,loss
