"""Nonparametric graph controls in a low-dimensional structural span."""
import functools
import math

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, ndtr


class Phase:
    def __init__(self, q, d, rank, k, t, mode, amplitude, polarity):
        self.mode = mode
        self.sign = polarity
        self.d = d
        self.k = k
        beta = q[1:1+d]
        self.v = beta[:k].copy()
        norm = np.linalg.norm(self.v)
        if norm < 1e-10:
            raise ValueError("no identifiable graph direction")
        self.v /= norm
        self.off = np.linalg.qr(self.v[:,None],mode="complete")[0][:,1:].copy()
        A = np.diag(q[1+d:1+2*d]/np.sqrt(2.))
        i,j = np.triu_indices(rank,1)
        A[i,j] = A[j,i] = .5*q[1+2*d:]
        self.mass_scale = norm
        self.amplitude = amplitude
        um = self.off.shape[1]
        vals = np.array([-1.9,-.95,0.,.95,1.9]) if um <= 2 else np.array([-1.55,0.,1.55])
        self.centres = np.array(np.meshgrid(*[vals]*um,indexing="ij")).reshape(um,-1).T
        self.width = .87 if um <= 2 else 1.09
        ti,tr = self.coords(t)
        zy = ti @ self.off.T
        f0 = q[0]-np.trace(A)+zy @ beta[:k]+np.sum((zy @ A[:k,:k])*zy,axis=1)
        F = self.features(ti)
        G = F.T @ F
        G.flat[::len(G)+1] += .33
        alpha = np.clip(-f0/norm,-4.5,4.5)
        self.initial = np.linalg.solve(G,F.T @ alpha)
        self.df = len(self.initial)
        self.logwidth = float(np.log(np.clip(1./norm,.105,1.4)))

    def coords(self,t):
        return t[:,:self.k] @ self.off, t[:,:self.k] @ self.v

    def features(self,y):
        a,b = np.triu_indices(y.shape[1],1)
        return np.column_stack((np.ones(len(y)),y,y*y-1.,y[:,a]*y[:,b],
            np.exp(-.5*cdist(y,self.centres,"sqeuclidean")/(self.width**2))))


@functools.lru_cache(maxsize=14)
def gaussian_grid(axes,n):
    t,w = np.polynomial.hermite.hermgauss(n)
    t,w = math.sqrt(2.)*t,w/math.sqrt(math.pi)
    p = np.array(np.meshgrid(*([t]*axes),indexing="ij")).reshape(axes,-1).T
    q = np.prod(np.array(np.meshgrid(*([w]*axes),indexing="ij")),axis=0).ravel()
    return p,q


def _moment(phase,coef, amplitude, logw):
    n_dim = phase.k-1
    def integ(n):
        z,p = gaussian_grid(n_dim,n)
        out = 0.
        for i in range(0,len(p),8192):
            a = phase.features(z[i:i+8192]) @ coef
            if phase.mode=="hinge":
                u = np.exp(-.5*a*a)/math.sqrt(2*np.pi) - a*ndtr(-a)
            else:
                sq = np.exp(2.*logw)
                u = np.sqrt(sq/(1.+sq))*np.exp(-.5*a*a/(1.+sq))
            out += p[i:i+8192] @ u
        return amplitude*out
    m1 = integ(26)
    m2 = integ(44)
    if abs(m2-m1) > 2e-7*max(1.,abs(m2)):
        m3 = integ(62 if n_dim<=2 else 56)
        if abs(m3-m2)>2e-6*max(1.,abs(m3)):
            return None
        return float(m3)
    return float(m2)


def fit_phase_model(t, X, y, nt, k, model, best, features):
    """Replace a small-span quadratic score by a fitted nonparametric graph."""
    d = t.shape[1]
    if k < 2 or k > min(d,4) or nt < 220:
        return None
    mode, bc, signs, rank, qq, amps = model
    scale = max(float(np.std(y)),1e-20)
    offset = float(np.median(y[:nt]))
    y0 = (y-offset)/scale
    p0 = bc/scale
    p0[0] -= offset/scale
    m = len(p0)
    phases = []
    for i,q in enumerate(qq):
        if np.linalg.norm(q[1:1+k]) < max(.40*np.linalg.norm(q[1:1+d]),1e-10):
            return None
        a = np.linalg.norm(q[1:1+k]) if mode=="hinge" else abs(amps[i])
        ph = Phase(q,d,rank,k,t[:nt],mode,a/scale,signs[i])
        phases.append(ph)
    fh,xx = [], []
    p, rr = [p0], [np.r_[.012,np.full(m-1,3.)]]
    for g in phases:
        c,r = g.coords(t)
        fh.append(g.features(c))
        xx.append(r)
        p.append(np.r_[g.amplitude,g.logwidth,g.initial])
        rr.append(np.r_[1.,2.,.15,np.full(g.df-1,2.4)])
    start = np.concatenate(p)
    reg = np.concatenate(rr)
    bounds = [(None,None)]*m
    for g in phases:
        bounds += [(0.,max(g.amplitude*3.,8.)),(math.log(.068),math.log(2.8))]
        bounds += [(None,None)]*g.df
    eps = .022
    def values(p,select,need_grad=False):
        pred = X[select] @ p[:m]
        parts = []
        j = m
        for F,r,g in zip(fh,xx,phases):
            a,w,b = p[j],p[j+1],p[j+2:j+2+g.df]
            s = r[select]-F[select] @ b
            if mode=="hinge":
                up = eps*np.logaddexp(0.,s/eps)
                dp = -expit(s/eps)
                dw = None
            else:
                width = np.exp(w)
                h = s/width
                up = np.exp(-.5*h*h)
                dp = up*h/width
                dw = up*h*h
            pred += (g.sign*a)*up
            if need_grad:
                parts.append((F[select],g.sign,a,up,dp,dw))
            j += 2+g.df
        return pred,parts
    def fit(size,initial,iters):
        ind = slice(0,size)
        def fun(p):
            pred,parts = values(p,ind,True)
            e = pred-y0[ind]
            der = [X[ind].T @ e]
            for F,s,a,up,dp,dw in parts:
                der.append(np.r_[s*(e @ up),0. if dw is None else s*a*(e @ dw),
                                 s*a*(F.T @ (e*dp))])
            delta = p-start
            return .5*(e @ e+np.dot(delta*reg,delta)), np.concatenate(der)+reg*delta
        return minimize(fun,initial,jac=True,bounds=bounds,method="L-BFGS-B",
                        options={"maxiter":iters,"maxls":16,"ftol":3e-8}).x
    opt = fit(nt,start,105)
    pred,_ = values(opt,slice(nt,None))
    if scale*scale*np.mean((pred-y0[nt:])**2) > .89*best:
        return None
    opt = fit(len(y),opt,75)
    coeff = opt[:m]*scale
    coeff[0] += offset
    mean = coeff[0]
    terms = []
    i = m
    for g in phases:
        a,w,b = opt[i]*scale*g.sign,opt[i+1],opt[i+2:i+2+g.df]
        moment = _moment(g,b,a,w)
        if moment is None or not np.isfinite(moment):
            return None
        mean += moment
        terms.append((g,a,w,b))
        i += 2+g.df
    def predict(z):
        p = features(z) @ coeff
        for g,a,w,b in terms:
            ti,tr = g.coords(z)
            zz = tr-g.features(ti) @ b
            p += a*(np.maximum(zz,0.) if mode=="hinge" else np.exp(-.5*(zz/np.exp(w))**2))
        return p
    return float(mean),predict
