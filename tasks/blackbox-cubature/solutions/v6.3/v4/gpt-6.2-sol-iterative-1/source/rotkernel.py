"""Gaussian kernel quadrature in a validated active subspace."""

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize


class Likelihood:
    def __init__(self, z, y):
        self.y = y
        self.n,self.r = z.shape
        self.delta2 = (z.T[:,:,None]-z.T[:,None,:])**2
        self.lower = np.tril_indices(len(z),-1)
        self.target = np.c_[y,np.ones(len(y))]

    def __call__(self,p):
        r = self.r
        invl = np.exp(2*p[:r])
        d = self.delta2*invl[:,None,None]
        a = np.exp(p[r]-.5*d.sum(axis=0))
        k = a.copy()
        noise = np.exp(p[r+1])
        k.flat[::len(k)+1] += noise
        try:
            l = cholesky(k,lower=True,check_finite=False)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros_like(p)
        s,u = cho_solve((l,True),self.target,check_finite=False).T
        u1 = u.sum()
        mu = s.sum()/u1
        s -= mu*u
        f = .5*((self.y-mu)@s) + np.log(l.diagonal()).sum()+.5*np.log(u1)
        i,j = self.lower
        ki,_ = dpotri(l,lower=True,overwrite_c=True)
        ki[j,i] = ki[i,j]
        g = .5*(ki-np.outer(s,s)-np.outer(u,u)/u1)
        out = np.empty(r+2)
        for j in range(r):
            out[j] = -np.einsum("ij,ij->",g,a*d[j])
        out[r] = np.einsum("ij,ij->",g,a)
        out[r+1] = noise*np.trace(g)
        return f/self.n,out/self.n


def components(x,z,p):
    r = x.shape[1]
    sc = np.exp(p[:r])
    a, b = x*sc,z*sc
    na = np.einsum("ij,ij->i",a,a)
    nb = np.einsum("ij,ij->i",b,b)
    dist = np.maximum(0,na[:,None]+nb[None,:]-2*(a@b.T))
    return np.exp(p[r]-.5*dist)


def coefficients(x,y,p):
    k = components(x,x,p)
    noise = np.exp(p[-1])
    k.flat[::len(k)+1] += noise
    l = cholesky(k,lower=True,overwrite_a=True,check_finite=False)
    c,u = cho_solve((l,True),np.c_[y,np.ones(len(y))],check_finite=False).T
    a = c.sum()/u.sum()
    return c-a*u, a


def freq_grid(axis,p,max_modes=80000):
    """Fourier trapezoid rule for the Gaussian characteristic function."""
    d,r = axis.shape
    b = axis*np.exp(p[:r])
    period = np.sum(abs(b),axis=0)+9.35
    step = 2*np.pi/period
    n = np.floor(8.75/step).astype(int)
    if np.prod(2*n+1) > max_modes*5:
        return None
    idx = np.stack(np.meshgrid(*[np.arange(-v,v+1) for v in n],indexing="ij"),axis=-1).reshape(-1,r)
    # Combine opposite frequencies, since the centered cube and the
    # Gaussian law both have real characteristic functions.
    first = np.argmax(idx!=0,axis=1)
    idx = idx[idx[np.arange(len(idx)),first]>=0]
    points = idx*step
    norm = np.sum(points**2,axis=1)
    points = points[norm < 8.75**2]
    norm = norm[norm < 8.75**2]
    freq = points@b.T
    w = np.prod(step)*np.exp(p[r]-.5*norm)/(2*np.pi)**(r/2)
    w *= np.sinc(freq/(2*np.pi)).prod(axis=1)
    w[norm>0] *= 2
    keep = abs(w)>2e-16
    freq,w = freq[keep],w[keep]
    if len(w) > max_modes:
        return None
    return freq,w


def fit(x,y,n,xt,yt,eig,gp_error,validation_size=None):
    if eig is None:
        return None
    lam,axis = eig
    d = len(lam)
    if d < 3 or lam[0] <= 0:
        return None
    rank = int(np.count_nonzero(lam > .018*lam[0]))
    if rank > min(3,d-1):
        return None
    rank = max(rank,1)
    if lam[rank] > .15*lam[rank-1] and lam[rank] > .002*lam[0]:
        return None
    axis = axis[:,:rank]
    z = (x-.5)@axis
    v = (xt-.5)@axis
    init = np.r_[np.log(4.2*np.sqrt(lam[:rank]/lam[0])),0.,-7.5]
    obj = Likelihood(z[:n],y[:n])
    fit = minimize(obj,init,jac=True,method="L-BFGS-B",
                   bounds=[(-2.3,4.25)]*rank+[(-8.,8.),(-25.,-.9)],
                   options={"maxiter":32,"ftol":4e-6,"gtol":2e-5})
    p = fit.x
    m = n if validation_size is None else validation_size
    c,a = coefficients(z[:m],y[:m],p)
    err = np.sqrt(np.mean((components(v,z[:m],p)@c+a-yt)**2))
    if err > (.65 if rank==3 else .81)*gp_error:
        return None
    spectral = freq_grid(axis,p,max_modes=52000)
    if spectral is None:
        return None
    freq,w = spectral
    c,a = coefficients(z,y,p)
    mean = a
    for i in range(0,len(w),1200):
        f = freq[i:i+1200]
        phase = (x-.5)@f.T
        np.cos(phase,out=phase)
        mean += (c@phase)@w[i:i+1200]
    residual = np.exp(p[-1])*c
    if not np.isfinite(mean) or abs(mean) > 5 or np.max(abs(residual)) > 8:
        return None
    return float(mean), residual, float(err)
