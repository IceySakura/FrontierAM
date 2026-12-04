"""Projection-pursuit control variates with integrated Fourier profiles."""

from dataclasses import dataclass
import time

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.optimize import minimize


def matrix(z, omega, damp, derivative=False):
    p = z[:,None]*omega
    s,c = np.sin(p),np.cos(p)
    a = np.empty((len(z),2*len(omega)))
    a[:,::2] = c*damp
    a[:,1::2] = s*damp
    if not derivative:
        return a
    da = np.empty_like(a)
    da[:,::2] = -s*(damp*omega)
    da[:,1::2] = c*(damp*omega)
    return a,da


def regression(x, y, reg):
    a = x.T@x
    a.flat[::len(a)+1] += reg
    l = cholesky(a,lower=True,overwrite_a=True,check_finite=False)
    return cho_solve((l,True),x.T@y,check_finite=False)


@dataclass
class Profile:
    direction: np.ndarray
    omega: np.ndarray
    damp: np.ndarray
    coef: np.ndarray
    const: float

    def features(self, x):
        return matrix(x@self.direction, self.omega,self.damp)

    def eval(self, x):
        return self.features(x)@self.coef+self.const

    def derivative(self, x):
        _,a = matrix(x@self.direction,self.omega,self.damp,True)
        return (a@self.coef)[:,None]*self.direction

    def means(self):
        p = self.omega[:,None]*self.direction
        m = np.zeros(2*len(self.omega))
        m[::2] = np.sinc(p/(2*np.pi)).prod(axis=1)*self.damp
        return m


class FitProfile:
    def __init__(self, x, y, scale, count, reg, grad_x, grad, grad_weight):
        self.x = x
        self.y = y-y.mean()
        self.mu = y.mean()
        self.omega = np.arange(1,count+1)*(2*np.pi/scale)
        self.damp = 1 / np.sqrt(1+(np.arange(1,count+1)/6)**4)
        self.reg = reg
        self.gx,self.g = grad_x,grad
        self.gw = grad_weight

    def solve(self, v, want_model=False):
        norm = np.linalg.norm(v)
        u = v/max(norm,1e-13)
        a, da = matrix(self.x@u,self.omega,self.damp,True)
        ec = a.mean(axis=0)
        d = a-ec
        gram = d.T@d
        rhs = d.T@self.y
        m = self.reg*len(a)
        grad_part = self.gw and len(self.gx)>0
        if grad_part:
            z = self.gx @ u
            b, db = matrix(z,self.omega,self.damp,True)
            rg = self.g @ u
            w = self.gw*len(d)/len(z)
            gram += w*(db.T @ db)
            rhs += w*(db.T @ rg)
        gram.flat[::len(gram)+1] += m
        l = cholesky(gram,lower=True,overwrite_a=True,check_finite=False)
        beta = cho_solve((l,True),rhs,check_finite=False)
        if want_model:
            return Profile(u,self.omega,self.damp,beta,float(self.mu-ec@beta))
        r = d@beta-self.y
        loss = (r@r+m*(beta@beta))/len(d)
        der = (2/len(d))*(self.x.T @ (r*(da@beta)))
        if grad_part:
            gb = db@beta
            rr = gb[:,None]*u-self.g
            loss += w*np.sum(rr*rr)/len(d)
            derivative2 = b @ (-np.repeat(self.omega,2)**2 * beta)
            der += (2*w/len(d)) * (rr.T@gb + self.gx.T @ ((rr@u)*derivative2))
        dr = (der-u*(u@der))/max(norm,1e-13)
        # The direction is scale-invariant; keep the optimizer well-conditioned.
        dr += 2e-5*(norm-1)*u
        loss += 1e-5*(norm-1)**2
        return loss, dr


def directions(x, y, gradients):
    _,d = x.shape
    ans = []
    if len(gradients):
        norms = np.linalg.norm(gradients,axis=1)
        typical = max(1e-10,np.median(norms))
        g = gradients * np.minimum(1,4*typical/np.maximum(norms,1e-15))[:,None]
        a,b = np.linalg.eigh(g.T@g)
        if a[-1] > 1e-13:
            ans.append(b[:,-1])
            if a[-2] > .32*a[-1]:
                ans.append(b[:,-2])
    i,j = np.triu_indices(d,1)
    q = np.c_[x, x*x-1/12, x[:,i]*x[:,j]]
    v = regression(q,y-y.mean(),.002*len(x))
    h = np.diag(v[d:2*d]*2)
    h[i,j] = h[j,i] = v[2*d:]
    a,b = np.linalg.eigh(h)
    for k in np.argsort(-abs(a))[:2]:
        if all(abs(b[:,k]@vp) < .967 for vp in ans):
            ans.append(b[:,k])
    return ans


@dataclass
class RidgeTrend:
    profiles: list
    coeff: np.ndarray
    constant: float

    def evaluate(self, x):
        z = x-.5
        f = np.concatenate([p.features(z) for p in self.profiles],axis=1)
        return self.constant+f@self.coeff

    def integral(self):
        mn = np.concatenate([p.means() for p in self.profiles])
        return float(self.constant+mn@self.coeff)


def learn(x,y,n_uniform,grad_x,grad,max_seconds=2.6):
    if n_uniform < 900 or len(grad)==0:
        return None
    deadline = time.monotonic()+max_seconds
    n = min(896, n_uniform-320)
    tr = x[:n]-.5
    tar = y[:n]
    va = x[n:n_uniform]-.5
    tv = y[n:n_uniform]
    gx = grad_x-.5
    current = tar.copy()
    va_res = tv.copy()
    rg = grad.copy()
    models, winner = [], None
    best = np.std(tv)
    max_prof = 5 if x.shape[1]>=5 else 4
    for j in range(max_prof):
        if time.monotonic() >= deadline or best < 2e-7:
            break
        candidates = directions(tr,current,rg)[:(4 if j<2 else 3)]
        test = []
        for v in candidates:
            if time.monotonic() >= deadline and test:
                break
            scale = 1.47*sum(abs(v))
            count = 11 if j<3 else 8
            fp = FitProfile(tr,current,scale,count,3e-7,gx,rg,.00027 if j<3 else .00013)
            res = minimize(fp.solve, v, jac=True, method="L-BFGS-B",
                           options={"maxiter":25, "ftol":1e-8, "gtol":1e-5})
            m = fp.solve(res.x,True)
            err = np.sqrt(np.mean((va_res-m.eval(va))**2))
            test.append((err,m))
        if not test:
            break
        err,m = min(test,key=lambda k:k[0])
        if err > best*(.94 if j==0 else .985):
            break
        models.append(m)
        f = np.concatenate([p.features(tr) for p in models],axis=1)
        fv = np.concatenate([p.features(va) for p in models],axis=1)
        a = f.mean(axis=0)
        b = tar.mean()
        coef = regression(f-a,tar-b,len(f)*1.3e-7)
        cc = b-a@coef
        newr = tv-cc-fv@coef
        rrmse = np.sqrt(np.mean(newr**2))
        if rrmse > best*.985:
            models.pop()
            break
        va_res = newr
        current = tar-cc-f@coef
        seen = 0
        rg = grad.copy()
        for p in models:
            k = len(p.coef)
            _,wd = matrix(gx@p.direction, p.omega,p.damp,True)
            rg -= (wd@coef[seen:seen+k])[:,None]*p.direction
            seen += k
        best = rrmse
        winner = (models.copy(),best)
    if winner is None:
        return None
    models,err = winner
    f = np.concatenate([p.features(x-.5) for p in models],axis=1)
    fa = f.mean(axis=0)
    ya = y.mean()
    c = regression(f-fa,y-ya,len(x)*2e-7)
    return RidgeTrend(models,c,float(ya-fa@c)),err
