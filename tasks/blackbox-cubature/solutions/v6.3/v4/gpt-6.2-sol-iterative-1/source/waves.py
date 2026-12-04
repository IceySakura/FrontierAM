"""Sparse continuous-frequency control variates for smooth oscillations."""

from dataclasses import dataclass
import time

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.optimize import minimize

from ridge import directions


def polynomial(x):
    # Coordinate-linear trends prevent very small frequencies from acting as
    # ill-conditioned surrogates for a constant or an affine function.
    return np.c_[np.ones(len(x)),x]


def trig(x,f):
    z = x @ f.T
    a = np.empty((len(x),2*len(f)))
    a[:,::2], a[:,1::2] = np.cos(z),np.sin(z)
    return a


def solve(f,y,reg=2e-8):
    k = f.T@f
    k.flat[::len(k)+1] += reg*len(f)
    l = cholesky(k,lower=True,overwrite_a=True,check_finite=False)
    return cho_solve((l,True),f.T@y,check_finite=False)


def unique(dirs,v,limit=.976):
    r = np.linalg.norm(v)
    if r > 1e-16:
        v = v/r
        if not dirs or np.max(abs(np.array(dirs)@v)) < limit:
            dirs.append(v)


def curvature_directions(hess):
    if hess is None or not len(hess):
        return []
    raw = []
    for h in hess:
        e,v = np.linalg.eigh(h)
        i = np.argsort(-abs(e))
        for j in i[:2]:
            if abs(e[j])>.19*np.linalg.norm(e):
                raw.append((abs(e[j]),v[:,j]))
    raw.sort(key=lambda c:-c[0])
    ans = []
    for a,v in raw:
        unique(ans,v,.96)
        if len(ans)>=14:
            break
    return ans


def candidate_scores(x,res,q,w):
    z = x@w.T
    a,b = np.cos(z),np.sin(z)
    a -= q@(q.T@a)
    b -= q@(q.T@b)
    aa = np.einsum("ij,ij->j",a,a)
    bb = np.einsum("ij,ij->j",b,b)
    ab = np.einsum("ij,ij->j",a,b)
    ra,rb = res@a,res@b
    det = aa*bb-ab*ab
    return (bb*ra*ra+aa*rb*rb-2*ab*ra*rb)/(det+1e-8)


def refiner(x,y,poly,reg):
    n,d = x.shape
    polyn = poly.shape[1]
    def refine(flat, only_coeff=False):
        waves = flat.reshape(-1,d)
        f = trig(x,waves)
        a = np.c_[poly,f]
        co = solve(a,y,reg)
        if only_coeff:
            return co
        r = a@co-y
        diff = f[:,::2]*co[polyn+1::2]-f[:,1::2]*co[polyn::2]
        grad = (2/n)*(diff.T @ (r[:,None]*x))
        return float((r@r)/n+reg*(co@co)),grad.ravel()
    return refine


@dataclass
class WaveTrend:
    coeff: np.ndarray
    omega: np.ndarray

    def evaluate(self,x):
        x = x-.5
        return np.c_[polynomial(x),trig(x,self.omega)]@self.coeff

    def integral(self):
        off = self.omega.shape[1]+1
        w = np.sinc(self.omega/(2*np.pi)).prod(axis=1)
        return float(self.coeff[0]+w@self.coeff[off::2])


def learn(x,y,n_uniform,gx,grad,hess=None,max_seconds=2.2):
    if n_uniform<930:
        return None
    deadline = time.monotonic()+max_seconds
    n = min(896,n_uniform-300)
    d = x.shape[1]
    tr,va = x[:n]-.5,x[n:n_uniform]-.5
    yt,yv = y[:n],y[n:n_uniform]
    pb,pv = polynomial(tr),polynomial(va)
    c = solve(pb,yt)
    res = yt-pb@c
    best = np.std(yv)
    basis0 = curvature_directions(hess)
    info = np.std(grad,axis=0) if len(grad) else np.ones(d)
    for j in np.argsort(-info)[:min(4,d)]:
        unique(basis0,np.eye(d)[j])
    waves = np.empty((0,d))
    winner = None
    g = grad.copy()
    for i in range(12):
        if time.monotonic() > deadline:
            break
        b = list(basis0)
        for u in directions(tr,res,g):
            unique(b,u)
        if waves.size:
            for u in waves:
                unique(b,u)
        if not b:
            break
        freq = (np.array(b)[:,None,:]*np.linspace(3.,37.,35)[None,:,None]).reshape(-1,d)
        code = np.c_[pb,trig(tr,waves)]
        q = np.linalg.qr(code,mode="reduced")[0]
        score = candidate_scores(tr,res,q,freq)
        chosen = []
        qfit = refiner(tr,yt,code,4e-8)
        for k in np.argsort(-score):
            w = freq[k]
            if all(min(np.linalg.norm(w-v),np.linalg.norm(w+v))>2.9 for v in chosen):
                chosen.append(w)
            if len(chosen)==4:
                break
        candidates = []
        for w in chosen:
            width = 4.1 if d<=3 else 5.2
            opt = minimize(qfit,w,jac=True,method="L-BFGS-B",
                           bounds=np.c_[w-width,w+width],
                           options={"maxiter":24,"ftol":1e-8,"gtol":3e-6})
            w1 = opt.x
            if np.linalg.norm(w1)<1.7:
                continue
            a = np.r_[waves,w1[None]]
            coef = qfit(w1,True)
            fv = np.c_[pv,trig(va,a)]@coef
            loss = np.sqrt(np.mean((yv-fv)**2))
            candidates.append((loss,a,coef))
        if not candidates:
            break
        err,ws,c = min(candidates,key=lambda t:t[0])
        if len(ws)>=2:
            qjoint = refiner(tr,yt,pb,4e-8)
            v = ws.ravel()
            opt = minimize(qjoint,v,jac=True,method="L-BFGS-B",
                           bounds=np.c_[v-2.2,v+2.2],
                           options={"maxiter":22,"ftol":8e-8,"gtol":2e-5})
            alt = opt.x.reshape(-1,d)
            b = qjoint(opt.x,True)
            loss = np.sqrt(np.mean((yv-np.c_[pv,trig(va,alt)]@b)**2))
            if loss < err:
                err,ws,c = loss,alt,b
        if err > best*(.974 if i<3 else .991):
            break
        best,waves = err,ws
        res = yt-np.c_[pb,trig(tr,waves)]@c
        out = len(pb[0])
        dz = (gx-.5)@waves.T
        g = grad-c[1:out] - ((np.cos(dz)*c[out+1::2]-np.sin(dz)*c[out::2])@waves)
        winner = ws.copy(),err
    if winner is None:
        return None
    w,err = winner
    z = x-.5
    c = solve(np.c_[polynomial(z),trig(z,w)],y,4e-8)
    return WaveTrend(c,w),err
