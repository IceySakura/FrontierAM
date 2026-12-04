"""Conservative localized refinement for smooth, rare excursions."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
import math

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.special import roots_legendre


def exponents(d, degree):
    out = [np.zeros(d,dtype=int)]
    for k in range(1,degree+1):
        for v in combinations_with_replacement(range(d),k):
            out.append(np.bincount(v,minlength=d))
    return np.array(out)


def features(x, idx):
    d = x.shape[1]
    z = np.polynomial.legendre.legvander(x,idx.max())
    a = np.ones((len(x),len(idx)))
    for i in range(d):
        a *= z[:,i,idx[:,i]]
    return a


def linfit(a,y,reg=1e-8):
    k = a.T@a
    k.flat[::len(k)+1] += reg*len(a)
    return cho_solve((cholesky(k,lower=True,overwrite_a=True,check_finite=False),True),a.T@y,check_finite=False)


def detect(oracle, x, y, correction):
    """Find one small region explaining an unusual observed excursion."""
    n,d = x.shape
    idx = exponents(d,4 if d==3 else 5)
    a = features(2*x-1,idx)
    med = np.median(y)
    scale = np.std(y)
    if scale <= 1e-14*max(1,abs(med)):
        return None
    co = linfit(a,y-med,2e-4)
    r = y-med-a@co
    small = np.quantile(abs(r),.80)
    imax = int(np.argmax(abs(r)))
    largest = r[imax]
    if abs(largest) < 5.2*small or abs(largest) < 2.9*scale:
        return None
    active = x[(r*largest > 0)&(abs(r) > max(.23*abs(largest),3.6*small))]
    if len(active)>max(20,n//20) or np.any(np.ptp(active,axis=0)>.39):
        return None
    s = r*np.sign(largest)
    lev = max(.19*abs(largest),2.25*small)
    use = s>lev
    if np.count_nonzero(use)>max(31,n//15):
        return None
    mid = x[imax].copy()
    steps = np.array([.017,.035,.062,.10,.17])
    eye = np.eye(d)
    z = np.r_[eye,-eye]
    q = np.clip(mid+steps[:,None,None]*z,0,1)
    p = q.reshape(-1,d)
    m = (oracle(p)-correction(p)-med-features(2*p-1,idx)@co).reshape(len(steps),2*d)
    f = m*np.sign(largest)
    if np.count_nonzero(f[-1]>.35*abs(largest))>1 or np.any(f[-1]<-.8*abs(largest)):
        return None
    sizes = np.empty(2*d)
    for i in range(2*d):
        seen = np.flatnonzero(f[:,i]<.12*max(abs(largest),f[:,i].max()))
        pos = seen[0] if len(seen) else len(steps)-1
        sizes[i] = max(steps[pos],.035)
    a = np.maximum(0,mid-1.22*sizes[d:])
    b = np.minimum(1,mid+1.22*sizes[:d])
    if math.prod(b-a)>.19 or np.any(b-a < .04):
        return None
    if np.count_nonzero(np.all((active>=a)&(active<=b),axis=1))<.80*len(active):
        return None
    return a,b


@dataclass
class Trend:
    lo: np.ndarray
    hi: np.ndarray
    coef: np.ndarray
    idx: np.ndarray

    def terms(self,x):
        t = 2*(x-self.lo)/(self.hi-self.lo)-1
        w = np.prod(np.maximum(0,1-t*t)**3,axis=1)
        return features(np.clip(t,-1,1),self.idx)*w[:,None]

    def evaluate(self,x):
        return self.terms(x)@self.coef

    def integral(self):
        t,w = roots_legendre(12)
        vals = np.polynomial.legendre.legvander(t,self.idx.max())
        q = (w*.5*(1-t*t)**3)@vals
        return float(math.prod(self.hi-self.lo)*(np.prod(q[self.idx],axis=1)@self.coef))


def learn(x, y, xl, yl, box):
    d = x.shape[1]
    baseidx = exponents(d,4)
    a = features(2*x-1,baseidx)
    al = features(2*xl-1,baseidx)
    ia = np.arange(len(yl)) % 5 != 4
    if not ia.any() or np.count_nonzero(~ia)<12:
        return None
    train = np.r_[a,al[ia]]
    ytrain = np.r_[y,yl[ia]]
    base = linfit(train,ytrain,4e-6)
    ref = np.std(yl[~ia]-al[~ia]@base)
    best = None
    for degree in (2,4,6):
        idx = exponents(d,degree)
        p = Trend(*box,np.zeros(len(idx)),idx)
        b = p.terms(x)
        bl = p.terms(xl)
        f = np.c_[train,np.r_[b,bl[ia]]]
        vv = np.c_[al[~ia],bl[~ia]]
        for reg in (3e-7,6e-5,.0018):
            beta = linfit(f,ytrain,reg)
            e = np.sqrt(np.mean((yl[~ia]-vv@beta)**2))
            if best is None or e<best[0]:
                best = e,reg,p,b,bl
    e,reg,p,b,bl = best
    if e > .5*ref:
        return None
    an = np.c_[np.r_[a,al],np.r_[b,bl]]
    bet = linfit(an,np.r_[y,yl],reg)
    p.coef = bet[len(baseidx):]
    return p


def integrate_2d(oracle, box):
    n = math.isqrt(oracle.left)
    rules = []
    for a,b in zip(*box):
        cuts = [0.] + [v for v in (a,b) if .008<v<.992] + [1.]
        widths = np.diff(cuts)
        centers = .5*(np.array(cuts[:-1])+cuts[1:])
        focus = (centers>=a)&(centers<=b)
        goal = widths + .37*focus
        count = np.full(len(widths),4,dtype=int)
        while count.sum() < n:
            count[np.argmax(goal/count)] += 1
        ts,ws = [],[]
        for q,lo,hi in zip(count,cuts[:-1],cuts[1:]):
            t,w = roots_legendre(int(q))
            ts.extend((lo+hi+t*(hi-lo))*.5)
            ws.extend(w*(hi-lo)*.5)
        rules.append((ts,ws))
    (a,u),(b,v) = rules
    p = np.stack(np.meshgrid(a,b,indexing="ij"),axis=-1).reshape(-1,2)
    f = oracle(p).reshape(len(a),len(b))
    return float(np.array(u)@f@np.array(v))
