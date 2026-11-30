"""Independent stratified safeguard for a data-dependent provisional answer."""

import math

import numpy as np
from scipy import linalg
from scipy.special import ndtr, ndtri

from common import Quadratic, log
from design import grouped


def reserved(total):
    """Two equal dyadic replicates, together using at most N/16 calls."""
    return 1 << max(1,total.bit_length()-5) if total >= 256 else 0


def _control(s, x, y):
    """A bounded-L2 Hermite predictor; all fitting precedes certification."""
    m = len(x)//6
    n = len(x)-2*m
    cv = Quadratic(x[:n],y[:n],lam=.075,full=(s.d<=32 or len(x)>=700))
    ar = cv.coeff
    mag = float(np.linalg.norm(ar))
    if mag > 6.:
        ar *= 6./mag
    if m:
        z = cv(x[n:])
        dy=y[n:n+m]-y[n+m:]
        dq=z[:m]-z[m:]
        score = np.mean(.5*dq*dq-dy*dq)
        if not score<0.:
            ar[:]=0.
    return cv


def _draw(rng,m,depth):
    d=len(depth)
    bits=int(np.sum(depth))
    if not bits:
        return grouped(rng,m,d)
    b = 1 << depth
    ncell = 1 << bits
    sz = m//ncell
    ans = np.empty((m,d))
    shift=np.r_[0,np.cumsum(depth[:-1])]
    for j in range(ncell):
        pos = (j >> shift) & (b-1)
        ans[j*sz:(j+1)*sz] = (pos+grouped(rng,sz,d))/b
    return ans


def _geometry(s,cv,m):
    d = s.d
    h = m.bit_length()-1
    b = h//(2*d)
    depth = np.full(d,b,dtype=np.int64)
    if np.linalg.norm(cv.coeff)<1.e-9:
        return np.eye(d),depth
    g=cv.coeff[:d]
    H=np.diag(np.sqrt(2.)*cv.coeff[d:2*d])
    if cv.full:
        H[cv.tr]=cv.coeff[2*d:]
        H+=np.triu(H,1).T
    ew,V=linalg.eigh(np.outer(g,g)+H@H,check_finite=False)
    power=np.maximum(0.,ew[::-1])
    if power[:3].sum()<.69*power.sum():
        return np.eye(d),depth
    r=min(3,1+int(np.searchsorted(np.cumsum(power[:3]),.72*power.sum())))
    extra=max(0,(h-b*d-2)//(2*r))
    depth[:r]+=extra
    return V[:,::-1],depth


def measure(s,count):
    x,y = s.audit_data
    m = count//2
    if m<4 or s.remaining<count:
        return None
    cv = _control(s,x,y)
    V,depth = _geometry(s,cv,m)
    L = min(8.,39.875/np.max(np.abs(V).sum(axis=1)))
    eps = float(ndtr(-L))
    # Variance of the symmetrically truncated normal minus one.
    diag_shift = -2.*L*math.exp(-.5*L*L)/(math.sqrt(2.*math.pi)*(1.-2.*eps))
    mu = cv.center+(diag_shift/math.sqrt(2.))*float(cv.coeff[s.d:2*s.d].sum())

    def sample():
        u = _draw(s.audit_rng,m,depth)
        p = np.clip(eps+(1.-2.*eps)*u,eps,1.-eps)
        z = ndtri(p)@V.T
        v = s.query(z)
        return v-cv(z)+mu

    first,second = sample(),sample()
    center = (.5/m)*float(first.sum()+second.sum())
    risk = float(np.mean(.5*(first-second)**2))
    return center,risk,count


def certify(s,provisional,record):
    if record is None:
        return provisional
    center,risk,count=record
    # The floor accommodates instances with no rare hit in a safeguard block.
    # It vanishes at the same rate as the other term; it is not a CI estimate.
    floor = 55. if s.rare_seen else .4
    radius = (5.*math.sqrt(max(0.,risk))+floor)/math.sqrt(count)
    out = float(np.clip(provisional,center-radius,center+radius))
    log("safeguard",round(center,8),round(radius,8),out!=provisional)
    return out
