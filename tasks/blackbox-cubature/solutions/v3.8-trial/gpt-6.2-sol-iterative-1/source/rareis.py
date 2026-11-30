"""Defensive Gaussian mixture when a rare phase has no trusted chart."""

import numpy as np
from scipy import linalg
from scipy.special import logsumexp

from common import Quadratic, basis, block_average, gaussian, log, main_net, normal


class Proposal:
    def __init__(self,center,C):
        ev,self.V = linalg.eigh(C,check_finite=False)
        self.sd = np.sqrt(np.clip(ev,.145,2.8))
        self.avg = center
        self.ld = float(np.log(self.sd).sum())

    def draw(self,z):
        return self.avg+(z*self.sd)@self.V.T

    def ratio(self,z):
        a = ((z-self.avg)@self.V)/self.sd
        return .5*np.sum(z*z-a*a,axis=1)-self.ld


def covariance(C,n,effective):
    d=len(C)
    mid=float(np.clip(np.mean(np.diag(C)),.23,1.10))
    shrink=float(np.clip(effective/(effective+d*2),.25,.74))
    return shrink*C+(1-shrink)*mid*np.eye(d)


def rare_is(s,x,y,phase=None,V=None,k=None,bg=None):
    d = s.d
    hits = x[y>25]
    if len(hits)==0 or s.remaining<2300:
        return None
    if V is None:
        V,k = np.eye(d),d
    z0 = hits@V
    probs = np.exp(-.12*(np.sum(z0*z0,axis=1)-np.min(np.sum(z0*z0,axis=1))))
    probs /= probs.sum()
    chains = 16 if s.remaining>=6400 else 10
    m = min(108,max(20,(s.remaining-3600)//chains))
    xcur = z0[s.rng.choice(len(z0),size=chains,replace=True,p=probs)]
    sdev = .35 if k>=12 else .63
    ar = .40
    keep=[]
    for j in range(m):
        t = np.r_[np.full(k,sdev), np.full(d-k,.89)]
        guess = xcur*np.sqrt(1-t*t)+t*s.rng.standard_normal((chains,d))
        ok = s.query(guess@V.T)>25
        xcur[ok]=guess[ok]
        ar=.84*ar+.16*float(ok.mean())
        sdev=float(np.clip(sdev*np.exp(.31*(ar-.42)),.105,.94))
        if j>=m//5 and j%3==0:
            keep.append(xcur.copy())
        if s.seconds_left<8.5 and len(keep)>4:
            break
    X = np.vstack(keep) if keep else xcur
    avg = X.mean(axis=0)
    L = X-avg
    C = L.T@L/len(L)
    if k<d:
        C[k:,:] = 0.
        C[:,k:] = 0.
        avg[k:] *= .15
        C[:k,:k] = covariance(C[:k,:k],len(X),max(15,len(X)/3))
        C[k:,k:] = np.eye(d-k)
    else:
        C = covariance(C,len(X),max(10,len(X)/5))
    Q = Proposal(avg*.98,C*1.055)
    if s.remaining>=5800 and s.seconds_left>8.:
        M = 1024
        z = Q.draw(normal(s.rng,M,d))
        sel = s.query(z@V.T)>25.
        if np.sum(sel)>25:
            zz=z[sel]
            lw=-Q.ratio(zz)
            lw -= lw.max()
            w=np.exp(lw)
            w/=w.sum()
            ess=1./np.dot(w,w)
            if ess>=14:
                a=w@zz
                e=zz-a
                J=(e*w[:,None]).T@e
                Q=Proposal(.55*avg+.45*a,1.09*(.62*C+.38*covariance(J,len(w),ess)))
    Q2=Proposal(.83*Q.avg,C*1.36)
    A=float(phase.amp) if phase is not None else float(np.median(y[y>25])-np.median(y[y<=25]))
    if not np.isfinite(A):
        return None
    if bg is None:
        j= min(2048,max(512,s.remaining//5))
        resid=y-A*(y>25)
        ctl=Quadratic(x,resid,lam=.026)
        from jumps import gradient_rows

        U=basis(gradient_rows(ctl))
        def run(u):
            z=gaussian(u)@U.T
            f=s.query(z)
            return f-A*(f>25)-ctl(z)+ctl.center
        bg=block_average(s,run,d,j,anti=True)
    numer,used=0.,0
    while s.remaining>=64 and s.seconds_left>4.8:
        m=int(1<<((s.remaining//7).bit_length()-1))
        cnt=(m,4*m,2*m)
        t=tuple(gaussian(main_net(s.rng,j,d)) for j in cnt)
        Z=np.vstack((t[0],Q.draw(t[1]),Q2.draw(t[2])))
        f=s.query(Z@V.T)>25
        lp=logsumexp(np.vstack((np.zeros(len(Z)),np.log(4.)+Q.ratio(Z),
                                np.log(2.)+Q2.ratio(Z))),axis=0)-np.log(7.)
        numer+=float(np.exp(-lp[f]).sum())
        used+=len(Z)
        s.backup=float(bg+A*numer/used)
    log("rare mixture",used,"event",float(numer/max(1,used)),"accept",ar)
    return s.backup if used else None
