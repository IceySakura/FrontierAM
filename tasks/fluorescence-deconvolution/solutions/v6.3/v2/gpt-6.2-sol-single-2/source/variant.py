import time

import numpy as np

from physics import Blur, ClipLaw, admm, estimate_noise, local_linear
from spectral import fit_spectrum


def count_fit(u, w, B, law, lam, x0, b, amp, niter=22, deadline=np.inf):
    """Shifted-Poisson likelihood proximal update with a smoothness prior."""
    sl = B.sl
    r0, r1 = .16, .095
    nu = (1/np.median(w))/max(law.gain, 1e-8*amp)
    delta = law.read**2 / max(law.gain, 1e-8*amp)
    delta = min(delta, 100*amp)
    nu = min(nu, 150*amp)
    mu = nu/r0
    datum = 4*mu*np.maximum(u+delta, 0)
    denom = 1/(r0*B.K2+r1+lam*B.L**1.55)
    Ld = r1*denom
    Hd = r0*B.Kt*denom
    f = np.zeros(B.full, np.float32)
    v = np.zeros_like(f)
    d0 = np.zeros_like(f)
    d1 = np.zeros_like(f)
    f[sl] = np.maximum(B.fwd(x0),0)
    v[sl] = x0
    shrink = (.002 + .010/(1+35*(b/max(amp,1e-9))**1.4))*amp
    for _ in range(niter):
        if time.monotonic() >= deadline:
            break
        xf = B.rfft(f-d0)*Hd+B.rfft(v-d1)*Ld
        vv = 1.63*B.irfft(xf)-.63*v+d1
        bb = 1.63*B.irfft(B.K*xf)-.63*f+d0
        f[:] = bb
        z = bb[sl]+(delta-mu)
        f[sl] = np.maximum((z+np.sqrt(z*z+datum))*.5-delta,0)
        v[sl] = np.maximum(vv[sl]-shrink,0)
        d0 = bb-f
        d1 = vv-v
    return v[sl].copy()


def features_b(y, k, g=None, s=None, dlimit=np.inf, return_extra=False, prep=None):
    if prep is None:
        if g is None:
            g, s = estimate_noise(y)
        s = max(s, g*.0003, 1e-10)
        B = Blur(y.shape, k)
        law = ClipLaw(g, s, max(float(y.max()), 8*s))
    else:
        B,law = prep
        g,s = law.gain,law.read
    u, w, b = local_linear(y, B, law, sigma=1.05)
    # A variance floor preserves the shot-noise limit when the read noise is tiny.
    w = 1 / (1/w+(.24*g)**2)
    pk = max(np.quantile(b,.991)-.68*np.quantile(b,.34),.75*s,.17*g,1e-8)
    d = np.indices(k.shape, dtype=np.float32) - (np.array(k.shape)//2).astype(np.float32)[:,None,None,None]
    kernamp = np.sum(k*np.exp(-.5*(d*d).sum(0)/1.13**2))
    amp0 = max(pk/(.09+.94*kernamp),1e-8)
    vmed = 1/np.median(w)
    lam0 = float(np.clip((1.22*vmed+.32*g*pk)/amp0**2,.0004,.13))
    lfit,_,_ = fit_spectrum(u,w,B,lam0)
    t = np.clip(lfit/lam0,.3,11.)
    lam = float(lam0*t**.45)
    def ww(v):
        return 1/(1+(.24*g)**2*v)
    x0 = admm(y,B,law,lam,niter=22,rho0=.105,rho=.100,deadline=dlimit,wt=ww(w))
    pred = np.maximum(B.fwd(x0),0)
    der = np.interp(pred,law.t,law.dm).astype(np.float32)
    u1 = pred+(y-np.interp(pred,law.t,law.m).astype(np.float32))/der
    v1 = np.interp(pred,law.t,law.v).astype(np.float32)/der**2
    w1 = 1/(v1+(.30*g)**2)
    x1 = count_fit(.65*u1+.35*u,.65*w1+.35*w,B,law,lam0*.28,
                   x0,b,amp0,niter=24,deadline=dlimit)
    est = np.maximum(np.quantile(x1,.998),np.quantile(x0,.998))
    amp = np.float32(max(.65*est+.17*amp0,.34*s,.21*g,1e-8))
    a0,a1 = x0/amp,x1/amp
    a2 = B.adj(u)/(amp*B.sens)
    a3 = b/(amp*B.flat)
    a4 = u/(amp*B.flat)
    a5 = B.flat
    ax = np.sqrt(np.sum(k*d[0]**2))
    pla = np.sqrt(.5*np.sum(k*(d[1]**2+d[2]**2)))
    sides = [np.log1p(8*s/amp)*.85, np.log1p(6*g/amp)*.85,
             1.85*kernamp, .45*ax, .6*pla, np.log1p(k.max()*50)*.45,
             .35*np.log1p(lfit/.005), .85*np.sum(np.abs(k-k[::-1,::-1,::-1]))]
    f = np.empty((6+len(sides),)+y.shape,np.float32)
    f[:6] = np.clip(np.stack([a0,a1,a2,a3,a4,a5]),-12,12)
    f[6:] = np.asarray(sides,np.float32)[:,None,None,None]
    if return_extra:
        return f, amp, B, law, lam
    return f, amp
