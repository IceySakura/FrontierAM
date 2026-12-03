import numpy as np

from physics import Blur, ClipLaw, admm, estimate_noise, local_linear


def features(y, k, g=None, s=None, dlimit=np.inf, return_extra=False):
    if g is None:
        g, s = estimate_noise(y)
    s = max(s, g*.0003, 1e-10)
    B = Blur(y.shape, k)
    law = ClipLaw(g, s, max(float(y.max()), 8*s))
    u, w, b = local_linear(y, B, law, sigma=1.05)
    off = np.quantile(b, .32)
    pk = max(np.quantile(b, .989)-off*.75, .8*s, .12*g, 1e-8)
    d = np.indices(k.shape, dtype=np.float32) - (np.array(k.shape)//2).astype(np.float32)[:, None, None, None]
    kernamp = np.sum(k*np.exp(-.5*(d*d).sum(0) / 1.13**2))
    avar = 1/max(np.median(w), 1e-25)
    amp0 = max(pk / (.09+.94*kernamp), 1e-8)
    lam = float(np.clip(1.12 * avar/amp0**2 + .28*g*pk/amp0**2, .00045, .095))
    x0 = admm(y,B,law,lam,niter=20,deadline=dlimit,rho0=.095,rho=.11)
    x1 = admm(y,B,law,lam*.22,niter=17,x0=x0,prior=x0,deadline=dlimit,
              rho0=.095,rho=.080)
    est = np.maximum(np.quantile(x1,.998), np.quantile(x0,.998))
    amp = np.float32(max(.63*est+.18*amp0, .3*s, .2*g, 1e-8))
    a0 = x0 / amp
    a1 = x1 / amp
    a2 = B.adj(u) / (amp * B.sens)
    a3 = b / (amp*B.flat)
    a4 = u / (amp*B.flat)
    a5 = B.flat
    a6 = np.full(y.shape, np.log1p(8*s/amp)*.85, np.float32)
    a7 = np.full(y.shape, np.log1p(6*g/amp)*.85, np.float32)
    a8 = np.full(y.shape, 1.85*kernamp, np.float32)
    a9 = np.full(y.shape, np.sqrt(np.sum(k*d[0]**2))*.45, np.float32)
    a10 = np.full(y.shape, np.sqrt(.5*np.sum(k*(d[1]**2+d[2]**2)))*.6, np.float32)
    a11 = np.full(y.shape, np.log1p(k.max()*50)*.45, np.float32)
    f = np.clip(np.stack([a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11]), -12, 12)
    if return_extra:
        return f, amp, B, law, lam
    return f, amp
