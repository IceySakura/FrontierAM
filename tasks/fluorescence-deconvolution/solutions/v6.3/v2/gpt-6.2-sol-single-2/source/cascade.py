import time

import numpy as np
from scipy import ndimage as ndi

from physics import local_linear


def signed_inverse(B, residual, weight, lam, eta, iters, deadline):
    """Preconditioned signed inverse of a residual, with exact cropped blur."""
    den = 1/(B.K2+lam*B.L**1.45+eta)
    rhs = B.adj(residual*weight)
    g = rhs.copy()
    x = np.zeros_like(g)
    p = None
    tau = 1.
    for _ in range(iters):
        if time.monotonic() >= deadline:
            break
        pre = B.irfft(B.rfft(g)*den)[B.sl]
        t = float(np.sum(g*pre))
        if t <= 1e-13:
            break
        p = pre.copy() if p is None else pre+(t/tau)*p
        ap = B.adj(weight*B.fwd(p)) + eta*p - lam*ndi.laplace(p)
        h = t / max(float(np.sum(p*ap)),1e-20)
        x += h*p
        g -= h*ap
        tau = t
    return x


def features_c(y, k, f, amp, B, law, lam, prediction, deadline=np.inf):
    b = np.maximum(B.fwd(prediction),0)
    m = np.interp(b,law.t,law.m).astype(np.float32)
    d = np.interp(b,law.t,law.dm).astype(np.float32)
    r = (y-m)/d
    _, _, pilot = local_linear(y,B,law,sigma=1.30)
    vq = np.interp(.64*b+.36*pilot,law.t,law.v).astype(np.float32)
    w = d**2 / (vq+(.32*law.gain)**2)
    w = np.clip(w / max(np.median(w),1e-12), .12, 3.)
    low = B.adj(r*w) / B.sens
    z = signed_inverse(B,r,w,max(lam*.6,.002),.030,7,deadline)
    q = signed_inverse(B,r,w,max(lam*.15,.0008),.004,9,deadline)
    res = np.empty((15,)+y.shape,dtype=np.float32)
    res[0] = prediction/amp
    res[1] = q/amp
    res[2] = z/amp
    res[3] = f[0]
    res[4] = low/amp
    res[5] = f[5]
    res[6] = f[1]
    res[7:13] = f[6:12]
    res[13] = np.sum(np.abs(k-k[::-1,::-1,::-1]))*.85
    res[14] = np.log1p(lam/.005)*.4
    return np.clip(res,-12,12)
