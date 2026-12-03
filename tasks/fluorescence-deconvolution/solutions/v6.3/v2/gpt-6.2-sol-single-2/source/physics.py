import time

import numpy as np
from scipy import fft, ndimage as ndi, optimize, special


def noise_stats(y):
    """Estimate clipping probability and high-frequency noise by intensity."""
    loc = (ndi.uniform_filter(y, 6)[1:, 1:, 1:] -
           ndi.uniform_filter(y, 2)[1:, 1:, 1:] / 27) * (27 / 26)

    def block(v):
        return ndi.uniform_filter(v, 2)[1:, 1:, 1:]

    vd = np.diff(np.diff(np.diff(y, axis=0), axis=1), axis=2)**2 * .125
    yi = block(y)
    zero = block((y == 0).astype(np.float32))
    sl = (slice(2, -2),) * 3
    a, b, c, d = [v[sl].ravel() for v in (loc, yi, vd, zero)]
    order = np.argsort(a)
    edges = np.array([0, .12, .25, .4, .55, .7, .8, .88, .935, .975, 1])
    bins = np.split(order, (len(order)*edges[1:-1]).astype(int))
    return np.array([(b[i].mean(), c[i].mean(), d[i].mean(), len(i))
                     for i in bins if len(i)])


class ClipLaw:
    """First and second moments of a clipped Poisson-Gaussian observation."""
    def __init__(self, gain, read, vmax):
        vmax = max(float(vmax), read * 4, gain * 4, 1e-6)
        t = np.unique(np.r_[0, np.geomspace(vmax * 1e-5, vmax, 180),
                              np.linspace(0, vmax, 90)])
        sd = np.sqrt(read*read + gain*t)
        q = t/sd
        pdf = np.exp(-.5*q*q) / np.sqrt(2*np.pi)
        p = special.ndtr(q)
        m = t*p + sd*pdf
        m2 = (t*t+sd*sd)*p + t*sd*pdf
        p0 = special.ndtr(-q)
        if gain >= .12 * read:
            reg = (t / gain <= 80) & (q < 7.5)
            a = t[reg] / gain
            nmax = np.ceil(np.max(a) + 10*np.sqrt(np.max(a)+1)+6)
            n = np.arange(nmax+1)
            pn = np.exp(special.xlogy(n[None], a[:, None]) -
                        a[:, None] - special.gammaln(n[None]+1))
            qn = n * gain / read
            pn0 = special.ndtr(-qn)
            p = special.ndtr(qn)
            phi = np.exp(-.5*qn**2) / np.sqrt(2*np.pi)
            mm = (qn*p + phi) * read
            mm2 = ((1+qn**2)*p + qn*phi) * read**2
            m[reg] = pn @ mm
            m2[reg] = pn @ mm2
            p0[reg] = pn @ pn0
        self.t, self.m = t, m
        self.v = np.maximum(m2-m*m, 1e-16)
        self.p0 = p0
        self.dm = np.clip(np.gradient(m, t), .45, 1.05)
        self.bias = np.maximum(m-t, 0)
        self.read, self.gain = read, gain

    def inv(self, mean):
        return mean - np.interp(mean, self.m, self.bias).astype(np.float32)


def estimate_noise(y, diagnostics=False):
    stats = noise_stats(y)
    scale = max(float(stats[-1, 0]), float(y.max())*.015, 1e-7)
    m, var, p0, n = stats.T
    m, var = m / scale, var / (scale*scale)
    weights = (n / max(n))**.43
    vmin = max(5e-7, min(var[0], var[1]))
    read0 = np.clip(np.sqrt(vmin) * 1.45, .0002, 1.50)
    gain0 = np.clip((var[-1]-vmin)/(m[-1]-m[0]+.001), .00015, 2.50)

    def res(param):
        g, s = np.exp(param)
        law = ClipLaw(g, s, 2.0)
        mv = np.interp(m, law.m, law.v)
        prob = np.interp(m, law.m, law.p0)
        return np.r_[weights*np.log((mv+1e-10)/(var+1e-10)),
                     3.0*weights*(prob-p0),
                     5.0*min(0, m[0]-law.m[0]) / max(.05, m[0])]

    fit = optimize.least_squares(res, np.log([gain0, read0]),
                                 bounds=(np.log([1e-5, 1e-5]), np.log([4., 4.])),
                                 diff_step=.002, loss='soft_l1', f_scale=.15,
                                 max_nfev=18, ftol=.0007)
    g, s = np.exp(fit.x)*scale
    if diagnostics:
        return g, s, stats
    return g, s


class Blur:
    def __init__(self, shape, psf):
        self.shape = shape
        self.sl = tuple(slice(0, d) for d in shape)
        self.full = tuple(fft.next_fast_len(max(n + k//2, k), real=True)
                          for n, k in zip(shape, psf.shape))
        # Rolling the PSF origin before transforming preserves asymmetry.
        kp = np.zeros(self.full, np.float32)
        kp[tuple(slice(0, k) for k in psf.shape)] = psf
        kp = np.roll(kp, tuple(-(k//2) for k in psf.shape), axis=(0, 1, 2))
        self.K = fft.rfftn(kp)
        self.Kt = self.K.conj()
        self.K2 = self.K.real**2 + self.K.imag**2
        self.L = sum(
            (2 - 2 * np.cos(2 * np.pi * f)).astype(np.float32).reshape(view)
            for f, view in [
                (fft.fftfreq(self.full[0]), (-1, 1, 1)),
                (fft.fftfreq(self.full[1]), (1, -1, 1)),
                (fft.rfftfreq(self.full[2]), (1, 1, -1)),
            ]
        )
        self.sens = np.maximum(self.adj(np.ones(shape, np.float32)), .05)
        self.flat = np.maximum(self.fwd(np.ones(shape, np.float32)), .05)

    def rfft(self, x):
        return fft.rfftn(x, s=self.full)

    def irfft(self, xf):
        return fft.irfftn(xf, s=self.full)

    def fwd(self, x):
        return self.irfft(self.K * self.rfft(x))[self.sl]

    def adj(self, y):
        return self.irfft(self.Kt * self.rfft(y))[self.sl]


def local_linear(y, B, law, sigma=1.4):
    # Reflection of the observation would put too little mass at the faces.
    smooth = ndi.gaussian_filter(y/B.flat, sigma)*B.flat
    b = np.maximum(law.inv(smooth), 0)
    bias = np.interp(b, law.t, law.bias).astype(np.float32)
    dm = np.interp(b, law.t, law.dm).astype(np.float32)
    v = np.interp(b, law.t, law.v).astype(np.float32)
    u = b + (y-b-bias)/dm
    w = dm*dm / v
    return u, w, b


def admm(y, B, law, lam=.012, niter=35, x0=None, deadline=np.inf, prior=None,
         pow=1.6, rho=.10, rho0=.11, sp=0., support=0., wt=None):
    """Weighted nonnegative least squares with an L2 curvature prior."""
    sl = B.sl
    if prior is not None:
        b = np.maximum(B.fwd(prior), 0)
        bi = np.interp(b, law.t, law.bias).astype(np.float32)
        dm = np.interp(b, law.t, law.dm).astype(np.float32)
        u = b + (y-b-bi)/dm
        w = dm**2 / np.interp(b, law.t, law.v).astype(np.float32)
    else:
        u, w, b = local_linear(y, B, law)
    w = w / np.median(w)
    if wt is not None:
        w *= wt
    amp = max(float(np.quantile(b, .985)), law.read*.5)
    denom = 1 / (rho0 * B.K2 + rho + lam * B.L**pow)
    Kd = (rho0 * B.Kt) * denom
    d0 = np.zeros(B.full, np.float32)
    d1 = np.zeros_like(d0)
    b0 = np.zeros_like(d0)
    v = np.zeros_like(d0)
    v[sl] = b / B.flat if x0 is None else x0
    b0[sl] = np.maximum(B.fwd(v[sl]), 0)
    wb = w / (w + rho0)
    q = wb * u
    rb = 1-wb
    if support:
        fac = 1/(1+support / (1e-3+(b/amp)**1.4))
    else:
        fac = 1.
    sp *= amp
    alpha = 1.65
    dr = rho * denom
    for i in range(niter):
        if time.monotonic() > deadline:
            break
        xf = B.rfft(b0-d0)*Kd + B.rfft(v-d1)*dr
        x = B.irfft(xf)
        b1 = B.irfft(xf * B.K)
        # Overrelaxed ADMM; outside the image there is no data term.
        b1 = alpha*b1+(1-alpha)*b0+d0
        x = alpha*x+(1-alpha)*v+d1
        b0[:] = b1
        b0[sl] = q+rb*b1[sl]
        v[sl] = np.maximum(x[sl]-sp, 0)*fac
        d0 = b1-b0
        d1 = x-v
    return v[sl].copy()
