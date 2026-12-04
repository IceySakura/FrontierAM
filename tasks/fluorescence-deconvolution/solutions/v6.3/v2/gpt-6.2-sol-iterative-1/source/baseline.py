"""Noise-adaptive, nonnegative fluorescence deconvolution."""
import os
import time

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
from scipy import fft, ndimage, special
from simplex2 import simplex_minimize


class Blur:
    def __init__(self, shape, psf):
        self.shape = tuple(fft.next_fast_len(n+k-1, real=True) for n,k in zip(shape,psf.shape))
        self.crop = tuple(slice(n) for n in shape)
        pad = np.zeros(self.shape, dtype=np.float32)
        pad[tuple(slice(k) for k in psf.shape)] = psf
        pad = np.roll(pad, tuple(-(k//2) for k in psf.shape), (0,1,2))
        self.freq = fft.rfftn(pad)
        self.adj = self.freq.conj()
        ones = np.ones(shape, dtype=np.float32)
        self.norm = self(ones)
        self.sensitivity = self(ones, True)

    def __call__(self, x, adj=False):
        v = fft.rfftn(x, s=self.shape)
        v *= self.adj if adj else self.freq
        return fft.irfftn(v, s=self.shape, overwrite_x=True)[self.crop]


_PROBITS = np.array([0., .08, .18, .30, .45, .58, .70, .80, .88, .94, .98, 1.])
_WIDTHS = np.diff(_PROBITS)


def noise_statistics(y):
    samples = []
    for axis in range(3):
        v = np.moveaxis(y, axis, 0)
        a,b,c = (v[i:i+len(v)-4,2:-2,2:-2] for i in (1,2,3))
        smooth = ndimage.gaussian_filter(v, (0,1.25,1.25))
        pilot = (smooth[:-4,2:-2,2:-2]+smooth[4:,2:-2,2:-2])*0.5
        samples.append(np.stack((pilot.ravel(),b.ravel(),(b==0).ravel(),((2*b-a-c)**2/6).ravel())))
    rows = np.concatenate(samples, axis=1)
    bins = np.rint(rows.shape[1]*_PROBITS).astype(int)
    rows = rows[:,np.argsort(rows[0],kind="stable")]
    return np.stack([rows[1:,i:j].mean(axis=1) for i,j in zip(bins[:-1],bins[1:])],axis=1)


class Moments:
    def __init__(self, gain, read):
        self.gain = gain
        self.read = read
        self.n = n = np.arange(min(120,int(7.5*read/gain)+2),dtype=np.float64)
        t = n * gain / read
        self.logfac = special.gammaln(n+1)
        self.p0 = p0 = special.ndtr(-t)
        pdf = np.exp(-.5*t*t) / np.sqrt(2*np.pi)
        self.dmean = a = read * (pdf-t*p0)
        self.dsec = read*read*((t*t+1)*p0-t*pdf)
        self.dslope = np.diff(np.r_[a,0])/gain

    def poisson(self, mu):
        a = mu[:,None]/self.gain
        return np.exp(-a+special.xlogy(self.n,a)-self.logfac)

    def at(self, mu):
        p = self.poisson(mu)
        mean = mu+p@self.dmean
        var = mu**2+self.gain*mu+self.read**2-p@self.dsec-mean**2
        return mean,var,p@self.p0,1+p@self.dslope

    def invert(self, b):
        mu = np.maximum(b-.4*self.read,1e-12)
        for _ in range(4):
            p = self.poisson(mu)
            mu = np.maximum(mu+(b-mu-p@self.dmean)/(1+p@self.dslope),1e-12)
        return mu


def estimate_noise(y):
    mean,zero,var = noise_statistics(y).astype(np.float64)
    p0 = np.mean(y==0)
    pos = y[y>0]
    sd = np.sqrt(max(var[0],0.))
    lo = max(1.e-6, .07*sd)
    hi = max(lo*3, 1.9*sd+.001)
    s0 = np.clip(.8*p0*np.quantile(pos,.075)/max(1e-5,.075*(1-p0)),lo,hi)
    g0 = np.clip((var[-2]-var[0])/max(1e-10,mean[-2]-mean[0]),.004,.16)
    low_fraction = np.count_nonzero(pos<.25*s0)/y.size
    w = np.array([.75,1,1,1,1,1,1,1,.85,.6,.37])

    def loss(theta):
        gain,read = np.exp(theta)
        if gain>.28 or gain<.0001 or read>hi*1.2 or read<lo*.25:
            return 1.e3
        model = Moments(gain,read)
        mu = model.invert(mean)
        m,v,p,_ = model.at(mu)
        z = np.log(np.maximum(v,1e-20)/np.maximum(var,1e-16))
        a = w*(np.where(z<0,.8,1.5)*abs(z)**1.8+(p-zero)**2/(.003+.012*zero)
               + np.maximum(m-mean,0)**2/np.maximum(v*.002,1e-15))
        r = 0.
        if p0>.08 and low_fraction*y.size>60:
            pn = _WIDTHS@model.poisson(mu)
            z0 = pn@model.p0
            delta = pn@special.ndtr(.25*s0/read-model.n*(gain/read))-z0
            r = 2*np.log(max(1e-6,delta*p0/max(z0,1e-20))/low_fraction)**2
        return np.sum(a)+r

    logpar = np.log([g0,s0])
    return np.exp(simplex_minimize(loss,logpar))


def wls(op,pilot,pseudo,var,psf,lam,pen,stop):
    bg = np.quantile(pilot[3:-3,3:-3,3:-3],.28)
    vref = np.quantile(var,.65)
    w = (vref/(vref*.30+var*.70)).astype(np.float32)
    w /= max(1.,float(w.max()))
    rms = np.sqrt(np.sum(psf**2,dtype=np.float64))
    sd = np.sqrt(vref)*rms / float(np.mean(w))
    sup = np.maximum(op(pilot,True)/op.sensitivity-bg,0)
    linear = (pen*sd)*np.exp(-sup/max(1.e-6,sd*2.2/rms))*op.sensitivity
    linear *= (1.+bg/(sd/rms+1e-6))**-.55
    target = op(w*pseudo, True)-linear
    x = np.maximum(pilot/np.maximum(op.norm,.04),0)
    old = x
    step = 1./(1+16*lam)
    for i in range(62):
        if i%4==0 and time.monotonic() >= stop:
            break
        z = np.maximum(x+((i-1.)/(i+2.5))*(x-old),0) if i else x
        reg = ndimage.laplace(ndimage.laplace(z,mode="nearest"),mode="nearest")
        grad = op(w*op(z),True)-target+(lam/9)*reg
        old,x = x,np.maximum(z-step*grad,0)
    return x


def photon_table(y, gain, read):
    nr,nm = 1024,512
    ymax = max(1e-6,float(y.max()))
    obs = np.linspace(0,ymax,nr,dtype=np.float32)
    mu = np.geomspace(1.e-7,max(.03,1.25*ymax),nm).astype(np.float32)
    n = np.arange(max(3,min(1200,int((ymax+8*read)/gain)+2)),dtype=np.float32)
    v = -.5*((obs[:,None]-gain*n)/read)**2
    a = np.exp(v-v.max(axis=1,keepdims=True))
    a[-1] = np.exp(special.log_ndtr(-n*gain/read))
    lp = special.xlogy(n,mu[:,None]/gain)-special.gammaln(n+1)
    b = np.exp(lp-lp.max(axis=1,keepdims=True))
    table = (a[:,1:]@b[:,:-1].T)/np.maximum(a@b.T,1.e-30)
    rows = np.minimum((y*((nr-1)/ymax)+.5).astype(np.intp),nr-2)
    rows[y==0] = nr-1
    return table,rows,np.log(mu[0]),(nm-1)/(np.log(mu[-1])-np.log(mu[0]))


def pg_deconvolve(op,y,pilot,gain,read,stop):
    table,row,lo,mult = photon_table(y,gain,read)
    x = np.maximum(pilot/np.maximum(op.norm,.04),.0002)
    for i in range(35):
        if i%4==0 and time.monotonic()>=stop:
            break
        col = np.clip((np.log(np.maximum(op(x),1.e-7))-lo)*mult,0,table.shape[1]-1.001)
        idx = col.astype(np.intp)
        r = table[row,idx]
        r += (table[row,idx+1]-r)*(col-idx).astype(np.float32)
        a = np.clip(op(r,True)/np.maximum(op.sensitivity,.04),.001,3.)
        x *= a**1.28
        x = .69*x+.31*ndimage.gaussian_filter(x,.61)
    return x


def solve(y,psf,deadline):
    if y.max()<=1e-8 or min(y.shape)<7:
        return y
    gain,read = estimate_noise(y)
    op = Blur(y.shape,psf)
    m = Moments(gain,read)
    mu = np.linspace(0,1.3*float(y.max())+1.e-5,1025)
    mean,var,_,slope = m.at(mu)
    pilot = np.interp(ndimage.gaussian_filter(y,1.05),mean,mu).astype(np.float32)
    d = np.interp(pilot,mu,slope).astype(np.float32)
    a = np.interp(pilot,mu,mean).astype(np.float32)
    pseudo = pilot+(y-a)/d
    v = np.maximum(np.interp(pilot,mu,var).astype(np.float32)/(d*d),1e-9)
    core = float(psf.max())
    peak = max(.020,float(np.quantile(pilot,.985)))
    noise = (gain*peak+read**2)/peak**2
    lam = np.clip((.068 + .40*core)*(noise/.23)**.43,.035,.56)
    if core>.20:
        lam *= 1.0+min(.40,5*read)
    run_pg = core < .145 and time.monotonic()+.21<deadline
    stop = deadline-(.16 if run_pg else .095)
    x = wls(op,pilot,pseudo,v,psf,lam,.30,stop)
    if run_pg and time.monotonic()+.11 < deadline:
        b = pg_deconvolve(op,y,pilot,gain,read,deadline-.080)
        frac = np.clip(.62-core*3.7,.15,.6)
        x = (1.-frac)*x+frac*b
    return x
