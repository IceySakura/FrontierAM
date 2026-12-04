"""Boundary-aware inverse features for the learned conditional prior."""
import numpy as np
from scipy import ndimage, special

from baseline import Blur, Moments, estimate_noise
from scipy import fft


def poisson_features(y, initial, g, s, variance_floor=.002):
    # Likelihood score and Fisher information for the censored photon/read-noise model.
    # Build a per-case table rather than enumerating photon counts at each voxel.
    s = float(max(s, .0015))
    g = float(max(g, .0005))
    imax = float(initial.max())
    ymax = float(max(np.max(y)*1.012,imax+6*np.sqrt(g*imax+s*s)+3*g,.032))
    ymin = max(.00018,min(.0048,s*.080+g*.028))
    n = np.arange(int(min(1200,max(5,(ymax+7*s)/g)))+2,dtype=np.float32)
    nz = 210
    nr = int(np.clip(2.0*ymax/s,400,872))
    loga = np.log(ymin)
    logb = np.log(max(ymin*1.2,imax*1.25+.002))
    mus = np.exp(np.linspace(loga,logb,nz,dtype=np.float32))
    yy = np.linspace(0,ymax,nr,dtype=np.float32)
    prob = np.exp(-.5*((yy[:,None]-g*n)/s)**2 - np.log(s*np.sqrt(2*np.pi)))* (ymax/(nr-1))
    prob[0] *= .5
    prob[-1] = special.ndtr(-g*n/s)
    logp = special.xlogy(n,mus[:,None]/g) - special.gammaln(n+1) - mus[:,None]/g
    photon = np.exp(logp)
    a = prob @ photon.T
    b = prob[:,1:] @ photon[:,:-1].T
    dif = b-a
    ip0 = np.sum(dif*(dif/np.maximum(a,1e-26)),axis=0) + 1e-9
    effvar = g*g/ip0
    vmax = (g*mus+s*s)*3.0
    effvar = np.clip(effvar,(g*mus+s*s)*.33,vmax)
    score = (dif/np.maximum(a,1e-28))*(effvar/g)
    score = np.clip(score,-np.maximum(mus*1.6,g*.6), 2.0*ymax)

    row = np.minimum(y*((nr-1)/ymax),nr-2.001)
    rix = row.astype(np.intp)
    wx = row-rix.astype(np.float32)
    rix[y==0]=nr-1
    rix1 = np.where(y==0,rix,rix+1)
    col = np.clip((np.log(np.maximum(initial,ymin))-loga)*((nz-1)/(logb-loga)),0,nz-1.001)
    cix = col.astype(np.intp)
    wy = col-cix.astype(np.float32)
    a0,a1 = score[rix,cix],score[rix1,cix]
    b0,b1 = score[rix,cix+1],score[rix1,cix+1]
    sa = a0+(a1-a0)*wx
    sb = b0+(b1-b0)*wx
    b = initial + sa + (sb-sa)*wy
    v0,v1 = effvar[cix],effvar[cix+1]
    v = v0+(v1-v0)*wy
    # A moment-based score provides a stable limit in the bright tails of the table.
    return b,v


class Inversion:
    def __init__(self, op, w, target):
        self.op = op
        self.w = w
        self.target = target
        self.h2 = op.freq.real**2+op.freq.imag**2
        t = [4*np.sin(np.pi*fft.fftfreq(n))**2 for n in op.shape[:-1]]
        t.append(4*np.sin(np.pi*fft.rfftfreq(op.shape[-1]))**2)
        self.ds = ((t[0][:,None,None]+t[1][None,:,None]+t[2][None,None,:])**2/9).astype(np.float32)
        self.sw = float(w.mean())

    def system(self, v, lam, damp):
        op = self.op
        p = op(self.w*op(v),True)
        return p+(lam/9)*ndimage.laplace(ndimage.laplace(v,mode='nearest'),mode='nearest')+damp*v

    def cg(self, x, lam, n, damp=.0008, tgt=None):
        if tgt is None:
            tgt = self.target
        op = self.op
        f = 1.0/(self.sw*self.h2+self.ds*lam+damp)

        def precon(r):
            a = fft.rfftn(r,s=op.shape)
            a *= f
            return fft.irfftn(a,s=op.shape,overwrite_x=True)[op.crop]

        r = tgt - self.system(x,lam,damp)
        d = precon(r)
        rz = np.sum(r*d)
        x = x.copy()
        for i in range(n):
            a = self.system(d,lam,damp)
            alpha = rz / max(1e-18,float(np.sum(d*a)))
            x += alpha*d
            r -= alpha*a
            if i+1==n:
                break
            z = precon(r)
            old=rz
            rz = np.sum(r*z)
            d = z + (rz / max(1e-18,float(old))) * d
        return x

    def projected(self, x, lam, n, target=None):
        if target is None:
            target=self.target
        old = x = np.maximum(x,0)
        step = 1/(float(self.w.max())+16*lam)
        for i in range(n):
            z = np.maximum(x + ((i-1.)/(i+2.5))*(x-old),0) if i else x
            q = self.system(z,lam,0)-target
            old,x = x,np.maximum(z-step*q,0)
        return x


def make_features(y, k, noise=None, mode=0, return_aux=False):
    g,s = estimate_noise(y) if noise is None else noise
    op = Blur(y.shape,k)
    mu = np.linspace(0,1.3*float(y.max())+1.e-5,770)
    mean,var,_,slope = Moments(g,s).at(mu)
    pilot = np.interp(ndimage.gaussian_filter(y,1.06),mean,mu).astype(np.float32)
    d = np.interp(pilot,mu,slope).astype(np.float32)
    a = np.interp(pilot,mu,mean).astype(np.float32)
    mb = pilot+(y-a)/d
    mv = np.maximum(np.interp(pilot,mu,var).astype(np.float32)/(d*d),1e-9)
    if mode!=2:
        pb,pv = poisson_features(y,pilot,g,s)
        eta = .77
        b,v = eta*pb+(1-eta)*mb, eta*pv+(1-eta)*mv
    else:
        b,v = mb,mv
    v0 = float(np.quantile(v,.65))
    w = v0/(v0*.37+v*.63)
    w /= max(1.,float(w.max()))
    target = op(w*b, True)
    covxyz = np.indices(k.shape,dtype=np.float32).reshape(3,-1)-4
    center = covxyz @ k.ravel()
    cov = (covxyz*k.ravel()) @ covxyz.T - np.outer(center,center)
    diag = np.maximum(np.diag(cov),0.)**.5
    core = float(k.max())
    q = np.quantile(pilot[2:-2,2:-2,2:-2],(.1,.44,.75,.95,.985,.997))
    peak = max(.016,float(q[4]))
    noise = (g*peak+s*s)/peak**2
    lam = np.clip((.057 + .37*core)*(noise/.23)**.45,.025,.62)
    inv = Inversion(op,w,target)
    x0 = pilot/np.maximum(.03,op.norm)
    mid = inv.cg(x0,float(lam),7)
    sharp = inv.cg(mid,float(lam)*.235,5)
    support = np.maximum(op(pilot,True)/op.sensitivity - q[1],0)
    lam1 = .28*np.sqrt(v0)*np.sqrt(np.sum(k*k))/float(w.mean())
    linear = lam1 * np.exp(-support/max(1e-6,np.sqrt(v0)*1.6))*op.sensitivity
    linear *= (1.+q[0]/(np.sqrt(v0)+1e-6))**-.45
    base = inv.projected(mid,float(lam)*.72,13,target-linear)
    scale = np.clip(.073+.72*(q[4]-q[1])+.38*q[1],.073,.56)
    if mode==1:
        z = np.clip(.3*base+.7*mid,0,None)
        p2 = np.maximum(op(z),0)
        residual = op(w*(b-p2),True)/np.maximum(.015,op.sensitivity)
    else:
        residual = op(w*(b-op(base)),True)/np.maximum(.015,op.sensitivity)
    features = np.stack([base/scale,mid/scale,(sharp-mid)/scale,x0/scale,
                         residual/scale,b/scale,np.sqrt(v)/scale,op.norm-1.,op.sensitivity-1.]).astype(np.float32,copy=False)
    stat = np.asarray([ np.log(g/.021),np.log(s/.027),np.log(scale/.13),np.log(core/.05),
                        *(diag-1.4),cov[0,1],cov[0,2],cov[1,2],*(center*4),
                        *((q[[0,1,2,3,5]]/scale - [.06,.12,.19,.52,1.38])*2.),
                        np.mean(y==0)*4-1.15,np.log(np.sqrt(v0)/scale+.010)+.98],dtype=np.float32)
    if return_aux:
        return features,stat,np.float32(scale), (op,inv,g,s,pilot,b,v,base,sharp,mid,lam,q)
    return features,stat,np.float32(scale)
