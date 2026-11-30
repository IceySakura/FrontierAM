"""Learn controls on active slices and correct them in the ambient space."""

import numpy as np
from scipy import linalg

from common import Quadratic, basis, gaussian, gradient, log, main_net, normal, normal_band, sobol, unit


def square_dist(x,y):
    return np.maximum(0.,np.sum(x*x,axis=1)[:,None]+np.sum(y*y,axis=1)-2.*(x@y.T))


class SliceKernel:
    def __init__(self,x,y,stretch,lam=.0001):
        self.fit = Quadratic(x,y,lam=.04)
        self.stretch = np.asarray(stretch,dtype=float)
        self.inv = 1/self.stretch
        self.a = x * self.inv
        self.scales = (.54,1.15,2.4)
        self.weights = (.28,.8,.65)
        cov = self.kernel(x)
        cov.flat[::len(x)+1] += lam
        self.coeff = linalg.solve(cov,y-self.fit(x),assume_a="pos",check_finite=False)
        mean = np.zeros(len(x))
        for w,sc in zip(self.weights,self.scales):
            ell = self.stretch*sc
            m = np.prod(ell/np.sqrt(1+ell*ell))
            mean += w*m*np.exp(-.5*np.sum(x*x/(1+ell*ell),axis=1))
        self.center = float(self.fit.center + self.coeff@mean)

    def kernel(self,x):
        r = square_dist(x*self.inv,self.a)
        w0,w1,w2 = self.weights
        a,b,c = self.scales
        return w0*np.exp(-.5/a**2*r)+w1*np.exp(-.5/b**2*r)+w2*np.exp(-.5/c**2*r)

    def __call__(self,x):
        out = self.fit(x)
        for j in range(0,len(x),768):
            out[j:j+768] += self.kernel(x[j:j+768])@self.coeff
        return out


class ConditionalSpline:
    """A smooth control given as a mixture of Gaussian ridge sections."""
    def __init__(self,x,y,V,sv,k):
        self.V = V
        rel = np.clip((sv[0]/np.maximum(.09,sv[:k]))**.28,1.,1.8)
        ell = (.38 if k<=3 else .56)*rel
        self.model = SliceKernel(x,y,ell)

    def __call__(self,z):
        return self.model(z@self.V)

    @property
    def center(self):
        return self.model.center


def fit_slice(s,V,sv,k):
    d = s.d
    n0 = 896 if k<=3 else 1200
    n1 = 384 if k<=3 else 448
    n2 = 128
    # The wider cloud is for extrapolation, whereas the dense core is for the
    # part of the slice that receives appreciable Gaussian mass.
    t0 = normal(s.rng,n0,k)
    t1 = 1.54*normal(s.rng,n1,k)
    t2 = 1.6*(2*sobol(s.rng,n2,k)-1)
    x = np.vstack((t0,t1,t2))
    z = x@V[:,:k].T
    y = s.query(z)
    return ConditionalSpline(x,y,V[:,:k],sv,k)


def complete_basis(V,k,q):
    d = len(V)
    rows = np.zeros((d+1,d))
    beta = q.coeff
    rows[0] = beta[:d]
    H = np.diag(np.sqrt(2)*beta[d:2*d])
    if q.full:
        H[q.tr]=beta[2*d:]
        H += np.triu(H,1).T
    rows[1:] = H
    R = V.copy()
    R[:,k:] = R[:,k:]@basis(rows@R[:,k:])
    return R


def estimate_slice(s,x,y,n,V,sv,k,g=None,axis_alpha=None):
    cv = None
    bg = None
    if k==3 and g is not None:
        from active import fit_active,train_again

        act = fit_active(s,V,g,axis_alpha=axis_alpha)
        if act is not None:
            pred,V,mu = act
            rerun = None if axis_alpha is not None else train_again(s,pred,V,x,y,n)
            if rerun is not None:
                pred,bg,mu = rerun
            cv = SliceView(pred,V[:,:k],mu)
    if cv is None:
        if s.remaining<4700:
            return None
        cv = fit_slice(s,V,sv,k)
    if bg is None:
        nadd = 768 if s.d<=32 else 1536
        x0 = normal(s.rng,nadd,s.d)@V.T
        y0 = s.query(x0)
        z0 = np.vstack((x[:n],x0))
        v0 = np.r_[y[:n],y0]-cv(z0)
        bg = Quadratic(z0,v0,lam=.018)
    V = complete_basis(V,k,bg)
    mean = bg.center+cv.center
    higher = None
    if 'z0' in locals():
        from higher import HigherHermite

        higher = HigherHermite(z0,v0-bg(z0),V[:,k:],size=7)

    def predict(z):
        return cv(z)+bg(z)+(higher(z) if higher is not None else 0.)

    nv = min(128,s.remaining//22)
    xv = s.rng.standard_normal((nv,s.d))
    xx = np.vstack((xv, xv*np.r_[np.ones(k),-np.ones(s.d-k)]))
    zv = xx@V.T
    yv = s.query(zv)
    yp = predict(zv)
    res = yv-yp
    risk = res.var()/max(1.e-20,yv.var())
    if risk > .80:
        return None
    # Paired samples share the fitted active coordinates. Use the pairing only
    # when cancellation is large enough to pay for halving their count.
    a,b = res[:nv],res[nv:]
    corr = float(np.mean((a-a.mean())*(b-b.mean()))/max(1.e-20,res.var()))
    together = corr < -.22
    log("slice control",k,"relative residual variance",round(float(risk),4),"paired",together,
        "covariance",round(corr,4))
    # A little extra spread on the structural coordinates makes the weighted
    # residual smaller near the inverse-normal singularities.
    t0 = np.mean(res*res) + 1.e-20
    shell = float(np.mean(res*res*np.sum(xx[:,:k]**2,axis=1))/(k*t0))
    spread = float(np.clip(1.+.24*(shell-1),1.07,1.38))
    band = None
    if isinstance(cv,SliceView):
        from active import BumpControl,HingeControl

        obj = cv.pred
        if isinstance(obj,BumpControl):
            def candidates(t):
                _,a,w = obj.parts(t[:,1:3])
                return a-2.3*w-.16,a+2.3*w+.16
            aa,bb=candidates(xx)
            keep=(xx[:,0]>aa)&(xx[:,0]<bb)
            if float(np.mean(keep*res*res))>.65*t0 and np.mean(keep)<.63:
                band=candidates
        elif isinstance(obj,HingeControl):
            def candidates(t):
                _,a,_ = obj.parts(t[:,1:3])
                return a-.44,np.full(len(t),np.inf)
            aa,bb=candidates(xx)
            keep=xx[:,0]>aa
            if float(np.mean(keep*res*res))>.92*t0 and np.mean(keep)<.72:
                band=candidates
    pred_var=np.var(yp)
    coeff=float(np.clip(np.mean((yp-yp.mean())*(yv-yv.mean()))/max(1.e-20,pred_var),.74,1.22))
    center_resid=float(np.mean(yv-coeff*yp))
    nmain = s.remaining
    total,count = 0.,0.
    while nmain >= 64 and s.seconds_left>4.5:
        m = min(8192,1<<(nmain.bit_length()-1))
        uu=main_net(s.rng,m//2 if together else m,s.d)
        tt=gaussian(uu)
        axis=0 if band is None else 1
        s2=np.sum(tt[:,axis:k]**2,axis=1)
        weight=spread**(k-axis)*np.exp(-.5*(spread*spread-1)*s2)
        tt[:,axis:k]*=spread
        if band is not None:
            lo,hi=band(tt)
            tt[:,0],w=normal_band(uu[:,0],lo,hi)
            weight*=w
        if together:
            tt = np.vstack((tt,tt*np.r_[np.ones(k),-np.ones(s.d-k)]))
            weight=np.r_[weight,weight]
        z = tt@V.T
        raw = s.query(z)
        vals = weight*(raw-coeff*predict(z)-center_resid)+coeff*mean+center_resid
        mass = m**1.34
        total += mass*vals.mean()
        count += mass
        nmain -= m
        s.backup = float(total/count)
    return total/count if count else None


class SliceView:
    def __init__(self,pred,V,mu):
        self.pred,self.V,self.center = pred,V,mu

    def __call__(self,z):
        return self.pred(z@self.V)


def kink_plane(s,g,V):
    d = s.d
    nv = min(20,(s.remaining-6800)//(2*d+60))
    if nv<7:
        return None
    avg = np.mean(g,axis=0)
    if np.linalg.norm(avg)>.22*np.sqrt(np.mean(np.sum(g*g,axis=1))):
        v = np.broadcast_to(unit(avg),(nv,d))
    else:
        # Two axes and several nearby directions avoid a nearly tangent pilot.
        dd = np.vstack((np.eye(2),unit(s.rng.standard_normal((nv-2,2)))))
        v = dd@V[:,:2].T
    x = normal(s.rng,nv,d)*1.04
    x -= np.sum(x*v,axis=1)[:,None]*v
    t = np.arange(-6,7)*.61
    pts = x[:,None,:]+t[None,:,None]*v[:,None,:]
    fw = s.query(pts.reshape(-1,d)).reshape(nv,len(t))
    sl = np.diff(fw,axis=1)/.61
    df = np.diff(sl,axis=1)
    k = np.argmax(abs(df),axis=1)
    n = np.arange(nv)
    use = np.abs(df[n,k])>.13
    if np.sum(use)<6:
        return None
    x,v,k,sl = x[use],v[use],k[use],sl[use]
    n = np.arange(len(x))
    ll,rr = t[k],t[k+2]
    dl,dr = sl[n,np.maximum(0,k-1)],sl[n,np.minimum(len(t)-2,k+2)]

    def deriv(tt,delta):
        w = x + tt[:,None]*v
        z = w+delta*v
        f = s.query(np.vstack((w,z)))
        return (f[len(x):]-f[:len(x)])/delta

    for _ in range(9):
        mm = .5*(ll+rr)
        ds = deriv(mm,5.e-5)
        left = abs(ds-dl)<abs(ds-dr)
        ll[left],dl[left] = mm[left],ds[left]
        rr[~left],dr[~left] = mm[~left],ds[~left]
    d0,d1 = deriv(ll-.0025,2.e-4),deriv(rr+.0025,2.e-4)
    ok = (abs(d1-d0)>.145)&(abs(d1-d0)> .42*np.maximum(.05,abs(dr-dl)))
    if np.sum(ok)<6:
        return None
    v,x,ll,rr = v[ok],x[ok],ll[ok],rr[ok]
    l = x+(ll-.0025)[:,None]*v
    r = x+(rr+.0025)[:,None]*v
    gg = gradient(s,np.vstack((l,r)),h=.00019)
    G = gg[len(l):]-gg[:len(l)]
    mag = np.linalg.norm(G,axis=1)
    G = G[mag>.16]
    if len(G)<6:
        return None
    uu,sv,vt = linalg.svd(unit(G),full_matrices=True,check_finite=False)
    dim = None
    best = 1.
    for j in range(2,min(6,len(sv)-1)):
        if sv[j]<.15*sv[0] and sv[j]<.29*sv[j-1]:
            ratio = sv[j]/sv[j-1]
            if ratio<best:
                dim,best = j,ratio
    log("kink stencils",len(G),"spectrum",np.round(sv[:8],4),"rank",dim)
    if dim is None:
        return None
    W = vt.T
    a = avg@W[:,:dim]
    a /= max(.000001,np.linalg.norm(a))
    alpha = None
    if dim==3 and np.linalg.norm(avg)>.24*np.sqrt(np.mean(np.sum(g*g,axis=1))):
        jj = G@W[:,:dim]
        jf = jj - np.mean(jj,axis=0)
        _,ss,z = linalg.svd(jf,check_finite=False)
        theta = z[-1]*np.copysign(1.,z[-1]@a)
        aa = float(np.median(jj@theta))
        if (ss[-1]<.025*ss[-2] and ss[-2]>.06 and theta@a>.44 and
                .33<aa<1.75 and np.mean(np.abs(jj@theta-aa)<.035*aa)>.91):
            alpha = aa
            a = theta
            log("distinct constant-slope direction",round(aa,5))
    if np.linalg.norm(avg)>.21*np.sqrt(np.mean(np.sum(g*g,axis=1))):
        W[:,:dim] = W[:,:dim]@basis(g@W[:,:dim],first=a)
    return W,dim,alpha


def pulse_plane(s,x,y,n,v):
    """Use gradients on both sides of high points to see a narrow ridge."""
    d=s.d
    if s.remaining<9000 or n<192:
        return None
    f=y[:n]
    cut=np.quantile(f,.970)
    base=np.median(f)
    top=np.flatnonzero(f>=cut)
    count=min(24 if d<=32 else 20,len(top))
    if count<10 or cut-base<.74:
        return None
    ii=s.rng.choice(top,size=count,replace=False)
    z=x[ii]
    ys=s.query(np.vstack((z-.52*v,z+.52*v)))
    a,b=ys[:count],ys[count:]
    if np.median(f[ii]-np.maximum(a,b))<.28*(cut-base)+.20:
        return None
    # Compression by the Hessian's action along a rapidly varying axis.
    h=.045
    zp=np.vstack((z-h*v,z+h*v))
    p=gradient(s,zp,h=.0025)
    dif=p[:count]-p[count:]
    strength=np.linalg.norm(dif,axis=1)
    keep=strength>=max(.15,np.quantile(strength,.27))
    if np.sum(keep)<8:
        return None
    uu,sv,vv=linalg.svd(unit(dif[keep]),full_matrices=True,check_finite=False)
    if sv[2]<.10*sv[0] or sv[3]>.42*sv[2]:
        return None
    W=vv.T
    q=unit(dif[keep])@W[:,:3]
    q*=np.copysign(1.,dif[keep]@v)[:,None]
    w0=W[:,:3]@basis(q,first=np.mean(q,axis=0))
    W[:,:3]=w0
    log("pulse plane",np.round(sv[:6],4))
    return W,sv[:3]


def smooth(s,x,y,n,g):
    if s.remaining<5100 or len(g)<8:
        return None
    _,sv,W = linalg.svd(g,full_matrices=True,check_finite=False)
    v = W.T
    ks = []
    for j in (2,3,4,5):
        if j<len(sv) and sv[j]<.39*sv[j-1] and sv[j-1]>.18 and sv[j]<.25*sv[0]:
            ks.append(j)
    req = np.sum(sv[:min(4,len(sv))]**2) > .74*np.sum(sv**2)
    if req and s.remaining>9300:
        test = kink_plane(s,g,v)
        if test is not None:
            v,k,alpha = test
            vv = np.linalg.norm(g@v[:,:k],axis=0)
            return estimate_slice(s,x,y,n,v,vv,k,g,axis_alpha=alpha)
    if not ks or max(ks)<=2:
        ridge_test=pulse_plane(s,x,y,n,v[:,0])
        if ridge_test is not None:
            vv,vv_s=ridge_test
            return estimate_slice(s,x,y,n,vv,vv_s,3,g)
    if not ks:
        return None
    k = 3 if 3 in ks and (2 in ks or sv[2]>.09*sv[0]) else ks[0]
    if k>=s.d-1 or s.remaining<5650:
        return None
    return estimate_slice(s,x,y,n,v,sv,k,g)
