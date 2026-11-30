"""Analytic conditional controls fitted on a learned three-dimensional slice."""

import math

import numpy as np
from scipy import linalg
from scipy.special import ndtr, roots_legendre

from common import Quadratic, basis, gaussian, log, main_net, normal, sobol
from common import ridge


def _kernel(x,t):
    rr = np.maximum(0.,np.sum(x*x,axis=1)[:,None]+np.sum(t*t,axis=1)-2*x@t.T)
    return .40*np.exp(-.42*rr)+.45*np.exp(-1.65*rr)+.15*np.exp(-5.5*rr)+.10


class Regression2:
    def __init__(self,x,y,lam=.001):
        self.x = x
        self.med = np.median(y,axis=0)
        K = _kernel(x,x)
        K.flat[::len(x)+1] += lam
        self.beta = linalg.solve(K,y-self.med,assume_a="pos",check_finite=False)

    def __call__(self,x):
        if len(x)<3000:
            return self.med+_kernel(x,self.x)@self.beta
        return np.vstack([self(x[i:i+2560]) for i in range(0,len(x),2560)])


def _first_jet(s,V,t):
    n = 14
    h = .16
    e = np.eye(3)
    ii,jj = np.triu_indices(3,1)
    uv = normal(s.rng,n,3)
    uv[:,0] = t
    z = uv[:,None,:]+np.vstack((np.zeros((1,3)),e,-e,e[ii]+e[jj]))[None,:,:]*h
    f = s.query((z.reshape(-1,3)@V.T)).reshape(n,-1)
    H = np.zeros((n,3,3))
    d = np.arange(3)
    H[:,d,d] = (f[:,1:4]+f[:,4:7]-2*f[:,:1])/h**2
    w = (f[:,7:] - f[:,1+ii] - f[:,1+jj] + f[:,:1])/h**2
    H[:,ii,jj],H[:,jj,ii] = w,w
    return H


def _direction(s,V):
    h = _first_jet(s,V,4.5)-np.median(_first_jet(s,V,-4.5),axis=0)[None,:,:]
    H = h.reshape(-1,3)
    _,sv,q = linalg.svd(H,check_finite=False)
    v = q[-1]*np.copysign(1.,q[-1,0])
    if v[0]>.83 and sv[2]<.56*sv[1]:
        W = V@basis(H,first=v)
        return W
    return V


def _density(t):
    return np.exp(-.5*t*t)/math.sqrt(2*math.pi)


class HingeControl:
    def __init__(self,m,ratio):
        self.m,self.ratio = m,ratio

    def parts(self,w):
        z = self.m(w)
        beta = np.clip(z[:,0],.14,6.)
        h = np.clip(z[:,1],-6.,6.)
        delta = np.clip(z[:,2],0.,4.)
        return beta,h-(1-self.ratio)*delta,h+self.ratio*delta

    def __call__(self,x):
        a,b,c = self.parts(x[:,1:3])
        t = x[:,0]
        return a*(self.ratio*np.maximum(t-b,0)+(1-self.ratio)*np.maximum(t-c,0))

    def means(self,w):
        a,b,c = self.parts(w)
        return a*(self.ratio*(_density(b)-b*ndtr(-b))+(1-self.ratio)*(_density(c)-c*ndtr(-c)))

    def training_parameters(self,x):
        a,b,c = self.parts(x[:,1:3])
        return np.column_stack((a,self.ratio*b+(1-self.ratio)*c,c-b))

    def derivatives(self,x):
        a,b,c = self.parts(x[:,1:3])
        t = x[:,0]
        r = self.ratio
        u,v = (t>b).astype(float),(t>c).astype(float)
        return np.column_stack((r*np.maximum(t-b,0)+(1-r)*np.maximum(t-c,0),
                                -a*(r*u+(1-r)*v),a*r*(1-r)*(u-v)))


class BumpControl:
    def __init__(self,m):
        self.m = m

    def parts(self,w):
        p = self.m(w)
        return np.clip(p[:,0],.0,8.),np.clip(p[:,1],-5.2,5.2),np.clip(p[:,2],.075,.9)

    def __call__(self,x):
        a,b,c = self.parts(x[:,1:3])
        return a*np.exp(-.5*((x[:,0]-b)/c)**2)

    def means(self,w):
        a,b,c = self.parts(w)
        var = 1+c*c
        return (a*c/np.sqrt(var))*np.exp(-.5*b*b/var)

    def training_parameters(self,x):
        return np.column_stack(self.parts(x[:,1:3]))

    def derivatives(self,x):
        a,h,s = self.parts(x[:,1:3])
        t = (x[:,0]-h)/s
        v = np.exp(-.5*t*t)
        return np.column_stack((v,a*v*t/s,a*v*t*t/s))


def _sphere(w):
    v = ndtr(w)
    b = 2*v[:,0]-1.
    ang = 2*math.pi*v[:,1]
    rad = np.sqrt(np.maximum(0.,1-b*b))
    return np.column_stack((b,rad*np.cos(ang),rad*np.sin(ang)))


class DomeControl:
    def __init__(self,c,u,f,amp):
        self.c,self.u,self.amp = c,u,amp
        self.trend = np.median(f,axis=0)
        M = self.kernel(u)
        M.flat[::len(u)+1] += .0075
        self.coef = linalg.solve(M,f-self.trend,assume_a="pos",check_finite=False)
        d,w = roots_legendre(24)
        self.t,self.w = .5*(d+1),.5*w

    def kernel(self,u):
        d = u@self.u.T
        return .76*np.exp(2.2*(d-1))+.45*np.exp(8.3*(d-1))+.22*np.exp(24*(d-1))

    def parts(self,u):
        p = self.trend+self.kernel(u)@self.coef
        return np.clip(p[:,0],-2.4,2.4),np.clip(p[:,1],.007,30.)

    def __call__(self,x):
        z=x-self.c
        r=np.linalg.norm(z,axis=1)
        a,b=self.parts(z/np.maximum(r,1.e-20)[:,None])
        return np.maximum(0.,self.amp-a*r-b*r*r)

    def means(self,w):
        u=_sphere(w)
        a,b=self.parts(u)
        R=np.minimum(14.5,2*self.amp/(a+np.sqrt(a*a+4*b*self.amp)))
        rr=R[:,None]*self.t
        t=np.exp(-.5*(rr*rr+(self.c@self.c))-(u@self.c)[:,None]*rr)
        r=(np.maximum(0.,self.amp-a[:,None]*rr-b[:,None]*rr*rr)*rr*rr*t)@self.w
        return (2./math.pi)**.5*R*r


def fit_dome(s,V):
    k=3
    q = normal(s.rng,176,k)*.94
    val = s.query(q@V.T)
    c = q[np.argmax(val)].copy()
    ymax = float(np.max(val))
    e = np.eye(k)
    for j,h in enumerate((.36,.22,.14,.086,.051)):
        vv = np.r_[c[None,:]+h*e,c[None,:]-h*e]
        f = s.query(vv@V.T)
        d2 = f[:k]+f[k:]-2*ymax
        est = c+np.clip(-.5*h*(f[:k]-f[k:])/np.minimum(-.00001,d2),-h,h)
        v = s.query(est[None,:]@V.T)[0]
        m = np.argmax(f)
        if v>max(ymax,f[m]):
            c,ymax=est,float(v)
        elif f[m]>ymax:
            c,ymax=vv[m],float(f[m])
    if np.linalg.norm(c)>2.50:
        return None,V
    n = min(268, (s.remaining-4250)//9)
    if n<88:
        return None,V
    u=_sphere(normal(s.rng,n,2))
    R=np.array([.33,.68,1.02,1.40,1.82,2.33,3.10,4.35,5.80])
    zz=c+R[None,:,None]*u[:,None,:]
    yf=s.query(zz.reshape(-1,3)@V.T).reshape(n,len(R))
    q=Quadratic(zz[:,-2:,:].reshape(-1,3),yf[:,-2:].ravel(),lam=.033)
    amp=float(ymax-q(c[None,:])[0])
    if not .45<amp<4.7:
        return None,V
    err = yf-q(zz.reshape(-1,3)).reshape(yf.shape)
    err -= np.clip(np.mean(err[:,-2:],axis=1),-.20,.20)[:,None]
    y = amp-err
    sel = (err>.13*amp)&(R[None,:]>=.62)
    var = np.maximum(1.e-6,np.sum(sel*R[None,:]**4,axis=1))
    cv = np.sum(sel*y*R[None,:]**2,axis=1)/var
    cv = np.where(var>1.e-5,np.clip(cv,.014,10.),amp/(1.4**2))
    P=np.column_stack((R,R*R))
    fit=np.column_stack((np.zeros(n),cv))
    for _ in range(3):
        pred=amp-fit@P.T
        wgt=np.where((pred>-.04*amp)|(err>.16*amp),1.0,0.0)
        wgt[:,0]*=.48
        C=np.einsum("qi,ni,ri->nqr",P.T,wgt,P.T)
        C+=np.diag([.46,.11])[None,:,:]
        target = (wgt*y)@P
        target[:,1]+=.11*cv
        z=np.linalg.solve(C,target[:,:,None])[:,:,0]
        fit[:,0]=np.clip(z[:,0],-1.4,1.4)
        fit[:,1]=np.clip(z[:,1],.014,15.)
    keep=np.mean(err[:,1]>.055*amp)
    if keep<.61:
        return None,V
    log("active dome","height",round(amp,4),"center",np.round(c,3))
    return DomeControl(c,u,fit,amp),V


class AdjustedModel:
    def __init__(self,prior,t,coef):
        self.prior,self.t,self.coef = prior,t,coef

    def __call__(self,x):
        return self.prior(x)+_kernel(x,self.t)@self.coef


def train_again(s,pred,V,x,y,n):
    if isinstance(pred,DomeControl):
        return None
    d = s.d
    nadd = min(1450 if d<=32 else 1216,max(0,s.remaining-3700))
    if nadd<210:
        return None
    za = normal(s.rng,nadd,d)
    par = pred.training_parameters(za)
    isb = isinstance(pred,BumpControl)
    if isb:
        near = np.arange(nadd)<int(.72*nadd)
        za[near,0] = par[near,1]+par[near,2]*1.28*za[near,0]
    else:
        near = np.arange(nadd)<int(.62*nadd)
        za[near,0] = par[near,1]+.91*za[near,0]
    z = za@V.T
    f = s.query(z)
    xx = np.vstack((x[:n],z))
    ff = np.r_[y[:n],f]
    uu = np.vstack((x[:n]@V[:,:3],za[:,:3]))
    xx2 = uu[:,1:3]
    g = np.linspace(-2.8,2.8,9)
    t = np.column_stack((np.repeat(g,len(g)),np.tile(g,len(g))))
    K = _kernel(xx2,t)
    b0 = pred.m
    pad = np.r_[np.full(len(t),.0019),np.full(len(t),.0011),np.full(len(t),.007)]
    model = pred
    coef = np.zeros((len(t),3))
    for _ in range(3):
        delta = ff-model(uu)
        bg = Quadratic(xx,delta,lam=.015)
        err = delta-bg(xx)
        a = model.derivatives(uu)
        F = np.column_stack(tuple(K*a[:,j,None] for j in range(3)))
        corr = ridge(F,err,pad).reshape(3,-1).T
        beta = .68 if isb else .82
        # Bound the changes on the observed slices before extrapolating.
        scale = np.max(np.quantile(np.abs(K@corr),.98,axis=0)/np.array([.85,.39,.34]))
        coef += corr*beta/max(1.,scale)
        new = AdjustedModel(b0,t,coef)
        model = BumpControl(new) if isb else HingeControl(new,pred.ratio)
    bg = Quadratic(xx,ff-model(uu),lam=.015)
    risk0 = np.mean((ff-bg(xx)-pred(uu))**2)
    risk1 = np.mean((ff-bg(xx)-model(uu))**2)
    log("slice refit","residual fraction",round(float(risk1/max(1e-20,risk0)),4))
    mu = 0.
    w = gaussian(main_net(s.rng,32768,2))
    for j in range(0,len(w),2048):
        mu += model.means(w[j:j+2048]).sum()
    return model,bg,float(mu/len(w))


def _base_curve(t,y,peak=None):
    """Smooth reference from the outer nodes or the low side of a slice."""
    A = np.column_stack((np.ones(len(t)),t,t*t))
    if peak is None:
        x = t[:2]
        slope = np.clip((y[:,1]-y[:,0])/(x[1]-x[0]),-.15,.15)
        cen = np.mean(y[:,:2],axis=1)-np.mean(x)*slope
        return cen[:,None]+slope[:,None]*t[None,:],cen,slope,np.zeros(len(cen))
    dev = abs(t[None,:]-peak[:,None])
    w = (dev>1.0).astype(float)
    # Robust fit on the parts of the line outside the tentative pulse.
    if len(t)>5:
        mass = np.quantile(y,.50,axis=1)
        w *= (y < mass[:,None]+.14)
    allw = np.einsum("qi,ni,ri->nqr",A.T,w,A.T)
    allw += np.diag([.0001,.35,3.5])[None,:,:]
    rhs = (w*y)@A
    c = np.linalg.solve(allw,rhs[:,:,None])[:,:,0]
    return c@A.T,c[:,0],c[:,1],c[:,2]


def fit_hinge(s,V,axis_alpha=None):
    W=V if axis_alpha is not None else _direction(s,V)
    m = min(236,(s.remaining-3600)//16)
    if m<95:
        return None,W
    w = normal(s.rng,m,2)*1.15
    t = np.array([-4.3,-2.8,-1.7,-.8,-.08,.58,1.31,2.18,3.35,4.7])
    z = w@W[:,1:].T
    y = s.query((z[:,None,:]+t[None,:,None]*W[:,0]).reshape(-1,s.d)).reshape(m,-1)
    base,*_ = _base_curve(t,y)
    f = y-base
    slopes = np.diff(f,axis=1)/np.diff(t)
    A = np.quantile(slopes[:,-3:],.60,axis=1)
    ga = float(np.median(A))
    if not np.isfinite(ga) or ga<.18 or np.quantile(A,.15)<.05:
        return None,W
    A = np.clip(.70*A+.30*ga,.25*ga,2.*ga)
    if axis_alpha is not None and .75*ga<axis_alpha<1.28*ga:
        A[:] = axis_alpha
    else:
        axis_alpha=None
    h0 = np.clip(np.median(t[None,-2:]-f[:,-2:]/A[:,None],axis=1),-4.,4.)
    ypre = A[:,None]*np.maximum(t[None,:]-h0[:,None],0.)
    scale = float(np.median(np.max(f-ypre,axis=1)))
    lam = .43
    if scale<.030:
        delta = np.zeros(len(w))
    else:
        est = (f/A[:,None] - lam*(t[None,:]-h0[:,None]))/(lam*(1-lam))
        active = (f > ypre+.012+.032*ga)&(t[None,:]>-2.7)&(t[None,:]<3.3)
        wgt = active * np.exp(-.15* t[None,:]**2)
        delta = np.maximum(0.,np.sum(wgt*est,axis=1)/np.maximum(1.e-3,wgt.sum(axis=1)))
    ok = (delta<.43)&(abs(h0)<3.35)
    if np.any(ok):
        dz = np.array([-.42,-.19,.19,.42])
        zz = z[ok,None,:]+(h0[ok,None]+dz[None,:])[:,:,None]*W[:,0]
        u = s.query(zz.reshape(-1,s.d)).reshape(-1,4)
        p,q = (u[:,1]-u[:,0])/.23,(u[:,3]-u[:,2])/.23
        gap = q-p
        adj = ((u[:,1]+.19*p)-(u[:,2]-.19*q))/np.maximum(.12,gap)
        j = np.flatnonzero(ok)
        yes = (abs(adj)<.178)&(gap>.26*ga)&(gap<1.7*ga)
        j = j[yes]
        h0[j] += .93*adj[yes]
        A[j] = .18*A[j]+.82*gap[yes]
        delta[j] *= .25
        if axis_alpha is not None and len(j)>=12:
            zz=z[j,None,:]+(h0[j,None]+np.array([-.15,-.064,.064,.15]))[:,:,None]*W[:,0]
            fnew=s.query(zz.reshape(-1,s.d)).reshape(-1,4)
            ll=(fnew[:,1]-fnew[:,0])/.086
            rr=(fnew[:,3]-fnew[:,2])/.086
            gap=rr-ll
            step=fnew[:,1]+.064*ll-(fnew[:,2]-.064*rr)
            good=(abs(step)<.059*axis_alpha)&(abs(gap-axis_alpha)<.14*axis_alpha)
            h0[j[good]]+=step[good]/gap[good]
            A[j[good]]=axis_alpha
            delta[j[good]]=0.
    cols = (A,h0,np.clip(delta,0,5.))
    est = Regression2(w,np.column_stack(cols),lam=.009 if scale>.06 else .0034)
    log("active hinge",round(ga,4),"double",round(float(scale),4))
    return HingeControl(est,lam),W


def bump_direction(s,V):
    m = 28
    x = 1.28*normal(s.rng,m,2)
    center = x@V[:,1:].T
    v = V[:,0]
    t = np.arange(-8,9)*.46
    y = s.query((center[:,None,:]+t[None,:,None]*v).reshape(-1,s.d)).reshape(m,-1)
    j = np.argmax(y,axis=1)
    p = t[j]
    ok = (j>0)&(j<len(t)-1)&((np.max(y,axis=1)-np.median(y,axis=1))>.83)
    if np.sum(ok)<10:
        return V
    center,p = center[ok],p[ok]
    for eta in (.16,.09,.035):
        yy = s.query((center[:,None,:]+(p[:,None]+np.array([-eta,0.,eta])[None,:])[:,:,None]*v
                      ).reshape(-1,s.d)).reshape(-1,3)
        curvature = yy[:,0]+yy[:,2]-2*yy[:,1]
        p += np.where(curvature<0,np.clip(-.5*eta*(yy[:,2]-yy[:,0])/np.minimum(-.0001,curvature),
                                         -eta,eta),0.)
    z = center+p[:,None]*v
    # At a centered Gaussian pulse, H v is a scaled surface normal.
    h = .006
    b = np.vstack((np.zeros((1,3)),np.eye(3),-np.eye(3),
                   np.array([[1.,1.,0.],[1.,0.,1.]])))@V.T
    f = s.query((z[:,None,:]+h*b[None,:,:]).reshape(-1,s.d)).reshape(-1,len(b))
    e0 = (f[:,1]+f[:,4]-2*f[:,0])/h**2
    ei = (f[:,7:]-f[:,1:2]-f[:,2:4]+f[:,:1])/h**2
    ok = e0< -8.
    if np.sum(ok)<9:
        return V
    nr = -np.column_stack((e0[ok],ei[ok]))/np.sqrt(-e0[ok,None])
    nr = nr[np.linalg.norm(nr,axis=1) < 2.2*np.median(np.linalg.norm(nr,axis=1))]
    if len(nr)<7:
        return V
    _,sr,W = linalg.svd(nr-nr.mean(axis=0),check_finite=False)
    u = W[-1]*np.copysign(1.,W[-1,0])
    if u[0]>.65 and sr[-1]<.60*sr[-2]:
        log("pulse axis",np.round(u,3))
        return V@basis(nr,first=u)
    return V


def fit_bump(s,V):
    if s.remaining>8000:
        V = bump_direction(s,V)
    m = min(216,(s.remaining-3750)//20)
    if m<76:
        return None,V
    x = normal(s.rng,m,2)*1.18
    z = x@V[:,1:].T
    t = np.arange(-7,8)*.46
    y = s.query((z[:,None,:]+t[None,:,None]*V[:,0]).reshape(-1,s.d)).reshape(m,-1)
    p = t[y.argmax(axis=1)]
    base,a,b,c = _base_curve(t,y,p)
    f = y-base
    p = t[f.argmax(axis=1)]
    u = p[:,None]+np.array([-.26,-.13,0.,.13,.26])[None,:]
    ya = s.query((z[:,None,:]+u[:,:,None]*V[:,0]).reshape(-1,s.d)).reshape(m,-1)
    ba = (a[:,None]+b[:,None]*u+c[:,None]*u*u)
    k = ya-ba
    t1 = np.array([-.26,-.13,0.,.13,.26])
    A = np.column_stack((np.ones(5), t1, .5*t1*t1))
    lam = np.diag([.001,.0004,.000025])
    w = (k>.12)*np.sqrt(np.maximum(0.,k))
    M = np.einsum("qi,ni,ri->nqr",A.T,w,A.T)+lam[None,:,:]
    d = (w*np.log(np.maximum(.015,k)))@A
    q = np.linalg.solve(M,d[:,:,None])[:,:,0]
    sc = np.sqrt(1/np.maximum(1.9, -q[:,2]))
    mu = np.clip(q[:,1]*sc*sc,-.64,.64)
    amp = np.exp(np.clip(q[:,0]+.5*mu*mu/(sc*sc),-3.,2.08))
    upd = (w>0).sum(axis=1)>=3
    upd &= q[:,2]<-1.5
    if np.sum(upd)<max(42,.55*m):
        return None,V
    sc = np.clip(sc,.082,.72)
    med = np.median(amp[upd])
    amp = .54*amp+.46*med
    medw = np.median(sc[upd])
    sc = .60*sc+.40*medw
    log("active bump","width",round(float(medw),4),"usable",int(np.sum(upd)))
    return BumpControl(Regression2(x[upd],np.column_stack((amp,p+mu,sc))[upd],lam=.0065)),V


def fit_active(s,V,g,axis_alpha=None):
    if s.remaining<7300:
        return None
    V = V.copy()
    U = V[:,:3]
    m = 38
    w = normal(s.rng,m,2)
    z = w@U[:,1:].T
    t = np.array([-4.5,-2.5,-1.25,-.35,.45,1.3,2.5,4.5])
    f = s.query((z[:,None,:]+t[None,:,None]*U[:,0]).reshape(-1,s.d)).reshape(m,len(t))
    lo,hi = (f[:,1]-f[:,0])/2.,(f[:,-1]-f[:,-2])/2.
    # Detect a rising high side, reversing the trial direction if needed.
    flip = np.median(lo)<-.34 and abs(np.median(hi))<.20
    if flip:
        U[:,0] *= -1
        lo,hi = -hi,-lo
    if np.median(hi)>.33 and np.quantile(abs(lo),.70)<.30*np.median(hi)+.21:
        pred,W = fit_hinge(s,U,axis_alpha=axis_alpha)
    elif np.mean(np.argmax(f,axis=1).clip(1,len(t)-2)==np.argmax(f,axis=1))>.71 and \
            np.quantile(np.max(f,axis=1)-.5*(f[:,0]+f[:,-1]),.70)>1.10:
        baseline = .5*(f[:,0]+f[:,-1])
        half = f > (baseline+.49*(np.max(f,axis=1)-baseline))[:,None]
        broad = np.mean(np.sum(half,axis=1)>=2)>.52
        pred,W = fit_dome(s,U) if broad else fit_bump(s,U)
    else:
        return None
    if pred is None:
        return None
    V[:,:3] = W
    mu = float(pred.means(gaussian(main_net(s.rng,65536,2))).mean())
    return pred,V,mu
