"""Verified discontinuity detection and radial controls with overlapping values."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from boundaries import acquire_subspace
from importance import Gaussian, weighted_split
from numerics import eigbasis, fit_design, gradient_design, normals, rotation, sample_rotated
from radial import (acquire_radial_control, fit_quadratic_radial, orientation,
                    quadratic_mass, radial_root)


def scan_rays(session, rng):
    d = session.d
    n = 44 if d < 48 else 37
    r = np.sqrt(d)*np.array([0., .115, .23, .35, .48, .61, .74, .88, 1.02,
                            1.18, 1.36, 1.57, 1.83, 2.16, 2.62, 3.15])
    v = orientation(rng.normal(size=(n,d)))
    xs = (v[:,None]*r[None,:,None]).reshape(-1,d)
    f = session.query(xs).reshape(n,len(r))
    return v, r, f


def jump_brackets(session, y, scan):
    """Locate an observed jump on each usable ray without a global value threshold."""
    d = session.d
    v, r, f = scan
    n = len(v)
    diff = np.diff(f, axis=1)
    j = (np.abs(diff)/(np.diff(r)**.35)).argmax(axis=1)
    j0 = np.arange(n)
    lo, hi = r[j], r[j+1]
    fl, fh = f[j0,j].copy(), f[j0,j+1].copy()
    scale = float(np.quantile(y,.90)-np.quantile(y,.10))
    limit = max(.16*scale, .004*abs(np.median(y)), 1.e-7)
    for l in range(12):
        mid = (lo+hi)*.5
        z = session.query(mid[:,None]*v)
        left = np.abs(fl-z) > np.abs(z-fh)
        lo, hi = np.where(left,lo,mid), np.where(left,mid,hi)
        fl, fh = np.where(left,fl,z), np.where(left,z,fh)
        if l == 4:
            live = np.abs(fl-fh) >= limit
            if live.sum() < .55*n:
                return None
            lo,hi,fl,fh,v,f = lo[live],hi[live],fl[live],fh[live],v[live],f[live]
    delta = fl-fh
    good = np.abs(delta) > limit
    if good.sum() < .55*n:
        return None
    sign = np.sign(np.median(delta[good]))
    mask = good & (sign*delta > 0)
    if mask.sum() < .51*n:
        return None
    amplitude = np.median(delta[mask])
    ratio = np.quantile(sign*delta[mask],.10)/max(abs(amplitude),1.e-12)
    if ratio < .24:
        return None
    active = v[mask]
    R = .5*(lo[mask]+hi[mask])
    surface = R[:,None]*active
    exterior = ((r[None,:] > R[:,None]+.015) &
                (r[None,:] < np.maximum(1.75*np.sqrt(d), R[:,None]+.6)))
    xx = (r[None,:,None]*active[:,None])[exterior]
    yy = f[mask][exterior]
    return (surface, fl[mask], fh[mask], np.array([f[0,0]]), R,
            amplitude, xx, yy)


def boundary_level(surface, a, b, amplitude, outside, values):
    """Select a classifier level by held-out bracketing success."""
    n, d = surface.shape
    z = (a+b)*.5
    sign = np.sign(amplitude)
    check = np.arange(n) % 3 == 0
    available = ~check
    best = None
    for strategy in ("constant", "middle", "outside"):
        center = np.median(z[available])
        if strategy == "constant":
            def fn(x, c=center):
                return np.full(len(x), c)
        else:
            if strategy == "middle":
                X = surface[available]
                Y = z[available]
            else:
                X = np.r_[surface[available], outside]
                Y = np.r_[b[available], values]+.5*amplitude
            if len(X) < 8:
                continue
            sigma2 = max(4., .96*d)
            # Average a linear and a localized kernel; extrapolation is
            # clipped to the observed range of the smooth boundary level.
            def gram(x,y):
                xy = x @ y.T
                sq = np.maximum(0., (x*x).sum(axis=1)[:,None]+(y*y).sum(axis=1)-2*xy)
                return np.exp(-sq/(2*sigma2)) + .34*xy/max(d,1)
            G = gram(X,X)
            G.flat[::len(G)+1] += .007
            coefficient = cho_solve(cho_factor(G, check_finite=False), Y-center, check_finite=False)
            vmin, vmax = np.quantile(Y,[.015,.985])
            def fn(x, X=X, coefficient=coefficient, c=center, vmin=vmin, vmax=vmax):
                return np.clip(c+gram(x,X)@coefficient,
                               vmin-.25*abs(amplitude), vmax+.25*abs(amplitude))
        pred = fn(surface[check])
        hit = (sign*(a[check]-pred) > 0) & (sign*(b[check]-pred) < 0)
        val = np.mean(hit) - .04*np.mean(np.minimum(3., abs(z[check]-pred)/abs(amplitude)))
        if best is None or val > best[0]:
            best = val, fn
    valid, model = best
    if valid < .905:
        return None
    return model


class LabelSession:
    """Counted oracle view returning a signed score rather than a raw value."""
    def __init__(self, session, model, sign):
        self._session = session
        self.model = model
        self.sign = sign

    def __getattr__(self, name):
        return getattr(self._session, name)

    def query(self, x):
        return self.sign*(self._session.query(x)-self.model(x))


def quadratic_jump(session,rng,x,y,surf,R,delta,amplitude):
    """Fit a contour from local differences, without using a global level classifier."""
    d = session.d
    if d > 20 or session.remaining < 11000 or len(R)<25 or session.seconds_left<17.:
        return None
    S = surf/R[:,None]
    A,a,e = fit_quadratic_radial(S,R,np.eye(d))
    if e > min(.19, .70*np.std(R)) and d > 10:
        return None
    if e > .34:
        return None
    n = max(100,min(262,d*(d+3)//2+46-len(R)))
    S1 = orientation(normals(rng,n,d))
    r0 = radial_root(S1,A,a)
    sig = np.clip(2.6*e,.24,1.3)
    lo,hi=np.maximum(.01,r0-sig),np.minimum(r0+sig,3.4*np.sqrt(d))
    vals=session.query(np.r_[S1*lo[:,None],S1*hi[:,None]]).reshape(2,n)
    f0,f1=vals
    sg=np.sign(amplitude)
    large = sg*(f0-f1)>.35*abs(amplitude)
    if large.mean()<.58:
        return None
    lo,hi,f0,f1,S1=lo[large],hi[large],f0[large],f1[large],S1[large]
    for layer in range(12):
        mid=.5*(lo+hi)
        val=session.query(S1*mid[:,None])
        l=sg*(f0-val) > sg*(val-f1)
        lo,hi=np.where(l,lo,mid),np.where(l,mid,hi)
        f0,f1=np.where(l,f0,val),np.where(l,val,f1)
        if layer==4:
            ok = sg*(f0-f1) > .26*abs(amplitude)
            if ok.sum() < n*.50:
                return None
            lo,hi,f0,f1,S1=lo[ok],hi[ok],f0[ok],f1[ok],S1[ok]
    ok=sg*(f0-f1)>.21*abs(amplitude)
    Sx=np.r_[S,S1[ok]]
    Rx=np.r_[R,.5*(lo+hi)[ok]]
    yy=np.r_[delta,(f0-f1)[ok]]
    order=rng.permutation(len(Rx))
    Sx,Rx,yy=Sx[order],Rx[order],yy[order]
    A,a,e2=fit_quadratic_radial(Sx,Rx,np.eye(d))
    if e2>.10 or e2>.54*np.std(Rx):
        return None
    Z=Sx*Rx[:,None]
    B=np.column_stack((np.ones(len(Z)),Z))
    c=fit_design(B,yy,np.r_[1.e-6,np.full(d,.058*len(Z))])
    prob=quadratic_mass(A,a,float(c[0]),c[1:])
    if prob is None or abs(prob) > 2.5*abs(amplitude):
        return None
    def cv(z):
        val=((z@A)*z).sum(axis=1)+z@a
        return (c[0]+z@c[1:])*(val<1.)
    res=y-cv(x)
    if np.std(res)>.82*np.std(y):
        return None
    num=min(15,max(7,700//(d+1)))
    ids=rng.choice(len(x),num,replace=False)
    _,g=gradient_design(session,x[ids])
    r=x[ids]
    g-=c[1:]*((((r@A)*r).sum(axis=1)+r@a)<1.)[:,None]
    B=rotation(x,res,g)
    estimate = sample_rotated(session,rng,B,transform=lambda z,w:w-cv(z))
    return None if estimate is None else prob+estimate


def select_radial_chart(x, label, y, gradients, basis):
    """Use a projected radius only when it has a stronger held-out signal."""
    n,d=x.shape
    if d<16:
        return basis,d
    cut=3*n//4
    v=label[:cut].mean()-label[:cut]
    M=(x[:cut].T*v)@x[:cut]/cut
    _,V=eigbasis(M)
    val=x[cut:]@V
    label_val=label[cut:].astype(float)
    if np.std(label_val)==0:
        return basis,d
    energy=np.cumsum(val*val,axis=1)
    rho=lambda k: abs(np.corrcoef(energy[:,k-1],label_val)[0,1])
    score=[(rho(k),k) for k in (d//3,d//2,(3*d)//4)]
    best,k=max(score)
    if best < max(.38,rho(d)+.085):
        return basis,d
    first,last=V[:,:k],V[:,k:]
    R1=rotation(x@first,y,gradients@first)
    R2=rotation(x@last,y,gradients@last)
    return np.column_stack((first@R1,last@R2)),k


def common_jump_cubature(session, rng, x, y, scan):
    if session.remaining < 13000 or session.seconds_left < 23.:
        return None
    br = jump_brackets(session,y,scan)
    if br is None:
        return None
    surf, a, b, f0, R, amplitude, xx, yy = br
    d = session.d
    conic=quadratic_jump(session,rng,x,y,surf,R,a-b,amplitude)
    if conic is not None:
        return conic
    model = boundary_level(surf,a,b,amplitude,xx,yy)
    if model is None:
        return None
    sg = np.sign(amplitude)
    def classify(z, v):
        return sg*(v-model(z)) > 0
    if not classify(np.zeros((1,d)), f0)[0]:
        return None
    labels = classify(x,y)
    p = labels.mean()
    if not .07 <= p <= .92:
        return None
    stage = LabelSession(session,model,sg)
    corr = np.corrcoef((x*x).sum(axis=1), labels.astype(float))[0,1]
    relative_radius = np.std(R)/np.median(R)
    # A broad spread of radial distances calls for attempting a projection
    # only if the standard radius itself is not a useful stratifier.
    angular = None
    if corr > -.34 and relative_radius > .18 and session.remaining >= 11000 and d <= 32:
        axes, _ = acquire_subspace(stage,rng,np.zeros(d),x[~labels],lambda z: z>0)
        if axes is not None and axes.shape[1] in (2,3):
            regular = Gaussian(np.zeros(d), np.eye(d), 1.)
            angular = acquire_radial_control(stage,rng,axes,x,sg*(y-model(x)),0.,regular)
    if angular is not None and abs(angular.integral-p) > .16:
        angular = None
    if angular is None and corr > -.31:
        return None
    rest = y-amplitude*labels
    ids = rng.choice(len(x), min(22,max(10, 850//(d+1))), replace=False)
    if session.remaining > 5700:
        _, g = gradient_design(session,x[ids])
    else:
        g = np.empty((0,d))
    B = rotation(x,rest,g)
    if angular is None:
        # Preserve Gaussian law exactly but stratify its Euclidean radius,
        # using the first Sobol coordinate for the chi quantile.
        B,k=select_radial_chart(x,labels,rest,g,B)
        return sample_rotated(session,rng,B,radial=k)
    N = session.remaining
    if N < 4500:
        return None
    n0 = 8192 if N >= 12300 else (4096 if N >= 6400 else 2048)
    return weighted_split(session,rng,B,[angular],[n0,N-n0],amplitude,classify,angular)
