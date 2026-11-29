"""Gaussian controls from a tensor spline on an inferred low-dimensional slice."""

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, spline_filter1d
from scipy.special import ndtr, roots_legendre

from numerics import eigbasis, fit_design, gradient_design, normal_pdf


def strong_subspace(G, curvature=False):
    if len(G) < 8:
        return None
    e, u = eigbasis(G.T @ G)
    raw = np.maximum(e, 0)
    strongest = max(raw[0], 1.e-30)
    total = raw.sum()
    for k in ((3,2) if curvature else (2,3)):
        if k >= len(e):
            return None
        kmin = .00020 if curvature else .003
        ratio = 3.8 if curvature else 5.
        if raw[k-1] >= kmin*strongest and raw[k-1] > ratio*raw[k] \
                and raw[:k].sum() > (.95 if curvature else .90)*total:
            return u[:,:k]
    if len(e) > 3 and raw[0] >= 420*raw[3] and raw[:3].sum() > .965*total:
        return u[:,:3]
    return None


def detect_slice_axes(session, rng, xg, G, spread):
    d = session.d
    guess = strong_subspace(G)
    if len(G) < 11 or session.remaining < 7200+d*22 or session.seconds_left < 18.:
        return guess
    raw, U = eigbasis(G.T @ G)
    if raw[0] < .56*max(raw[1], 1.e-25) or raw[:min(3,d)].sum() < .78*raw.sum():
        return guess
    weights = np.linalg.norm(G, axis=1)
    if weights.max() < .37*spread:
        return guess
    n = min(14,max(8,1050//(d+1)),len(G))
    ranked = np.argsort(weights)[::-1][:min(len(G), n*2)]
    ii = rng.choice(ranked,n,replace=False)
    offsets = .11 * U[:,0] + .04*rng.standard_normal((n, min(d,3))) @ U[:,:min(d,3)].T
    X = xg[ii]
    _, DD = gradient_design(session, np.r_[X-offsets,X+offsets], h=2.e-4)
    A, B = np.split(DD,2)
    D = np.r_[B-A, 2*(A+B-2*G[ii])]
    sig = np.linalg.norm(D, axis=1)
    if np.quantile(sig,.8) < .028*spread:
        return guess
    W = strong_subspace(D, curvature=True)
    return guess if W is None else W


def axis_integral(n, a, b):
    """Integrals of the clamped spline basis under a univariate Gaussian."""
    x,w = roots_legendre(10)
    u = (0.5*(x+1)+np.arange(n-1)[:,None]).ravel()
    v = np.sinh((2*u/(n-1)-1)*b)
    weights = (np.tile(w*.5,n-1)*normal_pdf(a*v)*a*(2*b/(n-1))*
               np.sqrt(1+v*v))
    end = ndtr(-a*np.sinh(b))
    res = np.empty(n)
    for j in range(n):
        coeff = spline_filter1d(np.eye(n)[j], order=3, mode='mirror')
        interpolated = map_coordinates(coeff, u[None], order=3, mode='mirror', prefilter=False)
        res[j] = weights @ interpolated
    res[0] += end
    res[-1] += end
    return res


class SliceControl:
    def __init__(self, axes, widths, ends, values):
        self.axes, self.widths, self.ends = axes,widths,ends
        self.shape = values.shape
        self.coeff = spline_filter(values, order=3, mode='mirror')
        self.mean = values
        for n,a,b in zip(self.shape,widths,ends):
            self.mean = np.tensordot(axis_integral(n,a,b), self.mean, axes=1)
        self.mean = float(self.mean)

    def coordinates(self, s):
        return np.clip((.5 + .5*np.arcsinh(s/self.widths)/self.ends)*
                       (np.array(self.shape)-1),0,np.array(self.shape)-1)

    def local(self, s):
        q = self.coordinates(s)
        return map_coordinates(self.coeff,q.T,order=3,mode='mirror',prefilter=False)

    def __call__(self,x):
        return self.local(x@self.axes)

    def gradient(self,x):
        s = x@self.axes
        step = 3.e-5*np.eye(s.shape[1])
        return np.column_stack([(self.local(s+z)-self.local(s-z))/6.e-5 for z in step]) @ self.axes.T


def peak_design(x):
    A = [np.ones(len(x)), *x.T, *(x*x-1).T]
    if x.shape[1] == 2:
        A.append(x[:,0]*x[:,1])
    A.extend((x*(x*x-3)).T)
    return np.column_stack(A)


def quadrature_axis(n,a,b,with_tails=False):
    x,w = roots_legendre(7)
    u = (0.5*(x+1)+np.arange(n-1)[:,None]).ravel()
    v = np.sinh((2*u/(n-1)-1)*b)
    s = a*v
    dx = np.tile(w*.5,n-1)*a*(2*b/(n-1))*np.sqrt(1+v*v)
    if with_tails:
        p = ndtr(-a*np.sinh(b))
        return np.r_[-a*np.sinh(b),s,a*np.sinh(b)], np.r_[p,dx*normal_pdf(s),p]
    return s,dx


class GaussianPeak:
    """Analytically preintegrable spline of local Gaussian peaks."""
    def __init__(self,axes,widths,ends,values):
        self.axes,self.widths,self.ends = axes,widths,ends
        self.shape=values.shape[1:]
        self.coeff=[spline_filter(a,order=3,mode='mirror') for a in values]
        self.bounds=[(a.min(),a.max()) for a in values]
        X=[quadrature_axis(n,a,b,True) for n,a,b in zip(self.shape,widths,ends)]
        w=np.column_stack([a.ravel() for a in np.meshgrid(*[q[0] for q in X],indexing='ij')])
        wt=np.prod(np.column_stack([a.ravel() for a in np.meshgrid(*[q[1] for q in X],indexing='ij')]),axis=1)
        height,center,scale=self.curve(w)
        z=scale*scale+2.
        self.mean=float(wt@(height*scale/np.sqrt(z)*np.exp(-center*center/z)))

    def curve(self,s):
        c=np.clip((.5+.5*np.arcsinh(s/self.widths)/self.ends)*(np.array(self.shape)-1),
                  0.,np.array(self.shape)-1)
        g=[np.clip(map_coordinates(a,c.T,order=3,mode='mirror',prefilter=False),lo,hi)
           for a,(lo,hi) in zip(self.coeff,self.bounds)]
        return np.exp(g[0]),g[1],np.exp(g[2])

    def local(self,x):
        h,c,s=self.curve(x[:,1:])
        return h*np.exp(-((x[:,0]-c)/s)**2)

    def __call__(self,x):
        return self.local(x@self.axes)

    def gradient(self,x):
        s=x@self.axes
        h=2.e-5*np.eye(s.shape[1])
        return np.column_stack([(self.local(s+t)-self.local(s-t))/4.e-5 for t in h])@self.axes.T


def peak_fit(t,Y):
    """Simultaneous damped Gauss--Newton fits of a peak and a local quadratic baseline."""
    n=len(Y)
    amp=np.maximum(Y.max(axis=1)-np.minimum(Y[:,0],Y[:,-1]),1.e-9)
    P=np.column_stack((.5*(Y[:,0]+Y[:,-1]), (Y[:,-1]-Y[:,0])/(t[-1]-t[0]), np.zeros(n),
                      .86*amp,np.clip(t[Y.argmax(axis=1)],-1.3,1.3),np.zeros(n)))
    T=t[None,:]
    def calc(B):
        b,c,e,h,m,s=B.T
        k=np.exp(s[:,None])
        x=(T-m[:,None])/k
        E=np.exp(-x*x)
        A=h[:,None]*E
        z=b[:,None]+c[:,None]*T+e[:,None]*T*T+A
        return x,k,E,A,z
    for _ in range(16):
        x,k,E,A,z=calc(P)
        J=np.stack([np.ones_like(x),np.broadcast_to(T,x.shape),np.broadcast_to(T*T,x.shape),
                    E,2.*A*x/k,2.*A*x*x],axis=2)
        L=J.transpose(0,2,1)
        H=L@J
        ij=np.arange(6)
        H[:,ij,ij]+=np.array([2.e-6,2.e-5,.0007,.0001,.003,.010])
        g=L@(Y-z)[:,:,None]
        D=np.linalg.solve(H,g)[:,:,0]
        D[:,4:]=np.clip(D[:,4:],-.7,.7)
        S=P+D
        S[:,3]=np.clip(S[:,3],.025*amp,2.3*amp)
        S[:,4]=np.clip(S[:,4],-2.5,2.5)
        S[:,5]=np.clip(S[:,5],-2.15,1.48)
        err=np.square(calc(S)[-1]-Y).sum(axis=1)
        old=np.square(z-Y).sum(axis=1)
        subset=err>old
        S[subset]=.78*P[subset]+.22*S[subset]
        use=np.square(calc(S)[-1]-Y).sum(axis=1)<old
        P=np.where(use[:,None],S,P)
    return P,np.sqrt(np.mean((calc(P)[-1]-Y)**2,axis=1))


def gaussian_peak_control(session, axes, x, y, spread, wtrain, Ttrain):
    k = axes.shape[1]
    shape = (31,) if k==2 else (13,12)
    if 17*np.prod(shape)+4100 > session.remaining or session.seconds_left < 14.:
        return None
    D=peak_design(wtrain)
    beta=fit_design(D,Ttrain,.015*len(D))
    sd=np.std(Ttrain-D@beta)
    if sd>.47:
        return None
    widths=np.full(k-1,1.45)
    ends=np.arcsinh(np.full(k-1,4.35)/widths)
    grids=[a*np.sinh(np.linspace(-b,b,n)) for a,b,n in zip(widths,ends,shape)]
    W=np.column_stack([g.ravel() for g in np.meshgrid(*grids,indexing='ij')])
    c=np.clip(peak_design(W)@beta,-3.7,3.7)
    h=np.clip(sd*1.20,.108,.53)
    ss=np.array([-5.4,-3.9,-2.85,-2.04,-1.42,-.91,-.50,-.22,0.,
                 .22,.50,.91,1.42,2.04,2.85,3.9,5.4])
    tab=c[:,None]+h*ss
    P=np.column_stack((tab.ravel(),np.repeat(W,len(ss),axis=0)))
    F=session.query(P@axes.T).reshape(tab.shape)
    beta,e=peak_fit(ss,F)
    reg=np.exp(-.27*(W*W).sum(axis=1))
    m=np.sqrt(np.average(e*e,weights=reg))
    amp=beta[:,3]
    if m>.062*spread or np.average(amp,weights=reg)<.46*spread:
        return None
    values=np.stack([np.log(np.clip(amp,.04*spread,4.8*spread)),c+h*beta[:,4],
                     np.log(h)+beta[:,5]])
    model=GaussianPeak(axes,widths,ends,values.reshape((3,)+shape))
    err=y-model(x)
    if np.std(err)>.57*np.std(y):
        return None
    return model


class WarpedSlice(SliceControl):
    def __init__(self, axes, widths, ends, values, center, radius):
        self.axes,self.widths,self.ends = axes,widths,ends
        self.shape,self.center,self.radius = values.shape, center, radius
        self.coeff = spline_filter(values,order=3,mode='mirror')
        k = len(widths)
        g = [quadrature_axis(n,a,b,True) for n,a,b in zip(self.shape[1:],widths[1:],ends[1:])]
        ww = np.column_stack([y.ravel() for y in np.meshgrid(*[z[0] for z in g],indexing='ij')])
        p = np.prod(np.column_stack([y.ravel() for y in np.meshgrid(*[z[1] for z in g],indexing='ij')]),axis=1)
        s,ds = quadrature_axis(self.shape[0],widths[0],ends[0])
        limit = widths[0]*np.sinh(ends[0])
        s = np.r_[-limit,s,limit]
        v = np.empty(len(ww))
        for j in range(0,len(ww),360):
            W = ww[j:j+360]
            c = self.cut(W)
            phi = normal_pdf(s[None,1:-1]+c[:,None])*ds
            Phi = np.column_stack((ndtr(c-limit),phi,ndtr(-c-limit)))
            pts = np.column_stack((np.tile(s,len(W)),np.repeat(W,len(s),axis=0)))
            f = self._unwarped(pts).reshape(len(W),len(s))
            v[j:j+len(W)] = (Phi*f).sum(axis=1)
        self.mean = float(p@v)

    def cut(self,w):
        b = self.widths[1:]*np.sinh(self.ends[1:])
        return np.clip(peak_design(np.clip(w,-b,b))@self.center,-self.radius,self.radius)

    def _unwarped(self,s):
        return super().local(s)

    def local(self,s):
        t = s.copy()
        t[:,0] -= self.cut(t[:,1:])
        return self._unwarped(t)


def try_peak_slice(session, axes, x, y, spread):
    if session.remaining < 7400:
        return None
    c0, p97 = np.quantile(y,[.50,.97])
    if p97-c0 < 1.03*spread:
        return None
    keep = y > c0 + .51*(p97-c0)
    if not .034 <= keep.mean() <= .31:
        return None
    p = x@axes
    k = p.shape[1]
    A = peak_design(p[keep,1:])
    rr = fit_design(A,p[keep,0],.08*len(A))
    delta = p[keep,0]-A@rr
    sigma = np.std(delta)
    if sigma > .58:
        return None
    if sigma < .46:
        peak = gaussian_peak_control(session,axes,x,y,spread,p[keep,1:],p[keep,0])
        if peak is not None:
            return peak
        if session.remaining < 7200:
            return None
    shape = (55,19) if k == 2 else (43,8,9)
    widths = np.array([.66]+[1.63]*(k-1))
    ends = np.arcsinh(np.array([6.2]+[4.45]*(k-1))/widths)
    grid = [a*np.sinh(np.linspace(-b,b,n)) for a,b,n in zip(widths,ends,shape)]
    w = np.column_stack([j.ravel() for j in np.meshgrid(*grid[1:],indexing='ij')])
    A = peak_design(w)
    cp = np.clip(A@rr,-3.6,3.6)
    s=max(.28,2.5*sigma)
    T = s*np.array([ -1.70,-1.10,-.65,-.31,0.,.31,.65,1.1,1.70])
    t=cp[:,None]+T
    D = np.concatenate((t[:,:,None],np.broadcast_to(w[:,None,:],(len(w),len(T),k-1))),axis=2)
    f = session.query(D.reshape(-1,k)@axes.T).reshape(t.shape)
    j = f.argmax(axis=1)
    ii = np.arange(len(w))
    good = (j>0)&(j<len(T)-1)
    front = np.exp(-.26*(w*w).sum(axis=1))
    if front[good].sum() < .76*front.sum():
        return None
    i=ii[good]
    j=j[good]
    yb,yp,ya=f[i,j-1],f[i,j],f[i,j+1]
    h0,h1=T[j]-T[j-1],T[j+1]-T[j]
    left=(yp-yb)/h0
    right=(ya-yp)/h1
    slope=(h1*left+h0*right)/(h0+h1)
    beta=(left-right)/(h0+h1)
    modes=t[i,j]+np.clip(.5*slope/np.maximum(beta,1.e-14),-.65*h0,.65*h1)
    wt=front[good]
    D=A[good]*np.sqrt(wt)[:,None]
    ridge=.0015*np.maximum(wt.sum(),1.)
    c=fit_design(D,np.sqrt(wt)*modes,ridge)
    if np.sqrt(np.average((A[good]@c-modes)**2,weights=wt)) > max(.19, .88*sigma):
        return None
    if np.prod(shape)+3100 >= session.remaining:
        return None
    c0=np.clip(A@c,-3.6,3.6)
    G=np.stack([j for j in np.meshgrid(*grid,indexing='ij')],axis=-1)
    G[...,0]+=c0.reshape(shape[1:])[None]
    obs=session.query(G.reshape(-1,k)@axes.T).reshape(shape)
    mod=WarpedSlice(axes,widths,ends,obs,c,3.6)
    if np.std(y-mod(x)) < .56*np.std(y):
        return mod
    return None


def acquire_slice(session, rng, axes, x, y, xg, g):
    d = session.d
    if session.remaining < 7400 or session.seconds_left < 15.:
        return None
    spread = max(np.quantile(y,.90)-np.quantile(y,.10), 1.e-12)
    if axes is None:
        axes = detect_slice_axes(session,rng,xg,g,spread)
    if axes is None or not 2 <= axes.shape[1] <= 3 or axes.shape[1] >= d:
        return None
    if session.remaining < 6800:
        return None
    if len(g):
        D = g @ axes
        _, Q = eigbasis(D.T @ D)
        axes = axes @ Q
    mod = try_peak_slice(session,axes,x,y,spread)
    if mod is not None:
        return mod
    # Dense near the Gaussian mode and wider-spaced in the tails.
    k = axes.shape[1]
    shape = (61,23) if k == 2 else (47,9,9)
    widths = np.array([1.2]+[1.65]*(k-1))
    ends = np.arcsinh(np.array([5.0]+[4.65]*(k-1))/widths)
    coords = [a*np.sinh(np.linspace(-b,b,n)) for a,b,n in zip(widths,ends,shape)]
    grid = np.column_stack([j.ravel() for j in np.meshgrid(*coords,indexing='ij')])
    if len(grid) + 3300 > session.remaining:
        return None
    z = session.query(grid@axes.T).reshape(shape)
    model = SliceControl(axes,widths,ends,z)
    e = y-model(x)
    if (not np.isfinite(model.mean) or
            np.std(e) > min(.76*np.std(y), max(.64*spread,1.e-12))):
        return None
    return model
