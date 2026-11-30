"""Detect discontinuities, learn a radial chart, and integrate two residuals."""

import math
import warnings

import numpy as np
from scipy import integrate, linalg, optimize
from scipy.special import gammainc, gammaincinv, gammaln, ndtr, ndtri, roots_legendre

from common import (Quadratic, basis, block_average, boundary_normals, gaussian, log,
                    logistic, main_net, normal, ridge, rotation_from_first, sobol, solve_brackets, unit)


class Phase:
    def __init__(self, x, y, a, b, ya, yb, rare):
        self.rare = rare
        self.amp = float(np.median(ya-yb))
        self.w = np.zeros(x.shape[1])
        self.loga = math.log(max(.05,self.amp))
        if not rare:
            delta = ya-yb
            zz = (a+b)*.5
            raw = np.log(np.maximum(delta, .03))
            avg = float(np.median(raw))
            ww = ridge(zz,raw-avg, .002)
            err = raw - zz@ww - avg
            good = np.abs(err-np.median(err)) < max(.08, np.quantile(np.abs(err), .79)*1.5)
            if np.sum(good) > 3:
                zz, raw = zz[good], raw[good]
                ww = ridge(zz-zz.mean(axis=0),raw-raw.mean(), .001)
            mag = np.linalg.norm(ww)
            self.w = ww/max(1.,mag/.70)
            self.loga = float(np.median(raw - zz@self.w))
            self.bmodel = Quadratic(b, yb, lam=.07, bound=(-6.,8.5))
        self.fit_background(x, y, a, b, ya, yb)
        if not rare:
            z = self.contrast(x,y)
            self.soft = np.mean((z>.28)&(z<.76))>.031

    def fit_background(self, x, y, a, b, ya, yb):
        xx = np.vstack((x,a,b))
        yy = np.r_[y,ya,yb]
        rr = self.amplitude(xx)
        p = np.r_[self.label(x,y), np.ones(len(a), dtype=bool), np.zeros(len(b), dtype=bool)]
        if self.rare:
            self.bmodel = Quadratic(xx, yy-rr*p, lam=.012)
            self.bdata=(xx,yy-rr*p)
        else:
            self.pmin, self.pmax = np.quantile(yb,[.01,.99]) + np.array([-1.,1.])
            for _ in range(2):
                pred = self.bmodel(xx)
                vv = yy - rr*p
                err = np.abs(vv-pred)
                m = max(.18, np.quantile(err,.70)*2.8, .18*np.median(rr))
                good = (err<m) | (np.arange(len(xx))>=len(x))
                self.bmodel = Quadratic(xx[good],vv[good],lam=.018)
                self.bdata=(xx[good],vv[good])
                p[:len(x)] = self.label(x,y)

    def amplitude(self, x):
        if self.rare:
            return np.full(len(x), self.amp)
        return np.exp(self.loga + x@self.w)

    def label(self,x,y):
        if self.rare:
            return y > 25.
        return self.contrast(x,y) > .52

    def contrast(self,x,y):
        bg = self.bmodel(x)
        if hasattr(self,"pmin"):
            bg = np.clip(bg,max(-6.,self.pmin),min(8.,self.pmax))
        return (y-bg)/self.amplitude(x)

    def activity(self,x,y):
        if self.rare:
            return (y>25.).astype(float)
        if not self.soft:
            return self.label(x,y).astype(float)
        a = np.clip((self.contrast(x,y)-.34)/.36,0.,1.)
        return a*a*(3.-2.*a)

    def part(self,x,y):
        return self.amplitude(x)*self.activity(x,y)


def find_jumps(s, x, y, n, rare):
    d = s.d
    m = 96 if d >= 48 else 72
    if rare:
        hit = x[y>25]
        if not len(hit):
            return None
        norm = np.linalg.norm(hit,axis=1)
        best = hit[np.argmin(norm)]
        if len(hit) >= 3 and np.linalg.norm(best) > .02:
            zz = np.r_[np.zeros((1,d)), hit[np.argsort(norm)[:min(10,len(hit))]].mean(axis=0)[None,:]]
            yy = s.query(zz)
            if np.any(yy>25):
                best = zz[yy>25][0]
        a = np.broadcast_to(best, (m,d)).copy()
        u = unit(normal(s.rng,m,d))
        b = a + (2.7*math.sqrt(d)+3.)*u
        yb = s.query(b)
        valid = yb < 25
        if np.sum(valid) < 12:
            return None
        a,b,yb,u = a[valid],b[valid],yb[valid],u[valid]
        ya = s.query(best[None,:]).repeat(len(a))
        _,a,b,ya,yb = solve_brackets(s,a,b,ya,yb,lambda _,y: y>25,it=13)
        # Constant jump: one high-precision bracket suffices, but average a few.
        q = min(8,len(a))
        _,_,_,ha,hb = solve_brackets(s,a[:q].copy(),b[:q].copy(),ya[:q].copy(),
                                     yb[:q].copy(),lambda _,y: y>25,it=17)
        phase = Phase(x,y,a,b,ya,yb,True)
        phase.amp = float(np.median(ha-hb))
        phase.fit_background(x,y,a,b,ya,yb)
        return a,b,ya,yb,u,phase,best

    u = unit(normal(s.rng,m,d))
    t = math.sqrt(d)*np.array([.0,.49,.83,1.18,1.60,2.12])
    # The origin is already in the pilot.
    zz = u[:,None,:]*t[None,1:,None]
    v = s.query(zz.reshape(-1,d)).reshape(m,-1)
    v = np.column_stack((np.full(m,y[n]),v))
    difference = v[:,:-1]-v[:,1:]
    pick = np.argmax(np.abs(difference)/np.sqrt(np.diff(t))[None,:],axis=1)
    row = np.arange(m)
    ya,yb = v[row,pick],v[row,pick+1]
    good = np.abs(ya-yb) > .19
    if np.sum(good) < max(9,int(.13*m)):
        return None
    u,pick,ya,yb = u[good],pick[good],ya[good].copy(),yb[good].copy()
    inside0 = ya > yb
    a = np.where(inside0,t[pick],t[pick+1])[:,None]*u
    b = np.where(inside0,t[pick+1],t[pick])[:,None]*u
    ya,yb = np.maximum(ya,yb),np.minimum(ya,yb)
    for it in range(12):
        c = (a+b)*.5
        yc = s.query(c)
        left = np.abs(yc-ya) <= np.abs(yc-yb)
        a[left],ya[left] = c[left],yc[left]
        b[~left],yb[~left] = c[~left],yc[~left]
        if it == 6:
            ok = ya-yb > .135
            a,b,ya,yb,u = a[ok],b[ok],ya[ok],yb[ok],u[ok]
            if len(a) < 9:
                return None
    ok = ya-yb > .14
    a,b,ya,yb,u = a[ok],b[ok],ya[ok],yb[ok],u[ok]
    if len(a) < 9:
        return None
    phase = Phase(x,y,a,b,ya,yb,False)
    # Prefer a central point in the positive phase when the origin is not in it.
    hit = x[phase.label(x,y)]
    if len(hit):
        best = hit[np.argmin(np.linalg.norm(hit,axis=1))]
    else:
        best = a[np.argmin(np.linalg.norm(a,axis=1))]
    return a,b,ya,yb,u,phase,best


def chart_basis(s,a,b,ya,yb,phase,best,outer_rate=0.):
    d = s.d
    k = d
    V = np.eye(d)
    geom = None
    far = np.linalg.norm(best)>1.1
    local = d>=48 and (far or outer_rate>.026)
    local_n = 2*d+12 if local else 0
    nit = 6 if local else 7
    nst = min((12 if d<=32 else 8) if far else (8 if d<=32 else 6),
              len(a), (s.remaining-(7100 if local else 8350))//max(1,d*nit+local_n))
    radial = np.linalg.norm(.5*(a+b)-best,axis=1)
    if d>=48 and not local and not far and len(radial)>=62 and outer_rate<.022:
        l,md,r = np.quantile(radial,[.20,.50,.80])
        if (r-l)/max(.1,md)<.30:
            nst = 0
    if nst >= 5:
        # Near-tangential returns and tiny chords give poorly conditioned normals.
        scale = np.linalg.norm(.5*(a+b)-best,axis=1)
        ok = np.flatnonzero(scale>=np.quantile(scale,.15))
        ii = s.rng.choice(ok if len(ok)>=nst else len(a),size=nst,replace=False)
        anchor = (a[ii]+b[ii])*.5
        orient = unit(b[ii]-a[ii])
        if local:
            z = s.rng.standard_normal((nst,local_n,d))
            yz = s.query((anchor[:,None,:]+.018*z).reshape(-1,d)).reshape(nst,local_n)
            f = (yz>.5*(ya[ii,None]+yb[ii,None])).astype(float)
            # Local random halfspace moments give a direction that is not
            # nearly tangent to the surface.
            nn = -np.sum(z*(f-f.mean(axis=1,keepdims=True))[:,:,None],axis=1)
            nn = unit(nn)
            rate = f.mean(axis=1)
            test = np.vstack((anchor-.063*nn,anchor+.063*nn))
            yn = s.query(test)
            lev = .5*(ya[ii]+yb[ii])
            good = (rate>.07)&(rate<.93)&(yn[:nst]>lev)&(yn[nst:]<=lev)
            orient[good] = nn[good]
            log("locally transverse normals",int(np.sum(good)),"of",nst)
        nn, sat = boundary_normals(s,anchor,orient,phase.label,
                                  width=.018 if d<48 else .013,it=nit,
                                  levels=.5*(ya[ii]+yb[ii]))
        good = sat < .32
        if np.sum(good) >= 5:
            nn = unit(nn[good])
            geom = (anchor[good],nn)
            _, sv, vt = linalg.svd(nn,full_matrices=True,check_finite=False)
            log("jump normals", np.round(sv,3))
            for kk in (2,3,4,5):
                if kk+1 < len(sv) and sv[kk] < min(.31*sv[kk-1], .21*sv[0]):
                    k,V = kk,vt.T
                    break
            if k<d and s.remaining>4300+(k+1)*d*10:
                ids = ii[good]
                V = refine_plane(s,a[ids],b[ids],ya[ids],yb[ids],V,k,phase,nn)
    center = (best@V[:,:k])@V[:,:k].T
    if np.linalg.norm(center) > .02:
        alphas = np.r_[0., .60, .83, 1., 1.12]
        cs = alphas[:,None]*center
        zc = s.query(cs)
        ok = phase.label(cs,zc)
        if ok[0]:
            center = cs[0]
        elif np.any(ok):
            imin = np.flatnonzero(ok)[0]
            # Leave a margin: centring at the first very near hit can be unstable.
            c1 = min(len(cs)-1,imin+1)
            center = cs[c1] if ok[c1] else cs[imin]
        elif k < d:
            k,V,center = d,np.eye(d),best
    if not phase.rare and k<=5 and geom is not None:
        roots,norms = geom
        U=V[:,:k]
        nz=norms@U
        b0=np.sum((roots@U)*nz,axis=1)
        margin=float(np.min(b0-nz@(center@U)))
        if margin<.19:
            G=np.column_stack((nz,np.ones(len(nz))))
            start=np.r_[center@U,margin]
            try:
                res=optimize.minimize(lambda t:-t[-1],start,method="SLSQP",
                    jac=lambda t: np.r_[np.zeros(k),-1.],
                    constraints=[{'type':'ineq','fun':lambda t:b0-G@t,'jac':lambda t:-G}],
                    bounds=[(-1.8,1.8)]*k+[(None,None)],options={"maxiter":25,"ftol":1.e-7})
                c1=.27*center+.73*res.x[:k]@U.T
                if res.success and res.x[-1]>max(.23,margin+.18) and np.linalg.norm(c1)<1.9:
                    if phase.label(c1[None,:],s.query(c1[None,:]))[0]:
                        center=c1
            except ValueError:
                pass
    if phase.rare and k<=3 and np.linalg.norm(center)>.8 and s.remaining>=6200:
        X = V[:,:k]
        r = np.linalg.norm((.5*(a+b)-center)@X,axis=1)
        step = float(np.clip(np.median(r)*.56,.18,1.65))
        z = center + (step*normal(s.rng,160,k))@X.T
        good = phase.label(z,s.query(z))
        if np.sum(good) >= 8:
            c0 = .17*center+.83*np.mean(z[good],axis=0)
            if np.linalg.norm(c0)<4.1 and phase.label(c0[None,:],s.query(c0[None,:]))[0]:
                center = c0
    inside = phase.label(center[None,:],s.query(center[None,:]))[0]
    log("phase", "rare" if phase.rare else "jump", "amp",phase.amp,
        "norm w",np.linalg.norm(phase.w),"k",k,"shift",np.linalg.norm(center),"inside",inside)
    return V,k,center,inside,geom


def refine_plane(s,a,b,ya,yb,V,k,phase,nn):
    """Resolve normal components in the provisional transverse space."""
    d = s.d
    # Choose independent normal rows with a rank-revealing factorization.
    _,_,order = linalg.qr((nn@V[:,:k]).T,pivoting=True,check_finite=False)
    m = min(k+(2 if d>=48 else 3),len(order),(s.remaining-5850)//max(1,12*d))
    if m<k:
        return V
    i = order[:m]
    ar,br,arv,brv = a[i].copy(),b[i].copy(),ya[i].copy(),yb[i].copy()
    midlevel = .5*(arv+brv)
    local = lambda _, y: y>midlevel
    r,_,_,_,_ = solve_brackets(s,ar,br,arv,brv,local,it=12)
    w = unit(nn[i])
    p_test = s.query(np.vstack((r-.044*w,r+.044*w)))
    g_ok = (p_test[:len(r)]>midlevel)&(p_test[len(r):]<=midlevel)
    w[~g_ok] = unit(b[i]-a[i])[~g_ok]
    # For the inactive coordinates, the actual displacement in the active
    # plane is small, allowing a comparatively large finite-difference step.
    scale = np.r_[np.full(k,.004),np.full(d-k,.15)]
    lim = np.r_[np.full(k,.012),np.full(d-k,.048)]
    lo = np.broadcast_to(-lim,(m,d)).copy()
    hi = -lo
    z = r[:,None,:]+scale[None,:,None]*V.T[None,:,:]
    for _ in range(12):
        t = .5*(lo+hi)
        x = (z+t[:,:,None]*w[:,None,:]).reshape(-1,d)
        p = s.query(x).reshape(m,d)>midlevel[:,None]
        lo[p],hi[~p] = t[p],t[~p]
    g = -.5*(lo+hi)/scale
    ok = np.sum(abs(g[:,k:]) > .98*lim[k:]/scale[k:],axis=1)<=2
    if np.sum(ok)<k:
        return V
    R = g[ok,:k]
    M = ridge(R,g[ok,k:],.000015)
    if np.linalg.norm(M) > .58:
        return V
    S = np.concatenate((np.eye(k),M),axis=1)
    W,_ = linalg.qr(V@S.T,mode="full",check_finite=False)
    log("subspace update",round(float(np.linalg.norm(M)),5))
    return W


class RadiusModel:
    """A prior for choosing bracketing intervals, not an assumed level set."""
    def __init__(self, direction, radius, k, feature_plane=None):
        self.k = k
        self.flavor = feature_plane
        good = (radius > 1.e-3) & np.isfinite(radius)
        self.u = direction[good]
        y = np.log(radius[good])
        self.avg = float(np.median(y)) if len(y) else math.log(math.sqrt(k))
        self.a = np.zeros(len(y))
        self.width = .6
        if len(y) < 7:
            return
        if k <= 5:
            self.scale = max(.9, 4.5 / (k-1))
        else:
            self.scale = 1.
        M = self.kernel(self.u,self.u)
        M.flat[::len(y)+1] += (8.e-5 if k<=5 else .040 if feature_plane is not None else .09)
        self.a = linalg.solve(M,y-self.avg,assume_a="pos",check_finite=False)
        self.width = float(np.clip(np.quantile(np.abs(self(self.u)-radius[good]),.80)*
                                   2.1 + .095*np.exp(self.avg), .18,2.5))

    def kernel(self,u,v):
        uv = u@v.T
        if self.k <= 5:
            a = uv-1.
            return np.exp(self.scale*a) + .16*np.exp(7.*a) + .023*np.exp(25.*a) + .5
        base = .25+uv+uv**2
        if self.flavor is None:
            return base
        a,b=u@self.flavor,v@self.flavor
        rr=np.maximum(0.,np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)-2*a@b.T)
        rr*=self.k
        return base + .58*np.exp(-.68*rr)+.31*np.exp(-.16*rr)

    def __call__(self,u):
        if len(self.u)<7:
            return np.full(len(u),math.exp(self.avg))
        z = self.avg+self.kernel(u,self.u)@self.a
        return np.exp(np.clip(z, self.avg-1.4, self.avg+1.6))


def directions(u,k):
    if k == 1:
        return np.where(u[:,:1] < .5, -1., 1.)
    if k == 2:
        p = 2*math.pi*u[:,0]
        return np.column_stack((np.cos(p),np.sin(p)))
    if k == 3:
        t = 2*u[:,0]-1
        a = 2*math.pi*u[:,1]
        r = np.sqrt(np.maximum(0.,1-t*t))
        return np.column_stack((t,r*np.cos(a),r*np.sin(a)))
    return unit(gaussian(u[:,:k]))


def direction_dim(k):
    return max(1,k-1) if k <= 3 else k


def positive_root(h, b, limit=80.):
    z = b + np.sqrt(np.maximum(0.,b*b+4.*h))
    return np.minimum(limit,2/np.maximum(z,2/limit))


class QuadRadius:
    def __init__(self,H,L):
        self.H,self.L = H,L
        self.ew,self.ev = linalg.eigh(H,check_finite=False)

    def __call__(self,u):
        return positive_root(np.sum((u@self.H)*u,axis=1),u@self.L)

    def gaussian_mass(self,chart):
        a = chart.phase
        s = (a.w-chart.c) @ chart.V[:,:chart.k]
        b = (self.L+2*self.H@s)@self.ev
        h = self.ew
        c = float(s@self.H@s+s@self.L-1.)

        def integrand(t):
            D = 1.-2j*t*h
            v = np.sum(-.5*np.log(D)-.5*t*t*b*b/D)+1j*t*c
            return np.exp(v).imag/t if t else c+h.sum()

        H = np.sort(h[h>1.e-5])[::-1]
        if len(H) < 5:
            return None
        lim = 12/max(H)
        maxlim = 1.e6
        while lim < maxlim:
            rr = 4*(lim*H)**2
            bound = np.exp(-.25*np.log1p(rr).sum())/max(.1,.5*np.sum(rr/(1+rr)))
            if bound < 5.e-11:
                break
            lim *= 2
        if lim >= maxlim:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
            tot,err = integrate.quad(integrand,0.,lim,epsabs=6.e-10,epsrel=6.e-10,limit=220)
        p = .5-tot/math.pi
        if not np.isfinite(p) or p < 0 or p > 1 or err > 1.e-6:
            return None
        return float(math.exp(a.loga+.5*(a.w@a.w))*p) if not a.rare else float(a.amp*p)


def origin_quad(s,chart,model,bg=None,pilot=None):
    """Correct a fitted quadratic interval using nominal polar rays.

    Rays originate at the mean of the exponentially tilted target, not
    at the fitted interior point. Both radial crossings are kept.
    """
    k = chart.k
    d = s.d
    if s.remaining<1500:
        return None
    V = chart.V
    e = (chart.phase.w-chart.c)@V[:,:k]
    B = model.L+2*model.H@e
    C = float(e@model.H@e+e@model.L-1.)
    # This width addresses the root error, with extra room for grazing rays.
    width = max(.007,min(.82 if k>=6 else .40,chart.m.width*(1+.26*np.linalg.norm(e))))

    def bounds(u):
        a = np.maximum(1.e-12,np.sum((u@model.H)*u,axis=1))
        b = u@B
        q = np.maximum(-1.e9,b*b-4*a*C)
        h = np.sqrt(np.maximum(0.,q))
        z = -.5*(b+np.copysign(h,b))
        t0 = z/a
        t1 = C/np.where(np.abs(z)<1.e-12,1.e-12,z)
        l = np.maximum(0,np.minimum(t0,t1))
        r = np.maximum(l,np.maximum(t0,t1))
        center = np.clip(-.5*b/a,0.,32.)
        l = np.clip(np.where(q>=0.,l,center),0.,32.)
        r = np.clip(np.where(q>=0.,r,center),0.,32.)
        def cdf(t):
            return gammainc(.5*k,.5*t*t)
        e0,e1 = cdf(l),cdf(r)
        lw,up = width*np.where(l>0.,1.20,0.),width
        a,b = cdf(np.maximum(0.,l-lw)),cdf(l+lw)
        c,d1 = cdf(np.maximum(0.,r-up)),cdf(r+up)
        c = np.maximum(c,b)
        d1 = np.maximum(c,d1)
        return e0,e1,a,b,c,d1

    nd = chart.nd
    ns = 65536 if k>=4 else 131072
    nodes = directions(sobol(s.rng,ns,nd),k)
    a,b,c,d0,e,f = bounds(nodes)
    mx = np.maximum(0.,b-a)
    md = np.maximum(0.,d0-c+f-e)
    known = model.gaussian_mass(chart)
    if known is None:
        ds = directions(sobol(s.rng,65536,nd),k)
        known = float(np.mean(chart.expected_over_complement(ds,model(ds))))
    scale = .57*mx+.43*md
    w = np.minimum(scale,max(1.e-16,0.999*np.quantile(scale,.9998)+10*np.mean(scale)))
    ave = float(np.mean(w))
    if ave < 1.e-16:
        return None
    pp = .13+.87*w/ave
    order = np.argsort(nodes[:,0],kind="stable")
    p = np.cumsum(pp[order])/ns
    p[-1]=1.

    n = min(10600,s.remaining)
    # Independent sample in each interval on the proposal CDF.
    jj = order[np.searchsorted(p,(np.arange(n)+s.rng.random(n))/n,side="right")]
    est,inside_a,aa,bb,cc,dd = a[jj],b[jj],c[jj],d0[jj],e[jj],f[jj]
    w1 = bb-aa
    w2 = dd-cc
    ms = w1+w2
    vari = sobol(s.rng,n,d-k+1)
    alpha=np.where(ms>1.e-14,.19 if width<.14 else .26,1.)
    share=(1-alpha)*w1/np.maximum(1.e-14,ms)
    den=alpha+(1-alpha)/np.maximum(1.e-14,ms)
    l1,r1=alpha*aa,alpha*bb+share
    l2,r2=alpha*cc+share,alpha*dd+1-alpha
    v=vari[:,-1]
    ii=(v>=l1)&(v<r1)
    gg=(v>=l2)&(v<r2)
    radial=np.where(ii,aa+(v-l1)/den,np.where(gg,cc+(v-l2)/den,
             np.where(v<l1,v/alpha,np.where(v<l2,(v-share)/alpha,(v-(1-alpha))/alpha))))
    R = np.sqrt(2.*gammaincinv(.5*k,np.clip(radial,2.e-16,1.-2.e-16)))
    shift = chart.phase.w + gaussian(vari[:,:d-k])@V[:,k:].T
    ray = nodes[jj]@V[:,:k].T
    points=shift+R[:,None]*ray
    vals=s.query(points)
    value=chart.phase.activity(points,vals)
    proxy=(radial>est)&(radial<inside_a)
    diff=value-proxy.astype(float)
    weight=1/(pp[jj]*np.where(ii|gg,den,alpha))
    residual=diff*weight
    val = known+chart.amplitude*float(residual.mean())
    if bg is not None and pilot is not None and not chart.phase.rare:
        ph=chart.phase
        x,y=pilot
        t=(x-chart.c)@V[:,:k]
        pred=np.sum((t@model.H)*t,axis=1)+t@model.L<1.
        part=ph.part(x,y)
        m1=part-ph.amplitude(x)*pred
        m2=y-part-ph.bmodel(x)
        cross=float(np.mean((m1-m1.mean())*(m2-m2.mean())))
        vr=float(np.var(m2))
        mix=float(np.clip(-.70*cross/max(1.e-20,vr),0.,.82))
        if mix>.055:
            # This corrects the fitted background in the same samples as
            # the phase, removing apparent jumps caused by a wrong split.
            ratio=np.exp(.5*(ph.w@ph.w)-points@ph.w)
            back=vals-ph.amplitude(points)*value-ph.bmodel(points)
            if hasattr(ph,"higher_bg"):
                back-=ph.higher_bg(points)
            val+=mix*(float(np.mean(weight*ratio*back))+ph.bmodel.center-bg)
        log("joint residual weight",round(mix,4))
    log("origin quadratic",n,"width",round(width,5),"control",round(known,8),
        "correction",round(float(val-known),8),"sd",round(float(chart.amplitude*residual.std()),8))
    return val


def fit_quad(chart):
    """Learn a normalized quadratic from axial and pair-direction sign tests."""
    s,k = chart.s,chart.k
    if not chart.inside or s.remaining < (2950 if k<=5 else 5150):
        return None
    c,V0,phase = chart.c,chart.V[:,:k],chart.phase
    U = np.eye(k)
    if k>=6:
        U = linalg.qr(s.rng.standard_normal((k,k)),check_finite=False)[0]
    V = V0@U
    o = c[None,:]

    def axial(u,it):
        v = u@V.T
        lo = np.zeros(len(u))
        hi = np.full(len(u),chart.rcap*(1.15 if k<6 else 1.))
        if not phase.rare:
            ss = chart.m(u@U.T)
            t = np.minimum(hi[:,None],ss[:,None]*np.array([.36,.63,.83,1.02,1.24,1.51,1.95]))
            q = (o[:,None,:]+t[:,:,None]*v[:,None,:]).reshape(-1,s.d)
            fq = s.query(q).reshape(t.shape)
            amp = phase.amplitude(q).reshape(t.shape)
            bga = phase.bmodel(q).reshape(t.shape)
            score = (fq[:,:-1]-fq[:,1:]+.65*np.diff(bga,axis=1)+.38*np.diff(amp,axis=1))
            score /= np.maximum(.10,.5*(amp[:,:-1]+amp[:,1:]))
            nm = np.argmax(score,axis=1)
            idx = np.arange(len(u))
            lo,hi = t[idx,nm],t[idx,nm+1]
            al,ah = amp[idx,nm],amp[idx,nm+1]
            bl,bh = fq[idx,nm]-al,fq[idx,nm+1]
            good = score[idx,nm]>.39
            for _ in range(it):
                r = (lo+hi)*.5
                z = o+r[:,None]*v
                f = s.query(z)
                us = phase.amplitude(z)
                p = f>.5*(bl+bh+us)
                lo[p],bl[p] = r[p],f[p]-us[p]
                hi[~p],bh[~p] = r[~p],f[~p]
            good &= abs(bl-bh) < .45*np.maximum(.15,.5*(al+ah))
            return .5*(lo+hi),good
        for _ in range(it):
            r = (lo+hi)*.5
            x = o+r[:,None]*v
            p = phase.label(x,s.query(x))
            lo[p],hi[~p] = r[p],r[~p]
        rr = .5*(lo+hi)
        return rr,(rr<chart.rcap*.96)&(rr>.044)

    m = 15 if k<=5 else 10 if not phase.rare else 12
    eye = np.eye(k)
    ax = np.vstack((eye,-eye))
    r,good = axial(ax,m)
    if np.sum(~good)>max(1,len(good)//12):
        log("quad axes rejected",int(np.sum(good)),len(good))
        return None
    r[~good] = chart.m(ax[~good]@U.T)
    pos,neg = r[:k],r[k:]
    diag = 1/(pos*neg)
    L = 1/pos-1/neg
    vv = unit(normal(s.rng,16 if k<=5 or k>32 else 20,k))
    rr,valid = axial(np.vstack((vv,-vv)),m-1)
    j = len(vv)
    r0,r1 = rr[:j],rr[j:]
    valid = valid[:j]&valid[j:]
    if np.sum(valid)<12:
        return None
    vv,r0,r1 = vv[valid],r0[valid],r1[valid]
    scale = np.sqrt(1/(r0*r1))
    de = (1/r0-1/r1-vv@L)/scale
    if np.median(np.abs(de)) > .013 or np.quantile(np.abs(de),.85) > .043:
        log("not a central quad",np.round(np.quantile(np.abs(de),[.5,.85,1]),4))
        return None
    ii,jj = np.triu_indices(k,1)
    H = np.diag(diag)
    off = len(ii)
    if off:
        rounds = min(18 if k<=5 else 12,(s.remaining-(1150 if k<=5 else 3100))//off)
        local_bg = 0.
        if not phase.rare and rounds>=3 and s.remaining>4500:
            rounds -= 1
            q0 = positive_root(.5*(diag[ii]+diag[jj]),(L[ii]+L[jj])*(0.5**0.5),
                               limit=chart.rcap)
            zw = o+np.minimum(chart.rcap,1.20*q0)[:,None]*(V[:,ii].T+V[:,jj].T)*(0.5**0.5)
            ob = s.query(zw)-phase.bmodel(zw)
            local_bg = .83*np.where(abs(ob)<.55*phase.amplitude(zw),ob,0.)
        if rounds < (2 if k>=48 else 4):
            return None
        X = (V[:,ii].T+V[:,jj].T)*(0.5**0.5)
        B = (L[ii]+L[jj])*(0.5**0.5)
        P = .5*(diag[ii]+diag[jj])
        rel = (1/(r0*r1))/np.maximum((vv*vv)@diag,1.e-8)-1
        sd = float(np.clip(np.sqrt(.5)*np.std(rel)*np.sqrt(k/max(1,k-1)), .025,.60))
        if k < 6:
            sd = max(.25,sd*1.8)
        sc = sd*np.sqrt(diag[ii]*diag[jj])
        lo = np.zeros(off)
        hi = np.ones(off)
        for _ in range(rounds):
            mid = .5*(lo+hi)
            rho = positive_root(P+ndtri(mid)*sc,B,limit=chart.rcap)
            z = o+rho[:,None]*X
            yes = phase.label(z,s.query(z)-local_bg)
            hi[yes],lo[~yes] = mid[yes],mid[~yes]
        q = ndtri(.5*(lo+hi))*sc
        H[ii,jj],H[jj,ii] = q,q
    if k >= 16:
        kept_diag=float(np.sum(diag))
        zz=(chart.roots-c)@V
        r=np.linalg.norm(zz,axis=1)
        ok=(r>.14)&(r<26.)
        gg=unit(zz[ok])
        r=r[ok]
        H0=H
        trial=[H0]
        if len(r)>=24:
            rs=(1.-r*(gg@L))/(r*r)-np.sum((gg@H0)*gg,axis=1)
            # Correct off-diagonal error using already measured, independent
            # angular brackets. Holding the axial diagonal fixed prevents
            # an erroneous covariance trace from moving the entire shell.
            gg2=gg*gg
            Gram=(gg@gg.T)**2-gg2@gg2.T
            Gram.flat[::len(r)+1]+=.20
            coeff=linalg.solve(Gram,rs,assume_a="pos",check_finite=False)
            adj=(gg.T*coeff)@gg
            np.fill_diagonal(adj,0.)
            if np.linalg.norm(adj)<.65*np.linalg.norm(H0):
                trial.append(H0+.70*adj)
        val,rot=linalg.eigh(H0,check_finite=False)
        if np.min(val)<-.10*np.median(diag) and k%2==0:
            vv0=np.maximum(0.,val)
            vv0[:k//2]=0.
            if vv0.sum()>0:
                trial.append((rot*vv0)@rot.T)
        target=1/(r0*r1)
        scores=[]
        opts=[]
        for j,h0 in enumerate(trial):
            e,R=linalg.eigh(h0,check_finite=False)
            e=np.maximum(e,1.e-6*np.median(diag))
            p0=(R*e)@R.T
            a0=np.sum((vv@p0)*vv,axis=1)
            scores.append(np.mean(np.minimum(.20,abs(a0/target-1.)))+.0018*(j>0))
            opts.append(p0)
            if j or np.min(val)<0:
                p0=p0*kept_diag/max(1.e-15,np.trace(p0))
                a0=np.sum((vv@p0)*vv,axis=1)
                scores.append(np.mean(np.minimum(.20,abs(a0/target-1.)))+.0011)
                opts.append(p0)
        H=opts[int(np.argmin(scores))]
    else:
        val,rot = linalg.eigh(H,check_finite=False)
        H = (rot*np.maximum(val,.000001*np.median(diag)))@rot.T
    model = QuadRadius(U@H@U.T,L@U.T)
    err = np.abs(model(vv@U.T)-r0)
    relerr = err/np.maximum(.1,r0)
    if np.median(relerr) > .048 or np.quantile(relerr,.9) > .14:
        log("quad held out radii failed",np.round(np.quantile(relerr,[.5,.9,1]),4))
        return None
    w = np.quantile(err,.93)*1.7+max(.007,.004*np.median(r0))
    chart.m.width = min(chart.rcap*.32,max(.015,.97*w))
    log("quad model",k,"width",chart.m.width,"r error",np.round(np.quantile(err,[.5,.9,1]),4))
    return model


class AngleTransport:
    def __init__(self,chart,model,graph=False):
        self.dd = chart.nd
        self.nn = 512 if self.dd == 1 else 96
        u = (np.arange(self.nn)+.5)/self.nn
        if self.dd == 1:
            v = u[:,None]
        else:
            v = np.column_stack((np.repeat(u,self.nn),np.tile(u,self.nn)))
        th = v if graph else directions(v,chart.k)
        pp = chart.expected_over_complement(th,model(th)).reshape(self.nn,-1)
        self.p = .89*pp/max(1.e-20,pp.mean())+.11
        self.p /= self.p.sum()
        self.p1 = self.p.sum(axis=1)
        self.c1 = np.r_[0.,np.cumsum(self.p1)]
        self.c1[-1] = 1.
        self.c2 = np.column_stack((np.zeros(self.nn),np.cumsum(self.p/self.p1[:,None],axis=1)))
        self.c2[:,-1] = 1.

    def __call__(self,u):
        u = u.copy()
        ii = np.minimum(self.nn-1,np.searchsorted(self.c1,u[:,0],side="right")-1)
        u[:,0] = (ii+(u[:,0]-self.c1[ii])/self.p1[ii])/self.nn
        if self.dd == 1:
            return u,1/(self.nn*self.p1[ii])
        c2 = self.c2[ii]
        jj = np.minimum(self.nn-1,np.sum(c2<=u[:,1,None],axis=1)-1)
        pp = self.p[ii,jj]
        u[:,1] = (jj+(u[:,1]-self.c2[ii,jj])*self.p1[ii]/pp)/self.nn
        return u,1/(self.nn*self.nn*pp)


class GraphPrior:
    def __init__(self,x,r):
        self.x = x
        self.avg = float(np.median(r))
        A = self.kernel(x)
        A.flat[::len(r)+1] += .000025
        self.w = linalg.solve(A,r-self.avg,assume_a="pos",check_finite=False)

    def kernel(self,x):
        k = self.x
        r = np.maximum(0.,np.sum(x*x,axis=1)[:,None]+np.sum(k*k,axis=1)-2*x@k.T)
        return .8*np.exp(-r*.40)+.23*np.exp(-r*1.5)+.030*np.exp(-r*5.)

    def __call__(self,x):
        return np.clip(self.avg+self.kernel(x)@self.w,-6.8,8.0)


class GraphChart:
    nd,k = 2,3

    def __init__(self,amp):
        self.amp=amp

    def expected_over_complement(self,th,r):
        return self.amp*ndtr(-r)


def rare_graph(s,V,phase,c,a,b,direction=None):
    """A rare epigraph control in a detected three-dimensional plane."""
    if s.remaining<4200:
        return None
    U = V[:,:3]
    if direction is None:
        q = directions(sobol(s.rng,192,2),3)
        z = 29*q@U.T
        f = phase.label(z,s.query(z))
        if not .16<np.mean(f)<.84:
            return None
        a0 = np.column_stack((np.ones(len(q)),q))
        g = logistic(a0,f,lam=.00012)
        if np.mean((a0@g>0)==f)<.89:
            return None
        direction = U@g[1:]
    U = U @ rotation_from_first(direction@U)
    v = U[:,0]
    bb = (a+b)*.5@U
    guess = GraphPrior(bb[:,1:],bb[:,0])
    mt = min(412,(s.remaining-3200)//14)
    if mt<75:
        return None
    xy = 1.2*normal(s.rng,mt,2)
    wo = xy@U[:,1:].T
    p0 = guess(xy)
    lo,hi = np.maximum(-7.5,p0-1.0),np.minimum(8.,p0+1.0)
    for i in range(2):
        if i == 0:
            t = lo
        else:
            t = hi
        z = wo+t[:,None]*v
        yy = phase.label(z,s.query(z))
        if i == 0:
            lo[yy] = -7.5
        else:
            hi[~yy] = 8.
    for _ in range(12):
        t = .5*(lo+hi)
        z = wo+t[:,None]*v
        yy = phase.label(z,s.query(z))
        lo[~yy],hi[yy] = t[~yy],t[yy]
    r = .5*(lo+hi)
    if np.mean(abs(r)<6.8)<.82:
        return None
    mod = GraphPrior(xy,r)
    def raw(x):
        return mod(gaussian(x))
    chart = GraphChart(phase.amp)
    angle = AngleTransport(chart,raw,graph=True)
    x = sobol(s.rng,65536,2)
    cm = 0.
    for i in range(0,len(x),4096):
        cm += ndtr(-raw(x[i:i+4096])).sum()
    cm *= phase.amp/len(x)
    d = s.d
    W = V[:,3:]
    p = np.quantile(abs(r-p0),.65)
    width = float(np.clip(p*.31,.105,.65))
    total,count = 0.,0
    while s.remaining>=32 and s.seconds_left>4.5:
        m = min(4096,1<<((s.remaining//2).bit_length()-1))
        UU,jac = angle(main_net(s.rng,m,d+1))
        x = gaussian(UU[:,:2])
        rt = mod(x)
        x0 = x@U[:,1:].T+gaussian(UU[:,2:d-1])@W.T
        wid = np.minimum(.9,width*(.75+np.sum(x*x,axis=1)*.20))
        a,b = ndtr(rt-wid),ndtr(rt+wid)
        mi = b-a
        pi = a+mi*UU[:,-2]
        po = (1-mi)*UU[:,-1]
        po += mi*(po>a)
        t = gaussian(np.column_stack((pi,po)))
        z = (x0[:,None,:]+t[:,:,None]*v).reshape(-1,d)
        f = phase.label(z,s.query(z)).reshape(-1,2)
        f = f.astype(float)-(t>rt[:,None])
        y = cm+jac*phase.amp*(mi*f[:,0]+(1-mi)*f[:,1])
        total += y.sum()
        count += m
    log("rare graph",width,"control",cm,"value",total/max(1,count))
    return total/count if count else None


def first_graph(s,x,y):
    """A far-field halfspace test, followed by graph-aligned boundary probes."""
    if s.remaining<9000 or not np.any(y>25):
        return None
    d = s.d
    q = np.clip(13.*normal(s.screen_rng,64,d),-39.5,39.5)
    f = s.query(q)>25.
    if not .16<np.mean(f)<.86:
        return None
    q = np.clip(13.*normal(s.screen_rng,512 if d<=32 else 768,d),-39.5,39.5)
    f = s.query(q)>25.
    rate = np.mean(f)
    if not .18<rate<.81:
        return None
    q1 = np.column_stack((np.ones(len(q)),q/13.))
    c = logistic(q1,f,lam=.00055)
    if np.mean((q1@c>0)==f)<.91 or np.linalg.norm(c[1:])<.1:
        return None
    v = unit(c[1:])
    nv = min(11 if d<=32 else 8,(s.remaining-7700)//(d*7))
    if nv<5:
        return None
    V = rotation_from_first(v)
    w = 1.35*normal(s.rng,nv,d-1)@V[:,1:].T
    a,b = w+9.*v,w-8.*v
    ya,yb = s.query(a),s.query(b)
    ok = (ya>25)&(yb<=25)
    if np.sum(ok)<5:
        return None
    a,b,ya,yb = a[ok],b[ok],ya[ok],yb[ok]
    r,a,b,ya,yb = solve_brackets(s,a,b,ya,yb,lambda _,y:y>25,it=29)
    ph = Phase(x,y,a,b,ya,yb,True)
    nrm,sat = boundary_normals(s,r,-v,ph.label,width=.015,it=7,
                              levels=np.full(len(a),25.))
    keep = sat<.35
    if np.sum(keep)<4:
        return None
    nn = unit(nrm[keep])
    _,sv,vt = linalg.svd(nn,full_matrices=True,check_finite=False)
    if len(sv)>3 and sv[3] > max(.33*sv[2],.096*sv[0]):
        return None
    U = vt.T
    U = refine_plane(s,a[keep],b[keep],ya[keep],yb[keep],U,3,ph,nn)
    if np.linalg.norm(v@U[:,:3])<.66:
        return None
    bg = fit_background_estimate(s,ph)
    if bg is None:
        return None
    ep = rare_graph(s,U,ph,np.zeros(d),a,b,direction=v)
    if ep is None:
        return None
    return ep+bg


def radial_pool(s,chart,model,du):
    """Two-level angular quadrature with a defensive discrete proposal."""
    na = 131072 if chart.k<=32 else 65536
    U = sobol(s.rng,na,chart.nd)
    p = np.empty(na)
    for j in range(0,na,4096):
        sl = slice(j,j+4096)
        v = directions(U[sl],chart.k)
        p[sl] = chart.expected_over_complement(v,model(v))
    if not np.isfinite(p).all() or np.mean(p)<=1.e-13:
        return None
    mu = float(np.mean(p))
    if chart.phase.rare and not .10<mu<5.0:
        log("angular proposal insufficient",round(mu,7))
        return None
    scale = np.minimum(p,max(mu*120.,np.quantile(p,.999)))
    v = (scale+.006*mu)**.74
    prob = .15+.85*v/np.mean(v)
    # Put similar angular frequencies near each other before inversion.
    order = np.argsort(U[:,0],kind="stable")
    U,p,prob = U[order],p[order],prob[order]
    cum = np.cumsum(prob)/na
    cum[-1] = 1.
    n = min(2200,s.remaining//10)
    if n<96:
        return None
    # Per-stratum jitters are independent of the frame and the line draws.
    r = (np.arange(n)+s.rng.random(n))/n
    j = np.searchsorted(cum,r,side="right")
    uu = np.column_stack((U[j],sobol(s.rng,n,du-chart.nd)))
    y,_,_,ok = chart.core(uu,it=5,rec=model)
    z = (y-p[j])/prob[j]
    log("angular frame",n,"accepts",ok,"proxy",mu,"error spread",float(z.std()))
    return float(mu+z.mean())


class Radial:
    def __init__(self,s,phase,V,k,c,a,b,inside,hints=None):
        self.s,self.phase,self.V,self.k,self.c,self.inside = s,phase,V,k,c,inside
        self.roots=.5*(a+b)
        self.nd = direction_dim(k)
        x = (((a+b)*.5)-c) @ V[:,:k]
        cn = c @ V[:,:k]
        rad = np.linalg.norm(x,axis=1)
        at = unit(x)
        first = -cn if np.linalg.norm(cn)>.05 else None
        if first is None:
            first = ((rad-np.mean(rad))[:,None]*at).mean(axis=0)
        R = basis(at*(rad-np.mean(rad))[:,None],first=first)
        V = V.copy()
        V[:,:k] = V[:,:k]@R
        self.V = V
        self.feature_plane = None
        if hints is not None and k>=10:
            hit,nn=hints
            root=unit((hit-c)@V[:,:k])
            g=nn@V[:,:k]
            scale=np.sum(g*root,axis=1)
            ok=scale>.16
            if np.sum(ok)>=4:
                gr=(root[ok]-g[ok]/scale[ok,None])
                gr=gr[np.linalg.norm(gr,axis=1)>.12]
                if len(gr)>=4:
                    _,e,Z=linalg.svd(gr,full_matrices=False,check_finite=False)
                    q=min(6,max(2,1+int(np.searchsorted(np.cumsum(e*e),.86*np.sum(e*e)))))
                    self.feature_plane=Z[:q].T
        self.complement_shift = (phase.w@V[:,k:])@V[:,k:].T
        self.shift = c-(phase.w@V[:,:k])@V[:,:k].T
        self.amplitude = phase.amp if phase.rare else math.exp(phase.loga+.5*(phase.w@phase.w))
        self.m = RadiusModel(at@R,rad,k)
        self.rcap = float(max(10., min(23., max(np.quantile(rad,.90)*2.9, math.sqrt(k)*2.4+3))))
        self.tq,self.wq = roots_legendre(24)
        self.tq = (self.tq+1)*.5
        self.wq *= .5
        self.lognorm = (1.-.5*k)*math.log(2.)-gammaln(.5*k)

    def core(self, U, it=7, build=False, rec=None):
        s,k,c,V,phase = self.s,self.k,self.c,self.V,self.phase
        u = directions(U[:,:self.nd],k)
        eps = gaussian(U[:,self.nd:self.nd+s.d-k]) @ V[:,k:].T
        o = c+self.complement_shift+eps
        v = u @ V[:,:k].T
        pred = self.m(u)
        if rec is not None:
            pred = rec(u)
        wid = self.m.width
        cap = max(self.rcap, float(np.max(pred))+wid) if it==0 else self.rcap
        lo,hi = np.maximum(0,np.minimum(cap,pred-wid)),np.minimum(cap,pred+wid)
        if it == 0:
            return self.residual(U,u,o,v,lo,hi,pred,np.ones(len(u),dtype=bool))
        aa,bb = o+lo[:,None]*v,o+hi[:,None]*v
        ly,hy = s.query(aa),s.query(bb)
        valid = phase.label(aa,ly)&(~phase.label(bb,hy))
        lo[~valid] = 0.
        hi[~valid] = self.rcap
        if np.any(~valid):
            jj = np.flatnonzero(~valid)
            tt = o[jj] + hi[jj,None]*v[jj]
            high = phase.label(tt,s.query(tt))
            # Charts away from the event can remain all in or all out.
            # Bisection still produces a control; independent residuals fix it.
            if np.any(high):
                hi[jj[high]] = min(32.,self.rcap*1.35)
        for _ in range(it):
            r = (lo+hi)*.5
            z = o+r[:,None]*v
            y = phase.label(z,s.query(z))
            lo[y],hi[~y] = r[y],r[~y]
        if build:
            return u, (lo+hi)*.5

        return self.residual(U,u,o,v,lo,hi,(lo+hi)*.5,valid)

    def residual(self,U,u,o,v,lo,hi,rho,valid):
        s,k,c,phase = self.s,self.k,self.c,self.phase
        lo_c,hi_c = gammainc(.5*k,lo*lo*.5),gammainc(.5*k,hi*hi*.5)
        m = hi_c-lo_c
        ui = lo_c+m*U[:,-2]
        uo = (1-m)*U[:,-1]
        uo += m*(uo>lo_c)
        rr = np.sqrt(2*gammaincinv(.5*k,np.clip(np.column_stack((ui,uo)),1.e-15,1-1.e-15)))
        points = o[:,None,:]+rr[:,:,None]*v[:,None,:]
        xx = points.reshape(-1,s.d)
        yy = s.query(xx)
        wt = self.amplitude*np.exp(-.5*(self.shift@self.shift) - (v@self.shift)[:,None]*rr)
        rem = wt*(phase.activity(xx,yy).reshape(-1,2)-(rr<rho[:,None]).astype(float))
        cf = self.mass(v,rho)
        return cf+m*rem[:,0]+(1-m)*rem[:,1],u,o-c,float(np.mean(valid))

    def mass(self,v,r):
        c = self.shift
        a0 = self.amplitude*np.exp(-.5*(c@c))
        lam = -v@c
        z = r[:,None]*self.tq[None,:]
        y = np.exp(self.lognorm + (self.k-1)*np.log(np.maximum(z,1.e-100))
                   - .5*z*z + lam[:,None]*z)
        tot = r*(y@self.wq)
        jj = np.abs(lam)<1.e-14
        tot[jj] = gammainc(.5*self.k,.5*r[jj]*r[jj])
        return a0*tot

    def expected_over_complement(self,u,r):
        step = u@self.V[:,:self.k].T
        return self.mass(step,r)

    def one(self,u,rec,wid,validate=False):
        k,V,c,s=self.k,self.V,self.c,self.s
        a=directions(u[:,:self.nd],k)
        w=gaussian(u[:,self.nd:self.nd+s.d-k])@V[:,k:].T + c + self.complement_shift
        v=a@V[:,:k].T
        q=rec(a)
        l=np.maximum(0.,q-wid)
        r=q+wid
        if validate:
            x=w+l[:,None]*v
            y=w+r[:,None]*v
            aa=self.phase.label(x,s.query(x))
            bb=self.phase.label(y,s.query(y))
            return float(np.mean(aa&~bb))
        a0,b0=gammainc(.5*k,.5*l*l),gammainc(.5*k,.5*r*r)
        alpha=.24
        den=alpha+(1-alpha)/np.maximum(1.e-15,b0-a0)
        mid=(u[:,-1]>=alpha*a0)&(u[:,-1]<alpha*b0+1-alpha)
        p=np.where(mid,a0+(u[:,-1]-alpha*a0)/den,
               np.where(u[:,-1]<alpha*a0,u[:,-1]/alpha,(u[:,-1]-1+alpha)/alpha))
        rad=np.sqrt(2*gammaincinv(.5*k,np.clip(p,1.e-15,1-1.e-15)))
        z=w+rad[:,None]*v
        hit=self.phase.activity(z,s.query(z))
        ratio=np.exp(-.5*(self.shift@self.shift)-(v@self.shift)*rad)/np.where(mid,den,alpha)
        return self.amplitude*ratio*(hit-(rad<q))


def _background(s, V, phase, n):
    from higher import HigherHermite

    x,y = phase.bdata
    q = HigherHermite(x,y-phase.bmodel(x),V,size=7)
    phase.higher_bg=q
    def f(u):
        z = gaussian(u)@V.T
        y = s.query(z)
        return y-phase.part(z,y)-phase.bmodel(z)+phase.bmodel.center-q(z)
    return block_average(s,f,s.d,min(n,s.remaining),anti=True)


def fit_background_estimate(s,phase,n=1536):
    if n<=0 or s.remaining<n:
        return None
    Vbg = basis(gradient_rows(phase.bmodel))
    return _background(s,Vbg,phase,n)


def jump(s,x,y,n,rare):
    if s.remaining < 7200:
        return None
    if rare:
        val = first_graph(s,x,y)
        if val is not None:
            return val
    dat = find_jumps(s,x,y,n,rare)
    if dat is None:
        if rare:
            from rareis import rare_is
            return rare_is(s,x,y)
        return None
    a,b,ya,yb,_,phase,best = dat
    outer = slice(n+1+n//3,n+1+2*(n//3))
    r0 = float(np.mean(phase.label(x[outer],y[outer]))) if n//3 else 0.
    V,k,c,inside,geom = chart_basis(s,a,b,ya,yb,phase,best,r0)
    if np.linalg.norm(c)>4.0 or (not inside and k==s.d and np.linalg.norm(c)>2.):
        if rare:
            from rareis import rare_is
            return rare_is(s,x,y,phase,V,k)
        return None
    # For the background, order PCA axes by its quadratic energy, not by the chart.
    Vbg = basis(gradient_rows(phase.bmodel))
    bg = _background(s,Vbg,phase,1024 if k<=5 and s.remaining<6800 else 2048)
    if s.remaining < 512:
        return None
    if rare and k==3 and np.linalg.norm(c)>1.:
        epigraph = rare_graph(s,V,phase,c,a,b)
        if epigraph is not None:
            return float(bg+epigraph)
    chart = Radial(s,phase,V,k,c,a,b,inside,hints=geom)
    du = chart.nd+s.d-k+2
    # Train a cheap angular control on a fresh chart. Its expectation is
    # computed without black-box calls, in the structural coordinates only.
    quad = fit_quad(chart)
    if quad is not None and (np.linalg.norm(chart.shift)>(.68 if k>=6 else .72) or
                             chart.m.width<.44):
        crt = origin_quad(s,chart,quad,bg=bg,pilot=(x[:n],y[:n]))
        if crt is not None:
            return float(bg+crt)
    ctrl = quad
    mtrain = min((s.remaining-4500)//13,384 if k<=5 else 320)
    if mtrain >= 32 and quad is None:
        u = sobol(s.rng,mtrain,du)
        th,r = chart.core(u,it=10,build=True)
        good = (r>.02) & (r<chart.rcap*.86)
        if np.sum(good) >= 20 and np.mean(good) >= .65:
            th0,r0 = th[good],r[good]
            cut = len(r0)*3//4
            aniso=None
            if chart.feature_plane is not None and cut>=60:
                old=RadiusModel(th0[:cut],r0[:cut],k)
                new=RadiusModel(th0[:cut],r0[:cut],k,feature_plane=chart.feature_plane)
                tail=th0[cut:]
                rr=r0[cut:]
                d_old=np.abs(np.log(old(tail)/rr))
                d_new=np.abs(np.log(new(tail)/rr))
                wgt=np.clip(rr/np.median(r0),.4,1.8)**(2.4 if rare else .5)
                p_old=np.mean(wgt*np.minimum(d_old,.5)**2)
                p_new=np.mean(wgt*np.minimum(d_new,.5)**2)
                if p_new<.88*p_old and np.median(d_new)<1.06*np.median(d_old):
                    log("normal-guided angular kernel",round(float(p_new/p_old),4))
                    aniso=chart.feature_plane
            ctrl = RadiusModel(th0,r0,k,feature_plane=aniso)
            chart.m.width = min(1.6,max(.08,ctrl.width,np.quantile(abs(ctrl(th0)-r0),.93)*3.5))
    if rare and k>5 and ctrl is not None and quad is None and s.remaining>=3500:
        got = radial_pool(s,chart,ctrl,du)
        if got is not None:
            return float(bg+got)
        from rareis import rare_is
        alt=rare_is(s,x,y,phase,V,k,bg)
        if alt is not None:
            return alt
    if rare and quad is None and (not inside or (ctrl is None and k>5)) and s.remaining>=2800:
        from rareis import rare_is
        posterior = rare_is(s,x,y,phase,V,k,bg)
        if posterior is not None:
            return posterior
    cvmean = 0.
    angle = None
    if ctrl is not None:
        cvmean = quad.gaussian_mass(chart) if quad is not None else None
        if cvmean is None:
            cvN = 65536 if k<=3 else 32768
            t0 = directions(sobol(s.rng,cvN,chart.nd),k)
            acc = 0.
            for j in range(0,cvN,4096):
                st = t0[j:j+4096]
                acc += chart.expected_over_complement(st,ctrl(st)).sum()
            cvmean = float(acc/cvN)
        if k<=3 and (rare or np.linalg.norm(c)>.5):
            angle = AngleTransport(chart,ctrl)
        if quad is None and k<=5 and s.remaining>=1800:
            vv=sobol(s.rng,96,du)
            if angle is not None:
                vv,_=angle(vv)
            width=min(1.1,max(.10,chart.m.width*1.14))
            ok=chart.one(vv,ctrl,width,validate=True)
            if ok>=.92:
                def batch(uu):
                    x,jac=(angle(uu) if angle is not None else (uu,1.))
                    return cvmean+jac*chart.one(x,ctrl,width)
                val=block_average(s,batch,du,s.remaining)
                log("single angular residual",ok,width,val)
                return float(bg+val)
    tot,N = 0.,0
    if quad is not None:
        select = (0,0,0,0,0,0)
    elif ctrl is not None and k<=5:
        select = (4,4,3,3,2,2,2)
    else:
        select = (6,6,5,5,4,3,3)
    for it in select:
        if s.seconds_left < 4.5:
            break
        m = min(4096 if not it else 1024,s.remaining//(it+5 if it else 2))
        if m < 8:
            break
        m = (1 << (m.bit_length()-1))
        U = main_net(s.rng,m,du)
        if angle is not None:
            U,jac = angle(U)
        else:
            jac = 1.
        yy,th,_,vr = chart.core(U,it=it,rec=ctrl)
        if ctrl is not None:
            cvval = chart.expected_over_complement(th,ctrl(th))
            yy = (yy-cvval)*jac+cvmean
        tot += yy.sum()
        N += len(yy)
        log("chart block",m,"bracket",round(vr,3),"background",round(bg,7),
            "jump",round(tot/N,7),"line sd",round(float(yy.std()),5))
        s.backup = float(bg+tot/N)
    return s.backup if N else None


def gradient_rows(q):
    d = q.d
    c = q.coeff
    H = np.diag(c[d:2*d]*math.sqrt(2.))
    if q.full:
        H[q.tr] = c[2*d:]
        H += np.triu(H,1).T
    return np.vstack((c[:d],H))
