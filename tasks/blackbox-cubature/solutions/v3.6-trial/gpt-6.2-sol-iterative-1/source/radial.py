"""Radial controls for closed surfaces in a discovered small subspace."""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.special import gammainc, gammaln, ndtr, roots_legendre

from boundaries import bisect
from numerics import eigbasis, fit_design, inv_normal, normal_pdf, normals, sobol


def directions(u, k):
    theta = 2 * np.pi * u[:, 0]
    x, y = np.cos(theta), np.sin(theta)
    if k == 2:
        return np.column_stack((x, y))
    z = 2*u[:, 1] - 1
    a = np.sqrt(np.maximum(0., 1-z*z))
    return np.column_stack((a*x, a*y, z))


def orientation(u):
    return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1.e-30)


class AngularControl:
    def __init__(self, axes, center, root, sigma, integral):
        self.axes, self.center, self.root = axes, center, root
        self.sigma, self.integral = sigma, integral
        self.d, self.k = axes.shape
        self.B = np.linalg.svd(axes.T, full_matrices=True)[2][self.k:].T
        self.log_area = np.log(2.) + (self.k/2)*np.log(np.pi) - gammaln(self.k/2)

    def region(self, x):
        p = x @ self.axes - self.center
        return np.linalg.norm(p, axis=1) < self.root(orientation(p))

    def points(self, rng, n):
        if self.k in (2, 3):
            u = sobol(rng, n, self.d)
            v = directions(u, self.k)
            j = self.k-1
        else:
            u = sobol(rng, n, self.d+1)
            v = orientation(inv_normal(u[:, :self.k]))
            j = self.k
        r = self.root(v)
        lo = ndtr(-r / self.sigma)
        rr = np.maximum(1.e-12, r + self.sigma*inv_normal(lo + (1-lo)*u[:, j]))
        a = (self.center + rr[:, None]*v) @ self.axes.T
        b = inv_normal(u[:, j+1:]) @ self.B.T
        return a+b, u

    def log_ratio(self, x, square):
        z = x @ self.axes
        p = z - self.center
        r = np.maximum(1.e-20, np.linalg.norm(p, axis=1))
        mu = self.root(p / r[:, None])
        return (-(self.k-1)*np.log(r) - self.log_area - np.log(self.sigma*ndtr(mu/self.sigma)) +
                ((self.k-1)/2)*np.log(2*np.pi) +
                .5*((z*z).sum(axis=1) - ((r-mu)/self.sigma)**2))


def mass_on_rays(u, r, center):
    """Radial integral for directions uniform on a k-dimensional sphere."""
    k = len(center)
    if not center.any():
        return gammainc(.5*k, .5*r*r)
    x, wt = roots_legendre(36)
    s = .5*r[:, None]*(x+1)
    logr = (k-1)*np.log(np.maximum(s, 1.e-300))
    ell = -.5*((center*center).sum() + s*s) - (u @ center)[:, None]*s
    logfactor = (1-k/2)*np.log(2.) - gammaln(k/2)
    return .5*r*(np.exp(logr+ell+logfactor) @ wt)


def acquire_radial_control(session, rng, axes, allx, ally, threshold, q0):
    d, k = axes.shape
    if k not in (2, 3) or session.remaining < 8300:
        return None
    ins = lambda v: v > threshold
    xh = allx[ally > threshold] @ axes
    rng.shuffle(xh, axis=0)
    mu = q0.mu @ axes
    candidates = np.vstack((mu, xh[:48], xh[:24]*.6 + .4*mu, mu + .22*rng.normal(size=(32,k))))
    mask = ins(session.query(candidates @ axes.T))
    if not mask.any():
        return None
    candidates = candidates[mask][:32]
    rad = float(np.clip(np.mean(q0.sigma[:k]) * .65, .08, .42))
    checks = np.r_[np.eye(k), -np.eye(k)]
    score = ins(session.query(((candidates[:,None] + rad*checks) @ axes.T).reshape(-1,d))).reshape(-1, 2*k)
    c = candidates[np.argmax(score.sum(axis=1)-.015*np.linalg.norm(candidates-mu, axis=1))]
    a = c @ axes.T
    if k == 2:
        n = 96
        us = np.arange(n)/n
        U = directions(us[:,None], k)
    else:
        n = 156
        # Equal-area spherical Fibonacci training design.
        j = np.arange(n)
        US = np.column_stack((np.remainder(j * ((np.sqrt(5.)-1)/2), 1), (j+.5)/n))
        U = directions(US, k)
    K = 48
    V = directions(sobol(rng, K, k-1), k)
    B = np.linalg.svd(axes.T, full_matrices=True)[2][k:].T
    b = a + normals(rng, K, d-k) @ B.T if k < d else np.broadcast_to(a, (K,d))
    valid = ins(session.query(b))
    if valid.mean() < .90:
        return None
    V, b = V[valid], b[valid]
    dirs = np.r_[U, V]
    bases = np.r_[np.broadcast_to(a, (n,d)), b]
    unitd = dirs @ axes.T
    hi = np.full(len(dirs), 8.5)
    if ins(session.query(bases + hi[:,None]*unitd)).any():
        return None
    y = bisect(session, bases, unitd, np.zeros(len(dirs)), hi, lambda x: ~ins(x), 12)
    rs, ys = y[:n], y[n:]
    if rs.min() < .035 or rs.max() > 7.5:
        return None
    if k == 2:
        s = CubicSpline(np.r_[us, 1.] * (2*np.pi), np.r_[rs, rs[0]], bc_type="periodic")
        def model(u):
            angles = np.remainder(np.arctan2(u[:,1], u[:,0]), 2*np.pi)
            return np.clip(s(angles), rs.min()*.6, rs.max()*1.4)
    else:
        design = U @ U.T - 1
        y0 = np.log(rs).mean()
        best = None
        for alpha in (1.5, 3., 6., 12.):
            M = np.exp(alpha*design)
            M.flat[::n+1] += 2.e-5
            beta = cho_solve(cho_factor(M, check_finite=False), np.log(rs)-y0, check_finite=False)
            pred = np.exp(np.clip(y0 + np.exp(alpha*(V@U.T-1))@beta, -5., 3.))
            err = np.mean((pred-ys)**2)
            if best is None or err < best[0]:
                best = err, alpha, beta
        _, alpha, beta = best
        def model(u):
            lr = y0 + np.exp(alpha*(u@U.T-1))@beta
            return np.exp(np.clip(lr, np.log(rs.min()*.6), np.log(rs.max()*1.4)))
    delta = model(V)-ys
    rms = np.sqrt(np.mean(delta**2))
    if rms > .32*max(.20, float(np.median(rs))):
        return None
    prob_err = mass_on_rays(V, model(V), c)-mass_on_rays(V, ys, c)
    if np.mean(np.abs(prob_err)) > .5 * np.mean(mass_on_rays(V, ys, c)):
        return None
    if k == 2:
        u = directions(np.arange(2048)[:,None]/2048, k)
        prob = mass_on_rays(u, model(u), c).mean()
    else:
        z, wz = roots_legendre(48)
        azimuth = 2*np.pi*np.arange(96)/96
        z = np.repeat(z, len(azimuth))
        a = np.tile(azimuth, len(wz))
        u = np.column_stack((np.sqrt(1-z*z)*np.cos(a), np.sqrt(1-z*z)*np.sin(a), z))
        probs = mass_on_rays(u, model(u), c).reshape(len(wz), len(azimuth))
        prob = .5 * (wz @ probs.mean(axis=1))
    return AngularControl(axes, c, model, float(np.clip(1.75*rms, .007, .85)), float(prob))


def quadratic_mass(A, a, amplitude=1., linear=None):
    """Gil-Pelaez inversion with an optional affine multiplier."""
    lam, B = eigbasis(A)
    ae = B.T @ a
    b = ae*ae
    if lam[-1] <= 0 or len(lam) < 6:
        return None
    scale = max(np.sqrt(2*(lam*lam).sum()+b.sum()), 1.e-3)
    lam = lam/scale
    theta = 1./scale
    b = b/(scale*scale)
    ell = (B.T@linear)*ae/scale if linear is not None else None
    k = min(len(lam), 16)
    logcut = (-(np.log(2*lam[:k])).sum()/2 - np.log(k*.5*np.pi*2.e-10))/(.5*k)
    cut = max(55., np.exp(min(logcut, 8.0)))
    if logcut > 8.:
        return None

    def integrand(v):
        if v == 0:
            return amplitude*(lam.sum()-theta)+(ell.sum() if ell is not None else 0.)
        z = 1.-2.j*v*lam
        C = amplitude if ell is None else amplitude+1.j*v*(ell/z).sum()
        return np.imag(C*np.exp(-.5*np.log(z).sum()-.5*v*v*(b/z).sum()-1.j*v*theta))/v

    ans = quad(integrand, 0, cut, epsabs=2.e-10, epsrel=1.e-9, limit=300, full_output=True)
    inc = amplitude*.5-ans[0]/np.pi
    if len(ans) == 3 and ans[1] < 1.e-7 and (linear is not None or 0. < inc < 1.):
        return inc
    return None


def fit_quadratic_radial(U, radii, B):
    """Fit a positive quadratic contour and select shrinkage by held-out radial error."""
    d = U.shape[1]
    X = U*radii[:,None] @ B
    # Fast-rotating directions may be weakly identified; penalize their
    # off-diagonal entries more heavily than their radial mean.
    p, q = np.triu_indices(d, 1)
    n = len(X)
    split = (3*n)//4
    target = np.ones(n)
    z = np.median(radii)/np.sqrt(d)
    X = X/max(z,.15)
    mmax = min(d, max(5, int(np.sqrt(n))))
    best = None
    for dense in (False, True):
        if dense and d > 36:
            continue
        mask = np.ones_like(p, dtype=bool) if dense else ((p < 4) & (q < mmax))
        i, j = p[mask], q[mask]
        s = X*X
        A = np.column_stack((s.mean(axis=1), X/np.sqrt(d),
                             s-s.mean(axis=1, keepdims=True), X[:,i]*X[:,j]))
        for reg in (0.00004, .001, .02):
            penalty = np.r_[1.e-8, np.full(d, reg*n*.45), np.full(d, reg*n*.6),
                            np.full(len(i), reg*n)]
            coef = fit_design(A[:split], target[:split], penalty)
            M, a = interpret_quadratic(d, coef, i, j, z)
            pred = radial_root(U[split:]@B, M, a)
            err = min(np.mean((pred-radii[split:])**2), 1.e30)
            if best is None or err < best[0]:
                best = (err, A, i, j, penalty)
    err, A, i, j, penalty = best
    coef = fit_design(A, target, penalty)
    M, a = interpret_quadratic(d, coef, i, j, z)
    return B@M@B.T, B@a, float(np.sqrt(err))


def interpret_quadratic(d, coef, i, j, z):
    diag = coef[1+d:1+2*d]
    diag = diag-diag.mean()+coef[0]/d
    M = np.diag(diag)
    M[i,j] = M[j,i] = 0.5*coef[1+2*d:]
    lam, B = eigbasis(M)
    lam = np.maximum(lam, max(np.mean(lam)*.004, .00002/d))
    sz = max(z,.15)
    return (B * lam) @ B.T/(sz*sz), coef[1:1+d]/(sz*np.sqrt(d))


def radial_root(u, A, a):
    v, w = ((u@A)*u).sum(axis=1), u@a
    s = np.sqrt(np.maximum(w*w+4*v, 1.e-30))
    return np.clip(np.where(w>=0, 2./np.maximum(s+w, 1.e-30),
                            (s-w)/np.maximum(2*v, 1.e-30)), .01, 36.)


def acquire_bulk_control(session, rng, is_inside, center, basis, n=220):
    """A quadratic radial proxy for a full-dimensional centred event.

    ``is_inside`` performs a counted oracle call on a table of points.
    """
    d = len(center)
    if session.remaining < 8200 or session.seconds_left < 12.:
        return None
    Z = orientation(normals(rng, n, d)) @ basis.T
    hi = np.full(n, max(2.0*np.sqrt(d), np.sqrt(d)+2.5))
    b = np.broadcast_to(center, (n,d))
    out = ~is_inside(b+hi[:,None]*Z)
    if out.mean() < .88:
        return None
    Z, hi, b = Z[out], hi[out], b[out]
    lo = np.zeros(len(Z))
    for _ in range(10):
        mid = .5*(lo+hi)
        flag = is_inside(b+mid[:,None]*Z)
        lo, hi = np.where(flag, mid, lo), np.where(flag, hi, mid)
    radii = (lo+hi)*.5
    if radii.min() < .22 or np.quantile(radii,.95) > 1.95*np.sqrt(d):
        return None
    A, a, rms = fit_quadratic_radial(Z, radii, basis)
    if rms > max(.27, .84*np.std(radii)):
        # A nearly spherical proxy still pays when the radius is very
        # concentrated, but not if angular variability is broad.
        if np.std(radii) > .46:
            return None
        rad = np.median(radii)
        A, a = np.eye(d)/(rad*rad), np.zeros(d)
        rms = np.sqrt(np.mean((radii-rad)**2))
    _, Q = eigbasis(A)
    Arot, arot = Q.T @ A @ Q, a @ Q
    cent = center @ Q
    def model(u):
        return radial_root(u, Arot, arot)
    # In original Gaussian coordinates the inequality is x^T A x + b^T x <= c.
    bshift = a-2*(A@center)
    limit = 1. - (center @ A @ center) + a @ center
    mass = quadratic_mass(A/limit, bshift/limit) if limit > .05 else None
    if mass is None:
        p = []
        size = 8192 if cent.any() else 16384
        for _ in range(8 if cent.any() else 12):
            u = orientation(normals(rng, size, d))
            p.append(mass_on_rays(u,model(u),cent).mean())
        mass = np.mean(p)
    return AngularControl(Q, cent, model, np.clip(1.45*rms,.012,1.2), float(mass))


def observed_radii(session, U, is_inside, maximum, n_steps, center=None):
    n,d = U.shape
    hi = np.full(n,maximum)
    lo = np.zeros(n)
    Z = np.zeros(d) if center is None else center
    good = ~is_inside(Z+U*hi[:,None])
    for _ in range(n_steps):
        mid = .5*(lo+hi)
        inside = is_inside(Z+U*mid[:,None])
        lo,hi = np.where(inside,mid,lo),np.where(inside,hi,mid)
    return .5*(lo+hi),good


def quantized_ellipsoid(session, rng, is_inside):
    """Reconstruct a centred-fibre quadratic score from comparator queries.

    The origin must have been observed to be inside. No such model is used
    unless exact bilateral and pair-direction constraints agree in the pilot.
    """
    d = session.d
    if session.remaining < 12000 or session.seconds_left < 18. or d < 7:
        return None
    B = np.linalg.qr(rng.standard_normal((d,d)))[0]
    radius = 2.1*np.sqrt(d)+1.8
    rt,good = observed_radii(session,np.r_[B.T,-B.T],is_inside,radius,13)
    if not good.all() or rt.min()<.26 or rt.max()>1.85*np.sqrt(d):
        return None
    u,w = (1./rt).reshape(2,d)
    h,ell = u*w,u-w
    i,j = np.triu_indices(d,k=1)
    n=len(i)
    a0=(ell[i]+ell[j])/np.sqrt(2.)
    de=(h[i]+h[j])*.5
    num=min(36,max(12,n//7))
    used=rng.choice(n,num,replace=False)
    I,J=i[used],j[used]
    plus=(B[:,I]+B[:,J]).T/np.sqrt(2.)
    minus=(B[:,I]-B[:,J]).T/np.sqrt(2.)
    rt,good=observed_radii(session,np.r_[plus,-plus,minus,-minus],is_inside,radius,12)
    if not good.all() or rt.min()<=.24:
        return None
    pp,pm,mp,mm=(1./rt).reshape(4,num)
    symm=((pp*pm+mp*mm)-(h[I]+h[J]))
    lin=np.r_[pp-pm-a0[used],mp-mm-(ell[I]-ell[J])/np.sqrt(2.)]
    if np.sqrt(np.mean(symm*symm)) > max(.0008, .020*np.mean(h)) or \
       np.sqrt(np.mean(lin*lin)) > max(.0013, .012*np.sqrt(h.mean())):
        return None
    val=.5*(pp*pm-mp*mm)
    prior=np.sqrt(np.mean(val*val))
    if prior < .00012*h.mean():
        return None
    coefs=np.zeros(n)
    coefs[used]=val
    ids=np.flatnonzero(~np.isin(np.arange(n),used))
    di,la=de[ids],a0[ids]
    P=(B[:,i[ids]]+B[:,j[ids]]).T/np.sqrt(2.)
    K = min(9,(session.remaining-5800)//max(1,len(ids)))
    if K<2:
        return None
    L,H=np.zeros(len(P)),np.ones(len(P))
    for _ in range(K):
        mid=.5*(L+H)
        v = np.maximum(.000002,di+prior*inv_normal(mid))
        s = np.sqrt(la*la+4*v)
        q = np.minimum(radius,np.where(la>=0,2./(s+la),(s-la)/(2*v)))
        inside=is_inside(q[:,None]*P)
        L,H=np.where(inside,L,mid),np.where(inside,mid,H)
    coefs[ids]=prior*(normal_pdf(inv_normal(L))-normal_pdf(inv_normal(H)))/(H-L)
    M=np.diag(h)
    M[i,j]=M[j,i]=coefs
    v,Q=eigbasis(M)
    v=np.maximum(v,.00005*h.mean())
    M=(Q*v)@Q.T
    A=B@M@B.T
    a=B@ell
    ncheck=72
    w=orientation(normals(rng,ncheck,d))
    tt,good=observed_radii(session,w,is_inside,radius,10)
    guess=radial_root(w,A,a)
    rms=np.sqrt(np.mean((guess-tt)**2))
    if not good.all() or rms > .38 or rms > .72*np.std(tt):
        return None
    p=quadratic_mass(A,a)
    if p is None:
        return None
    R=B@Q
    ae=R.T@a
    def model(u):
        c=np.maximum((u*u)@v,1.e-30)
        b=u@ae
        s=np.sqrt(b*b+4*c)
        return np.clip(np.where(b>=0,2./np.maximum(1.e-30,b+s),(s-b)/(2*c)),.01,36.)
    return AngularControl(R,np.zeros(d),model,float(np.clip(rms*1.75,.007,.75)),p)
