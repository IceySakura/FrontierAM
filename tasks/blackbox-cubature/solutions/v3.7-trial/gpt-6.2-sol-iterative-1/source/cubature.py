"""Gaussian cubature using an independent pilot and rotated digital nets."""
import json
import math
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gamma, gammainc, gammaincinv, ndtr, ndtri
from scipy.stats import qmc

from controls import angular_control, cross_control, fit_control, hermite, projected_control
from hinge import hinge_features, positive_quadratic_mean
from importance import importance_payoff, payoff_proposal
from payoff_control import quadratic_prob
from projection import paired_projection


class Session:
    def __init__(self):
        self.started = time.monotonic()
        msg = json.loads(sys.stdin.buffer.readline())
        self.d = int(msg["dimension"])
        self.remaining = int(msg["budget"])
        self.max_batch = int(msg["max_batch"])
        self.limit = float(msg["time_limit_s"])
        self.rng = np.random.default_rng(int(msg["seed"]))
        self.pilot_value = None

    def query(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.d)
        if len(x) > self.remaining:
            raise ValueError("point budget exhausted")
        if not np.isfinite(x).all():
            raise ArithmeticError("non-finite query")
        x = np.clip(x, -40.0, 40.0)
        out = []
        for i in range(0, len(x), self.max_batch):
            if self.pilot_value is not None and time.monotonic()-self.started > self.limit-3.:
                raise TimeoutError("deadline reserve")
            batch = x[i:i+self.max_batch]
            line = json.dumps({"type": "query", "points": batch.tolist()}, separators=(",", ":"))
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
            reply = json.loads(sys.stdin.buffer.readline())
            if reply["type"] != "values" or len(reply["values"]) != len(batch):
                raise RuntimeError("unexpected oracle response")
            self.remaining -= len(batch)
            out.extend(reply["values"])
        return np.asarray(out)


def sobol(rng, n, d, normal=True):
    eng = qmc.Sobol(d, scramble=True, seed=int(rng.integers(2**32)), bits=50)
    u = eng.random_base2((n-1).bit_length())[:n]
    return ndtri(u.clip(2.0**-51, 1.0-2.0**-51)) if normal else u


def grad(s, x, h=2e-4, rotation=None):
    x = np.atleast_2d(x)
    e = np.eye(s.d) if rotation is None else rotation.T
    design = np.concatenate((x[:, None, :], x[:, None, :] + h*e[None, :, :]), axis=1)
    y = s.query(design.reshape(-1, s.d)).reshape(len(x), s.d+1)
    g = (y[:, 1:] - y[:, :1])/h
    return y[:, 0], g if rotation is None else g @ rotation.T


def basis(g, rng, scale_quantile=.50):
    d = g.shape[1]
    norms = np.linalg.norm(g, axis=1)
    if not np.any(norms > 1e-12):
        return np.eye(d)
    scale = np.quantile(norms[norms > 1e-12],scale_quantile)
    g = g * np.minimum(1., 3*scale/np.maximum(norms, 1e-100))[:, None]
    cov = g.T @ g
    m = g.mean(axis=0)
    cov += len(g)*0.25*np.outer(m, m)
    cov += (1e-8*np.trace(cov)/max(d, 1))*np.diag(rng.random(d))
    return np.linalg.eigh(cov)[1][:, ::-1].copy()


def poly_features(t, rank=8):
    t = np.asarray(t)
    r = min(t.shape[1], rank)
    a, b = np.triu_indices(r, 1)
    return np.column_stack((np.ones(len(t)), t, (t*t-1)/math.sqrt(2), t[:, a]*t[:, b]))


def ridge_fit(a, b, ridge=1.0):
    g = a.T @ a
    g.flat[::len(g)+1] += ridge
    return np.linalg.solve(g, a.T @ b)


def logistic(x, y, penalty=.18):
    a = np.column_stack((np.ones(len(x)), x))
    def fg(b):
        z = a @ b
        return (np.sum(np.logaddexp(0., z) - y*z) + penalty*(b @ b),
                a.T @ (expit(z)-y) + 2*penalty*b)
    return minimize(fg, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B",
                    options={'maxiter': 80, 'ftol': 1e-10}).x


def first_basis(v):
    v = v/np.linalg.norm(v)
    u = v.copy()
    u[0] += math.copysign(1., v[0])
    u /= np.linalg.norm(u)
    a = np.eye(len(v)) - 2.*np.outer(u,u)
    a[:, 0] = v
    return a


def threshold_fit(x, y, gx=None, gd=None):
    """Fit a linear plus low-rank quadratic model of a level crossing."""
    n, d = x.shape
    a = np.column_stack([np.ones(n), x])
    l = ridge_fit(a, y, .4)
    err = y-a @ l
    h = x.T @ (err[:, None] * x)/n
    G = None
    if gx is not None and len(gx) >= 3:
        de = gd-l[1:]
        G = de.T @ de/len(gd)
        Gh = np.linalg.eigh(G)
        # The slope covariance supplies orientation without a noisy ambient
        # second-moment regression of the thresholds themselves.
        h0 = (Gh[1]*np.sqrt(np.maximum(Gh[0],0.))) @ Gh[1].T
        h = .15*h+h0
    sv, u = np.linalg.eigh(h)
    u = u[:, np.argsort(-np.abs(sv))].copy()
    rank = min(d, 7)
    def feats(z):
        t = z @ u[:, :rank]
        i, j = np.triu_indices(rank, 1)
        return np.column_stack([np.ones(len(z)), z, t*t-1., t[:, i]*t[:, j],
                                (t[:, :3]**2-3)*t[:, :3]])
    F = feats(x)
    if G is not None:
        t = gx @ u[:,:rank]
        i,j = np.triu_indices(rank,1)
        D = np.zeros((len(gx),d,F.shape[1]))
        D[:,:,1:d+1] = np.eye(d)
        D[:,:,d+1:d+1+rank] = 2.*t[:,None,:]*u[None,:,:rank]
        off = d+1+rank
        D[:,:,off:off+len(i)] = t[:,None,j]*u[None,:,i]+t[:,None,i]*u[None,:,j]
        nr = min(3,rank)
        D[:,:,off+len(i):] = 3.*(t[:,None,:nr]**2-1.)*u[None,:,:nr]
        coef = ridge_fit(np.vstack((F,2.*D.reshape(-1,F.shape[1]))),np.r_[y,2.*gd.ravel()],1.6)
    else:
        coef = ridge_fit(F, y, 2.)
    # Refine the angular coordinate ordering with the learned linear activity.
    importance = h @ h + .65*np.outer(coef[1:d+1], coef[1:d+1])
    rot = np.linalg.eigh(importance)[1][:, ::-1].copy()
    def predict(z):
        return np.clip(feats(z) @ coef,-8.,8.)
    idx,jdx = np.triu_indices(rank,1)
    small = np.diag(coef[1+d:1+d+rank])
    start = 1+d+rank
    small[idx,jdx] = small[jdx,idx] = .5*coef[start:start+len(idx)]
    V = u[:,:rank]
    predict.quadratic = coef[0]-np.trace(small),coef[1:1+d],V @ small @ V.T
    return predict,rot


def digital(s, xp, y, vals):
    """Preintegrate a binary payoff with a randomized bracket correction."""
    d = s.d
    y = (y == vals[1]).astype(float)
    beta = logistic(xp, y)
    if np.linalg.norm(beta[1:]) < .1:
        return None
    t0 = np.clip(-beta[0]/np.linalg.norm(beta[1:]), -4., 4.)
    ans = line_probability(s, beta[1:], t0, lambda y: y > (vals[0]+vals[1])*.5,True)
    return None if ans is None else vals[0]+(vals[1]-vals[0])*ans


def line_probability(s, v, t0, mark, slopes=False):
    d = s.d
    b = first_basis(v)
    off = b[:, 1:].T
    v = b[:, 0]
    def labels(z, t):
        return mark(s.query(z+t[:, None]*v))
    n = 256
    train = sobol(s.rng, n, d-1)
    zp = train @ off
    lo, hi = np.full(n, t0-2.5), np.full(n, t0+2.5)
    yl, yh = labels(zp, lo), labels(zp, hi)
    ok = ~yl & yh
    if np.mean(ok) < .975:
        return None
    for _ in range(10):
        md = (lo + hi)*.5
        y0 = labels(zp, md)
        hi = np.where(y0, md, hi)
        lo = np.where(y0, lo, md)
    r = .5*(lo + hi)
    hx, hg = None,None
    if slopes and s.remaining >= 11400:
        # Differentiate a few roots by narrow, batched threshold searches.
        inds = np.flatnonzero(ok[:n-48])
        bidx = inds[np.linspace(0,len(inds)-1,6).astype(int)]
        rr,ss = lo[bidx].copy(),hi[bidx].copy()
        x0,z0 = train[bidx],zp[bidx]
        for _ in range(10):
            rt = .5*(rr+ss)
            q = labels(z0,rt)
            rr[~q],ss[q] = rt[~q],rt[q]
        rt = .5*(rr+ss)
        hh = .05
        z1 = (z0[:,None,:]+hh*off[None,:,:]).reshape(-1,d)
        mn = np.repeat(rt,d-1)
        lo1,hi1 = mn-hh*.52,mn+hh*.52
        f0,f1 = labels(z1,lo1),labels(z1,hi1)
        keep = (~f0&f1).reshape(len(bidx),d-1).all(axis=1)
        for _ in range(7):
            md = .5*(lo1+hi1)
            fm = labels(z1,md)
            lo1[~fm],hi1[fm] = md[~fm],md[fm]
        if keep.sum()>=3:
            hx,hg = x0[keep],((.5*(lo1+hi1)-mn)/hh).reshape(len(bidx),d-1)[keep]
    tr = ok & (np.arange(n)<n-48)
    mod0, _ = threshold_fit(train[tr],r[tr],hx,hg)
    hold = ok & (np.arange(n)>=n-48)
    err = r[hold]-mod0(train[hold])
    if hx is not None:
        m1,_ = threshold_fit(train[tr],r[tr])
        e1 = r[hold]-m1(train[hold])
        if np.mean(e1*e1) < .94*np.mean(err*err):
            hx,hg,err = None,None,e1
    rad = float(np.clip(1.35*np.quantile(np.abs(err), .92)+.012, .06, .9))
    pred, rot = threshold_fit(train[ok],r[ok],hx,hg)
    # Integrate the inexpensive surrogate much more densely than the oracle.
    c,bb,A = pred.quadratic
    ev,U = np.linalg.eigh(A)
    pc = quadratic_prob(-c,np.r_[-ev,0.],np.r_[-bb @ U,1.])
    meanpred = 0. if pc is None else pc
    for _ in range(4):
        tc = sobol(s.rng,8192,d-1) @ rot.T
        pv = ndtr(-pred(tc))
        if pc is not None:
            q0 = c+tc @ bb+np.einsum("ij,ij->i",tc @ A,tc)
            pv -= ndtr(-q0)
        meanpred += .25*np.mean(pv)
    tot, num = 0., 0
    nr = 3 if rad < .22 else 4
    cost = nr+4
    while s.remaining >= cost*64:
        m = 1 << ((s.remaining//cost).bit_length()-1)
        u = sobol(s.rng, m, d+1, normal=False)
        x = ndtri(u[:, :d-1].clip(2.**-51, 1.-2.**-51)) @ rot.T
        z = x @ off
        pr = pred(x)
        lo, hi = pr-rad, pr+rad
        yl, yh = labels(z, lo), labels(z, hi)
        lo = np.where(yl, np.minimum(lo-1.25, t0-2.5), lo)
        hi = np.where(yh, hi, np.maximum(hi+1.25, t0+2.5))
        for _ in range(nr):
            md = (lo + hi)*.5
            yy = labels(z, md)
            hi = np.where(yy, md, hi)
            lo = np.where(yy, lo, md)
        a, b = ndtr(lo), ndtr(hi)
        width = b-a
        inside = a+u[:, d-1]*width
        outside = u[:, d]*(1-width)
        upper = outside >= a
        outside += upper*width
        li = labels(z, ndtri(inside.clip(2.**-51, 1.-2.**-51)))
        lt = labels(z, ndtri(outside.clip(2.**-51, 1.-2.**-51)))
        est = 1-b + width*li + (1-width)*(lt.astype(float)-upper)
        tot += np.sum(est-ndtr(-pr))
        num += m
    if num == 0:
        return None
    return np.clip(meanpred+tot/num, 0., 1.)


def rare_probe(s, xp, yp):
    """Find large, genuinely discontinuous changes, not just extreme values."""
    d = s.d
    med = np.median(yp)
    dev = np.median(np.abs(yp-med))
    gap = max(5.*abs(med), 16.*dev, 1e-8)
    z = sobol(s.rng, 128, d)
    xq = np.vstack((np.zeros((1,d)), .36*z[:64], 1.6*z[:64], 2.6*z[64:]))
    yq = s.query(xq)
    x = np.vstack((xp, xq))
    y = np.r_[yp,yq]
    if (np.max(np.abs(y-med)) < gap and
            np.quantile(np.abs(yp-med),.91) < .23*max(abs(med),1e-10) and
            np.max(np.abs(y-med)) < 8.5*max(dev,1e-10)):
        # This additional probe uses a separate stream and keeps the original
        # design if the function has no hidden large responses.
        rng = np.random.Generator(s.rng.bit_generator.jumped())
        znew = sobol(rng,256,d)
        xc = znew*np.repeat([.54,1.16,2.13,3.55],64)[:,None]
        yc = s.query(xc)
        x,y = np.vstack((x,xc)),np.r_[y,yc]
    sign = 1. if np.max(y)-med >= med-np.min(y) else -1.
    cut = med+sign*gap
    mark = lambda u, x=None: sign*(u-cut)>0.
    hot, cold = np.flatnonzero(mark(y)), np.flatnonzero(~mark(y))
    if not len(hot) or len(cold) < 16:
        return None
    n = min(12, max(6, len(hot)))
    high = x[s.rng.choice(hot, n, replace=len(hot)<n)].copy()
    low = x[s.rng.choice(cold, n, replace=False)].copy()
    yh, yl = s.query(high), s.query(low)
    dx = high-low
    for _ in range(21):
        mid = .5*(high+low)
        yy = s.query(mid)
        ok = mark(yy)
        high[ok], yh[ok] = mid[ok], yy[ok]
        low[~ok], yl[~ok] = mid[~ok], yy[~ok]
    dj = sign*(yh-yl)
    good = dj > .35*gap
    if np.count_nonzero(good) < n*.65:
        return None
    jump = sign*float(np.median(dj[good]))
    low_scale_hit = float(np.mean(mark(yq[1:65])))
    return mark, jump, bool(mark(yq[0])), x[hot], .5*(high[good]+low[good]), dx[good], low_scale_hit


def sphere(u, d):
    if d == 2:
        q = (2*np.pi)*u[:,0]
        return np.column_stack((np.cos(q),np.sin(q)))
    if d == 3:
        q = (2*np.pi)*u[:,0]
        z = 2*u[:,1]-1
        r = np.sqrt(np.maximum(0.,1-z*z))
        return np.column_stack((r*np.cos(q),r*np.sin(q),z))
    a = ndtri(u[:, :d].clip(2.**-51, 1.-2.**-51))
    return a/np.maximum(np.linalg.norm(a, axis=1, keepdims=True),1e-20)


def angular_dim(d):
    return d-1 if d in (2,3) else d


def radial_fit(u, r, d, shrink=1.):
    # Boundary samples lie close to 1 = a'*z + z'*B*z, with an isotropic prior on B.
    ref = max(float(np.median(r)), .3)
    k, l = np.triu_indices(d, 1)
    z = (r/ref)[:, None]*u
    m = len(z)
    def emb(x):
        return np.column_stack((x*np.sqrt(d), x*x*d, x[:,k]*x[:,l]*d))
    a = emb(z)
    target = 1.-np.sum(z*z, axis=1)
    penalty = shrink*np.r_[np.full(d, .8), np.full(d, .2), np.full(len(k),.5)]
    if m < a.shape[1]:
        t = (a/penalty) @ a.T
        t.flat[::m+1] += 1.
        p = (a.T @ np.linalg.solve(t, target))/penalty
    else:
        h = a.T @ a + np.diag(penalty)
        p = np.linalg.solve(h, a.T @ target)
    lin = p[:d]*np.sqrt(d)
    mat = np.diag(1.+p[d:2*d]*d)
    mat[k,l] = mat[l,k] = .5*d*p[2*d:]
    def pred(t):
        A = np.clip(np.einsum("ij,ij->i", t @ mat, t), .015, 70.)
        B = t @ lin
        return np.clip(ref*2./(B+np.sqrt(B*B+4*A)), .02, math.sqrt(d)+10)
    rv = mat-np.eye(d)*np.trace(mat)/d
    rot = np.linalg.eigh(rv @ rv + .7*np.outer(lin,lin))[1][:,::-1].copy()
    return pred, rot


def shifted_chimass(d, r, dot, norm2):
    if norm2 == 0.:
        return gammainc(d/2., .5*r*r)
    b = dot+r
    cdf = np.where(dot >= 0, ndtr(-dot)-ndtr(-b), ndtr(b)-ndtr(dot))
    j0 = np.sqrt(2.*np.pi)*cdf
    if d == 1:
        res = j0
    else:
        ea, eb = np.exp(-.5*dot*dot), np.exp(-.5*b*b)
        j1 = ea-eb-dot*j0
        for k in range(2,d):
            j0, j1 = j1, (k-1)*j0-dot*j1-r**(k-1)*eb
        res = j1
    return np.maximum(0., np.exp(.5*(dot*dot-norm2)) * 2.**(1-d/2.)/gamma(d/2.)*res)


def measured_ellipsoid(s,label,d,rmax,budget):
    """Candidate quadratic reconstruction, checked by bivariate identities."""
    d0 = s.remaining
    n = 6
    U = sphere(sobol(s.rng,n,d,False),d)
    V = sphere(sobol(s.rng,n,d,False),d)
    V -= np.sum(U*V,axis=1)[:,None]*U
    V /= np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-20)
    test = np.vstack((U,V,(U+V)/np.sqrt(2.),(U-V)/np.sqrt(2.)))
    def locate(w,a,b,steps,endpoint=False):
        if endpoint:
            aa,bb = label(w,a),label(w,b)
            a[~aa],b[bb] = 0.,rmax
        for _ in range(steps):
            c = .5*(a+b)
            y = label(w,c)
            a[y],b[~y] = c[y],c[~y]
        return .5*(a+b)
    uv = np.vstack((test,-test))
    radius = locate(uv,np.zeros(len(uv)),np.full(len(uv),rmax),13)
    Rp,Rm = radius[:len(test)],radius[len(test):]
    if np.max(radius) > .977*rmax:
        return None, (uv,radius)
    pa = (1./(Rp*Rm)).reshape(4,n)
    pb = (1./Rp-1./Rm).reshape(4,n)
    rel = np.abs(pa[0]+pa[1]-pa[2]-pa[3])/np.maximum(.00001,pa[0]+pa[1])
    rel += (np.abs((pb[0]+pb[1])/np.sqrt(2.)-pb[2])+
            np.abs((pb[0]-pb[1])/np.sqrt(2.)-pb[3]))/np.sqrt(pa[0]+pa[1])
    i,j = np.triu_indices(d,1)
    fast = d > 32
    ax_steps = 13 if fast else 15
    steps = 4 if fast else (9 if d<=20 else 8)
    point_cost = steps if fast else steps+2
    minleft = 1800 if fast else 2500
    if (np.quantile(rel,.68)>.007 or
            budget-(d0-s.remaining)-2*ax_steps*d-point_cost*len(i)<minleft):
        return None,(uv,radius)
    eye = np.eye(d)
    Ra = locate(np.vstack((eye,-eye)),np.zeros(2*d),np.full(2*d,rmax),ax_steps)
    ra,rb = Ra[:d],Ra[d:]
    if np.quantile(Ra,.85) > .985*rmax:
        return None,(uv,radius)
    diag,lin = 1./(ra*rb),1./ra-1./rb
    def root(aa,bb):
        return 2./(np.sqrt(bb*bb+4.*aa)+bb)
    base_error = np.abs(root((uv*uv) @ diag,uv @ lin)-radius)
    wd = (eye[i]+eye[j])/np.sqrt(2.)
    rr = root(.5*(diag[i]+diag[j]),(lin[i]+lin[j])/np.sqrt(2.))
    if fast:
        width = max(.034,1.11*np.quantile(base_error,.94))
        middle = rr + width*(.16*s.rng.standard_normal(len(rr))).clip(-.31,.31)
        r = locate(wd,np.maximum(0.,np.minimum(rmax,middle-width)),
                   np.minimum(rmax,middle+width),steps)
        edge = np.flatnonzero(np.abs(r-middle)>.88*width)
        m = max(0,min(len(edge),260,(s.remaining-1900)//7))
        if m:
            ei = edge[:m]
            a = np.maximum(0.,np.minimum(rmax,middle[ei]-3*width))
            b = np.minimum(rmax,middle[ei]+3*width)
            r[ei] = locate(wd[ei],a,b,5,True)
    else:
        width = max(.018,1.40*np.max(base_error))
        r = locate(wd,np.maximum(0.,np.minimum(rmax,rr-width)),
                   np.minimum(rmax,rr+width),steps,True)
    off = (1.-r*((lin[i]+lin[j])/np.sqrt(2.)))/(r*r)-.5*(diag[i]+diag[j])
    A = np.diag(diag)
    A[i,j] = A[j,i] = off
    sv,Q = np.linalg.eigh(A)
    A = (Q*np.maximum(sv,max(sv[-1],1e-10)*1e-7)) @ Q.T
    def pred(t):
        return root(np.sum((t @ A)*t,axis=1),t @ lin)
    err = np.abs(pred(uv)-radius)
    if np.quantile(err,.85) > max(.028,.82*np.quantile(base_error,.85)):
        return None,(uv,radius)
    C = A-np.trace(A)*np.eye(d)/d
    q = np.linalg.eigh(C @ C + .12*np.outer(lin,lin))[1][:,::-1].copy()
    return (pred,q,err,A,lin),(uv,radius)


def radial_inside(s, mark, budget, W=None, center=None, jump_model=None, bulk=None):
    """Polar integration in an orthogonal subspace about an interior pilot."""
    if W is None:
        W = np.eye(s.d)
    d = W.shape[1]
    if center is None:
        center = np.zeros(d)
    center_norm2 = float(center @ center)
    q = np.linalg.qr(W,mode="complete")[0][:,d:]
    base = W @ center
    ydim = q.shape[1]
    dim = angular_dim(d)
    rmax = math.sqrt(d)+8.+np.sqrt(center_norm2)
    def label(w, r, nuisance=0.):
        x = base+(r[:,None]*w) @ W.T+nuisance
        return mark(s.query(x),x)
    start = s.remaining
    ell = None
    pilot = None
    if ((7 <= d <= 32 and budget >= 8200) or
            (32 < d <= 64 and budget >= 12300 and jump_model is None)):
        ell,pilot = measured_ellipsoid(s,label,d,rmax,budget)
    n = 192
    if ell is None:
        u = sphere(sobol(s.rng,n if pilot is None else n-len(pilot[0]),dim,False),d)
        lo,hi = np.zeros(len(u)),np.full(len(u),rmax)
        bisections = 14 if d <= 6 else 10
        for _ in range(bisections):
            mid = .5*(lo+hi)
            ok = label(u,mid)
            lo[ok],hi[~ok] = mid[ok],mid[~ok]
        r = .5*(lo+hi)
        if pilot is not None:
            u,r = np.vstack((pilot[0],u)),np.r_[pilot[1],r]
        fit0,_ = radial_fit(u[:144],r[:144],d)
        er0 = np.abs(r[144:] - fit0(u[144:]))
        const = float(np.median(r[:144]))
        angular = angular_control(u[:144],r[:144],fit0,u[144:],r[144:]) if d<=6 else None
        if np.median(er0) < .94*np.median(np.abs(r[144:]-const)):
            pred,rot = radial_fit(u,r,d)
            err = er0
        else:
            pred = lambda v: np.full(len(v),const)
            rot,err = np.eye(d),np.abs(r[144:]-const)
        if angular is not None and np.mean(angular[1]**1.4) < .94*np.mean(err**1.4):
            pred,err = angular
    else:
        pred,rot,err,shape,axis = ell
    used = start-s.remaining
    # A well-predicted quadratic surface can be measured to much finer
    # precision on a second design, using brackets from the first fit.
    nq = d*(d+3)//2
    if (ell is None and 7 <= d <= 32 and budget-used >= 6300 and
            np.median(er0) < .84*np.median(np.abs(r[144:]-const))):
        m = min(488,max(112,nq+48-n))
        nr = 10 if nq<=n else 7
        if budget-used-m*(nr+2) >= 3500:
            g = sphere(sobol(s.rng,m,dim,False),d) @ rot.T
            pv = pred(g)
            safe = max(.018,1.15*np.max(er0))
            a,b = np.maximum(0.,pv-safe),np.minimum(rmax,np.maximum(.04,pv+safe))
            a = np.minimum(a,b)
            ya,yb = label(g,a),label(g,b)
            a[~ya],b[yb] = 0.,rmax
            for _ in range(nr):
                h = .5*(a+b)
                q0 = label(g,h)
                a[q0],b[~q0] = h[q0],h[~q0]
            rnew = .5*(a+b)
            new,rot2 = radial_fit(np.vstack((u[:144],g)),np.r_[r[:144],rnew],d,
                                  .08 if nq<n else .45)
            err2 = np.abs(new(u[144:])-r[144:])
            if np.mean(err2**1.4) < .76*np.mean(err**1.4):
                pred,rot,err = new,rot2,err2
            used += m*(nr+2)
    rad = float(np.clip(1.2*np.quantile(err,.86)+.006,.010,3.0))
    wide = float(max(2.2*rad,1.16*np.max(err)+.022))
    base_mass = lambda a: gammainc(d/2., .5*a*a)
    mass = lambda a, w: shifted_chimass(d, a, w @ center, center_norm2)
    if jump_model is None:
        intercept, coeff, mat = 1., np.zeros(s.d), None
    else:
        intercept, coeff, mat = jump_model
    raw_coeff = W.T @ coeff
    local_coeff = raw_coeff.copy()
    local_matrix = None
    jbase = intercept
    if mat is not None:
        local_matrix = W.T @ mat @ W
        local_coeff += 2.*W.T @ mat @ base
        jbase += np.trace(mat)-np.trace(local_matrix)
    j0 = jbase+base @ coeff+(0. if mat is None else base @ mat @ base)
    rmom = np.sqrt(2.)*gamma((d+1)/2.)/gamma(d/2.)
    def mass_j(a, w, c0):
        v = mass(a,w)
        if np.any(local_coeff):
            v = c0*v + (w @ local_coeff)*rmom*shifted_chimass(d+1,a,w@center,center_norm2)
        else:
            v = c0*v
        if local_matrix is not None:
            v += d*np.einsum("ij,ij->i",w @ local_matrix,w)*shifted_chimass(
                d+2,a,w@center,center_norm2)
        return v
    mean0 = None
    if ell is not None:
        sv, QQ = np.linalg.eigh(shape)
        ac = center @ shape @ center-axis @ center-1.
        ab = axis-2.*shape @ center
        jv = QQ.T @ raw_coeff
        ma = None if local_matrix is None else QQ.T @ local_matrix @ QQ
        mean0 = quadratic_prob(-ac,-sv,-ab @ QQ,jv if np.any(jv) else None,jbase,ma)
    if mean0 is not None:
        pass
    elif d == 2:
        p = sphere(((np.arange(8192)+.5)/8192)[:,None],d) @ rot.T
        mean0 = np.mean(mass_j(pred(p),p,j0))
    elif d == 3:
        z,w = np.polynomial.legendre.leggauss(112)
        ang = (np.arange(192)+.5)/192
        unit = np.column_stack((np.tile(ang,len(z)),np.repeat(.5*(1+z),len(ang))))
        p = sphere(unit,d) @ rot.T
        mean0 = .5*w @ np.mean(mass_j(pred(p),p,j0).reshape(len(z),len(ang)),axis=1)
    else:
        mean0 = 0.
        for _ in range(3):
            p = sphere(sobol(s.rng,8192,dim,False),d) @ rot.T
            mean0 += np.mean(mass_j(pred(p),p,j0))/3
    if bulk is not None:
        return polar_mixture(s,mark,W,q,center,pred,rot,rad,wide,ell is not None,
                             jump_model,mean0,bulk)
    acc, cnt = 0., 0
    while budget-used >= 3*32:
        m = 1 << (((budget-used)//3).bit_length()-1)
        v = sobol(s.rng,m,dim+3+ydim,False)
        u = sphere(v, d) @ rot.T
        nuisance = ndtri(v[:,dim:dim+ydim].clip(2.**-51,1.-2.**-51)) @ q.T if ydim else 0.
        pr = pred(u)
        a,b = base_mass(np.maximum(0.,pr-rad)),base_mass(pr+rad)
        c,e = base_mass(np.maximum(0.,pr-wide)),base_mass(pr+wide)
        S0, S1, S2 = b-a, (a-c)+(e-b), 1-(e-c)
        v0 = a+S0*v[:,-3]
        v1 = S1*v[:,-2]
        v1 += np.where(v1 < a-c,c,c+b-a)
        v2 = S2*v[:,-1]
        v2 += np.where(v2 < c,0.,e-c)
        dot = u @ center
        a0 = j0 + nuisance @ coeff if ydim else j0
        a1 = u @ local_coeff
        for h,ww in [(v0,S0),(v1,S1),(v2,S2)]:
            r0 = np.sqrt(2*gammaincinv(d/2.,h.clip(2.**-51,1.-2.**-51)))
            yi = label(u,r0,nuisance)
            w0 = np.exp(-.5*center_norm2-r0*dot)
            acc += np.sum(ww*w0*(yi.astype(float)-(r0<=pr))*(a0+a1*r0))
        cnt += m
        used += m*3
    p = mean0 + acc/max(cnt,1)
    return np.clip(p,0.,1.) if jump_model is None else p


def polar_mixture(s, mark, W, Q, center, pred, R, small, wide, quadratic,
                  jump, indicator_mean, bulk):
    """Reuse target draws to correct both the bulk and the boundary model."""
    Rb,bmean,smooth = bulk
    c,b,jmat = jump
    k = W.shape[1]
    m0 = float(center@center)
    shift = W @ center
    vol = lambda r: gammainc(k/2.,.5*r*r)
    band = min(wide,max(2.05*small,.017))
    n = s.remaining
    n2 = int(n*(.20 if quadratic else .29))
    n1 = n-n2
    alpha = n2/n
    dim = angular_dim(k)

    def interval(pr):
        a,b = vol(np.maximum(0.,pr-band)),vol(pr+band)
        empty = b-a<2e-12
        return np.where(empty,0.,a),np.where(empty,1.,b)

    smooth_sum = diff_sum = 0.
    for num, tilt in ((n1,False),(n2,True)):
        rem = num
        while rem:
            m = 1 << (rem.bit_length()-1)
            if tilt:
                u = sobol(s.rng,m,dim+1+Q.shape[1],False)
                w = sphere(u,k) @ R.T
                pr = pred(w)
                a,e = interval(pr)
                h = a+(e-a)*u[:,dim]
                r = np.sqrt(2*gammaincinv(k/2.,h.clip(2.**-51,1.-2.**-51)))
                off = ndtri(u[:,dim+1:].clip(2.**-51,1.-2.**-51)) @ Q.T if Q.shape[1] else 0.
                x = shift+(r[:,None]*w) @ W.T+off
                den = np.exp(-.5*m0-r*(w @ center))*(e-a)
                qratio = 1./np.maximum(den,1e-120)
            else:
                t = sobol(s.rng,m,s.d)
                x = t @ Rb.T
                vv = x @ W-center
                r = np.linalg.norm(vv,axis=1)
                w = vv/np.maximum(r[:,None],1e-100)
                pr = pred(w)
                a,e = interval(pr)
                u = vol(r)
                den = np.exp(-.5*m0-r*(w @ center))*(e-a)
                qratio = ((u>=a)&(u<=e))/np.maximum(den,1e-120)
            y = s.query(x)
            val = mark(y,x)
            if quadratic and small < .046:
                val = np.where(qratio>0.,val,r<=pr)
            J = c+x @ b
            if jmat is not None:
                J += np.einsum("ij,ij->i",x @ jmat,x)
            diff_sum += np.sum(J*(val.astype(float)-(r<=pr))/(1.-alpha+alpha*qratio))
            if not tilt:
                smooth_sum += np.sum(y-smooth(t)-J*val)
            rem -= m
    return bmean+indicator_mean+smooth_sum/n1+diff_sum/n


def rare_background(s, xp, yp, mark, jump, n=2048):
    d = s.d
    x = sobol(s.rng, 32, d)[:max(8,550//(d+1))]
    y, g = grad(s,x)
    rot = basis(g,s.rng)
    yt = np.r_[yp,y]
    xt = np.vstack((xp,x)) @ rot
    m, cv = fit_control(xt,yt-jump*mark(yt),allow_hinge=False,allow_rbf=True)
    t = sobol(s.rng,n,d)
    y = s.query(t @ rot.T)
    return float(m + np.mean(y-jump*mark(y)-cv(t)))


def level_normals(s, mark, surf, directions, with_points=False):
    """Differentiate boundary locations, using batched membership comparisons."""
    n, d = surf.shape
    n = min(n, 7 if d <=32 else 6)
    b = surf[:n]
    v = directions[:n]
    v = v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-100)
    h = .028
    centers = b[:,None,:]+h*np.eye(d)[None,:,:]
    def labels(a):
        x = (centers+a[:,:,None]*v[:,None,:]).reshape(-1,d)
        return mark(s.query(x),x).reshape(n,d)
    lo, hi = np.full((n,d),-2.5*h), np.full((n,d),2.5*h)
    good = (~labels(lo)) & labels(hi)
    for _ in range(9):
        md = (lo+hi)*.5
        fm = labels(md)
        lo[~fm],hi[fm] = md[~fm],md[fm]
    off = -.5*(lo+hi)/h
    nonzero = (good.mean(axis=1) >= .98)&(np.linalg.norm(off,axis=1)>.25)
    off = off[nonzero]
    result = off/np.linalg.norm(off,axis=1,keepdims=True)
    return (result,b[nonzero]) if with_points else result


def refine_span(s, mark, W, normals, surf):
    """Resolve small transverse components in a provisional low-rank normal span."""
    d,k = W.shape
    if k+2 > len(normals) or s.remaining < 9700:
        return W
    Q = np.linalg.qr(W,mode="complete")[0][:,k:]
    v = (normals @ W) @ W.T
    v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-20)
    n = len(v)
    lo, hi = np.full(n,-.024), np.full(n,.024)
    def label(a):
        x = surf+a[:,None]*v
        return mark(s.query(x),x)
    ok = (~label(lo)) & label(hi)
    if ok.sum() <= k:
        return W
    for _ in range(16):
        m = (lo+hi)*.5
        t = label(m)
        lo[~t], hi[t] = m[~t],m[t]
    v, b = v[ok], (surf+.5*(lo+hi)[:,None]*v)[ok]
    if len(v)*(d-k)*13 > min(1900,.21*s.remaining):
        return W
    h = .17
    b = b[:,None,:]+h*Q.T[None,:,:]
    def label(a):
        x = (b+a[:,:,None]*v[:,None,:]).reshape(-1,d)
        return mark(s.query(x),x).reshape(len(v),d-k)
    lo,hi = np.full((len(v),d-k),-.055*h),np.full((len(v),d-k),.055*h)
    ok = (~label(lo))&label(hi)
    for _ in range(11):
        m = (lo+hi)*.5
        a = label(m)
        lo[~a],hi[a] = m[~a],m[a]
    good = np.all(ok,axis=1)
    if good.sum() <= k:
        return W
    g = v[good]-(.5*(lo+hi)/h)[good] @ Q.T
    _, e, vt = np.linalg.svd(g,full_matrices=False)
    if len(e)>k and e[k] < .055*e[k-1]:
        return vt[:k].T.copy()
    return W


def gaussian_importance(s, mark, W, center, sd, fraction=.78):
    # Deterministic stratification across the base target and a defensive tilt.
    d, k = W.shape
    U = np.linalg.qr(W,mode="complete")[0]
    U[:, :k] = W
    n = s.remaining
    if n == 0:
        return 0.
    n0 = int((1-fraction)*n)
    n1 = n-n0
    vals = 0.
    for count, tilt in [(n0, False), (n1, True)]:
        rem = count
        while rem:
            m = 1 << (rem.bit_length()-1)
            z = sobol(s.rng,m,d)
            if tilt:
                z[:,:k] = z[:,:k]*sd+center
            q = z[:,:k]
            lr = .5*(np.sum(q*q,axis=1)-np.sum(((q-center)/sd)**2,axis=1))-np.log(sd).sum()
            weight = 1./(n0/n+n1/n*np.exp(lr.clip(-100.,100.)))
            vals += np.sum(weight*mark(s.query(z @ U.T)))
            rem -= m
    return vals/n


def rare(s, xp, yp, data):
    mark, jump, at_origin, hits, surf, directions, low_scale_hit = data
    if at_origin and s.d >= 12 and low_scale_hit > .68:
        bg = rare_background(s,xp,yp,mark,jump)
        return bg+jump*radial_inside(s,mark,s.remaining)
    normals, bn = level_normals(s,mark,surf,directions,True)
    if len(normals) < 2:
        if not at_origin:
            return None
        bg = rare_background(s,xp,yp,mark,jump)
        return bg+jump*radial_inside(s,mark,s.remaining)
    _, sv, vt = np.linalg.svd(normals,full_matrices=False)
    k = max(2, np.count_nonzero(sv > .044*sv[0]))
    k = min(k,len(sv),s.d)
    W = vt[:k].T.copy()
    if k <= 4:
        W = refine_span(s,mark,W,normals,bn)
    h = hits @ W
    m = np.mean(h,axis=0)
    sel = np.argsort(np.sum(h*h,axis=1))[:8]
    cs = np.vstack((m, np.mean(h[sel],axis=0), h[sel]))
    yc = mark(s.query(cs @ W.T))
    if np.any(yc) and k <= min(6,len(normals)-1):
        c = cs[np.flatnonzero(yc)[0]]
        u = sphere(sobol(s.rng,48,angular_dim(k),False),k)
        test = mark(s.query((c+u*(max(7.,np.linalg.norm(c)*2)) ) @ W.T))
        if not np.any(test):
            bg = rare_background(s,xp,yp,mark,jump)
            return bg+jump*radial_inside(s,mark,s.remaining,W,c)
    if at_origin:
        bg = rare_background(s,xp,yp,mark,jump)
        return bg+jump*radial_inside(s,mark,s.remaining)
    nv = np.mean(normals,axis=0)
    if np.linalg.norm(nv) > .46:
        v = nv/np.linalg.norm(nv)
        t0 = float(np.clip(np.median(surf @ v),-4.5,4.5))
        # Reserve a separate background integral before the boundary estimator.
        bg = rare_background(s,xp,yp,mark,jump)
        val = line_probability(s,v,t0,mark)
        if val is not None:
            return bg+jump*val
    else:
        bg = rare_background(s,xp,yp,mark,jump)
    sd = np.clip(np.std(h,axis=0)*1.45,.28,1.15)
    return bg+jump*gaussian_importance(s,mark,W,m,sd)


def moving_level(x, lo, hi, fallback):
    """Use window midpoints to detect a common level trend across the surface."""
    mid = .5*(lo+hi)
    gap = hi-lo
    j0 = max(float(np.median(gap)),1e-13)
    static_margin = np.minimum(hi-fallback,fallback-lo)/gap
    if len(x)<14 or np.quantile(static_margin,.22)>.21:
        return None
    xvar = max(float(np.sqrt(np.mean(x*x))),.25)
    xc = x.mean(axis=0)
    h = float(np.mean(np.sum((x-xc)**2,axis=1))/xvar**2)
    def feats(z):
        z = (z-xc)/xvar
        return np.column_stack((np.ones(len(z)),z,(np.sum(z*z,axis=1)-h)/max(np.sqrt(h),1.)))
    A = feats(x)
    reg = np.ones(A.shape[1])*max(2.6,.19*len(x))
    reg[0],reg[-1] = .35,1.3
    hess = A.T @ A+np.diag(reg)
    v = np.linalg.solve(hess,A.T)
    coef = v @ (mid-fallback)
    Hv = A @ coef
    diag = np.einsum('ij,ji->i',A,v)
    loo = fallback + (Hv-diag*(mid-fallback))/(1.-diag).clip(.04,1.)
    margin = np.minimum(hi-loo,loo-lo)/gap
    if (np.mean(np.maximum(0.,.18-margin)**2) >
            .61*np.mean(np.maximum(0.,.18-static_margin)**2)):
        return None
    return lambda z: fallback+np.clip(feats(z) @ coef,-.60*j0,.60*j0)


def common_probe(s, xp, yp):
    """Locate and check a common jump level on independent radial chords."""
    d = s.d
    x = sobol(s.rng, 32, d)
    radii = np.array([0.,.26,.49,.67,.84,1.,1.2,1.48,1.9,2.45,3.1])
    xx = radii[None,:,None]*x[:,None,:]
    yy = s.query(xx.reshape(-1,d)).reshape(len(x),-1)
    ds = np.diff(yy,axis=1)
    i = np.arange(len(x))
    j = np.argmax(np.abs(ds),axis=1)
    scale = np.quantile(yp,.90)-np.quantile(yp,.10)
    amp = max(.085*abs(np.median(yp)),.22*scale,1e-10)
    ok = np.abs(ds[i,j]) > amp
    i,j = i[ok],j[ok]
    if len(i) < 8:
        return None
    plus = ds[i,j]>0
    a, b = j+plus, j+(~plus)
    zhi, zlo = xx[i,a].copy(),xx[i,b].copy()
    hi, lo = yy[i,a].copy(),yy[i,b].copy()
    target = .5*(hi+lo)
    dx = zhi-zlo
    for _ in range(18):
        md = .5*(zhi+zlo)
        fm = s.query(md)
        u = fm > target
        zhi[u], hi[u] = md[u],fm[u]
        zlo[~u],lo[~u] = md[~u],fm[~u]
        if _ == 8 and np.count_nonzero(hi-lo > amp) < 7:
            return None
    keep = (hi-lo > amp)&((hi-lo) < 8.*max(amp,scale))
    if np.count_nonzero(keep) < 7:
        return None
    gap = hi[keep]-lo[keep]
    margin = .08*gap
    cands = np.quantile((hi[keep]+lo[keep])*.5,np.linspace(.1,.9,17))
    vote = ((lo[keep,None]+margin[:,None]<cands)&(cands<hi[keep,None]-margin[:,None]))
    j = int(np.argmax(vote.sum(axis=0)))
    cut = float(cands[j])
    zb = .5*(zhi[keep]+zlo[keep])
    fn = moving_level(zb,lo[keep],hi[keep],cut)
    if fn is None:
        keep[keep] = vote[:,j]
        sep = lambda y,z=None: y>cut
    else:
        u = fn(zb)
        keep[keep] = (lo[keep]+margin<u)&(u<hi[keep]-margin)
        def sep(y,z=None):
            if z is None:
                return y>cut
            return y>fn(z.reshape(-1,d)).reshape(np.shape(y))
    if keep.sum() < 7:
        return None
    pp = sep(yp,xp)
    if min(np.count_nonzero(pp),np.count_nonzero(~pp)) < 32:
        return None
    majority = float(np.mean(sep(yy[:,-1],xx[:,-1])))
    if .15 < majority < .85:
        return None
    above_inside = majority <= .15
    sign = 1. if above_inside else -1.
    at_origin = sep(yy[0,:1],xx[0,:1])[0] == above_inside
    mark = lambda y,z=None: sep(y,z) == above_inside
    zc = .5*(zhi[keep]+zlo[keep])
    j0 = sign * float(np.median(hi[keep]-lo[keep]))
    hits = np.vstack((xp[mark(yp,xp)],xx[mark(yy,xx)]))
    return mark, at_origin, j0, zc, sign*dx[keep], hits, sign*(hi[keep]-lo[keep])


def common_models(s, xp, yp, mark, jump, surf, gaps):
    """Fit a smooth bulk control and a low-order coefficient of the event."""
    d = s.d
    pts = sobol(s.rng,32,d)[:max(10,650//(d+1))]
    y,g = grad(s,pts)
    rot = basis(g,s.rng)
    xx = np.vstack((xp,pts)) @ rot
    yy = np.r_[yp,y]
    sgn = mark(yy,np.vstack((xp,pts)))
    A = poly_features(xx,10)
    nparam = A.shape[1]
    jj0 = yy-jump*sgn
    sb = surf @ rot
    nt = min(416,len(yy)-64)
    def suite(deg):
        if deg == 1:
            L = np.column_stack((np.ones(len(xx)),xx))
            Lb = np.column_stack((np.ones(len(surf)),sb))
        else:
            L = poly_features(xx,6)
            Lb = poly_features(sb,6)
        D = np.column_stack((A,L*sgn[:,None]))
        R = np.ones(D.shape[1])*3.
        R[0] = 1e-6
        R[nparam:] = 18.
        R[nparam] = 10.
        R[nparam+1+d:] = 38.
        D2 = np.column_stack((np.zeros((len(surf),nparam)),Lb))
        def fit(n0):
            return ridge_fit(np.vstack((D[:n0],2.4*D2)),np.r_[jj0[:n0],2.4*(gaps-jump)],R)
        pred = D[nt:] @ fit(nt)
        e = np.mean((jj0[nt:]-pred)**2)
        return e,fit,L
    a,fit1,L1 = suite(1)
    b,fit2,L2 = suite(2)
    use2 = b < a*.90
    w = (fit2 if use2 else fit1)(len(yy))
    jj = float(w[nparam]+jump)
    jc = w[nparam+1:]
    jz = rot @ jc[:d]
    mat = None
    if use2:
        m0 = np.diag(jc[d:2*d]/np.sqrt(2.))
        i,j = np.triu_indices(min(d,6),1)
        m0[i,j] = m0[j,i] = .5*jc[2*d:]
        jj -= np.trace(m0)
        mat = rot @ m0 @ rot.T
    sv = (L2 if use2 else L1) @ w[nparam:]+jump
    yy0 = yy-sv*sgn
    mean, smoother = fit_control(xx,yy0,allow_hinge=False)
    return (rot,mean,smoother), (jj,jz,mat)


def common_jump(s, xp, yp, data):
    mark, at_origin, jump, surf, directions, hits, gaps = data
    d = s.d
    rr = np.linalg.norm(surf,axis=1)
    W, c = None, None
    if not at_origin or np.quantile(rr,.85) > 1.36*np.quantile(rr,.15):
        g, bn = level_normals(s,mark,surf,directions,True)
        if len(g) >= 4:
            _, sv, vt = np.linalg.svd(g,full_matrices=False)
            k = max(2, np.count_nonzero(sv > .053*sv[0]))
            if k <= min(6,len(g)-1):
                W = vt[:k].T.copy()
                if k <= 4:
                    W = refine_span(s,mark,W,g,bn)
                hc = hits @ W
                clos = np.argsort(np.sum(hc*hc,axis=1))[:8]
                cands = np.vstack((np.zeros((1,k)), np.mean(hc,axis=0), hc[clos]))
                xx = cands @ W.T
                m = mark(s.query(xx),xx)
                if np.any(m):
                    c = cands[np.flatnonzero(m)[0]]
                else:
                    W = None
    if not at_origin and W is None:
        return None
    ctrl, J = common_models(s,xp,yp,mark,jump,surf,gaps)
    return radial_inside(s,mark,s.remaining,W,c,J,ctrl)


def _patch_hessian(s, rot, anchor, k):
    """Full finite-difference Hessian in the leading k coordinates."""
    h = .005
    e = h*rot[:,:k].T
    i,j = np.triu_indices(k,0)
    z = anchor @ rot.T
    Y = s.query(np.vstack((z[None],z+e,z+e[i]+e[j])))
    yp, yy = Y[1:k+1],Y[k+1:]
    H = np.zeros((k,k))
    H[i,j] = H[j,i] = (yy-yp[i]-yp[j]+Y[0])/(h*h)
    g = (yp-Y[0])/h-.5*h*np.diag(H)
    return g,H


def local_hinge_control(s, t, y, rot, old):
    """Use a jump in the locally observed Hessian as a quadratic prior."""
    if not hasattr(old,"hinges") or s.remaining < 12500:
        return None
    p0,signs,k0,b0 = old.hinges
    if len(signs)!=1 or s.d>64:
        return None
    sign, b0 = signs[0], b0[0]
    d = s.d
    F0 = hinge_features(t,k0)
    a0 = F0 @ b0
    sd = float(np.std(a0))
    if sd < .115*np.std(y):
        return None
    good = np.arange(len(t)) < len(t)-128
    il = np.flatnonzero(good & (a0<-.35*sd))
    ih = np.flatnonzero(good & (a0>.35*sd))
    if min(len(il),len(ih))<13:
        return None
    # A short chord keeps the two observations of the smooth background close.
    T0,T1 = t[il],t[ih]
    dd = np.sum(T0*T0,axis=1)[:,None]+np.sum(T1*T1,axis=1)-2.*T0 @ T1.T
    i,j = np.unravel_index(np.argmin(dd),dd.shape)
    A,B = T0[i].copy(),T1[j].copy()
    lo,hi = 0.,1.
    za = (A+B)*.5
    for _ in range(13):
        mid = .5*(lo+hi)
        za = (1-mid)*A+mid*B
        if (hinge_features(za[None],k0) @ b0)[0] > 0:
            hi = mid
        else:
            lo = mid
    off = B-A
    stride = min(.36, .65/max(np.linalg.norm(off),1e-20))
    a,b = za-stride*off,za+stride*off
    k = min(d,31)
    gm,Hm = _patch_hessian(s,rot,a,k)
    gp,Hp = _patch_hessian(s,rot,b,k)
    H = np.clip(.5*sign*(Hp-Hm),-20*max(sd,1e-10),20*max(sd,1e-10))
    nH = np.linalg.norm(H)
    if not .07*sd < nH < 5.*sd:
        return None
    lin = b0[1:1+d].copy()
    lin[:k] = sign*(gp-gm-Hm@(b[:k]-a[:k]))-2.*H @ b[:k]
    if np.linalg.norm(lin)>5.5*sd:
        return None
    # Recalibrate the level and linear coefficients. Quadratic and background
    # coefficients remain regularized, so model selection can reject a poor chart.
    X = hermite(t)
    qquad = np.sum((t[:,:k] @ H)*t[:,:k],axis=1)-np.trace(H)
    P = np.column_stack((np.ones(len(t)),t,qquad))
    amp = max(float(np.std(y)),1e-13)
    shift = float(np.median(y))
    nc = X.shape[1]
    reg = np.r_[np.r_[.05,np.full(nc-1,4.)],.07,np.full(d,3.8),1.7]
    start = np.r_[p0,b0[0],lin,1.]
    start[:nc+d+1] /= amp
    start[0] -= shift/amp
    change = 1./amp
    P[:,-1] *= change
    target = (y-shift)/amp
    eps = .017
    def loss(v):
        f = P @ v[nc:]
        R = X @ v[:nc]+sign*eps*np.logaddexp(0.,f/eps)-target
        diff = v-start
        g = np.r_[X.T @ R,sign*(P.T @ (R*expit(f/eps)))]+reg*diff
        return .5*(R @ R+np.dot(reg*diff,diff)),g
    opt = minimize(loss,start,jac=True,method="L-BFGS-B",
                   options={"maxiter":95,"ftol":1e-8,"maxls":15}).x
    p = opt[:nc]*amp
    p[0] += shift
    H *= opt[-1]
    idx,jdx = np.triu_indices(k,1)
    q = np.r_[opt[nc:nc+1+d]*amp,np.r_[np.sqrt(2.)*np.diag(H),np.zeros(d-k)],
              2.*H[idx,jdx]]
    def new(z):
        return hermite(z) @ p + sign*np.maximum(0.,hinge_features(z,k) @ q)
    u = sobol(s.rng,192,d)
    z = s.query(u @ rot.T)
    if np.mean((z-new(u))**2)> .70*np.mean((z-old(u))**2):
        return None
    mean = p[0]+sign*positive_quadratic_mean(q,d,k)
    new.hinges = p,signs,k,q[None,:]
    return mean,new


def nets(s, rot, xpilot, ypilot, active=None, grads=None, project_rank=0, backup_rot=None):
    """Subtract a pilot-trained function with a known Gaussian mean."""
    tp = xpilot @ rot
    mean, control = fit_control(tp, ypilot, active,
                                allow_hinge=not np.any(ypilot==0.),grads=grads)
    if active is not None and np.min(ypilot)==0. and np.any(ypilot>0.) and s.remaining>=10000:
        ans = payoff_proposal(s,rot,tp,ypilot,mean,control,active,sobol)
        if ans is not None:
            return ans
    patch = local_hinge_control(s,tp,ypilot,rot,control)
    if patch is not None:
        mean,control = patch
    if project_rank and active is not None and not hasattr(control,"hinges"):
        v = paired_projection(s,rot,mean,control,project_rank,active,sobol)
        if v is not None:
            return v
    if project_rank and s.remaining >= 11800:
        k = project_rank
        t = np.zeros((768,s.d))
        t[:,:k] = sobol(s.rng,len(t),k)
        y = s.query(t @ rot.T)
        v = sobol(s.rng,192,s.d)
        yv = s.query(v @ rot.T)
        res = projected_control(t,y,k,active,control,yv,v)
        if res is not None:
            dm,control = res
            mean += dm
    internal = None
    anti = False
    if grads is not None:
        za = xpilot[:len(grads)] @ rot
        dim = s.d
        h = 2e-4
        ep = (za[:,None,:]+h*np.eye(dim)[None,:,:]).reshape(-1,dim)
        D = (control(ep).reshape(-1,dim)-control(za)[:,None])/h
        E = grads-D
        norms = np.linalg.norm(grads,axis=1)
        residual = np.linalg.norm(E,axis=1)
        cap = max(np.quantile(norms,.82),1e-14)
        a = np.mean(np.minimum(residual,cap)**2)
        b = np.mean(np.minimum(norms,cap)**2)
        if a < .32*b:
            ER = E*np.minimum(1.,cap/np.maximum(residual,1e-20))[:,None]
            GR = grads*np.minimum(1.,cap/np.maximum(norms,1e-20))[:,None]
            C = ER.T @ ER + max(.012,.10*a/max(b,1e-28))*(GR.T @ GR)
            internal = np.linalg.eigh(C)[1][:,::-1].copy()
        if a < .55*b and not np.any(ypilot==0.) and s.remaining>=9900:
            t = sobol(s.rng,96,dim)
            z = np.vstack((t,-t))
            y = s.query(z @ rot.T)-control(z)
            anti = np.var(.5*(y[:len(t)]+y[len(t):])) < .25*np.var(y)
    tsets, vsets = [], []
    # Prefer complete dyadic nets. Independently scramble smaller remainders.
    while s.remaining >= 64:
        n = 1 << (s.remaining.bit_length()-1)
        t = sobol(s.rng, n//2 if anti else n, s.d)
        if internal is not None:
            t = t @ internal.T
        elif backup_rot is not None and len(tsets)==1:
            t = t @ (backup_rot.T @ rot)
        if anti:
            t = np.vstack((t,-t))
        y = s.query(t @ rot.T)
        if not tsets:
            check = float(mean+np.sum((y-control(t))/n))
            if math.isfinite(check):
                s.pilot_value = check
        tsets.append(t)
        vsets.append(y)
    if not tsets:
        return np.mean(ypilot)
    t1, y1 = tsets[0],vsets[0]
    if len(tsets)<2 or s.d == 0:
        return mean+np.mean(y1-control(t1))
    t2,y2 = np.vstack(tsets[1:]),np.concatenate(vsets[1:])
    late = min(17.5, .61*s.limit)
    if active is not None and len(t2)>=2048 and time.monotonic()-s.started < late:
        a,c1 = cross_control(t2,y2,mean,control,active,True,project_rank)
        b,c2 = cross_control(t1,y1,mean,control,active,time.monotonic()-s.started < late,project_rank)
    else:
        a,b,c1,c2 = mean,mean,control,control
    return (len(y1)*a+len(y2)*b+np.sum(y1-c1(t1))+np.sum(y2-c2(t2)))/(len(y1)+len(y2))


def kink_normal_span(s, rot, C):
    """Isolate stable gradient jumps on short chords, even at nonzero values."""
    d = s.d
    n = 11 if d <= 32 else 8
    v = rot[:,0]
    z = sobol(s.rng,n,d)
    z -= (z @ v)[:,None]*v
    nodes = np.array([-2.75,-1.65,-.97,-.46,0.,.46,.97,1.65,2.75])
    q = z[:,None,:]+nodes[None,:,None]*v
    h = .00018
    def slopes(x):
        y = s.query(np.vstack((x-h*v,x+h*v)))
        return (y[len(x):]-y[:len(x)])/(2*h)
    p = slopes(q.reshape(-1,d)).reshape(n,-1)
    D = np.diff(p,axis=1)
    j = np.argmax(np.abs(D),axis=1)
    k = np.arange(n)
    amp = np.abs(D[k,j])
    valid = amp > max(.16*np.sqrt(np.trace(C)/max(10,d)),1e-12)
    if np.count_nonzero(valid)<4:
        return None
    z, j, k, amp = z[valid], j[valid], k[valid], amp[valid]
    lo, hi = nodes[j].copy(),nodes[j+1].copy()
    dl, dh = p[k,j].copy(), p[k,j+1].copy()
    cut = .5*(dl+dh)
    sign = np.sign(dh-dl)
    gap0 = amp.copy()
    for i in range(12):
        m = .5*(lo+hi)
        dy = slopes(z+m[:,None]*v)
        same = (dy-cut)*sign<0.
        lo[same],dl[same] = m[same],dy[same]
        hi[~same],dh[~same] = m[~same],dy[~same]
        if i==6:
            gap0 = np.abs(dh-dl)
            if np.count_nonzero(gap0>.34*amp)<4:
                return None
    ok = gap0>.31*amp
    if np.count_nonzero(ok)<4:
        return None
    good = np.flatnonzero(ok)
    if len(good)>7:
        good = good[np.argsort(-gap0[good])[:7]]
    a = z[good]+(lo[good]-.0011)[:,None]*v
    b = z[good]+(hi[good]+.0011)[:,None]*v
    _, dg = grad(s,np.vstack((a,b)),h=1.75e-5)
    A = dg[len(good):]-dg[:len(good)]
    gn = np.linalg.norm(A,axis=1)
    vote = np.abs(A @ v)/np.maximum(gap0[good],1e-100)
    ok = (vote>.75)&(vote<1.7)&(gn>1e-12)
    if ok.sum()<4:
        return None
    A = A[ok]/np.sqrt(gn[ok,None])
    e,U = np.linalg.eigh(A.T @ A)
    e = e[::-1]
    choices = [i for i in range(2,min(5,len(A))) if e[i] < .025*e[i-1] and
               e[:i].sum()>.9985*e.sum() and e[i-1]>4e-6*e[0]]
    if not choices:
        return None
    rank = max(choices,key=lambda i:e[i-1]/max(1e-9*e[0],e[i]))
    V = U[:,::-1].copy()
    B = V[:,:rank].T @ C @ V[:,:rank]
    if np.trace(B)<.935*np.trace(C):
        return None
    V[:,:rank] = V[:,:rank] @ np.linalg.eigh(B)[1][:,::-1]
    return V,rank


def active_span(s, xi, gi, rot):
    d = s.d
    ng = np.linalg.norm(gi,axis=1)
    cap = max(1e-15, np.quantile(ng,.88)*1.2)
    B = gi * np.minimum(1.,cap/np.maximum(ng,1e-15))[:,None]
    C = B.T @ B
    ev = np.maximum(np.linalg.eigvalsh(C)[::-1],0.)
    if ev[0] < 1e-20 or ev[:5].sum() < .94*ev.sum():
        return rot, 0
    if ev[:4].sum()>.968*ev.sum() and s.remaining>12400:
        fit = kink_normal_span(s,rot,C)
        if fit is not None:
            return fit
    if s.remaining<11600:
        return rot,0
    n = 8 if d <= 24 else 6
    subset = np.argsort(ng)[-n:]
    # A third difference of gradients largely cancels the smooth bulk.
    offsets = np.array([-.54,-.18,.18,.54])
    xx = (xi[subset,None,:]+offsets[None,:,None]*rot[:,0]).reshape(-1,d)
    _,g = grad(s,xx)
    gd = np.einsum('ijk,j->ik',g.reshape(n,4,d),[-1.,3.,-3.,1.])
    gdn = np.linalg.norm(gd,axis=1)
    gd *= np.minimum(1.,max(np.quantile(gdn,.84),1e-14)/np.maximum(gdn,1e-14))[:,None]
    H = gd.T @ gd
    if np.trace(H) < 1e-19:
        return rot, 0
    e,w = np.linalg.eigh(H)
    e = e[::-1]
    opts = [k for k in (2,3,4,5)
            if e[k] < .20*e[k-1] and e[:k].sum() > .989*e.sum() and e[k-1]>.0003*e[0]]
    if not opts:
        return rot,0
    rank = max(opts,key=lambda k: e[k-1]/max(e[k],.0005*e[0]))
    # Sort inside the accurately identified span using the usual pilot activity.
    V = w[:,::-1].copy()
    if rank < min(d-1,5):
        Q = V[:,rank:]
        ec,Wc = np.linalg.eigh(Q.T @ C @ Q)
        for a in range(min(5-rank,d-rank-1)):
            if (ec[-1-a] >= .014*np.trace(C) or
                ec[-1-a] >= max(.005*np.trace(C),4.*ec[-2-a])):
                continue
            break
        else:
            a += 1
        if a:
            V[:,rank:] = Q @ Wc[:,::-1]
            rank += a
    R = V[:,:rank]
    G0 = R.T @ C @ R
    V[:,:rank] = R @ np.linalg.eigh(G0)[1][:,::-1]
    return V,rank


def solve(s):
    d = s.d
    n = min(40, max(12, 1800//(d+1)))
    xp = sobol(s.rng, 512, d)
    yp = s.query(xp)
    s.pilot_value = float(np.sum(yp/len(yp)))
    vals, ct = np.unique(yp, return_counts=True)
    if len(vals) == 2 and min(ct) >= 12:
        ans = digital(s, xp, yp, vals)
        if ans is not None:
            return ans
    if not np.any(yp == 0.) and np.all(np.isfinite(yp)):
        data = rare_probe(s,xp,yp)
        if data is not None:
            ans = rare(s,xp,yp,data)
            if ans is not None:
                return ans
        if s.remaining > 14500:
            data = common_probe(s,xp,yp)
            if data is not None:
                ans = common_jump(s,xp,yp,data)
                if ans is not None:
                    return ans
    xi = sobol(s.rng, 64, d)[:n]
    peak = False
    if not np.any(yp==0.):
        q = np.quantile(yp,[.09,.51,.61,.88,.992])
        w = (q[3]-q[1])+(q[1]-q[0])
        if (q[3]-q[1] > 3.1*(q[1]-q[0]) and w > 1e-11 and
                q[4]-q[3] < .88*(q[3]-q[2])):
            jj = np.flatnonzero((yp[:384]>=q[2])&(yp[:384]<=q[3]))
            if len(jj)>n:
                nn = n//2
                ix = jj[np.linspace(0,len(jj)-1,nn).astype(int)]
                xi[:nn] = xp[ix]
                peak = True
    if np.mean(yp==0.) > .80 and np.any(yp>0.):
        inds = np.flatnonzero(yp > 0.)
        num = min(len(inds),n//2)
        xi[:num] = xp[s.rng.choice(inds,num,replace=False)]
    yi, gi = grad(s, xi)
    rot = basis(gi,s.rng,.67 if peak else .50)
    if np.any(yp == 0.) and np.min(yp)==0. and len(vals)>2:
        zero = np.mean(yp==0.)
        ans = None
        if zero>.82 and np.count_nonzero(yp)>3:
            ans = importance_payoff(s,xp,yp,rot,sobol)
        if ans is not None:
            return ans
    rank = 0
    oldrot = rot
    if not np.any(yp==0.) and s.remaining >= 12300:
        rot,rank = active_span(s,xi,gi,rot)
    G = gi @ rot
    active = np.sum(G**2,axis=0)/len(gi)
    return nets(s,rot,np.vstack([xi,xp]),np.r_[yi,yp],active,G,rank,
                oldrot if rank else None)


def main():
    s = Session()
    try:
        result = float(solve(s))
        if not math.isfinite(result):
            raise ArithmeticError("non-finite estimate")
    except (ArithmeticError, ValueError, np.linalg.LinAlgError, TimeoutError) as exc:
        print(f"cubature: numerical fallback ({exc})",file=sys.stderr,flush=True)
        result = s.pilot_value
        if s.remaining >= 256 and time.monotonic()-s.started < s.limit-8.:
            n = 1 << (min(s.remaining,8192).bit_length()-1)
            y = s.query(sobol(s.rng,n,s.d))
            trial = float(np.sum(y/n))
            if math.isfinite(trial):
                result = trial
        if result is None or not math.isfinite(result):
            raise
    print(json.dumps({"type": "result", "estimate": result},allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
