"""Point-query geometry for binary payoffs and separated jumps."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr

from numerics import (complement, eigbasis, fit_design, inv_normal, normal_pdf,
                      normals, sobol, unit)


def bisect(session, base, direction, left, right, is_upper, n_steps):
    """The caller supplies observed/opposite endpoint labels."""
    lo, hi = np.array(left, dtype=float, copy=True), np.array(right, dtype=float, copy=True)
    for _ in range(n_steps):
        mid = 0.5 * (lo + hi)
        upper = is_upper(session.query(base + mid[:, None] * direction))
        lo = np.where(upper, lo, mid)
        hi = np.where(upper, mid, hi)
    return (lo + hi) * 0.5


def logistic_plane(x, y, ridge=.006):
    y = np.asarray(y, dtype=float)
    n, d = x.shape
    p = np.clip(y.mean(), .001, .999)
    X = np.column_stack((np.ones(n), x))
    coef = np.r_[np.log(p / (1-p)), np.zeros(d)]

    def objective(a):
        s = X @ a
        loss = (np.logaddexp(0., s) - y*s).mean() + (ridge/2) * (a[1:] @ a[1:])
        g = (X.T @ (expit(s) - y)) / n
        g[1:] += ridge*a[1:]
        return loss, g

    a = minimize(objective, coef, method="L-BFGS-B", jac=True,
                 options={"maxiter": 75, "ftol": 1.e-10}).x
    return a[0], a[1:]


def threshold_gradient(session, base, direction, roots, offsets, is_upper,
                       spread=.16, steps=8):
    """Implicit differentiation by displaced, rebracketed line intersections."""
    n, d = base.shape
    k = len(offsets)
    x = (base[:, None] + offsets).reshape(-1, d)
    t = np.repeat(roots, k)
    v = direction if direction.ndim == 1 else np.repeat(direction, k, axis=0)
    lo, hi = t - spread, t + spread
    zl = session.query(x + lo[:, None]*v)
    zh = session.query(x + hi[:, None]*v)
    good = (~is_upper(zl) & is_upper(zh)).reshape(n, k).all(axis=1)
    if not good.any():
        return good, np.empty((0, k))
    ii = np.repeat(good, k)
    b = bisect(session, x[ii], v if v.ndim == 1 else v[ii], lo[ii], hi[ii], is_upper, steps)
    return good, b.reshape(-1, k) - roots[good, None]


class ThresholdFeatures:
    """Low-order polynomial response surface, with optional gradient observations."""

    def __init__(self, d, strong):
        self.d = d
        self.p = min(d, 8 if strong else 5)
        self.q = min(d, 10 if strong else 6)
        i, j = np.triu_indices(min(d, 20 if strong else 11), 1)
        keep = i < (6 if strong else 3)
        self.i, self.j = i[keep], j[keep]
        self.dim = 1 + d + self.q + len(self.i) + self.p * (2 if strong else 1)
        self.strong = strong

    def __call__(self, x):
        a = x[:, :self.p]
        a2 = a*a
        cols = [np.ones((len(x), 1)), x, x[:, :self.q]**2 - 1,
                x[:, self.i] * x[:, self.j], a * (a2 - 3)]
        if self.strong:
            cols.append(a2 * (a2 - 6) + 3)
        return np.column_stack(cols)

    def derivative(self, x):
        n, d = x.shape
        jac = np.zeros((n, d, self.dim))
        ii = np.arange(d)
        jac[:, ii, 1 + ii] = 1.
        q = np.arange(self.q)
        jac[:, q, 1 + d + q] = 2 * x[:, :self.q]
        off = 1 + d + self.q
        r = off + np.arange(len(self.i))
        jac[:, self.i, r] = x[:, self.j]
        jac[:, self.j, r] = x[:, self.i]
        r = off + len(self.i) + np.arange(self.p)
        p = np.arange(self.p)
        a = x[:, :self.p]
        jac[:, p, r] = 3 * (a*a - 1.)
        if self.strong:
            jac[:, p, r + self.p] = 4 * a * (a*a - 3.)
        return jac.reshape(-1, self.dim)


def threshold_model(w, t, wg, slopes):
    """Choose regularization and model order on a held-out randomized net."""
    d = w.shape[1]
    n = len(w)
    stop = min(n - 50, round(n * .75))
    # Principal curvature directions (rather than the average slope).
    A = (w[:stop].T * (t[:stop] - t[:stop].mean())) @ w[:stop] / stop
    B = A @ A
    if len(slopes) > 1:
        C = slopes - slopes.mean(axis=0)
        C = C.T @ C / len(C)
        B = C + .045 * B * (np.trace(C) + 1.e-5) / (np.trace(B) + 1.e-9)
    _, U = eigbasis(B)
    rp, gp = w @ U, wg @ U
    grad = slopes @ U
    best = None
    for strong in (False, True):
        feats = ThresholdFeatures(d, strong)
        design = feats(rp)
        deriv = feats.derivative(gp)
        for strength, gwt in ((.007, 1.2), (.035, .35), (.10, 3.0)):
            penalty = np.full(feats.dim, strength * stop)
            penalty[0] = 1.e-10
            penalty[1:1+d] *= .2
            a = np.vstack((design[:stop], deriv * gwt))
            b = np.r_[t[:stop], grad.ravel() * gwt]
            coef = fit_design(a, b, penalty)
            err = t[stop:] - design[stop:] @ coef
            mse = np.mean(err*err)
            if best is None or mse < best[0]:
                best = (mse, feats, penalty, design, deriv, gwt, err)
    mse, feats, pe, design, deriv, gwt, err = best
    coef = fit_design(np.vstack((design, deriv * gwt)),
                      np.r_[t, grad.ravel() * gwt], pe)
    return U, feats, coef, np.sqrt(mse), err


def graph_bisect_correction(session, rng, n, U, v, root, sigma, is_upper, steps=6):
    """Integrate a refined step on each line with one full-support correction."""
    d = len(v)
    design = sobol(rng,n,d+1)
    w = inv_normal(design[:,:d-1])
    a = w@U.T
    guess = root(w)
    spread = max(.024, 3.25*sigma)
    lo,hi=guess-spread,guess+spread
    yy = session.query(np.r_[a+lo[:,None]*v,a+hi[:,None]*v]).reshape(2,n)
    usable = ~is_upper(yy[0]) & is_upper(yy[1])
    if usable.mean() < .90:
        return None
    ell = lo[usable].copy()
    h = hi[usable].copy()
    b = a[usable]
    for _ in range(steps):
        mid = .5*(ell+h)
        right = is_upper(session.query(b+mid[:,None]*v))
        ell,h = np.where(right,ell,mid),np.where(right,mid,h)
    L,H = ndtr(guess),ndtr(guess)
    L[usable],H[usable] = ndtr(ell),ndtr(h)
    cut = .5*(L+H)
    width = np.maximum(H-L,1.e-15)
    base_frac = .12
    in_tight = (design[:, -1] >= base_frac) & usable
    t0 = design[:,-2]
    t0 = np.where(in_tight,L+width*t0,t0)
    density = np.where(usable,base_frac+(1-base_frac)*((t0 >= L)&(t0 <= H))/width,1.)
    chosen = is_upper(session.query(a+inv_normal(t0)[:,None]*v))
    remainder = (chosen.astype(float) - (t0>cut))/density
    return float(np.mean(ndtr(guess)-cut+remainder))


def graph_mean(rng, root, dim, n=65536, rep=2):
    answers = []
    for _ in range(rep):
        w = normals(rng,n,dim)
        answers.append(sum(ndtr(-root(z)).sum() for z in np.array_split(w,8))/n)
    return float(np.mean(answers))


def correction_net(session, rng, U, v, root, sig, payoff, N):
    """Balance-weighted correction, with the graph in the expectation formula."""
    n1 = 1 << (max(1, int(N*.81)).bit_length()-1)
    n3 = max(256, N//12)
    n2 = N - n1 - n3
    if n2 > .30*N:
        n1,n2=n1+n2//2,n2-n2//2
    sizes = np.array([n1,n2,n3])
    frac = sizes/N
    ret = 0.
    for j, nn in enumerate(sizes.tolist()):
        if not nn:
            continue
        u = sobol(rng,nn,len(v))
        z,ww = inv_normal(u[:,0]),inv_normal(u[:,1:])
        mu = root(ww)
        t = z if j == 2 else mu+(sig if j == 0 else 3*sig)*z
        normal = normal_pdf(t)
        mix = (frac[0]*normal_pdf((t-mu)/sig)/sig +
               frac[1]*normal_pdf((t-mu)/(3*sig))/(3*sig)+frac[2]*normal)
        vals = payoff(session.query(ww@U.T+t[:,None]*v))
        ret += np.sum((vals-(t>mu))*(normal/np.maximum(mix,1.e-300)))/N
    return ret


def binary_cubature(session, rng, x, y):
    """Learn a graph control variate, then integrate the unmodeled part by IS."""
    d = session.d
    amp = float(y.max() - y.min())
    offset = float(y.min())
    if amp <= 0:
        return None
    labels = y > offset + .5 * amp
    if not .015 <= labels.mean() <= .985:
        return None
    alpha, v = logistic_plane(x, labels)
    if np.linalg.norm(v) < .1:
        return None
    center = np.clip(-alpha / np.linalg.norm(v), -3.1, 3.1)
    v = unit(v)
    U = complement(v)
    n = 288
    if session.remaining < n*13 + 6200:
        return None
    w = normals(rng, n, d-1)
    b = w @ U.T
    def is_upper(vals):
        return vals > offset + .5 * amp
    spread = 2.75
    lo = np.full(n, center - spread)
    hi = np.full(n, center + spread)
    ylo, yhi = session.query(np.r_[b + lo[:, None]*v, b + hi[:, None]*v]).reshape(2, n)
    good = ~is_upper(ylo) & is_upper(yhi)
    if good.sum() < .965 * n:
        return None
    w, b = w[good], b[good]
    t = bisect(session, b, v, lo[good], hi[good], is_upper, 11)
    k = min(len(t), 7, max(0, (session.remaining-6250)//(10*(d-1))))
    if k:
        ii = rng.choice(len(t) - 70, k, replace=False)
        good, dw = threshold_gradient(session, b[ii], v, t[ii], .16*U.T, is_upper)
        wg, grad = w[ii[good]], dw / .16
    else:
        wg, grad = np.empty((0, d-1)), np.empty((0, d-1))
    R, feats, c, rms, err = threshold_model(w, t, wg, grad)
    if rms > .65:
        return None
    U = U @ R
    def root(a):
        return np.clip(feats(a) @ c, -6., 6.)

    sig = np.clip(max(.009, .90*rms, 1.3*np.median(np.abs(err))), .009, .65)
    if session.seconds_left < 8.:
        return None
    # The integral of the graph control requires no further calls to the oracle.
    const = graph_mean(rng,root,d-1)
    N = session.remaining
    extra = None
    if N >= 7000 and session.seconds_left > 12. and rms < .29:
        extra = graph_bisect_correction(session,rng,512,U,v,root,sig,is_upper,steps=7)
        N = session.remaining
    ret = correction_net(session,rng,U,v,root,sig,lambda y:(y-offset)/amp,N)
    if extra is not None:
        ret = .73*extra + .27*ret
    return offset + amp*np.clip(const + ret,0.,1.)


def learn_tail_graph(session, rng, x, y, threshold):
    """Recognize a persistent, approximately monotone upper tail from point values."""
    d = session.d
    if y[1024] > threshold or session.remaining < 13100:
        return None
    def event(vals):
        return vals > threshold
    H = x[event(y)]
    H = H[np.argsort((H*H).sum(axis=1))[:12]]
    with_tol = np.r_[1.4,1.85,2.35]
    good=event(session.query((H[:,None]*with_tol[None,:,None]).reshape(-1,d))).reshape(len(H),-1).all(axis=1)
    if not good.any():
        return None
    H=H[good][:min(3, max(1, 2500//(11*d)))]
    n = len(H)
    radii = np.linalg.norm(H,axis=1)
    D = H/radii[:,None]
    zeros = np.zeros_like(D)
    edge = bisect(session,zeros,D,np.zeros(n),radii,event,16)
    ok,deltas=threshold_gradient(session,zeros,D,edge,.055*np.eye(d),event,spread=.31,steps=9)
    if len(deltas):
        V = -deltas/np.maximum(np.linalg.norm(deltas,axis=1,keepdims=True),1.e-10)
        V *= np.sign((V*D[ok]).sum(axis=1))[:,None]
    else:
        V = np.empty((0,d))
    V = np.r_[V,D[:1]]
    t = np.linspace(.45,7.4,27)
    Y=event(session.query((V[:,None]*t[None,:,None]).reshape(-1,d))).reshape(len(V),-1)
    candidate = []
    for v,row in zip(V,Y):
        if row[-1] and np.count_nonzero(row[:-1] != row[1:]) == 1 and not row[0]:
            j=np.flatnonzero(row)[0]
            candidate.append((v,.5*(t[j-1]+t[j])))
    if not candidate:
        return None
    best = None
    for v,b0 in candidate:
        U=complement(v)
        w0=normals(rng,28,d-1)
        z=w0@U.T
        yy=event(session.query(np.r_[z+(b0-2.4)*v,z+(b0+2.4)*v,z+(b0+3.55)*v])).reshape(3,-1)
        a=(~yy[0]&yy[1]&yy[2]).mean()
        if best is None or a>best[0]:
            best=a,U,v,b0
    val,U,v,b0=best
    if val < .925 or session.remaining < 11000:
        return None
    n=192
    w=normals(rng,n,d-1)
    a=w@U.T
    lo,hi=np.full(n,b0-2.4),np.full(n,b0+2.4)
    yy=event(session.query(np.r_[a+lo[:,None]*v,a+hi[:,None]*v])).reshape(2,n)
    keep=~yy[0]&yy[1]
    if keep.mean() < .94:
        return None
    t=bisect(session,a[keep],v,lo[keep],hi[keep],event,10)
    a,w=a[keep],w[keep]
    nn=min(6,1000//(9*(d-1))) if d < 48 else 2
    if nn:
        pos=rng.choice(len(t)-52,nn,replace=False)
        g,delta=threshold_gradient(session,a[pos],v,t[pos],.14*U.T,event,spread=.22,steps=7)
        wg,slope=w[pos[g]],delta/.14
    else:
        wg,slope=np.empty((0,d-1)),np.empty((0,d-1))
    R,feat,coef,rms,err=threshold_model(w,t,wg,slope)
    if rms > .52 or session.remaining < 6100:
        return None
    U=U@R
    def model(xx):
        return np.clip(feat(xx)@coef,-6.,6.6)
    sig=np.clip(max(rms,1.25*np.median(np.abs(err))),.007,.7)
    return U,v,model,sig,event


def verified_large_jump(session, x, y):
    """Detect and measure a separated jump using only an observed bracket."""
    yy = np.sort(y)
    spread = max(np.quantile(y, .85) - np.quantile(y, .15), .01 * np.median(np.abs(y)), 1.e-12)
    start = max(0, int(.80 * len(y)) - 1)
    ii = start + np.argmax(np.diff(yy)[start:])
    thresh = .5 * (yy[ii] + yy[ii+1])
    if yy[ii+1] - yy[ii] < max(12 * spread, 3 * abs(np.median(y))):
        return None
    inside = y > thresh
    s = x[inside][np.argmin(np.sum(x[inside]**2, axis=1))]
    out = x[~inside]
    o = out[np.argmin(np.sum((out-s)**2, axis=1))]
    yl, yh = yy[ii], yy[ii+1]
    for _ in range(12):
        m = .5 * (s+o)
        val = float(session.query(m[None])[0])
        if val > thresh:
            s, yh = m, val
        else:
            o, yl = m, val
    if yh - yl < max(8 * spread, 2 * abs(np.median(y))):
        return None
    return thresh, float(yh - yl)


def acquire_subspace(session, rng, inside, outside, is_upper, anchors=None):
    """Estimate normals at several independent boundary points."""
    d = session.d
    n = min(len(outside), 9, max(5, 5000//(10*d)))
    # From the anchor, try exterior rays in both hemispheres; only taking
    # rays from the unshifted Gaussian can measure almost the same face.
    nprobe = 4*n
    disp = rng.standard_normal((nprobe, d))*1.35
    if anchors is None or len(anchors) == 0:
        A = np.broadcast_to(inside,(nprobe,d)).copy()
    else:
        A = anchors[rng.integers(len(anchors),size=nprobe)].copy()
        A[:n] = inside
    O = A + disp
    keep = ~is_upper(session.query(O))
    O = O[keep][:n]
    A = A[keep][:n]
    if len(O) < n:
        ix = rng.choice(len(outside), n-len(O), replace=False)
        O = np.r_[O, outside[ix]]
        A = np.r_[A,np.broadcast_to(inside,(len(ix),d))]
    D = A - O
    radius = np.linalg.norm(D, axis=1)
    U = D / radius[:, None]
    r = bisect(session, O, U, np.zeros(n), radius, is_upper, 16)
    delta = .065
    good, deltas = threshold_gradient(session, O, U, r, delta*np.eye(d), is_upper,
                                     spread=.25, steps=8)
    if len(deltas) < 3:
        return None, None
    normals_at_roots = -deltas / delta
    normals_at_roots /= np.maximum(np.linalg.norm(normals_at_roots, axis=1, keepdims=True), 1.e-10)
    sig, basis = eigbasis(normals_at_roots.T @ normals_at_roots)
    sig = np.sqrt(np.maximum(sig, 0))
    # A clear spectral gap alone is only evidence for projection, not an assertion of invariance.
    for k in range(1, len(deltas)-1):
        if sig[k] <= .30*sig[k-1] and sig[k+1] <= .085*sig[0]:
            return basis[:, :k], normals_at_roots
    return None, normals_at_roots
