"""Sampling, rotations and Gaussian moment controls shared by the estimators."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, null_space
from scipy.special import gammaincinv, ndtri
from scipy.stats import qmc


SQRT2PI = np.sqrt(2 * np.pi)


def normal_pdf(x):
    return np.exp(-0.5 * np.asarray(x)**2) / SQRT2PI


def inv_normal(u):
    return ndtri(np.clip(u, 2.**-34, 1. - 2.**-34))


def sobol(rng, n, d):
    """One independent LMS/digitally shifted net, or a prefix of such a net."""
    if not n:
        return np.empty((0, d))
    engine = qmc.Sobol(d, scramble=True, bits=32, rng=int(rng.integers(2**32)))
    return engine.random_base2((n - 1).bit_length())[:n]


def normals(rng, n, d):
    return inv_normal(sobol(rng, n, d))


def radial_normals(rng, n, d, k):
    u = sobol(rng,n,d+1)
    x = inv_normal(u[:,1:])
    r = np.sqrt(2*gammaincinv(k/2,np.clip(u[:,0],2.**-34,1.-2.**-34)))
    x[:,:k] *= (r / np.maximum(np.linalg.norm(x[:,:k],axis=1),1.e-20))[:,None]
    return x


def unit(v):
    return np.asarray(v) / max(np.linalg.norm(v), 1.e-50)


def complement(v):
    return null_space(np.asarray(v).reshape(1, -1))


def eigbasis(M):
    z, a = np.linalg.eigh((M + M.T) * 0.5)
    a = a[:, ::-1].copy()
    maxima = np.abs(a).argmax(axis=0)
    a *= np.sign(a[maxima, np.arange(a.shape[1])])
    return z[::-1], a


def fit_design(A, y, penalty):
    """Ridge solve with a (possibly nonuniform) diagonal quadratic penalty."""
    mat = A.T @ A
    mat.flat[::len(mat) + 1] += np.broadcast_to(penalty, (len(mat),))
    return cho_solve(cho_factor(mat, check_finite=False), A.T @ y, check_finite=False)


def gradient_design(session, x, h=2.e-4, basis=None, central=False):
    if basis is None:
        basis = np.eye(x.shape[1])
    shifts = h * basis.T
    m, d = shifts.shape
    offsets = np.r_[np.zeros((1, d)), shifts, -shifts] if central else np.r_[np.zeros((1, d)), shifts]
    out = session.query((x[:, None] + offsets).reshape(-1, d)).reshape(len(x), len(offsets))
    if central:
        return out[:, 0], (out[:, 1:m + 1] - out[:, m + 1:]) / (2 * h)
    return out[:, 0], (out[:, 1:] - out[:, :1]) / h


def rotation(x, y, g, option=False):
    d = x.shape[1]
    ranks = np.clip(y, *np.quantile(y, [0.05, .95]))
    ranks = (ranks - ranks.mean()) / max(ranks.std(), 1.e-15)
    moment = (x.T * ranks) @ x / len(x)
    cov = moment @ moment
    lin = x.T @ ranks / len(x)
    cov = cov / max(np.trace(cov), 1.e-15)
    if len(g):
        l = np.linalg.norm(g, axis=1)
        scale = np.minimum(1, max(np.quantile(l, .80), 1.e-12) / np.maximum(l, 1.e-12))
        a = g * scale[:, None]
        B = a.T @ a
        cov = 0.90 * B / max(np.trace(B), 1.e-15) + .10 * cov
    cov += (.20 if option else .035) * np.outer(lin, lin)
    return eigbasis(cov)[1]


def feature_table(x, depth=8, cross=8):
    """Zero-mean Gaussian Hermite features in an orthonormal basis."""
    d = x.shape[1]
    p = min(depth, d)
    a = x[:, :p]
    a2 = a*a
    h2 = (x*x - 1) / np.sqrt(2.)
    h3 = (a2 - 3)*a / np.sqrt(6.)
    h4 = (a2*(a2-6)+3) / np.sqrt(24.)
    h5 = ((a2-10)*a2+15)*a / np.sqrt(120.)
    h6 = (((a2-15)*a2+45)*a2-15) / np.sqrt(720.)
    ii, jj = np.triu_indices(d, 1)
    keep = (ii < cross) & ((jj < 18) | (ii < 2))
    ii, jj = ii[keep], jj[keep]
    i2, j2 = np.where(~np.eye(p, dtype=bool))
    mats = [x, h2, h3, h4, h5, h6,
            x[:, ii] * x[:, jj], h2[:, i2] * x[:, j2]]
    return np.concatenate(mats, axis=1)


def crossfit_means(xs, ys, option=False):
    """Cross-fit zero-mean controls across independent nets."""
    if len(xs) < 2:
        return float(np.mean(ys[0]))
    tabs = [feature_table(x, depth=7 if option else 8) for x in xs]
    dims = tabs[0].shape[1]
    totals = []
    for a, v, x in zip(tabs, ys, xs):
        aa, yy, xx = [], [], []
        for b, y, z in zip(tabs, ys, xs):
            if b is not a:
                aa.append(b)
                yy.append(y)
                xx.append(z)
        b = np.concatenate(aa)
        y = np.concatenate(yy)
        if len(y) < 2*dims:
            totals.append(v.mean())
            continue
        b = b - b.mean(axis=0)
        c = fit_design(b, y-y.mean(), .05 * len(y))
        answer = v.mean() - a.mean(axis=0) @ c
        d=x.shape[1]
        if d >= 12 and len(y) >= 1800:
            var=y-y.mean()-b@c
            Z=np.concatenate(xx,axis=0)
            Q=(Z.T*var)@Z/len(Z)
            jj,ii=np.triu_indices(d,1)
            pairs=(jj<8)&((ii<18)|(jj<2))
            Q[jj[pairs],ii[pairs]]=Q[ii[pairs],jj[pairs]]=0.
            np.fill_diagonal(Q,0.)
            signal=np.sum(Q*Q)
            noise=(np.count_nonzero(Q)*np.mean(var*var)/len(Z))
            shrink=max(0.,1.-.85*noise/max(signal,1.e-30))
            answer-=.5*shrink*np.sum(Q*(x.T@x/len(x)))
        totals.append(answer)
    return float(np.average(totals, weights=[len(v)**1.16 for v in ys]))


def sample_rotated(session, rng, basis, option=False, transform=None, radial=0):
    xs, ys = [], []
    while session.remaining >= 512 and (not ys or session.seconds_left > 3.5):
        n = 1 << (session.remaining.bit_length() - 1)
        n = min(n, 8192)
        x = (radial_normals(rng,n,session.d,radial) if radial else normals(rng,n,session.d))
        p = x @ basis.T
        y = session.query(p)
        if transform is not None:
            y = transform(p, y)
        xs.append(x)
        ys.append(y)
    if not ys:
        return None
    return crossfit_means(xs, ys, option=option)


def reflection_pilot(session,rng,x,y,basis,k,model=None):
    """Check whether odd fluctuations dominate in the reflected complement."""
    if session.remaining < 4350 or session.seconds_left < 13.:
        return False
    n = min(192,len(x)//4)
    if n < 96:
        return False
    V=basis[:,:k]
    ix = rng.choice(len(x),n,replace=False)
    z = x[ix]
    s = z@V
    y0 = y[ix]
    xr = 2*s@V.T-z
    y1 = session.query(xr)
    if model is not None:
        control = model(z)
    else:
        # Estimate the unreflected main effect before measuring the size
        # of complement fluctuations.
        w=x@V[:,0]
        perm=np.argsort(w)
        xx=np.array_split(w[perm],28)
        yy=np.array_split(y[perm],28)
        centers=np.array([t.mean() for t in xx])
        means=np.array([f.mean() for f in yy])
        control=np.interp(s[:,0],centers,means)
    e0,e1=y0-control,y1-control
    den=.5*(np.var(e0)+np.var(e1))
    if den <= 1.e-22:
        return False
    return np.var(.5*(e0+e1)) < .44*den


def sample_reflected(session,rng,basis,k,option=False,model=None):
    d = session.d
    flip = np.r_[np.ones(k),-np.ones(d-k)]
    xs,ys = [],[]
    while session.remaining >= 1024 and (not xs or session.seconds_left > 4.):
        n = min(8192,1 << ((session.remaining//2).bit_length()-1))
        x = normals(rng,n,d)
        a = x@basis.T
        b = (x*flip)@basis.T
        y,z = session.query(np.r_[a,b]).reshape(2,n)
        v = .5*(y+z)
        if model is not None:
            v -= model(a)
        xs.append(x)
        ys.append(v)
    return crossfit_means(xs,ys,option=option) if ys else None
