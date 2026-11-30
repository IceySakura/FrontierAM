"""Defensive Gaussian importance sampling for sparse positive payoffs."""

import numpy as np
from scipy.special import ndtr, ndtri


def _moments(z, w):
    k = z.shape[1]
    p = w/max(np.sum(w), 1e-100)
    eff = 1./max(p @ p, 1e-20)
    mu = np.clip(p @ z, -3.2, 3.2)
    cov = (z-mu).T @ ((z-mu)*p[:, None])
    q = min(.82, eff/(eff+3*k))
    cov = q*cov+(1-q)*np.eye(k)
    sv, u = np.linalg.eigh(cov)
    return mu, u, np.sqrt(np.clip(sv, .19, 1.8))


def importance_payoff(s, xp, yp, rot, sobol):
    """Adapt a defensive normal mixture to the payoff-weighted Gaussian."""
    d = s.d
    scale = max(np.quantile(yp[yp > 0.], .75), 1e-30)
    ww = np.minimum(yp/scale, 8.)
    if np.count_nonzero(ww) < 4 or s.remaining < 4096:
        return None
    v = rot[:, 0]
    mean0 = ww @ xp/ww.sum()
    mperp = mean0-v*(mean0 @ v)
    if np.linalg.norm(mperp) < 1e-7:
        mperp = rot[:, 1]
    z = np.column_stack((v, mperp, rot[:, 1:]))
    Q = np.linalg.qr(z, mode="complete")[0]
    k = min(d, 9)
    mu, u, sd = _moments(xp @ Q[:, :k], ww)
    n0, n1 = 256, 1280

    def block(m, tilt, mu, u, sd, p):
        x = sobol(s.rng, m, d)
        if tilt:
            x[:, :k] = (x[:, :k]*sd) @ u.T+mu
        z = x[:, :k]
        a = (z-mu) @ u/sd
        lr = .5*(np.einsum("ij,ij->i", z, z)-np.einsum("ij,ij->i", a, a))-np.log(sd).sum()
        wt = 1./((1-p)+p*np.exp(lr.clip(-100., 100.)))
        y = s.query(x @ Q.T)
        return z, y*wt

    p = n1/(n0+n1)
    a, b = block(n0, False, mu, u, sd, p)
    c, e = block(n1, True, mu, u, sd, p)
    w = np.r_[b, e]
    if np.count_nonzero(w > 0.) >= 16:
        mu, u, sd = _moments(np.vstack((a, c)), w)
    n = s.remaining
    n0 = max(1, int(.16*n))
    n1 = n-n0
    p = n1/n
    total = 0.
    for m, tilt in [(n0, False), (n1, True)]:
        while m:
            kblock = 1 << (m.bit_length()-1)
            _, f = block(kblock, tilt, mu, u, sd, p)
            total += f.sum()
            m -= kblock
    return total/n


def payoff_proposal(s, rot, t, y, mean, control, active, sobol):
    """Tilt a single coordinate by a strictly validated positive-part proxy."""
    d = t.shape[1]
    n0 = len(t)-128
    pos = y[:n0] > 0.
    npos = np.count_nonzero(pos)
    if npos < max(98,2*d) or npos > .92*n0:
        return None
    X = np.column_stack((np.ones(len(t)),t))
    v = X[:n0][pos]
    u = y[:n0][pos]
    hold = y[n0:] > 0.
    if np.count_nonzero(hold)<18:
        return None
    scale = max(np.median(u),1e-15)
    M = v.T @ v
    M.flat[::len(M)+1] += 1.8
    best = np.inf
    winner = None
    for K in scale*np.array([.7,1.55,3.4,7.4,16.]):
        beta = np.linalg.solve(M,v.T @ np.log1p(u/K))
        err = np.log1p(y[n0:][hold]/K)-X[n0:][hold] @ beta
        val = np.mean((err*K/scale)**2)
        if val<best:
            best,winner = val,beta
    if best > .39:
        return None
    beta = winner
    st = np.linalg.norm(beta[1:])
    if not .032 < st < 1.7:
        return None
    c = beta[0]
    a = -c/st
    if not -3.65 < a < 3.8:
        return None
    v = beta[1:]/st
    factor = np.exp(c+.5*st*st)
    full = factor*ndtr(st-a)-ndtr(-a)
    if not 1e-10 < full < 30.:
        return None
    def relative(x):
        return np.expm1(np.maximum(0.,np.minimum(80.,c+st*x)))/full
    w = .76
    r = y[n0:]-control(t[n0:])
    p = 1.-w+w*relative(t[n0:] @ v)
    err = r*r
    if np.mean(err/p) > .69*np.mean(err):
        return None

    # The integrated proxy above a is a difference of two Gaussian tails.
    def quantile(u):
        goal = (1.-u)*full
        lo,hi = np.full(len(u),a),np.full(len(u),max(10.,st+9.))
        for _ in range(35):
            mid = .5*(lo+hi)
            tail = factor*ndtr(st-mid)-ndtr(-mid)
            pos = tail>goal
            lo[pos],hi[~pos] = mid[pos],mid[~pos]
        return .5*(lo+hi)

    B = np.linalg.qr(v[:,None],mode="complete")[0]
    B[:,0] = v
    C = B[:,1:].T @ (np.maximum(active,1e-12)[:,None]*B[:,1:])
    B[:,1:] = B[:,1:] @ np.linalg.eigh(C)[1][:,::-1]
    n = s.remaining
    n1 = int(w*n)
    wb = n1/n
    acc = 0.
    for m,tilted in [(n-n1,False),(n1,True)]:
        while m:
            k = 1 << (m.bit_length()-1)
            u = sobol(s.rng,k,d,False)
            z = ndtri(u.clip(2.**-51,1.-2.**-51))
            if tilted:
                z[:,0] = quantile(u[:,0])
            p = (1.-wb)+wb*relative(z[:,0])
            zz = z @ B.T
            values = s.query(zz @ rot.T)-control(zz)
            acc += np.sum(values/p)
            m -= k
    return float(mean+acc/n)
