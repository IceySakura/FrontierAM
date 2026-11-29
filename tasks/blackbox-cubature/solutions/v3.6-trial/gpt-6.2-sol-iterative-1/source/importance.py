"""Defensive Gaussian-mixture importance sampling for separated events."""

import numpy as np
from scipy.special import logsumexp

from boundaries import (acquire_subspace, correction_net, graph_bisect_correction,
                        graph_mean, learn_tail_graph, verified_large_jump)
from numerics import (complement, crossfit_means, eigbasis, gradient_design,
                      normals, rotation, unit)
from radial import acquire_bulk_control, acquire_radial_control, quantized_ellipsoid


class Gaussian:
    def __init__(self, mu, basis, sigma):
        self.mu = np.asarray(mu)
        self.basis = basis
        self.sigma = np.broadcast_to(sigma, (len(mu),)).copy()
        self.logvol = np.log(self.sigma).sum()

    def points(self, rng, n):
        z = normals(rng, n, len(self.mu))
        return (z*self.sigma) @ self.basis.T + self.mu, z

    def log_ratio(self, x, square):
        w = ((x-self.mu) @ self.basis)/self.sigma
        return .5*(square - (w*w).sum(axis=1)) - self.logvol


def mixture_weights(x, components, fractions):
    square = (x*x).sum(axis=1)
    values = [q.log_ratio(x, square) + np.log(a) for a, q in zip(fractions, components) if a > 0]
    return np.exp(-logsumexp(values, axis=0))


def closest_event(session, x, y, threshold):
    """Approximate a near-origin point of the high-value region."""
    ids = np.flatnonzero(y > threshold)
    ii = ids[np.argsort((x[ids]**2).sum(axis=1))[:min(10, len(ids))]]
    a = x[ii]
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    if np.any(np.linalg.norm(a, axis=1) == 0.):
        return np.zeros(len(a[0]))
    for _ in range(8):
        t = .5 * (t0+t1)
        hi = session.query(a*t[:, None]) > threshold
        t0, t1 = np.where(hi, t0, t), np.where(hi, t, t1)
    z = a * t1[:, None]
    return z[np.argmin((z*z).sum(axis=1))]


def rare_probes(session, rng, x, y):
    """Build a small contraction/expansion pilot, also used for event discovery."""
    d = session.d
    mu = np.zeros(d)
    B = np.eye(d)
    scales = [1., .43, .68, 1.42]
    components = [Gaussian(mu, B, s) for s in scales]
    arrays = [x, np.zeros((1, d))] + [q.points(rng, 128)[0] for q in components[1:]]
    zz = np.concatenate(arrays[1:])
    allx, ally = np.r_[x, zz], np.r_[y, session.query(zz)]
    gap = verified_large_jump(session, allx, ally)
    if gap is None:
        return None
    return allx, ally, gap, components


def fit_event_proposals(session, rng, allx, ally, threshold, initial):
    d = session.d
    base = np.eye(d)
    hi = ally > threshold
    centered = bool(hi[1024])
    dims = None
    qzero = initial[0]
    rates = [hi[:1024].mean()] + [a.mean() for a in np.split(hi[1025:], 3)]
    bulk = centered and max(rates[1:3]) > max(.16, 14 * rates[0])
    if bulk:
        a = np.zeros(d)
    else:
        a = closest_event(session, allx, ally, threshold)
        # The subspace is used only to design a proposal, never to replace the event.
        if session.remaining >= 10600:
            ii = np.linalg.norm(allx[hi], axis=1).argmin()
            anchor = allx[hi][ii]
            pool = allx[:1024][~hi[:1024]]
            anchors = None
            if not centered and session.remaining >= 11800 and np.linalg.norm(a)>1.4:
                # Local exploration collects distinct components of the
                # boundary normal, even when only one query reached the event.
                near = anchor + .61*normals(rng,288,d)
                keep = session.query(near)>threshold
                if keep.sum() >= 10:
                    anchors = near[keep]
            dims, _ = acquire_subspace(session, rng, anchor, pool,
                                       lambda vals: vals > threshold, anchors=anchors)
            if anchors is not None and dims is not None and dims.shape[1]==1:
                # Several normals from one cap of a compact event do not
                # give enough evidence for a rank-one proposal.
                dims = None
    if dims is not None:
        k = dims.shape[1]
        C = np.linalg.svd(dims.T, full_matrices=True)[2][k:].T
        R = np.column_stack((dims, C))
        ah = a @ dims
        if np.linalg.norm(ah) < max(.4, .57*np.linalg.norm(a)) < np.linalg.norm(a):
            dims = None
        else:
            boost = ah * (1.14 if np.linalg.norm(ah) > 1. else 1.)
            warm = [Gaussian(boost @ dims.T, R, np.r_[np.repeat(.77, k), np.ones(d-k)]),
                    Gaussian(ah @ dims.T, R, np.r_[np.repeat(1.30, k), np.ones(d-k)]), qzero]
    if dims is None:
        if bulk:
            rr = allx[:1024][hi[:1024]]
            sig = np.clip(np.sqrt(np.mean(rr**2)), .4, .91) if len(rr) else .60
            if rates[2] > .22:
                sig = max(sig, .62)
            warm = [Gaussian(np.zeros(d), base, sig),
                    Gaussian(np.zeros(d), base, max(.36, sig*.80)), qzero]
        else:
            u = unit(a) if np.linalg.norm(a) > 1.e-12 else base[:, 0]
            R = np.column_stack((u, complement(u)))
            sig = .85 if d < 24 else .91
            warm = [Gaussian(a * 1.12, R, np.r_[.72, np.full(d-1, sig)]),
                    Gaussian(a * .72, R, np.r_[1.05, np.ones(d-1)]), qzero]
    sizes = [512, 512, 256]
    z = np.concatenate([q.points(rng, n)[0] for q, n in zip(warm, sizes)])
    y = session.query(z)
    selected = y > threshold
    if selected.sum() < 9:
        return warm[:2], dims
    v = z[selected]
    w = mixture_weights(v, warm, np.asarray(sizes)/sum(sizes))
    w /= w.sum()
    ess = 1. / np.sum(w*w)
    mu = w @ v
    if dims is not None:
        vs = (v-mu) @ dims
        C = (vs.T * w) @ vs
        C = .93*C + max(.005, .12/max(ess, 2.))*np.eye(len(C))
        ev, e = eigbasis(C)
        ev = np.clip(ev, .012, 1.5)
        basis = np.column_stack((dims @ e, R[:, k:]))
        shat = np.sqrt(ev)
        c = (mu @ dims) @ dims.T
        return [Gaussian(c, basis, np.r_[1.10*shat, np.ones(d-k)]),
                Gaussian(c, basis, np.r_[np.minimum(1.45, 1.82*shat + .045), np.ones(d-k)])], dims
    else:
        # Full covariance shrinkage for the exploratory model; main proposal uses only
        # a small number of covariance directions when there is strong evidence.
        mu = mu * np.clip(1 - max(0, d-3) / (max(ess, 2)*max(mu @ mu, .04)), 0., 1.)
        C = ((v-mu).T * w) @ (v-mu)
        common = float(np.trace(C)/d)
        shrink = np.clip(ess / (ess + 3*d), .04, .68)
        C = shrink*C + (1-shrink)*common*np.eye(d)
        ev, basis = eigbasis(C)
        ev = np.clip(ev, .13, 1.55)
        s = np.sqrt(ev)
        if bulk:
            mu *= .75
            return [Gaussian(mu, basis, s * 1.012), Gaussian(mu * .5, basis, s * .87)], None
        else:
            return [Gaussian(mu, basis, s*1.06), warm[0]], None


def rare_cubature(session, rng, x, y, pilot):
    allx, ally, (threshold, jump), initial = pilot
    d = session.d
    graph = learn_tail_graph(session,rng,allx,ally,threshold)
    if graph is None:
        proposals, dims = fit_event_proposals(session, rng, allx, ally, threshold, initial)
    else:
        proposals,dims = [],None
    angular = None
    if dims is not None and session.seconds_left > 12.:
        angular = acquire_radial_control(session, rng, dims, allx, ally, threshold, proposals[0])
    elif graph is None and ally[1024] > threshold and np.mean(ally[1025:1281] > threshold) > .15:
        inside=lambda z: session.query(z)>threshold
        angular=quantized_ellipsoid(session,rng,inside)
        if angular is None and session.remaining>=10500:
            angular = acquire_bulk_control(session, rng, inside, np.zeros(d), proposals[0].basis, n=192)
    lo = y < threshold
    ids = np.flatnonzero(lo)
    count = min(18, max(5, 990//(d+1)), len(ids))
    ids = rng.choice(ids, count, replace=False)
    _, g = gradient_design(session, x[ids])
    bg_basis = rotation(x[lo], y[lo], g)
    if graph is not None:
        U,v,root,sig,event=graph
        X,Y=[],[]
        for _ in range(2):
            a=normals(rng,2048 if session.remaining>7500 else 1024,d)
            z=session.query(a@bg_basis.T)
            X.append(a)
            Y.append(z-jump*event(z))
        const=graph_mean(rng,root,d-1)
        extra=None
        if session.remaining>=4500:
            extra=graph_bisect_correction(session,rng,256,U,v,root,sig,event,steps=7)
        corr=correction_net(session,rng,U,v,root,sig,lambda vals:event(vals).astype(float),session.remaining)
        if extra is not None:
            corr=.68*extra+.32*corr
        return crossfit_means(X,Y)+jump*np.clip(const+corr,0.,1.)
    modes = [angular, proposals[0]] if angular is not None else proposals[:2]
    N = session.remaining
    if N < 3700:
        return None
    n0 = 4096 if N >= 8300 else 2048
    sizes = [n0, 1 << (max(1, int((N-n0)*.84)).bit_length()-1)]
    sizes.append(N-sum(sizes))
    return weighted_split(session, rng, bg_basis, modes, sizes, jump,
                          lambda z, v: v > threshold, angular)


def weighted_split(session, rng, basis, modes, sizes, jump, classify, angular):
    """Normal-net smooth component plus mixture-net correction of event mass."""
    N = sum(sizes)
    regular = Gaussian(np.zeros(session.d), basis, 1.)
    components = [regular] + modes
    frac = np.array(sizes)/N
    bg_x, bg_y = [], []
    result = jump*angular.integral if angular is not None else 0.
    for j, (n,q) in enumerate(zip(sizes, components)):
        passes = (n//2, n-n//2) if j == 0 else (n,)
        for m in passes:
            if m == 0:
                continue
            z, qz = q.points(rng, m)
            vals = session.query(z)
            keep = classify(z, vals)
            residual = keep.astype(float)
            if angular is not None:
                residual -= angular.region(z)
            hit = residual != 0
            if np.any(hit):
                result += jump * (residual[hit]*mixture_weights(z[hit], components, frac)).sum()/N
            if j == 0:
                bg_x.append(qz)
                bg_y.append(vals-jump*keep)
    return result + crossfit_means(bg_x, bg_y)
