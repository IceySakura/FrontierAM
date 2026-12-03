"""Setup-only spectral probes and sparse constrained interpolation."""
from itertools import combinations

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def smooth_samples(a, diag, rng, count=64):
    """Sample a smooth space of the diagonally scaled operator."""
    n = a.shape[0]
    count = min(n, count)
    t = np.sqrt(diag)
    lu = splu(a.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
              options={"SymmetricMode": True})
    u = rng.standard_normal((n, count))
    for _ in range(2):
        u = la.qr(t[:, None] * lu.solve(t[:, None] * u), mode="economic",
                  check_finite=False)[0]
    x = u / t[:, None]
    ax = a @ x
    h = x.T @ ax
    vals, vec = la.eigh(0.5 * (h + h.T), check_finite=False)
    x = x @ vec
    z = lu.solve(t)
    z = np.maximum(z, 0.04 * np.max(z))
    z /= np.median(z)
    u = rng.standard_normal((n, 15)) / t[:, None]
    for _ in range(24):
        u -= 0.54*(a @ u) / diag[:, None]
    u *= np.sqrt(np.sum(diag[:, None]*x[:, -1:]**2) /
                 np.maximum(np.sum(diag[:, None]*u**2, axis=0), 1.e-80))
    return x, u, vals, z


def fit_rows(template, panel, coarse_panel, target, cap, penalty, extrap):
    """Fit at most three coefficients; compare feasible supports within each row."""
    n, nc = template.shape
    ip = template.indptr
    lens = np.diff(ip)
    w = int(lens.max())
    tr = np.repeat(np.arange(n), lens)
    pos = np.arange(template.nnz) - ip[tr]
    idx = np.zeros((n, w), dtype=np.int32)
    prior = np.zeros((n, w))
    idx[tr, pos] = template.indices
    prior[tr, pos] = template.data
    rows = np.arange(n)
    valid = np.arange(w)[None, :] < lens[:, None]

    # The objective is the squared sample error; the diagonal penalty favors
    # nearby columns and controls extrapolation when samples are nearly parallel.
    d = coarse_panel[idx] - panel[:, None, :]
    gram = d @ d.transpose(0, 2, 1)
    variance = np.sum(gram[:, np.arange(w), np.arange(w)] * prior, axis=1)
    reg = np.maximum(variance, np.median(variance) * 0.005 + 1.e-60)
    gram[:, np.arange(w), np.arange(w)] += (
        penalty * reg[:, None] * (0.12 + (1.-prior)**2))
    gram *= 1./reg[:, None, None]
    diag = gram[:, np.arange(w), np.arange(w)]
    selection = np.where(valid, diag, np.inf)
    result = np.zeros((n, w))
    j = np.argmin(selection, axis=1)
    result[rows, j] = 1.
    best = selection[rows, j]
    fee = 0.30 * penalty

    if cap >= 2:
        for i, j in combinations(range(w), 2):
            b = gram[:, i, j]
            den = np.maximum(diag[:, i] + diag[:, j] - 2*b, 1.e-30)
            f = np.clip((diag[:, j]-b)/den, -extrap, 1.+extrap)
            err = diag[:, j] + f*(2*(b-diag[:, j]) + f*den) + fee
            ok = (err < best) & valid[:, j]
            result[ok] = 0.
            result[ok, i] = f[ok]
            result[ok, j] = 1.-f[ok]
            best[ok] = err[ok]

    if cap >= 3:
        for i, j, k in combinations(range(w), 3):
            g = diag[:, k]
            x = gram[:, i, k]
            y = gram[:, j, k]
            ii = diag[:, i] + g - 2*x
            jj = diag[:, j] + g - 2*y
            ij = gram[:, i, j] + g - x - y
            p, q = g-x, g-y
            det = np.maximum(ii*jj - ij**2, 1.e-40)
            f, s = (p*jj - q*ij)/det, (q*ii - p*ij)/det
            t = 1.-f-s
            err = g - f*p - s*q + 2*fee
            ok = (err < best) & valid[:, k] & (f >= -extrap) & (s >= -extrap) & (t >= -extrap)
            result[ok] = 0.
            result[ok, i], result[ok, j], result[ok, k] = f[ok], s[ok], t[ok]
            best[ok] = err[ok]

    if extrap == 0.:
        result[result < 2.e-4] = 0.
    else:
        result[abs(result) < 2.e-4] = 0.
    s = result.sum(axis=1)
    result *= (target / s)[:, None]
    keep = result != 0.
    r, j = keep.nonzero()
    return sp.csr_matrix((result[r, j], (r, idx[r, j])), shape=(n, nc))


def embedded_groups(panel, diag, initial, nc, exponent, passes):
    """Weighted Lloyd refinement of aggregates in a smooth-vector embedding."""
    n, d = panel.shape
    if n*nc > 5_000_000:
        return initial
    w = (diag / np.median(diag))**exponent
    w = np.clip(w, .08, 12.0)
    v = panel * np.sqrt(np.sum(w)/np.maximum(np.sum(w[:, None]*panel**2, axis=0), 1.e-80))
    g = initial
    for _ in range(passes):
        mass = np.bincount(g, w, minlength=nc)
        cen = np.zeros((nc, d))
        np.add.at(cen, g, w[:, None]*v)
        cen /= np.maximum(mass[:, None], 1.e-60)
        cnorm = np.einsum('ij,ij->i', cen, cen)
        for a in range(0, n, 1000):
            b = min(n, a+1000)
            cost = cnorm[None, :] - 2*(v[a:b, :] @ cen.T)
            cost[:, mass == 0] = np.inf
            if a == 0:
                nxt = np.empty_like(g)
            nxt[a:b] = np.argmin(cost, axis=1)
        if np.array_equal(g, nxt):
            break
        g = nxt
    return g


def ideal_template(a, seed, width):
    """Strong entries of the exact harmonic extension, computed only in setup."""
    n, nc = a.shape[0], len(seed)
    keep = np.zeros(n, dtype=bool)
    keep[seed] = True
    f = np.flatnonzero(~keep)
    if f.size == 0 or f.size*nc > 4_500_000:
        return None
    aff = a[f][:, f].tocsc()
    lu = splu(aff, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
              options={"SymmetricMode": True})
    harm = np.empty((f.size, nc))
    for j in range(0, nc, 48):
        cols = seed[j:j+48]
        harm[:, j:j+len(cols)] = lu.solve(-a[f][:, cols].toarray(order="F"))
    k = min(width, nc)
    col = np.argpartition(-harm, k-1, axis=1)[:, :k]
    val = np.take_along_axis(harm, col, axis=1)
    val = np.maximum(val, 0.)
    row = np.repeat(f, k)
    # Isolated or pinned nodes that have no path to a seed need no transfer.
    r = np.r_[row, seed]
    c = np.r_[col.ravel(), np.arange(nc)]
    w = np.r_[val.ravel(), np.ones(nc)]
    p = sp.csr_matrix((w, (r, c)), shape=(n, nc))
    p.eliminate_zeros()
    return p


def improve_seeds(a, diag, seeds, rng, wanted):
    """Add anchors where smooth errors remain with the existing anchors fixed."""
    n = a.shape[0]
    used = np.zeros(n,dtype=bool)
    used[seeds] = True
    wanted = min(wanted,len(diag)//2)
    if wanted <= len(seeds) or wanted-len(seeds) < 6:
        return seeds
    f = np.flatnonzero(~used)
    m = a[f][:,f].tocsc()
    q = splu(m,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,
             options={"SymmetricMode": True})
    t = np.sqrt(diag[f])
    h = q.solve(t[:,None] * rng.normal(size=(len(f),24)))
    score = np.zeros(n)
    score[f] = t * np.sqrt(np.mean(h*h,axis=1))
    thresh = np.quantile(score[f],.50)
    priority = np.argsort(-score,kind="stable")
    candidate = list(seeds)
    count = 0
    for i in priority:
        if used[i]:
            continue
        if score[i] <= thresh * .57:
            break
        candidate.append(i)
        if len(candidate) >= wanted:
            break
        st,en = a.indptr[i:i+2]
        v = a.indices[st:en]
        w = -a.data[st:en]
        used[v[w > .17*np.minimum(diag[v],diag[i])]] = True
        used[i] = True
        count += 1
    return np.array(candidate,dtype=np.int32) if count > 0 else seeds


def local_basis(groups, panel, diag, strength, fraction):
    """Disjoint aggregate bases chosen by weighted local singular values."""
    n = len(groups)
    order = np.argsort(groups, kind="stable")
    _, bounds = np.unique(groups[order], return_index=True)
    groups = np.split(order, bounds[1:])
    ulist = []
    importance = []
    for g in groups:
        dg = np.sqrt(diag[g])
        mass = np.linalg.norm(dg)
        q = dg / mass
        z = dg[:, None] * panel[g]
        residual = z - q[:, None]*(q @ z)[None, :]
        u, s, _ = la.svd(residual, full_matrices=False, check_finite=False,
                         lapack_driver="gesvd")
        ulist.append(np.column_stack((q, u[:, :2]))/dg[:, None])
        # Rank by the local error before enrichment, with a mild mass scale.
        scale = max(np.linalg.norm(z), 1.e-40)**strength
        importance.append(np.pad(s[:min(2, len(g)-1)], (0, 2-min(2, len(g)-1)))/scale)
    rank = 1 + (np.asarray(importance) > 1.e-30).sum(axis=1)
    want = int(max(0., min(rank.sum()-len(rank), n*fraction - len(rank))))
    score = np.asarray(importance).ravel()
    pivots = np.argsort(-score, kind="stable")[:want]
    rank = 1 + np.bincount(pivots//2, minlength=len(groups))
    nc = int(rank.sum())
    ii, jj, vals = [], [], []
    start = 0
    for pts, u, r in zip(groups, ulist, rank):
        ii.append(np.repeat(pts, r))
        jj.append(np.tile(np.arange(start,start+r), len(pts)))
        vals.append(u[:, :r].ravel())
        start += r
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(ii), np.concatenate(jj))),
                         shape=(n, nc))
