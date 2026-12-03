"""Coarse minimization over groups of coordinates, all using value queries."""
from collections import deque
import numpy as np

import profiles as pf


def standard(v):
    lo, mid, hi = np.quantile(v, [.08, .5, .92])
    return np.clip((v - mid) / max(hi-lo, 1e-12 * max(1., np.max(np.abs(v)))), -2.5, 2.5)


def partition(o, features, k, rng):
    data = np.stack([w * standard(v) for v, w in features], axis=1)
    best = None
    for _ in range(4):
        centers = [data[int(rng.integers(o.n))]]
        nearest = np.sum((data-centers[0])**2, axis=1)
        for _ in range(k-1):
            nz = nearest.sum()
            i = int(rng.choice(o.n, p=nearest/nz)) if nz > 0 else int(rng.integers(o.n))
            centers.append(data[i])
            nearest = np.minimum(nearest, np.sum((data-centers[-1])**2, axis=1))
        centers = np.array(centers)
        for _ in range(12):
            ds = np.sum((data[:, None, :] - centers[None, :, :])**2, axis=2)
            labels = ds.argmin(1)
            for j in range(k):
                rows = data[labels == j]
                if len(rows):
                    centers[j] = rows.mean(0)
                else:
                    centers[j] = data[ds.min(1).argmax()]
        loss = np.sum((data-centers[labels])**2)
        if best is None or loss < best[0]:
            best = loss, labels
    return [s for j in range(k) if (s := pf.mask(o, best[1] == j))]


def mincut(a, w):
    """Dinic on a small double-precision symmetric-capacity objective."""
    m = len(a)
    src, sink = m, m+1
    cap = np.zeros((m+2,m+2))
    cap[:m,:m] = w
    cap[src,:m] = np.maximum(-a, 0)
    cap[:m,sink] = np.maximum(a, 0)
    tol = 2e-13 * max(1e-50, cap.max())

    def levels():
        dep = [-1]*(m+2)
        dep[src] = 0
        req = deque([src])
        while req:
            i = req.popleft()
            for j in np.flatnonzero(cap[i] > tol):
                if dep[j] < 0:
                    dep[j] = dep[i]+1
                    req.append(j)
        return dep

    while True:
        dep = levels()
        if dep[sink] < 0:
            return np.array(dep[:m]) >= 0
        adj = [[int(j) for j in np.flatnonzero(cap[i] > tol) if dep[j] == dep[i]+1]
               for i in range(m+2)]
        nextj = [0]*(m+2)

        def send(i, need):
            if i == sink:
                return need
            while nextj[i] < len(adj[i]):
                j = adj[i][nextj[i]]
                if cap[i,j] > tol:
                    got = send(j, min(need, cap[i,j]))
                    if got > tol:
                        cap[i,j] -= got
                        cap[j,i] += got
                        return got
                nextj[i] += 1
            return 0.

        while send(src, float("inf")) > tol:
            pass


def quadratic_groups(o, groups, cap, base=0):
    """Read the quadratic restriction to group unions, then minimize it."""
    m = len(groups)
    if m < 1:
        return
    pairs = [(i,j) for i in range(m) for j in range(i)]
    query = [base]+[base | b for b in groups]+[base | groups[i] | groups[j] for i,j in pairs]
    need = sum(s not in o.cache for s in query)
    if need >= min(o.left, cap):
        return
    vals = o.query(query)
    a = np.array(vals[1:m+1]) - vals[0]
    w = np.zeros((m,m))
    for (i,j),v in zip(pairs, vals[m+1:]):
        w[i,j] = w[j,i] = max(0., (a[i]+a[j]+vals[0]-v)*.5)
    zz = mincut(a - w.sum(1), w)
    o.query([base | sum(b for b, yes in zip(groups, zz) if yes)])


