"""Optional interpolation candidates recovered from the unlabelled stencil graph."""
from collections import deque
from itertools import combinations, product

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def _coordinate_check(q, row, col, metric, optional=0):
    if not np.all(np.isfinite(q)):
        return None
    integer = q.astype(np.int32)
    if not np.array_equal(q, integer):
        return None
    if len(np.unique(integer, axis=0)) != len(integer):
        return None
    d = abs(integer[row] - integer[col])
    if metric == "cheb":
        d = d.max(axis=1)
    else:
        d = d.sum(axis=1)
    if np.count_nonzero(d != 1) > optional:
        return None
    return integer - integer.min(axis=0)


def recover(a):
    n = a.shape[0]
    degrees = np.diff(a.indptr) - 1
    if np.max(degrees) > 8 or n < 40:
        return None
    row = np.repeat(np.arange(n), np.diff(a.indptr))
    off = row != a.indices
    row, col = row[off], a.indices[off]
    graph = a.copy()
    graph.data[:] = 1.
    dim = np.max(degrees) // 2
    if dim in (2,3) and np.max(degrees) == 2*dim:
        corners = np.flatnonzero(degrees == dim)
        if len(corners) == 2**dim:
            d = dijkstra(graph, directed=False, indices=corners, unweighted=True)
            if np.isfinite(d).all():
                zero = d[0]
                lens = zero[corners]
                for opt in combinations(np.argsort(lens[1:])+1, dim):
                    count = int(np.prod(lens[list(opt)] + 1))
                    if count != n:
                        continue
                    q = np.stack([(zero-d[i]+lens[i])/2 for i in opt],axis=1)
                    coord = _coordinate_check(q, row, col, "manh")
                    if coord is not None:
                        return coord
    # In a square king graph, distances to a pair of opposite corners
    # give min(x,y), max(x,y); a third corner distinguishes the axes.
    if np.max(degrees) == 8:
        corners = np.flatnonzero(degrees == 3)
        side = round(np.sqrt(n))
        if len(corners) == 4 and side**2 == n:
            d = dijkstra(graph, directed=False, indices=corners, unweighted=True)
            N = side-1
            if np.isfinite(d).all() and np.all(d[:, corners].max(axis=1) == N):
                for i in range(1,4):
                    j = next(j for j in range(1,4) if j != i)
                    hi, lo = d[0], N-d[i]
                    u = np.maximum(N-hi, lo)
                    w = np.maximum(N-lo, hi)
                    good = (d[j] == u) | (d[j] == w)
                    if not np.all(good):
                        continue
                    q = np.stack((np.where(d[j] == u, hi, lo),
                                  np.where(d[j] == u, lo, hi)), axis=1)
                    coord = _coordinate_check(q, row, col, "cheb")
                    if coord is not None:
                        return coord
    if 4 < np.max(degrees) <= 8 and n >= 200:
        # A diagonal shortcut can be weaker than both two-edge routes
        # around its cell. Check a reduced graph for a complete cardinal
        # lattice, then verify the removed edges in the full stencil.
        adj = [dict(zip(a.indices[a.indptr[i]:a.indptr[i+1]],
                        abs(a.data[a.indptr[i]:a.indptr[i+1]]))) for i in range(n)]
        for i, d in enumerate(adj):
            d.pop(i,None)
        edges = []
        for i, ni in enumerate(adj):
            for j, s in ni.items():
                if j <= i:
                    continue
                nj = adj[j]
                through = sorted([min(ni[k],nj[k]) for k in ni.keys() & nj.keys()])
                ratio = s/through[-2] if len(through) >= 2 and through[-2] > 0 else np.inf
                edges.append((i,j,ratio))
        ee = np.array(edges)
        for ratio in (.65,1.20):
            keep = ee[:,2] >= ratio
            if np.count_nonzero(keep) == len(keep):
                continue
            r,c = ee[keep,:2].astype(np.int32).T
            b = sp.csr_matrix((np.ones(len(r)), (r,c)), shape=a.shape)
            b = (b+b.T+sp.eye(n,format="csr")).tocsr()
            bd = np.diff(b.indptr)-1
            if bd.max() != 4 or np.sum(bd==2) != 4:
                continue
            q = recover(b)
            if q is None or q.shape[1] != 2 or np.prod(q.max(axis=0)+1) != n:
                continue
            q = _coordinate_check(q,row,col,"cheb")
            if q is not None:
                return q
    if np.max(degrees) != 4 or np.median(degrees) != 4:
        return None
    # For cutout grids, glue squares across common edges, verifying all
    # coordinates and rejecting inconsistent or disconnected restorations.
    adj = [set(a.indices[a.indptr[i]:a.indptr[i+1]]) - {i} for i in range(n)]
    faces, by_edge = [], {}
    def store(a0, a1):
        return min(a0, a1), max(a0, a1)
    for i, nei in enumerate(adj):
        for j, k in combinations(sorted(x for x in nei if x > i), 2):
            for l in adj[j] & adj[k]:
                if l <= i:
                    continue
                f = (i, j, l, k)
                nf = len(faces)
                for x in range(4):
                    e = store(f[x], f[(x+1)%4])
                    ids = by_edge.setdefault(e, [])
                    ids.append(nf)
                    if len(ids) > 2:
                        return None
                faces.append(f)
    if len(faces) < n*.50:
        return None
    xy = {v: p for v, p in zip(faces[0], ((0,0),(1,0),(1,1),(0,1)))}
    known = {0}
    queue = deque([0])
    while queue:
        src = queue.popleft()
        pa = faces[src]
        for k in range(4):
            u, v, _, w = pa[k:] + pa[:k]
            for dst in by_edge[store(u, v)]:
                if dst in known:
                    continue
                hu, hv, hw = xy[u], xy[v], xy[w]
                normal = (hw[0]-hu[0], hw[1]-hu[1])
                pb = faces[dst]
                i = pb.index(u)
                sign = 1 if pb[(i+1)%4] == v else -1
                fn = [(pb[(i-sign)%4], (hu[0]-normal[0], hu[1]-normal[1])),
                      (pb[(i+2*sign)%4], (hv[0]-normal[0], hv[1]-normal[1]))]
                for x, p in fn:
                    if x in xy and xy[x] != p:
                        return None
                    xy[x] = p
                queue.append(dst)
                known.add(dst)
    # Only extend coordinates uniquely determined by their existing neighbors.
    if len(xy) < .95*n:
        return None
    occupied = set(xy.values())
    xy1 = ((1,0), (0,1), (-1,0), (0,-1))
    for _ in range(4):
        for i in range(n):
            if i in xy:
                continue
            common = None
            for j in adj[i]:
                if j in xy:
                    p = xy[j]
                    d = {(p[0]+a, p[1]+b) for a,b in xy1} - occupied
                    common = d if common is None else common & d
            if common and len(common) == 1:
                xy[i] = common.pop()
                occupied.add(xy[i])
    if len(xy) != n:
        return None
    q = np.array([xy[i] for i in range(n)])
    return _coordinate_check(q, row, col, "manh")


def axis_positions(coords, rows, cols, weights):
    """Infer one-dimensional resistance distances along verified cardinal edges."""
    dr = coords[cols]-coords[rows]
    cardinal = abs(dr).sum(axis=1) == 1
    out = []
    for axis in range(coords.shape[1]):
        active = cardinal & (dr[:,axis] == 1) & (weights > 0.)
        pos = coords[rows[active],axis]
        u = int(coords[:,axis].max())
        if u == 0 or len(pos) == 0:
            return None
        m = np.bincount(pos,minlength=u)
        logs = np.log(weights[active])
        avg = np.mean(logs)
        s = np.bincount(pos, weights=logs,minlength=u)
        x = np.divide(s,m,out=np.full(u,avg),where=m>0)
        orth = coords[rows[active],1-axis]
        y = np.bincount(orth,weights=logs)/np.maximum(np.bincount(orth),1)
        model = x[pos] + y[orth] - avg
        if np.std(logs-model) > .29*max(.20,np.std(logs)):
            return None
        rr = np.exp(np.clip(-.88*(x-np.median(x)),-8.,8.))
        out.append(np.r_[0.,np.cumsum(rr)])
    if max(np.max(np.diff(x))/np.min(np.diff(x)) for x in out) < 2.:
        return None
    return out


def semi_template(coords, rows, cols, weights, physical, stride, threshold):
    n = len(coords)
    dr = coords[cols]-coords[rows]
    card = abs(dr).sum(axis=1) == 1
    strength = []
    for axis in range(2):
        nearby = card & (abs(dr[:,axis]) == 1)
        strength.append(np.bincount(rows[nearby],weights=weights[nearby],minlength=n))
    wx,wy = strength
    a = wx > threshold * wy
    b = wy > threshold * wx
    x,y = coords.T
    phase = (stride//2) % stride
    keep = (a & (x % stride == phase)) | (b & (y % stride == phase))
    keep |= (~(a|b) & (x%2==0) & (y%2==0))
    seeds = np.flatnonzero(keep)
    if len(seeds) < max(5,int(n*.11)) or len(seeds) > .45*n:
        return None
    dist,index = cKDTree(coords[seeds]).query(coords,k=min(len(seeds),24))
    p = coords[seeds[index]]
    dx = abs(p[:,:,0]-x[:,None])
    dy = abs(p[:,:,1]-y[:,None])
    if physical is not None:
        # Scale distances by adjacent local spacing so a genuinely strong
        # axis can reach a farther anchor on its own line.
        xt,yt = physical
        x0 = xt[np.clip(x-1,0,len(xt)-1)]
        x1 = xt[np.clip(x+1,0,len(xt)-1)]
        y0 = yt[np.clip(y-1,0,len(yt)-1)]
        y1 = yt[np.clip(y+1,0,len(yt)-1)]
        dx = .60*dx + .80*abs(xt[p[:,:,0]]-xt[x,None])/np.maximum(x1-x0,1.e-28)[:,None]
        dy = .60*dy + .80*abs(yt[p[:,:,1]]-yt[y,None])/np.maximum(y1-y0,1.e-28)[:,None]
    rel = np.sqrt(np.clip(wx/np.maximum(wy,1.e-30),.018,56.))
    score = dx**2/rel[:,None] + dy**2*rel[:,None]
    take = np.argsort(score,axis=1,kind="stable")[:,:6]
    values = .015+np.take_along_axis(score,take,axis=1)
    weights = 1./values
    weights /= weights.sum(axis=1)[:,None]
    jj = np.take_along_axis(index,take,axis=1)
    weights[seeds,:] = 0.
    weights[seeds,0] = 1.
    jj[seeds,0] = np.arange(len(seeds))
    p = sp.csr_matrix((weights.ravel(), (np.repeat(np.arange(n),len(take[0])),jj.ravel())),
                      shape=(n,len(seeds)))
    p.eliminate_zeros()
    return p, seeds.astype(np.int32)


def transfer(coords, stride, offset, style, physical=None):
    off = np.array(offset, dtype=np.int32)
    step = np.array(stride, dtype=np.int32)
    n, nd = coords.shape
    q = coords - off
    cell = q // step
    frac = q / step - cell
    if physical is not None:
        for d, x in enumerate(physical):
            left = cell[:,d]*step[d] + off[d]
            right = left + step[d]
            def at(v):
                return x[np.clip(v,0,len(x)-1)] + np.minimum(v,0)*(x[1]-x[0]) + (
                    np.maximum(v-(len(x)-1),0)*(x[-1]-x[-2]))
            frac[:,d] = np.clip((x[coords[:,d]]-at(left))/(at(right)-at(left)),0.,1.)
    seed = np.flatnonzero(np.all(q % step == 0, axis=1))
    if len(seed) < 1 or len(seed) > .87 * n:
        return None
    c = cell[seed]
    index = {tuple(x): j for j, x in enumerate(c)}
    rows, cols, vals = [], [], []
    if style == "simplex":
        # Barycentric interpolation on simplices with shared cell faces.
        order = np.argsort(-frac, axis=1)
        ordered_frac = np.take_along_axis(frac,order,axis=1)
        nodes = cell.copy()
        r = np.arange(n)
        for j in range(nd+1):
            if j:
                nodes[r,order[:,j-1]] += 1
            w = (1. if j == 0 else ordered_frac[:,j-1]) - (
                0. if j == nd else ordered_frac[:,j])
            for i in np.flatnonzero(w > 1.e-13):
                nc = index.get(tuple(nodes[i]), -1)
                if nc >= 0:
                    rows.append(i); cols.append(nc); vals.append(w[i])
    else:
        for corner in product((0,1), repeat=nd):
            z = np.asarray(corner)
            w = np.prod(np.where(z[None,:], frac, 1.-frac), axis=1)
            nodes = cell + z[None,:]
            for i in np.flatnonzero(w > 1.e-13):
                nc = index.get(tuple(nodes[i]), -1)
                if nc >= 0:
                    rows.append(i); cols.append(nc); vals.append(w[i])
    mass = np.bincount(rows, vals, minlength=n)
    missing = np.flatnonzero(mass == 0.)
    if missing.size:
        dist, nearest = cKDTree(coords[seed]).query(coords[missing], k=1)
        if np.max(dist) > 2.8*np.max(step):
            return None
        rows.extend(missing)
        cols.extend(nearest)
        vals.extend(np.ones(missing.size))
        mass[missing] = 1.
    p = sp.csr_matrix((np.asarray(vals)/mass[rows], (rows,cols)), shape=(n,len(seed)))
    return p, seed.astype(np.int32), c - c.min(axis=0)
