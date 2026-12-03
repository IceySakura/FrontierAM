"""Algebraic line interpolation using a disjoint cover of weighted paths."""
import numpy as np
import scipy.sparse as sp


def path_cover(rows, cols, w, d, mx, score_mode, threshold):
    n = len(d)
    ids = np.flatnonzero((rows < cols) & (w > 0.))
    u0, v0 = rows[ids], cols[ids]
    z = w[ids]
    r = z/np.sqrt(mx[u0]*mx[v0])
    if score_mode == "mass":
        score = r**.40 * (z/np.sqrt(d[u0]*d[v0]))**.60
    elif score_mode == "max":
        score = z / np.maximum(mx[u0], mx[v0])
    else:
        score = r
    keep = np.flatnonzero(score >= threshold)
    sel = keep[np.argsort(-score[keep], kind="stable")]
    parent = list(range(n))
    size = [1]*n
    adj = [[] for _ in range(n)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in sel:
        u, v = int(u0[k]), int(v0[k])
        if len(adj[u]) == 2 or len(adj[v]) == 2:
            continue
        x, y = root(u), root(v)
        if x == y:
            continue
        if size[x] < size[y]:
            x, y = y, x
        parent[y] = x
        size[x] += size[y]
        adj[u].append((v,z[k]))
        adj[v].append((u,z[k]))

    seen = np.zeros(n, dtype=bool)
    out = []
    for i in range(n):
        if seen[i] or len(adj[i]) > 1:
            continue
        path, length = [i], []
        seen[i] = True
        prev, cur = -1, i
        while True:
            nxt = [(j, s) for j, s in adj[cur] if j != prev]
            if not nxt:
                break
            j, s = nxt[0]
            path.append(j)
            length.append(s)
            prev, cur = cur, j
            seen[j] = True
        out.append((np.asarray(path, dtype=np.int32), np.asarray(length)))
    return out


def line_transfer(paths, n, stride, resistance, phase, include_ends):
    seed, rr, cc, vv = [], [], [], []
    for path, weights in paths:
        m = len(path)
        if m <= 2:
            idx = np.array([0 if phase == 0 else m-1])
        elif include_ends and m > stride:
            k = max(1, round((m-1)/stride))
            idx = np.rint(np.linspace(0,m-1,k+1)).astype(np.int32)
        else:
            k = max(1, int((m+stride//2)//stride))
            idx = np.rint((np.arange(k)+(.38 if phase else .56)) * m / k - .45).astype(np.int32)
            idx = np.clip(idx, 0, m-1)
        places = np.arange(m)
        lb = np.clip(np.searchsorted(idx, places, side="right")-1, 0, len(idx)-1)
        rb = np.clip(lb+1, 0, len(idx)-1)
        mass = np.r_[0., np.cumsum(weights**(-resistance))]
        a, b = mass[idx[lb]], mass[idx[rb]]
        q = np.divide(mass-a, b-a, out=np.zeros_like(a), where=b>a)
        q = np.clip(q, 0., 1.)
        r0, r1 = q < 1.-1.e-6, q > 1.e-6
        rr.extend((path[r0],path[r1]))
        cc.extend((lb[r0]+len(seed),rb[r1]+len(seed)))
        vv.extend((1.-q[r0],q[r1]))
        seed.extend(path[idx])
    p = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                      shape=(n,len(seed)))
    return p, np.asarray(seed,dtype=np.int32)


def line_order(paths, base_order, diag):
    rank = np.empty(len(diag), dtype=np.int32)
    rank[base_order] = np.arange(len(diag), dtype=np.int32)
    blocks = sorted((x for x,_ in paths), key=lambda x: np.mean(rank[x]))
    return np.concatenate([p if rank[p[0]] < rank[p[-1]] else p[::-1] for p in blocks])
