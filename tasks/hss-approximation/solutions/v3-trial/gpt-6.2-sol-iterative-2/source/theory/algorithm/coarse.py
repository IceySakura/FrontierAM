"""Masked acquisition, orthogonal readout, and binary re-compression."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import block_diag


@dataclass
class Front:
    lo: int
    hi: int
    u: np.ndarray
    v: np.ndarray
    wu: np.ndarray
    wv: np.ndarray
    col_cross: np.ndarray | None = None
    row_cross: np.ndarray | None = None
    hu: np.ndarray | None = None
    hv: np.ndarray | None = None

    @property
    def block(self):
        return slice(self.lo, self.hi)


def checkpoint_depths(L, h, enlarged_leaves=False):
    end = max(1, L-h) if enlarged_leaves else L
    return [*range(h, end, h), end]


def width(k, L, levels, p):
    return max((2*k) << (L-levels[-1]),
               max(p << (b-a) for a, b in zip([0]+levels[:-1], levels)))


def masked(n, depth, s, rng, query):
    blocks = 1 << depth
    nloc = n // blocks
    x = rng.standard_normal((blocks, nloc, s))
    a = rng.uniform(-1., 1., size=(blocks, 1, s))
    # Every input column has its own independently drawn labels.
    y = query(np.concatenate((x, x*a), axis=-1).reshape(n, 2*s))
    y = y.reshape(blocks, nloc, 2*s)
    return y[..., s:] - a*y[..., :s]


def learn(o, levels, p, s, rng, save_inputs=False):
    n = o.N
    # These probe batches are independent and do not depend on the responses.
    sketches = [(masked(n, d, s, rng, o.matvec), masked(n, d, s, rng, o.rmatvec))
                for d in levels]
    return learn_from(n,levels,p,sketches,save_inputs)


def learn_from(n, levels, p, sketches, save_inputs=False):
    fronts = {}
    previous = None
    for d, (y, z) in reversed(list(zip(levels, sketches))):
        size = n >> d
        here = []
        for i in range(1 << d):
            if previous is None:
                hu = hv = np.eye(size)
            else:
                cnt = len(previous) >> d
                kids = previous[i*cnt:(i+1)*cnt]
                hu = block_diag(*(f.u for f in kids))
                hv = block_diag(*(f.v for f in kids))
            uu = hu @ np.linalg.svd(hu.T @ y[i], full_matrices=y.shape[-1]<hu.shape[1])[0]
            vv = hv @ np.linalg.svd(hv.T @ z[i], full_matrices=z.shape[-1]<hv.shape[1])[0]
            f = Front(i*size, (i+1)*size, uu[:, :p], vv[:, :p], uu[:, p:], vv[:, p:])
            if save_inputs:
                f.hu,f.hv = hu,hv
            here.append(f)
        fronts[d] = previous = here
    rootu = block_diag(*(f.u for f in previous))
    rootv = block_diag(*(f.v for f in previous))
    root = Front(0, n, rootu[:, :0], rootv[:, :0], rootu, rootv)
    if save_inputs:
        root.hu,root.hv = rootu,rootv
    return fronts, root


def sign(rng, n):
    return 2*rng.integers(0, 2, size=n) - 1


def read_cross(o, fronts, levels, rng):
    for d in levels:
        fs = fronts[d]
        a, b = sign(rng, len(fs)), sign(rng, len(fs))
        p = np.concatenate([ai*f.v for ai, f in zip(a,fs)])
        q = np.concatenate([bi*f.u for bi, f in zip(b,fs)])
        y, z = o.matvec(p), o.rmatvec(q)
        for i, f in enumerate(fs):
            f.row_cross = a[i]*(f.wu.T @ y[f.block])
            f.col_cross = b[i]*(f.wv.T @ z[f.block]).T


def read(o, fronts, root, levels, r, rng):
    n = o.N
    read_cross(o,fronts,levels,rng)
    fs = [root, *(f for d in levels for f in fronts[d])]
    a = sign(rng, len(fs))
    probe = np.zeros((n, r))
    for ai, f in zip(a, fs):
        probe[f.block, :f.wv.shape[1]] += ai*f.wv
    y = o.matvec(probe)
    out = np.zeros((n,n))
    for f in fs[1:]:
        sa = f.block
        row_factor = f.wu @ f.row_cross
        col_factor = f.u @ f.col_cross
        y[sa] -= row_factor @ (f.v.T @ probe[sa])
        y[sa] -= col_factor @ (f.wv.T @ probe[sa])
        out[sa, sa] += row_factor @ f.v.T + col_factor @ f.wv.T
    for ai, f in zip(a, fs):
        w = f.wv.shape[1]
        diag = ai*(f.wu.T @ y[f.block, :w])
        out[f.block, f.block] += f.wu @ diag @ f.wv.T
    return out


def acquire(o, levels, p, s, rng):
    fronts, root = learn(o, levels, p, s, rng)
    return read(o, fronts, root, levels, width(o.k, o.L, levels, p), rng)


def expand(result):
    cur, u, v, d = result
    k = u[0].shape[-1]
    for us, vs, ds in zip(u,v,d):
        nb = len(ds)
        a = cur.reshape(nb,k,nb,k).transpose(0,2,1,3)
        a = us[:, None] @ a @ vs.swapaxes(1,2)[None]
        ids = np.arange(nb)
        a[ids,ids] += ds
        cur = a.transpose(0,2,1,3).reshape(2*k*nb,2*k*nb)
    return cur


def pack(u, v, c, diag):
    L, k = len(u)-1, u[1].shape[-1]
    root = np.zeros((2*k, 2*k))
    root[:k, k:], root[k:, :k] = c[1]
    d = []
    for level in range(2, L+1):
        a = np.zeros((1 << (level-1), 2*k, 2*k))
        a[:, :k, k:], a[:, k:, :k] = c[level][::2], c[level][1::2]
        d.append(a)
    return root, u[1:], v[1:], [*d, diag]


def greedy(a, L, k):
    b = 2*k
    u = [None]*(L+1)
    v = [None]*(L+1)
    c = [None]*(L+1)
    cur = a.copy()
    ix = np.arange(1 << L)
    diag = a.reshape(len(ix), b, len(ix), b)[ix, :, ix, :].copy()
    for d in range(L, 0, -1):
        nb = 1 << d
        ix = np.arange(nb)
        block = np.ascontiguousarray(cur).reshape(nb,b,nb,b)
        block[ix,:,ix,:] = 0.
        # The Gram eigenproblem has dimension 2k. Explicit zeroing avoids
        # cancellation when the diagonal is much larger than the exterior.
        row = block.reshape(nb,b,nb*b)
        col = np.ascontiguousarray(block.transpose(2,3,0,1)).reshape(nb,b,nb*b)
        e = np.linalg.eigh(row @ row.swapaxes(1,2))[1]
        f = np.linalg.eigh(col @ col.swapaxes(1,2))[1]
        u[d], v[d] = e[:,:, -k:].copy(), f[:,:, -k:].copy()
        p = (u[d].swapaxes(1,2) @ row).reshape(nb,k,nb,b).transpose(2,0,1,3)
        cc = (p.reshape(nb,nb*k,b) @ v[d]).reshape(nb,nb,k,k).transpose(1,2,0,3)
        c[d] = cc[ix, :, ix ^ 1, :].copy()
        cur = cc.reshape(nb*k,nb*k)
    return pack(u, v, c, diag)
