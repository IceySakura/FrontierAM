"""Compress a computed matrix using nested orthogonal bases."""

import numpy as np
from tree import tr, sib


def physical(frames):
    L = len(frames)-1
    z = [None]*(L+1)
    z[L] = frames[L]
    k = frames[L].shape[-1]
    for d in range(L-1,0,-1):
        z[d] = np.concatenate((z[d+1][::2] @ frames[d][:,:k],
                               z[d+1][1::2] @ frames[d][:,k:]), axis=1)
    return z


def orthogonal_gauge(frames):
    L = len(frames)-1
    k = frames[L].shape[-1]
    out = [None]*(L+1)
    q,r = np.linalg.qr(frames[L])
    out[L] = q
    for d in range(L-1,0,-1):
        f = frames[d]
        z = np.concatenate((r[::2]@f[:,:k],r[1::2]@f[:,k:]),axis=1)
        q,r = np.linalg.qr(z)
        out[d] = q
    return out


def products(a, v):
    n = len(a)
    out = [None]
    for d in range(1,len(v)):
        nb, w = 1 << d, n >> d
        ids = np.arange(nb)
        out.append(a.reshape(nb,w,nb,w)[ids,:,ids^1,:] @ sib(v[d]))
    return out


def anchored_frames(a,x,y,L,p):
    """Estimate exteriors using the interiors of an already fitted reference."""
    n,s = x.shape
    u = [None]*(L+1)
    child = None
    for d in range(L,0,-1):
        nb,w = 1 << d,n >> d
        if d == L and p == w:
            u[d] = child = np.broadcast_to(np.eye(p),(nb,p,p))
            continue
        j = np.arange(nb)
        inn = a.reshape(nb,w,nb,w)[j,:,j,:]
        out = y.reshape(nb,w,s) - inn@x.reshape(nb,w,s)
        if child is not None:
            k = w//2
            out = np.concatenate((tr(child[::2])@out[:,:k],
                                  tr(child[1::2])@out[:,k:]),axis=1)
        u[d] = np.linalg.svd(out,full_matrices=False)[0][:,:,:p]
        if child is None:
            child = u[d]
        else:
            child = np.concatenate((child[::2]@u[d][:,:p],
                                    child[1::2]@u[d][:,p:]),axis=1)
    return u


def coefficients(a,u,v,k):
    pu,pv = physical(u),physical(v)
    av = products(a,pv)
    return [None]+[tr(pu[d])@av[d] for d in range(1,len(u))],diag_of(a,len(u)-1,k)


def diag_of(a,L,k):
    b, nb = 2*k, 1 << L
    ids = np.arange(nb)
    return a.reshape(nb,b,nb,b)[ids,:,ids,:].copy()


def greedy(a,L,k):
    u,v = [None]*(L+1),[None]*(L+1)
    diag = diag_of(a,L,k)
    cur = np.array(a,order='C')
    for d in range(L,0,-1):
        nb,b = 1 << d,2*k
        ids = np.arange(nb)
        blocks = cur.reshape(nb,b,nb,b)
        blocks[ids,:,ids,:] = 0.
        row = blocks.reshape(nb,b,nb*b)
        col = np.ascontiguousarray(blocks.transpose(2,3,0,1)).reshape(nb,b,nb*b)
        u[d] = np.linalg.eigh(row @ tr(row))[1][:,:,-k:].copy()
        v[d] = np.linalg.eigh(col @ tr(col))[1][:,:,-k:].copy()
        left = (tr(u[d]) @ row).reshape(nb,k,nb,b).transpose(2,0,1,3)
        cur = ((left.reshape(nb,nb*k,b) @ v[d]).reshape(nb,nb,k,k)
               .transpose(1,2,0,3).reshape(nb*k,nb*k))
    return u,v,diag


def sweep(f, e, n):
    old = physical(f)
    new = [None]*len(f)
    k = f[-1].shape[-1]
    grad = None
    for d in range(1,len(f)):
        z = e[d] if grad is None else e[d]+grad
        if d == len(f)-1:
            g = z
        else:
            half = (n >> d)//2
            g = np.concatenate((tr(old[d+1][::2]) @ z[:,:half],
                                tr(old[d+1][1::2]) @ z[:,half:]), axis=1)
        p,_,r = np.linalg.svd(g, full_matrices=False)
        new[d] = p@r
        if d+1 < len(f):
            half = (n >> d)//2
            grad = np.stack((z[:,:half] @ tr(new[d][:,:k]),
                             z[:,half:] @ tr(new[d][:,k:])),axis=1)
            grad = grad.reshape(1 << (d+1),half,k)
    return new


def compress(a,L,k,passes=6,init=None,deadline=np.inf):
    import time
    if init is None:
        u,v,diag = greedy(a,L,k)
    else:
        u,v = init
        diag = diag_of(a,L,k)
    at = np.ascontiguousarray(a.T)
    v_physical = physical(v)
    vt = products(a,v_physical)
    u_physical = physical(u)
    for _ in range(passes):
        if time.monotonic() > deadline:
            break
        c = [None]+[tr(u_physical[d]) @ vt[d] for d in range(1,L+1)]
        u = sweep(u,[None]+[vt[d] @ tr(c[d]) for d in range(1,L+1)],len(a))
        u_physical = physical(u)
        ut = products(at,u_physical)
        ct = [None]+[tr(v_physical[d]) @ ut[d] for d in range(1,L+1)]
        v = sweep(v,[None]+[ut[d] @ tr(ct[d]) for d in range(1,L+1)],len(a))
        v_physical = physical(v)
        vt = products(a,v_physical)
    c = [None]+[tr(u_physical[d]) @ vt[d] for d in range(1,L+1)]
    return u,v,c,diag


def expand(u,v,c,diag):
    b = diag.shape[-1]
    n = diag.shape[0]*b
    a = np.zeros((n,n))
    pu,pv = physical(u),physical(v)
    for d in range(1,len(u)):
        nb,w = 1 << d,n >> d
        ids = np.arange(nb)
        a.reshape(nb,w,nb,w)[ids,:,ids^1,:] = pu[d] @ c[d] @ tr(sib(pv[d]))
    nb = len(diag)
    ids = np.arange(nb)
    a.reshape(nb,b,nb,b)[ids,:,ids,:] = diag
    return a
