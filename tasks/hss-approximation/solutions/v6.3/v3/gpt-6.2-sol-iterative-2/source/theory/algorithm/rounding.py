"""Explicit binary-tree compression, with a self-scaled relative SDP solver.

The power-law iteration budget is an exact-model bound, not a practical rate.
For L <= 2k the relative guarantee already follows from direct compression.
"""

import numpy as np
from scipy.linalg import block_diag

from coarse import expand, greedy, pack


def tr(x):
    return x.T


def symmetric(x):
    return .5*(x+x.T)


def eig(a):
    return np.linalg.eigh(symmetric(a))


def spectral(a, f):
    l, q = eig(a)
    return (q*f(l))@q.T


def local_frames(a, L, k, scale):
    n = len(a)
    winv, weights, costs, links = {}, {}, {}, {}
    for d in range(1,L+1):
        h = n >> d
        for i in range(1<<d):
            node = d,i
            left, right = i*h,(i+1)*h
            rect = np.concatenate((a[left:right,:left],a[left:right,right:]),axis=1)
            # Construct W and W^{-1} from the rectangular SVD to retain
            # numerical accuracy when K has a large leading eigenvalue.
            u,s,_ = np.linalg.svd(rect, full_matrices=False)
            w = np.hypot(1.,s/np.sqrt(scale))
            wmat, inv = (u*w)@u.T, (u/w)@u.T
            sib = (i^1)*h
            diag = a[left:right,sib:sib+h]
            cross = inv @ diag / np.sqrt(scale)
            winv[node], weights[node], costs[node] = inv, wmat@wmat, cross@cross.T
            if d > 1:
                par = d-1,i//2
                # W_parent is stored through its square; take the same
                # positive square root in the exact arithmetic model.
                wp = links[par][0]
                links[node] = wmat, wp[:,(i%2)*h:(i%2+1)*h]@inv
            else:
                links[node] = wmat, None
    return winv, weights, costs, links


def solve_discard(a, L, k, scale):
    n = len(a)
    inv, weights, costs, links = local_frames(a,L,k,scale)
    keys = tuple(inv)
    objective = costs
    traces = {j: inv[j]@inv[j] for j in keys}
    radius = 2*n*n
    delta = 1./(64*n**4)
    lam = 2./delta
    eta = 1./(16*L)
    lip = 1024*n**6
    step = eta/(lip*lip)
    iters = (radius * lip * 16 * L)**2
    z = {j: np.zeros_like(inv[j]) for j in keys}
    best = z
    smallest = np.inf
    relative_lb = 0.
    for d,i in keys:
        h = n >> d
        sib = (i^1)*h
        dd = np.linalg.svd(a[i*h:(i+1)*h,sib:sib+h],compute_uv=False)
        relative_lb += (dd[k:]@dd[k:])/scale

    for _ in range(iters):
        value = 0.
        g = {j: objective[j].copy() for j in keys}
        for j in keys:
            d,i = j
            val = z[j]
            value += np.vdot(objective[j],val)
            err = (len(val)-k) - np.vdot(traces[j],val)
            if err > 0.:
                value += lam*err
                g[j] -= lam*traces[j]
            ev, q = eig(val-weights[j])
            if ev[-1] > 0.:
                value += lam*ev[-1]
                g[j] += lam*np.outer(q[:,-1],q[:,-1])
            if d < L:
                left,right = (d+1,2*i),(d+1,2*i+1)
                l,r = links[left][1],links[right][1]
                ev, q = eig(l@z[left]@l.T + r@z[right]@r.T - val)
                if ev[-1] > 0.:
                    p = q[:,-1]
                    value += lam*ev[-1]
                    g[j] -= lam*np.outer(p,p)
                    for child, mat in ((left,l),(right,r)):
                        t = mat.T@p
                        g[child] += lam*np.outer(t,t)
        if value < smallest:
            smallest, best = value, z
        if value <= relative_lb+eta:
            break
        z = {j: spectral(z[j]-step*g[j],lambda w: np.maximum(w,0)) for j in keys}
        norm = np.sqrt(sum(np.vdot(v,v) for v in z.values()))
        if norm > radius:
            z = {j: v*(radius/norm) for j,v in z.items()}
    out = {}
    for j in keys:
        s = (1 << (L-j[0]+1))-1
        out[j] = symmetric(inv[j]@best[j]@inv[j] + s*delta*traces[j])/(1.+(n+1)*delta)
    return out


def round_discard(discard, L, k):
    """Extend the orthogonal discarded spaces bottom-up by Schur complements."""
    keep, transfer = {}, [None]*(L+1)
    whole = {}
    for d in range(L,0,-1):
        at_level = []
        for i in range(1<<d):
            di = discard[d,i]
            if d == L:
                e = np.empty((len(di),0))
                h = np.eye(len(di))
            else:
                e = block_diag(whole[d+1,2*i],whole[d+1,2*i+1])
                h = block_diag(keep[d+1,2*i],keep[d+1,2*i+1])
            m = (2*(k+1))*di
            a = e.T@m@e - np.eye(e.shape[-1])
            b = e.T@m@h
            c = h.T@m@h
            if len(a):
                ev, q = eig(a)
                w = q.T@b
                ok = ev > 1.e-12 * max(1., ev[-1])
                c = c - w[ok].T@(w[ok]/ev[ok,None])
            _, z = eig(c)
            v = z[:,:k]
            keep[d,i] = h@v
            whole[d,i] = np.concatenate((e,h@z[:,k:]),axis=1)
            at_level.append(v)
        transfer[d] = np.stack(at_level)
    return keep, transfer


def sdp_round(a,L,k,fallback,scale):
    left,u = round_discard(solve_discard(a,L,k,scale),L,k)
    right,v = round_discard(solve_discard(a.T,L,k,scale),L,k)
    n = len(a)
    c = [None]*(L+1)
    for d in range(1,L+1):
        h = n >> d
        c[d] = np.stack([
            left[d,i].T @ a[i*h:(i+1)*h,(i^1)*h:((i^1)+1)*h] @ right[d,i^1]
            for i in range(1<<d)])
    diag = fallback[3][-1]
    return pack(u,v,c,diag)


def compress(a,L,k):
    fallback = greedy(a,L,k)
    if L <= 2*k:
        return fallback
    diff = a - expand(fallback)
    scale = np.vdot(diff,diff).real
    return (fallback if scale == 0. else sdp_round(a,L,k,fallback,scale))
