"""Matrix-free HSS compression. Arrays at a level are batched over tree nodes."""

from __future__ import annotations

import os

import numpy as np

from hss_client import HSSOracleClient


def tr(a):
    return a.swapaxes(-1, -2)


def sibling(a):
    return a.reshape(-1, 2, *a.shape[1:])[:, ::-1].reshape(a.shape)


def top(a, k):
    return np.linalg.svd(a, full_matrices=(a.shape[-1] < k))[0][..., :k]


def offsketch(test, image):
    q, _ = np.linalg.qr(tr(test), mode="complete")
    return image @ q[..., test.shape[-2]:]


def null_residual(test, image):
    q, _ = np.linalg.qr(tr(test), mode="reduced")
    return image - (image @ q) @ tr(q)


def pooled_top(z, rank, weight):
    gram = z @ tr(z)
    energies = np.trace(gram,axis1=-2,axis2=-1)
    if weight > 0.0:
        scale = max(float(np.mean(energies))*0.04,1e-300)
        avg = np.mean(gram / np.maximum(energies,scale)[:,None,None],axis=0)
        gram += weight * energies[:,None,None] * avg
    _, basis = np.linalg.eigh(gram)
    return basis[..., -rank:].copy()


def paired_top(a, b, k, rank, pool, blend):
    f = a @ tr(a)
    g = b @ tr(b)
    wa = np.trace(f,axis1=-2,axis2=-1)
    wb = np.trace(g,axis1=-2,axis2=-1)
    ma = np.maximum(wa,max(0.04*float(np.mean(wa)),1e-300))
    mb = np.maximum(wb,max(0.04*float(np.mean(wb)),1e-300))
    if pool:
        f += pool * wa[:,None,None]*np.mean(f/ma[:,None,None],axis=0)
        g += pool * wb[:,None,None]*np.mean(g/mb[:,None,None],axis=0)
    _, u = np.linalg.eigh(f)
    _, v = np.linalg.eigh(g)
    close = float(np.mean(np.sum((tr(u[..., -k:]) @ v[..., -k:])**2,axis=(-2,-1))/k))
    weight = blend*max(0.0,min(1.0,(close-0.64)/0.24))
    if weight > 0.0:
        nf,ng = f + (weight*wa/mb)[:,None,None]*g, g + (weight*wb/ma)[:,None,None]*f
        _,u = np.linalg.eigh(nf)
        _,v = np.linalg.eigh(ng)
    return u[..., -rank:].copy(), v[..., -rank:].copy()


def probe(rng, n, k, width, orth=True, block=None):
    x = rng.standard_normal((n, width))
    b = 2*k if block is None else block
    if orth and width >= b:
        q, _ = np.linalg.qr(tr(x.reshape(-1, b, width)), mode="reduced")
        x = (tr(q) * np.sqrt(width)).reshape(n, width)
    return x


def physical_panels(direct,x,y,z,w,n,L,k,sym,raw_weight):
    if direct is None:
        direct = {}
    nf, nr = x.shape[-1], z.shape[-1]
    for ell in range(L-1,0,-1):
        physical = n >> ell
        avail = min(nf,nr)-physical
        if ell in direct or avail < k:
            continue
        scale = (min(nf,nr)/avail)**0.5 * raw_weight
        a = null_residual(x.reshape(-1,physical,nf),y.reshape(-1,physical,nf))*scale
        b = a if sym else null_residual(z.reshape(-1,physical,nr),w.reshape(-1,physical,nr))*scale
        direct[ell] = (a,b)
    return direct


def nested_probe(rng, L, k, width):
    """Put local test row spaces inside their parents' test row spaces."""
    rmax = max(2*k, width - k)
    ranks = [None]+[2*k+(rmax-2*k)*(L-ell)//max(1,L-1) for ell in range(1,L+1)]
    frame = [None]*(L+1)
    q,_ = np.linalg.qr(rng.standard_normal((2,width,ranks[1])),mode="reduced")
    frame[1] = tr(q)
    for ell in range(2,L+1):
        q,_ = np.linalg.qr(rng.standard_normal((1<<ell,ranks[ell-1],ranks[ell])),mode="reduced")
        frame[ell] = tr(q) @ np.repeat(frame[ell-1],2,axis=0)
    x = (frame[L]*width**0.5).reshape(-1,width)
    return x,frame


def panel_stack(client,rng,n,L,k,widths,symmetric,mode,raw_weight,block):
    """Use a nested panel on either the entire bank or a fixed subset."""
    n1,n2 = widths
    s1 = n1 if mode==1 else max(3*k,n1-2*k)
    s2 = n2 if mode==1 else max(3*k,n2-2*k)
    xn,xf = nested_probe(rng,L,k,s1)
    x = np.concatenate((xn,probe(rng,n,k,n1-s1,block=block)),axis=1)
    y = client.matvec(x)
    if symmetric:
        z,zf,w = x,xf,y
    else:
        zn,zf = nested_probe(rng,L,k,s2)
        z = np.concatenate((zn,probe(rng,n,k,n2-s2,block=block)),axis=1)
        w = client.rmatvec(z)
    direct = {}
    for ell in range(1,L):
        m1 = s1-xf[ell].shape[1]
        m2 = s2-zf[ell].shape[1]
        a = null_residual(xf[ell],y[:,:s1].reshape(1<<ell,-1,s1))*(s1/m1)**0.5*raw_weight
        b = a if symmetric else null_residual(zf[ell],w[:,:s2].reshape(1<<ell,-1,s2))*(s2/m2)**0.5*raw_weight
        direct[ell] = a,b
    return x,y,z,w,direct


def compress_sketches(x, y, z, w, L, k, symmetric, direct=None, prior=False, rank=None, flux=0.0,
                       pool=0.0, blend=0.0):
    """Learn nested bases from forward and transpose block-null sketches."""
    U, V = [None]*(L+1), [None]*(L+1)
    D = [None]*(L+1)
    rank = k if rank is None else rank
    if flux:
        raw = [a.reshape(1 << L,2*k,-1) for a in (x,y,z,w)]
        data = [None]*(L+1)
        data[L] = tr(raw[2]) @ raw[1] - tr(raw[3]) @ raw[0]
        for jj in range(L-1,0,-1):
            data[jj] = data[jj+1][::2] + data[jj+1][1::2]
    for ell in range(L, 0, -1):
        nb = 1 << ell
        b = 2*(k if ell == L else rank)
        x, y = x.reshape(nb, b, -1), y.reshape(nb, b, -1)
        z, w = z.reshape(nb, b, -1), w.reshape(nb, b, -1)
        fresh = not direct or ell not in direct
        if fresh:
            a = null_residual(x,y)
            bb = None if symmetric else null_residual(z,w)
            if flux and ell < L:
                ep = np.linalg.pinv(tr(z), rcond=1e-10)
                a2 = ep @ null_residual(x,data[ell])
                a = (1.0-flux)*a + flux*a2
                if not symmetric:
                    ep = np.linalg.pinv(tr(x), rcond=1e-10)
                    b2 = -ep @ null_residual(z,tr(data[ell]))
                    bb = (1.0-flux)*bb + flux*b2
            if blend and ell == L and not symmetric:
                u,v = paired_top(a,bb,k,rank,pool,blend)
            elif pool and ell == L:
                u = pooled_top(a,rank,pool)
                v = u if symmetric else pooled_top(bb,rank,pool)
            else:
                u = top(a, rank)
                v = u if symmetric else top(bb, rank)
        else:
            a, b = direct[ell]
            for j in range(L, ell, -1):
                a = tr(U[j]) @ a.reshape(U[j].shape[0], U[j].shape[1], -1)
                if not symmetric:
                    b = tr(V[j]) @ b.reshape(V[j].shape[0], V[j].shape[1], -1)
            a = a.reshape(nb, x.shape[1], -1)
            u = top(np.concatenate((a, null_residual(x, y)*0.35), axis=-1) if prior else a, rank)
            if symmetric:
                v = u
            else:
                b = b.reshape(nb, z.shape[1], -1)
                v = top(np.concatenate((b, null_residual(z, w)*0.35), axis=-1) if prior else b, rank)
        U[ell], V[ell] = u, v
        pu, pv = u @ tr(u), v @ tr(v)
        df = y @ np.linalg.pinv(x)
        dt = tr(w @ np.linalg.pinv(z))
        d = df - pu @ df + pu @ (dt - dt @ pv)
        if symmetric:
            d = (d + tr(d)) * 0.5
        D[ell] = d
        y = tr(u) @ (y - d @ x)
        w = tr(v) @ (w - tr(d) @ z)
        x, z = tr(v) @ x, tr(u) @ z
    m = y.reshape(2*rank, -1) @ np.linalg.pinv(x.reshape(2*rank, -1))
    m2 = tr(w.reshape(2*rank, -1) @ np.linalg.pinv(z.reshape(2*rank, -1)))
    return U, V, seed_coefficients(U, V, D, (m + m2)*0.5, L, rank)


def factored_panel(rng, n, ell, local_rank, width, orth=False):
    """Rank-limited local test X[I] = G_I T_I, with shared sketch columns."""
    nb = 1 << ell
    g = rng.standard_normal((nb, n//nb, local_rank))
    t = rng.standard_normal((nb, local_rank, width))
    if orth:
        q, _ = np.linalg.qr(tr(t), mode="reduced")
        t = tr(q) * width**0.5
        if ell == 1 and width >= 2*local_rank:
            t[:] = 0.0
            t[0, :, :local_rank] = np.eye(local_rank) * width**0.5
            t[1, :, -local_rank:] = np.eye(local_rank) * width**0.5
        if local_rank <= n//nb:
            g, _ = np.linalg.qr(g, mode="reduced")
            g *= (n//nb)**0.5
    x = ((g @ t) / local_rank**0.5).reshape(n, width)
    return x, t


def panel_image(t, y):
    return offsketch(t, y.reshape(t.shape[0], -1, t.shape[-1]))


def panels_to_bases(panels, L, k):
    """Use raw physical block-row sketches, contracting only on the output side."""
    bases = [None]*(L+1)
    for ell in range(L,0,-1):
        z = panels[ell]
        for j in range(L,ell,-1):
            q = bases[j]
            z = tr(q) @ z.reshape(q.shape[0], 2*k, -1)
        bases[ell] = top(z.reshape(1 << ell, 2*k, -1), k)
    return bases


def direct_panels(client, rng, sizes, symmetric, orth):
    out = {}
    xs, ys, zs, ws = [], [], [], []
    for ell, r, s in sizes:
        x,t = factored_panel(rng, client.N, ell, r, s, orth)
        y = client.matvec(x)
        a = panel_image(t,y)
        if symmetric:
            z,w,b = x,y,a
        else:
            z,t = factored_panel(rng, client.N, ell, r, s, orth)
            w = client.rmatvec(z)
            b = panel_image(t,w)
        out[ell] = (a,b)
        xs.append(x)
        ys.append(y)
        zs.append(z)
        ws.append(w)
    return out, (xs,ys,zs,ws)


def seed_coefficients(U, V, D, root, L, k):
    """Convert telescoping diagonals to explicit sibling coefficients."""
    K = [None]*(L+1)
    m = root.reshape(1, 2*k, 2*k)
    for ell in range(1, L+1):
        K[ell] = np.stack((m[:, :k, k:], m[:, k:, :k]), axis=1).reshape(-1, k, k)
        diag = np.stack((m[:, :k, :k], m[:, k:, k:]), axis=1).reshape(-1, k, k)
        m = D[ell] + U[ell] @ diag @ tr(V[ell])
    K[0] = m
    return K


def packed(U, V, coeff, L, k):
    """Convert the sibling gauge to the required telescoping factors."""
    D = [None]*(L+1)
    D[L] = coeff[0]
    for ell in range(L):
        a = np.zeros((1 << ell, 2*k, 2*k))
        t = coeff[ell+1]
        a[:, :k, k:] = t[::2]
        a[:, k:, :k] = t[1::2]
        D[ell] = a
    return D[0][0], U[1:], V[1:], D[1:]


def ascend(bases, x):
    L = len(bases)-1
    a = [None]*(L+1)
    for ell in range(L, 0, -1):
        x = x.reshape(bases[ell].shape[0], bases[ell].shape[1], -1)
        x = tr(bases[ell]) @ x
        a[ell] = x
    return a


class SiblingFit:
    """Linear operator for LS fitting while holding both nested bases fixed."""

    def __init__(self, U, V, x, z, symmetric):
        self.U, self.V, self.L = U, V, len(U)-1
        self.b = U[-1].shape[1]
        self.symmetric = symmetric
        n = x.shape[0]
        self.sx = self.sz = not symmetric
        wx = 1.0/np.sqrt(x.shape[1])
        wz = 1.0/np.sqrt(z.shape[1])
        x, z = x*wx, z*wz
        self.wx, self.wz = wx, wz
        self.X = [x.reshape(n//self.b, self.b, -1)]+ascend(V, x)[1:]
        self.Z = [z.reshape(n//self.b, self.b, -1)]+ascend(U, z)[1:]
        self.shapes = [g.shape[:2] + (g.shape[1],) for g in self.X]
        self.offsets = np.cumsum([0]+[int(np.prod(s)) for s in self.shapes])

    def pack(self, a):
        return np.concatenate([x.ravel() for x in a])

    def unpack(self, a):
        return [a[i:j].reshape(d) for i, j, d in zip(self.offsets, self.offsets[1:], self.shapes)]

    def sym(self, a):
        if self.symmetric:
            a = [(a[0]+tr(a[0]))*0.5]+[(x+tr(sibling(x)))*0.5 for x in a[1:]]
        return a

    def mv(self, a, transpose=False):
        R, G = (self.V, self.Z) if transpose else (self.U, self.X)
        if transpose:
            a = [tr(a[0])]+[tr(sibling(m)) for m in a[1:]]
        v = np.zeros_like(G[1])
        for ell in range(1, self.L+1):
            v = R[ell] @ (v + a[ell] @ sibling(G[ell]))
            if ell != self.L:
                v = v.reshape(G[ell+1].shape)
        v += a[0] @ G[0]
        return v.reshape(-1, v.shape[-1])

    def adj(self, y, w):
        y0 = y.reshape(self.X[0].shape[0], self.b, -1)
        w0 = w.reshape(self.Z[0].shape[0], self.b, -1)
        gy = y0 @ tr(self.X[0])
        gz = self.Z[0] @ tr(w0)
        Y = ascend(self.U, y)
        W = ascend(self.V, w)
        g = [gy+gz]
        for ell in range(1, self.L+1):
            a = Y[ell] @ tr(sibling(self.X[ell]))
            b = sibling(self.Z[ell]) @ tr(W[ell])
            g.append(a+sibling(b))
        return self.sym(g)

    def solve(self, y, w, start, niter=45, ridge=1e-4):
        y, w = y*self.wx, w*self.wz
        x = self.pack(self.sym(start))
        prior = x.copy()
        a = self.unpack(x)
        r = self.pack(self.adj(y-self.mv(a), w-self.mv(a, transpose=True)))
        d = r.copy()
        rr = float(r @ r)
        tol = max(1e-32, rr*1e-14)
        for _ in range(niter):
            if rr <= tol:
                break
            a = self.unpack(d)
            ad = self.pack(self.adj(self.mv(a), self.mv(a, transpose=True)))+ridge*d
            dad = float(d @ ad)
            if dad <= 0.0 or not np.isfinite(dad):
                break
            step = rr / dad
            x += step*d
            r -= step*ad
            rn = float(r @ r)
            d = r + (rn/rr)*d
            rr = rn
        if not np.isfinite(x).all():
            x = prior
        return self.sym(self.unpack(x))


def path_regression(V, x, y, k, ridge=0.0):
    """Fit each leaf row against its leaf block and all sibling column bases.

    The output contains a dense leaf diagonal and, for each node I, estimates
    of the |I|-by-k matrices A[I,sibling(I)] V_sibling(I).
    """
    L = len(V)-1
    nb = 1 << L
    f = ascend(V, x)
    walks = np.arange(nb)
    t = [x.reshape(nb, 2*k, -1)]
    for ell in range(L, 0, -1):
        t.append(f[ell][(walks >> (L-ell)) ^ 1])
    design = np.concatenate(t, axis=1)
    yy = y.reshape(nb, 2*k, -1)
    if ridge > 0:
        gram = design @ tr(design)
        gram += np.eye(gram.shape[-1]) * (ridge*x.shape[1])
        weight = tr(np.linalg.solve(gram, design))
    else:
        weight = np.linalg.pinv(design, rcond=1e-12)
    c = yy @ weight
    out = [c[:, :, :2*k]]
    for ell in range(1, L+1):
        off = (L-ell+2)*k
        out.append(c[:, :, off:off+k].reshape(1 << ell, -1, k))
    return out


def project_targets(U, targets):
    L = len(U)-1
    out = [targets[0]]
    for ell in range(1,L+1):
        x = targets[ell]
        for j in range(L,ell-1,-1):
            uu = U[j]
            x = tr(uu) @ x.reshape(uu.shape[0], uu.shape[1], -1)
        out.append(x)
    return out


def wavelet_test(V, rng):
    """Pack independently signed detail frames by depth into one forward test."""
    L = len(V)-1
    k = V[1].shape[-1]
    d = (L+2)*k
    s = np.zeros((2,k,d))
    s[:,:,:2*k] = np.eye(2*k).reshape(2,k,2*k)
    complements, signs = [None]*(L+1), [None]*(L+1)
    for ell in range(1,L+1):
        q, _ = np.linalg.qr(V[ell], mode="complete")
        v = q[:,:,k:]
        sig = rng.choice([-1.0,1.0], size=(1<<ell,k))
        yy = V[ell] @ s
        yy[:,:,(ell+1)*k:(ell+2)*k] += v*sig[:,None,:]
        complements[ell], signs[ell] = v, sig
        s = yy.reshape(-1,k,d)
    return s.reshape(-1,d), complements, signs


def protected_test(V, rng, mult=1):
    k = V[-1].shape[-1]
    Q,_ = np.linalg.qr(V[-1],mode="complete")
    v = Q[...,k:]
    h = rng.standard_normal((v.shape[0],k,k*mult))
    q,_ = np.linalg.qr(tr(h),mode="reduced")
    return (v @ tr(q)*(2*k*mult)**0.5).reshape(-1,k*mult)


def wavelet_decode(V, Y, complements, signs):
    """Read leaf-path coefficients by rotations of two k-column blocks at a time."""
    L = len(V)-1
    k = V[1].shape[-1]
    n = len(Y)
    out = [None]*(L+1)
    h = Y[:,:2*k].reshape(2,n//2,2,k)
    s = np.stack((h[0,:,0],h[1,:,1]))
    out[1] = np.stack((h[0,:,1],h[1,:,0]))
    for ell in range(1,L+1):
        nb = 1 << ell
        y = Y[:,(ell+1)*k:(ell+2)*k].reshape(nb,-1,k)
        a = s @ tr(V[ell]) + (y*signs[ell][:,None,:]) @ tr(complements[ell])
        if ell == L:
            out[0] = a
        else:
            h = a.reshape(nb,2,-1,2,k)
            sz = n//(2*nb)
            s = np.stack((h[:,0,:,0],h[:,1,:,1]),axis=1).reshape(2*nb,sz,k)
            out[ell+1] = np.stack((h[:,0,:,1],h[:,1,:,0]),axis=1).reshape(2*nb,sz,k)
    return out


def bases_from_targets(target, k, ancestor_weight):
    L = len(target)-1
    U = [None]*(L+1)
    for ell in range(L,0,-1):
        z = []
        for j in range(1,ell+1):
            h = target[j].reshape(1 << ell,-1,k)
            z.append(h * ancestor_weight**((ell-j)/2))
        s = np.concatenate(z,axis=-1)
        for j in range(L,ell,-1):
            s = tr(U[j]) @ s.reshape(1 << j,2*k,-1)
        U[ell] = top(s.reshape(1 << ell,2*k,-1), k)
    return U


def transpose_coeff(C):
    return [tr(C[0])]+[tr(sibling(t)) for t in C[1:]]


def path_refine(U,V,C,x,y,z,w,k,sym,ridge,ancestor_weight):
    F = SiblingFit(U,V,x,z,sym)
    err = y-F.mv(C)/F.wx
    target = path_regression(V,x,err,k,ridge)
    target[0] += C[0]
    ul = lift(U)
    for ell in range(1,len(U)):
        target[ell] += ul[ell] @ C[ell]
    u = bases_from_targets(target,k,ancestor_weight)
    c = project_targets(u,target)
    if sym:
        ul = lift(u)
        vl = lift(V)
        for ell in range(1,len(U)):
            c[ell] = c[ell] @ sibling(tr(vl[ell]) @ ul[ell])
        return u,u,c
    return u,V,c


def residual_proxy(U,V,C,x,y,z,w,sym,ridge,amount):
    """Update the proxy in the union of its two path-coordinate spaces."""
    k = U[1].shape[-1]
    b = 2*k
    f = SiblingFit(U,V,x,z,sym)
    left = path_regression(V,x,y-f.mv(C)/f.wx,k,ridge)
    if sym:
        right = left
    else:
        right = path_regression(U,z,w-f.mv(C,True)/f.wz,k,ridge)
    H = dense_proxy(U,V,C)
    n = H.shape[0]
    idx = np.arange(n//b)
    H.reshape(-1,b,n//b,b)[idx,:,idx,:] += amount*0.5*(left[0]+tr(right[0]))
    ul,vl = lift(U),lift(V)
    for ell in range(1,len(U)):
        Y, Z = left[ell], sibling(right[ell])
        uu,vv = ul[ell],sibling(vl[ell])
        m0 = tr(uu) @ Y
        m1 = tr(Z) @ vv
        block = (Y - 0.25*uu@(m0+m1)) @ tr(vv) + uu@(tr(Z)-0.25*(m0+m1)@tr(vv))
        sz = n >> ell
        for i in range(1<<ell):
            j = i^1
            H[i*sz:(i+1)*sz,j*sz:(j+1)*sz] += amount*block[i]
    if sym:
        H = (H+H.T)*0.5
    return H


def spaced_probe(rng,n,k):
    inds = np.arange(n)
    x = rng.standard_normal((n,2))
    stride = 12*k
    offset = int(rng.integers(0,stride))
    d0 = (inds-offset) % stride
    x[:,1] = np.where(d0 == 0, np.sign(x[:,1])*stride**0.5, 0)
    return x, np.minimum(d0,stride-d0)


def colored_band(client,rng,p,sym):
    n = client.N
    sign = rng.choice([-1.0,1.0],size=n)
    index = np.arange(n)
    x = np.zeros((n,p))
    x[index,index%p] = sign
    y = client.matvec(x)
    col = index[:,None]+np.arange(-(p//2),p-p//2)[None,:]
    valid = (col >= 0) & (col < n)
    c = np.clip(col,0,n-1)
    values = y[index[:,None],c%p] * sign[c]
    a = np.zeros((n,n))
    a[np.broadcast_to(index[:,None],c.shape)[valid],c[valid]] = values[valid]
    if sym:
        a = (a+a.T)*0.5
    return a,x,y


def smoothness(col, index, k):
    n = len(col)
    i = np.arange(n)
    d = np.minimum(abs(i-index),n-abs(i-index))
    valid = d > 2*k
    support = valid[1:] & valid[:-1]
    if not np.any(support):
        return np.inf,0.0
    norm = np.linalg.norm(col[valid])
    alloff = np.linalg.norm(col[d>0])
    rate = np.linalg.norm(np.diff(col)[support])/max(norm,1e-300)
    return rate,norm/max(alloff,1e-300)


def frequencies(n,width,col=None,index=None,k=None):
    t = 2*np.pi*np.arange(n)/n
    count = (width+1)//2
    h = np.arange(1,count+1)
    if col is not None and index is not None:
        sm = col.copy()
        ii = (index+np.arange(-k,k+1))%n
        sm[ii] = np.linspace(col[ii[0]],col[ii[-1]],len(ii))
        mass = np.abs(np.fft.rfft(sm))**2
        mass[0] = -1.0
        if n % 2 == 0:
            mass[-1] = -1.0
        h = np.sort(np.argpartition(mass,-count)[-count:])
    v = (t[:,None]*h[None,:])
    result = np.empty((n,1+2*len(h)))
    result[:,0] = 1/n**0.5
    result[:,1::2] = (2/n)**0.5*np.cos(v)
    result[:,2::2] = (2/n)**0.5*np.sin(v)
    return result[:,:width].copy()


def mean_probe_proxy(client, rng, n, L, k):
    """A symmetric proxy with measured local means in its column and row spaces."""
    blocks = 1 << L
    while blocks > client.remaining()-7*k and blocks > 2:
        blocks //= 2
    if blocks > client.remaining()-6*k:
        return None
    idx = np.arange(n)
    a = np.zeros((n,blocks))
    size = n//blocks
    a[idx,idx//size] = size**-0.5
    h = client.matvec(a)
    c = a.T@h
    c = (c+c.T)*0.5
    x = probe(rng,n,k,client.remaining())
    y = client.matvec(x)
    base = h@a.T
    base = base+base.T-(a@c)@a.T
    dy = y-base@x
    bases = physical_panels(None,x,dy,x,dy,n,L,k,True,.65)
    r = min(2*k,round(1.5*k),x.shape[-1]//3)
    ur,vr,cr = compress_sketches(x,dy,x,dy,L,k,True,bases,True,r,0.15,0.35)
    cr = SiblingFit(ur,vr,x,x,True).solve(dy,dy,cr,42,0.1)
    proxy = base+dense_proxy(ur,vr,cr)
    u,v,c = recompress(proxy,L,k,True,True)
    f = n**0.5*0.5
    xx,yy = np.concatenate((x,a*f),axis=1),np.concatenate((y,h*f),axis=1)
    c = SiblingFit(u,v,xx,xx,True).solve(yy,yy,c,44,0.035)
    u,v,c = optimize_bases(u,v,c,xx,yy,xx,yy,True,45,0.25)
    return u,v,c


def lift(bases):
    L = len(bases)-1
    out = [None]*(L+1)
    out[L] = bases[L]
    for ell in range(L-1,0,-1):
        nb,_,r = bases[ell].shape
        down = out[ell+1].reshape(nb,2,-1,r)
        trans = bases[ell].reshape(nb,2,r,r)
        out[ell] = (down @ trans).reshape(nb,-1,r)
    return out


def dense_proxy(U, V, C):
    u, v = lift(U), lift(V)
    b = C[0].shape[-1]
    n = b*C[0].shape[0]
    a = np.zeros((n,n))
    for i, block in enumerate(C[0]):
        a[i*b:(i+1)*b, i*b:(i+1)*b] = block
    for ell in range(1,len(U)):
        aij = (u[ell] @ C[ell]) @ tr(sibling(v[ell]))
        m = aij.shape[-1]
        for i, block in enumerate(aij):
            j = i ^ 1
            a[i*m:(i+1)*m,j*m:(j+1)*m] = block
    return a


def compress_dense(a, L, k, symmetric, ancestor_weight=1.0):
    U, V, C = [None]*(L+1), [None]*(L+1), [None]*(L+1)
    b = 2*k
    for ell in range(L,0,-1):
        nb = 1 << ell
        ids = np.arange(nb)
        q = a.copy().reshape(nb,b,nb,b)
        if ell == L:
            C[0] = q[ids,:,ids,:].copy()
        q[ids,:,ids,:] = 0.0
        if ancestor_weight == 1.0:
            basis_q = q
        else:
            weights = np.ones(nb)
            for j in range(1,ell):
                weights[1<<j:1<<(j+1)] = ancestor_weight**(0.5*j)
            basis_q = q*weights[ids[:,None]^ids[None,:]][:,None,:,None]
        f = basis_q.reshape(nb,b,-1)
        e, u = np.linalg.eigh(f @ tr(f))
        u = u[..., -k:].copy()
        if symmetric:
            v = u
        else:
            f = basis_q.transpose(2,3,0,1).reshape(nb,b,-1)
            e, v = np.linalg.eigh(f @ tr(f))
            v = v[..., -k:].copy()
        U[ell], V[ell] = u, v
        f = (tr(u) @ q.reshape(nb,b,-1)).reshape(nb,k,nb,b)
        a = (f.transpose(2,0,1,3).reshape(nb,nb*k,b) @ v).reshape(nb,nb,k,k)
        a = np.ascontiguousarray(a.transpose(1,2,0,3)).reshape(nb*k,nb*k)
        C[ell] = a.reshape(nb,k,nb,k)[ids,:,ids^1,:].copy()
    return U,V,C


def dense_polish(a, U, V, C, symmetric, rounds):
    L = len(U)-1
    k = U[-1].shape[-1]
    n = len(a)
    diag = C[0]
    blocks = [None]
    for ell in range(1,L+1):
        count = 1<<ell
        s = n//count
        ids = np.arange(count)
        blocks.append(a.reshape(count,s,count,s)[ids,:,ids^1,:])

    def test(u,v,need_targets):
        q,t = lift(u),lift(v)
        p = [None]*(L+1)
        h = [None]*(L+1)
        cs = [diag]
        for ell in range(1,L+1):
            p[ell] = blocks[ell] @ sibling(t[ell])
            if need_targets and not symmetric:
                h[ell] = tr(sibling(blocks[ell])) @ sibling(q[ell])
            c = tr(q[ell]) @ p[ell]
            cs.append(c)
        if symmetric:
            cs = [0.5*(a+b) for a,b in zip(cs,transpose_coeff(cs))]
            h = p
        return cs,p,h,sum(float(np.vdot(x,x)) for x in cs[1:])

    def move(u,c,targets):
        cov, grad = None, None
        updates = [None]*(L+1)
        for i in range(1,L+1):
            ca = c[i] @ tr(c[i])
            ga = targets[i] @ tr(c[i])
            if cov is not None:
                cr = u[i-1].reshape(-1,2,k,k)
                cov = (cr@cov[:,None]@tr(cr)).reshape(ca.shape)+ca
                grad = (grad.reshape(cr.shape[0],2,-1,k)@tr(cr)).reshape(ga.shape)+ga
            else:
                cov,grad = ca,ga
            gg = grad
            for j in range(L,i,-1):
                gg = tr(u[j]) @ gg.reshape(u[j].shape[0],2*k,k)
            gg = gg.reshape(1<<i,2*k,k)
            gg -= u[i] @ (tr(u[i]) @ gg)
            e,q = np.linalg.eigh(cov)
            fl = 0.05*np.maximum(e[:,-1:],1e-100)
            t = (gg @ q / np.maximum(e,fl)[:,None,:]) @ tr(q)
            scale = np.maximum(1.0, np.sqrt(np.sum(t*t,axis=(-2,-1)))/0.55)
            updates[i] = t/scale[:,None,None]
        return updates

    def retract(u,delta,step):
        out = [None]
        for ell in range(1,L+1):
            q,r = np.linalg.qr(u[ell]+step*delta[ell],mode="reduced")
            sign = np.where(np.diagonal(r,axis1=-2,axis2=-1)>=0.0,1.0,-1.0)
            out.append(q*sign[:,None,:])
        return out

    C,t,s,e = test(U,V,True)
    for _ in range(rounds):
        du = move(U,C,t)
        dv = du if symmetric else move(V,transpose_coeff(C),s)
        good = False
        for alpha in (0.85,0.4,0.17):
            uu = retract(U,du,alpha)
            vv = uu if symmetric else retract(V,dv,alpha)
            cc,tt,ss,ee = test(uu,vv,True)
            if ee > e*(1+1e-10):
                U,V,C,t,s,e = uu,vv,cc,tt,ss,ee
                good = True
                break
        if not good:
            break
    return U,V,C


def recompress(a, L, k, symmetric, search, polish=None):
    if not search:
        return compress_dense(a,L,k,symmetric)
    ans = None
    cost = float("inf")
    for weight in (1.0,0.7,0.42,0.2):
        u,v,c = compress_dense(a,L,k,symmetric,weight)
        err = a-dense_proxy(u,v,c)
        e = float(np.vdot(err,err))
        if e < cost:
            ans, cost = (u,v,c), e
    steps = int(os.environ.get("HSS_POLISH","0")) if polish is None else polish
    if steps:
        ans = dense_polish(a,*ans,symmetric,steps)
    return ans


def global_local_proxy(x,y,z,w,k,sym,ratio,steps):
    # Alternate global range fits in the nullspaces of the leaf designs.
    n, sx = x.shape
    sz = z.shape[1]
    b = 2*k
    rank = min(80, max(1, int((min(sx,sz)-b)*ratio)))
    X,Y = (h.reshape(-1,b,sx) for h in (x,y))
    Z,W = (h.reshape(-1,b,sz) for h in (z,w))
    qx, _ = np.linalg.qr(tr(X),mode="reduced")
    qz, _ = np.linalg.qr(tr(Z),mode="reduced")
    y0 = Y-(Y @ qx) @ tr(qx)
    w0 = W-(W @ qz) @ tr(qz)
    V = top(w0.reshape(n,sz),rank)
    reg = 0.10 if min(sx,sz) < 8*k else 0.035

    def row_fit(test, image, q, basis):
        g = basis.T @ test
        g = g[None] - (g[None] @ q) @ tr(q)
        gram = g @ tr(g)
        avg = np.trace(gram,axis1=-2,axis2=-1)/rank
        gram += (reg * np.maximum(1e-12,avg))[:,None,None] * np.eye(rank)
        return (image @ tr(np.linalg.solve(gram,g))).reshape(n,rank)

    for _ in range(steps):
        u = row_fit(x,y0,qx,V)
        if sym:
            U = top(u,rank)
            V = U
        else:
            U = top(u,rank)
            v = row_fit(z,w0,qz,U)
            V = top(v,rank)
    u = row_fit(x,y0,qx,V)
    if sym:
        a = u @ V.T
        a = 0.5*(a + a.T)
    else:
        v = row_fit(z,w0,qz,U)
        a = 0.5*((u @ V.T)+(U @ v.T))
    y1 = (y-a@x).reshape(-1,b,sx)
    w1 = (w-a.T@z).reshape(-1,b,sz)
    dx, ux = np.linalg.eigh((X @ tr(X))/sx)
    dz, uz = np.linalg.eigh((Z @ tr(Z))/sz)
    rhs = (y1 @ tr(X))/sx + (Z @ tr(w1))/sz
    local = uz @ ((tr(uz) @ rhs @ ux) /
                  np.maximum(dz[...,None]+dx[:,None,:], 1e-10)) @ tr(ux)
    if sym:
        local = (local + tr(local))*0.5
    inds = np.arange(n//b)
    a.reshape(n//b,b,n//b,b)[inds,:,inds,:] += local
    return a


def eval_fit(U,V,C,data,sym):
    x,y,z,w = data
    f = SiblingFit(U,V,x,z,sym)
    ry = f.mv(C) - y*f.wx
    rz = f.mv(C,True) - w*f.wz
    return float(np.vdot(ry,ry) + np.vdot(rz,rz))


def orthogonal_gauge(U,V,C,sym):
    uu,vv,cc = U.copy(),V.copy(),C.copy()
    r,s = None,None
    for ell in range(len(U)-1,0,-1):
        a,b = U[ell],V[ell]
        if r is not None:
            a = (r @ a.reshape(*r.shape[:-1],-1)).reshape(a.shape)
            if not sym:
                b = (s @ b.reshape(*s.shape[:-1],-1)).reshape(b.shape)
        uu[ell],r = np.linalg.qr(a,mode="reduced")
        if sym:
            vv[ell],s = uu[ell],r
        else:
            vv[ell],s = np.linalg.qr(b,mode="reduced")
        cc[ell] = r @ C[ell] @ tr(sibling(s))
    return uu,vv,cc


def shrink_noise(U,V,C,x,y,z,w,sym,strength):
    U,V,C = orthogonal_gauge(U,V,C,sym)
    f = SiblingFit(U,V,x,z,sym)
    a = ascend(U,y*f.wx-f.mv(C))
    b = ascend(V,w*f.wz-f.mv(C,True))
    k = U[1].shape[-1]
    fac = 0.5 if sym else 0.25
    for ell in range(1,len(U)):
        t = C[ell]
        energy = np.sum(t*t,axis=(-2,-1))
        noise = np.sum(a[ell]**2,axis=(-2,-1))*f.wx**2
        noise += sibling(np.sum(b[ell]**2,axis=(-2,-1)))*f.wz**2
        scale = 1-np.minimum(1.0,fac*strength*k*noise/np.maximum(1e-300,energy))
        C[ell] = t*scale[:,None,None]
    return U,V,f.sym(C)


def tangent_refine(U,V,C,x,y,z,w,sym,rounds,steps,ridge):
    """Damped Gauss--Newton in independent horizontal tree coordinates."""
    L = len(U)-1
    k = U[1].shape[-1]
    n = x.shape[0]

    def comp(bases):
        return [None]+[np.linalg.qr(q,mode="complete")[0][...,k:] for q in bases[1:]]

    def pre(bases,cs):
        scale = [None]*(L+1)
        gram = None
        row_energy = sum(np.vdot(c,c) for c in cs[1:]) / n
        floor = max(0.025*row_energy,1e-70)
        for ell in range(1,L+1):
            c = cs[ell]
            h = c @ tr(c)
            gram = h if gram is None else gram+h
            e,q = np.linalg.eigh(gram)
            scale[ell] = (q * (np.maximum(e,floor)**-0.5)[:,None,:]) @ tr(q)
            if ell < L:
                b = bases[ell].reshape(-1,2,k,k)
                gram = (b @ gram[:,None] @ tr(b)).reshape(-1,k,k)
        return scale

    def state(R,S,K,X):
        ncol = X.shape[-1]
        X = X.reshape(-1,2*k,ncol)
        enc, nxt = [None]*(L+1), [None]*(L+1)
        h = X
        for ell in range(L,0,-1):
            enc[ell] = h
            h = tr(S[ell]) @ h
            nxt[ell] = h
            if ell > 1:
                h = h.reshape(1<<(ell-1),2*k,ncol)
        mid = [None]*(L+1)
        a = np.zeros((2,k,ncol))
        for ell in range(1,L+1):
            a = a.reshape(1<<ell,k,ncol) + K[ell] @ sibling(nxt[ell])
            mid[ell] = a
            a = R[ell] @ a
        return enc,nxt,mid,a+K[0] @ X

    wx,wz = 1.0/x.shape[-1]**0.5,1.0/z.shape[-1]**0.5
    if sym:
        wx *= 2**0.5
    x,y,z,w = x*wx,y*wx,z*wz,w*wz
    y,w = (a.reshape(-1,2*k,a.shape[-1]) for a in (y,w))
    for _ in range(rounds):
        D = comp(U)
        E = D if sym else comp(V)
        Ct = transpose_coeff(C)
        Su = pre(U,C)
        Sv = Su if sym else pre(V,Ct)
        astate = state(U,V,C,x)
        bstate = None if sym else state(V,U,Ct,z)
        offsets = [0]
        shapes = []
        names = C+[t[...,:k,:] for t in U[1:]]+([] if sym else [t[...,:k,:] for t in V[1:]])
        for t in names:
            offsets.append(offsets[-1]+t.size)
            shapes.append(t.shape)
        last = offsets[-1]

        def to_vector(q):
            return np.concatenate([t.ravel() for t in q])

        def unpack(b):
            q = [b[i:j].reshape(s) for i,j,s in zip(offsets,offsets[1:],shapes)]
            dc = q[:L+1]
            if sym:
                dc = [(a+b)*0.5 for a,b in zip(dc,transpose_coeff(dc))]
            du = [None]+[D[i] @ (q[L+i] @ Su[i]) for i in range(1,L+1)]
            dv = du if sym else [None]+[E[i] @ (q[2*L+i] @ Sv[i]) for i in range(1,L+1)]
            return du,dv,dc

        def action(R,S,K,inputs,dr,ds,dk):
            enc,nxt,mid,_ = inputs
            s = [None]*(L+1)
            ncol = enc[L].shape[-1]
            h = None
            for ell in range(L,0,-1):
                a = tr(ds[ell]) @ enc[ell]
                if h is not None:
                    a += tr(S[ell]) @ h.reshape(1<<ell,2*k,ncol)
                s[ell] = h = a
            b = np.zeros((2,k,ncol))
            for ell in range(1,L+1):
                a = b.reshape(1<<ell,k,ncol)+dk[ell] @ sibling(nxt[ell])+K[ell] @ sibling(s[ell])
                b = R[ell] @ a + dr[ell] @ mid[ell]
            return b+dk[0] @ enc[L]

        def adjoint(R,S,K,inputs,res):
            enc,nxt,mid,_ = inputs
            ncol = res.shape[-1]
            proj = ascend(R,res)
            gc = [res @ tr(enc[L])]
            gu,gv = [None]*(L+1),[None]*(L+1)
            bb = [None]+[sibling(tr(K[i]) @ proj[i]) for i in range(1,L+1)]
            for ell in range(1,L+1):
                v = res if ell==L else proj[ell+1].reshape(1<<ell,2*k,ncol)
                gu[ell] = v @ tr(mid[ell])
                gv[ell] = enc[ell] @ tr(bb[ell])
                if ell < L:
                    bb[ell+1] = bb[ell+1]+(S[ell] @ bb[ell]).reshape(bb[ell+1].shape)
                gc.append(proj[ell] @ tr(sibling(nxt[ell])))
            return gu,gv,gc

        def adj(da,db):
            gu,gv,gc = adjoint(U,V,C,astate,da)
            if sym:
                cc = [(a+b)*0.5 for a,b in zip(gc,transpose_coeff(gc))]
                un = [tr(D[i]) @ (gu[i]+gv[i]) @ Su[i] for i in range(1,L+1)]
                return to_vector(cc+un)
            hw,hu,hc = adjoint(V,U,Ct,bstate,db)
            cc = [a+b for a,b in zip(gc,transpose_coeff(hc))]
            un = [tr(D[i]) @ (gu[i]+hu[i]) @ Su[i] for i in range(1,L+1)]
            vn = [tr(E[i]) @ (gv[i]+hw[i]) @ Sv[i] for i in range(1,L+1)]
            return to_vector(cc+un+vn)

        err1 = y-astate[-1]
        err2 = None if sym else w-bstate[-1]
        r = adj(err1,err2)
        h = r.copy()
        rr = float(r @ r)
        target = max(rr*1e-6,1e-30)
        b = np.zeros(last)
        for _ in range(steps):
            if rr <= target or not np.isfinite(rr):
                break
            du,dv,dc = unpack(h)
            dy = action(U,V,C,astate,du,dv,dc)
            dw = None if sym else action(V,U,Ct,bstate,dv,du,transpose_coeff(dc))
            ah = adj(dy,dw)+ridge*h
            aha = float(h @ ah)
            if aha <= 0.0 or not np.isfinite(aha):
                break
            alpha = rr/aha
            b += alpha*h
            r -= alpha*ah
            rn = float(r @ r)
            h = r + (rn/rr)*h
            rr = rn

        def retract(u,du,alpha):
            out = [None]
            for ell in range(1,L+1):
                q, r = np.linalg.qr(u[ell]+alpha*du[ell],mode="reduced")
                out.append(q*np.where(np.diagonal(r,axis1=-2,axis2=-1)>=0.0,1.0,-1.0)[:,None,:])
            return out

        du,dv,dc = unpack(b)
        err = float(np.vdot(err1,err1)) + (0.0 if sym else float(np.vdot(err2,err2)))
        found = False
        for alpha in (1.0,0.5,0.25,0.125):
            ur = retract(U,du,alpha)
            vr = ur if sym else retract(V,dv,alpha)
            cr = [a+alpha*b for a,b in zip(C,dc)]
            e1 = y-state(ur,vr,cr,x)[-1]
            e2 = None if sym else w-state(vr,ur,transpose_coeff(cr),z)[-1]
            val = float(np.vdot(e1,e1)) + (0.0 if sym else float(np.vdot(e2,e2)))
            if val < err*(1-1e-7):
                U,V,C = ur,vr,cr
                found = True
                break
        if not found:
            break
    return U,V,C


def optimize_bases(U, V, C, x, y, z, w, sym, iterations, ridge, judge=None):
    """Variable basis-and-coupling least squares initialized in orthogonal gauge."""
    from scipy.optimize import minimize

    L = len(U)-1
    b = U[L].shape[1]
    k = b//2
    n = x.shape[0]
    wx, wz = 1.0/np.sqrt(x.shape[1]), 1.0/np.sqrt(z.shape[1])
    x, y = (h.reshape(-1,b,h.shape[1])*wx for h in (x,y))
    z, w = (h.reshape(-1,b,h.shape[1])*wz for h in (z,w))
    if sym:
        x, y, z, w = x*2**0.5, y*2**0.5, None, None

    def rescale(R, K):
        scl = [None]*(L+1)
        gram = K[1] @ tr(K[1])
        floor = max(np.linalg.norm(y)**2/max(1,n)*0.005, 1e-300)
        for ell in range(1,L+1):
            if ell != 1:
                gram = gram + K[ell] @ tr(K[ell])
            e, q = np.linalg.eigh(gram)
            scl[ell] = (q * (np.maximum(e, floor)**(-0.5))[:,None,:]) @ tr(q)
            if ell < L:
                rr = R[ell].reshape(-1,2,k,k)
                gram = (rr @ gram[:,None] @ tr(rr)).reshape(-1,k,k)
        return scl

    Su = rescale(U, C)
    Sv = Su if sym else rescale(V, [tr(C[0])] + [tr(sibling(t)) for t in C[1:]])
    blks = C+U[1:]+([] if sym else V[1:])
    offsets = np.cumsum([0]+[a.size for a in blks])
    shapes = [a.shape for a in blks]
    if sym:
        Cs = lambda c: [(t+tr(t) if i == 0 else t+tr(sibling(t)))*0.5 for i,t in enumerate(c)]
    else:
        Cs = lambda c: c

    def unpack(t):
        a = [t[i:j].reshape(shape) for i,j,shape in zip(offsets,offsets[1:],shapes)]
        c = Cs([C[i]+a[i] for i in range(L+1)])
        u = [None]+[U[j]+a[L+j] @ Su[j] for j in range(1,L+1)]
        v = u if sym else [None]+[V[j]+a[2*L+j] @ Sv[j] for j in range(1,L+1)]
        return u,v,c

    def onedir(u, v, c, xx, yy):
        s = ascend(v, xx)
        inner = [None]*(L+1)
        q = np.zeros((2,k,xx.shape[-1]))
        for j in range(1,L+1):
            qq = q.reshape(u[j].shape[0], k, -1) + c[j] @ sibling(s[j])
            q = u[j] @ qq
            inner[j] = qq
        residual = q + c[0] @ xx - yy
        loss = 0.5*float(np.vdot(residual,residual))
        b1 = ascend(u, residual)
        gc = [residual @ tr(xx)]
        gu = [None]*(L+1)
        gv = [None]*(L+1)
        bb = [None]+[sibling(tr(c[j]) @ b1[j]) for j in range(1,L+1)]
        for j in range(1,L+1):
            bb_in = bb[j]
            xj = xx if j == L else s[j+1].reshape(v[j].shape[0], 2*k, -1)
            rj = residual if j == L else b1[j+1].reshape(u[j].shape[0], 2*k, -1)
            gu[j] = rj @ tr(inner[j])
            gv[j] = xj @ tr(bb_in)
            if j != L:
                bb[j+1] = bb[j+1] + (v[j] @ bb_in).reshape(bb[j+1].shape)
            gc.append(b1[j] @ tr(sibling(s[j])))
        return loss,gu,gv,gc

    def func(t):
        u,v,c = unpack(t)
        fy,uy,vy,cy = onedir(u,v,c,x,y)
        if sym:
            grad = Cs(cy) + [(uy[j]+vy[j]) @ Su[j] for j in range(1,L+1)]
        else:
            ct = [tr(h) if i == 0 else tr(sibling(h)) for i,h in enumerate(c)]
            fw,vw,uw,cw = onedir(v,u,ct,z,w)
            fy += fw
            grad = [a+(tr(h) if i == 0 else tr(sibling(h))) for i,(a,h) in enumerate(zip(cy,cw))]
            grad += [(uy[j]+uw[j]) @ Su[j] for j in range(1,L+1)]
            grad += [(vy[j]+vw[j]) @ Sv[j] for j in range(1,L+1)]
        ft = fy + 0.5*ridge*float(t @ t)
        gt = np.concatenate([a.ravel() for a in grad])+ridge*t
        return ft, gt

    initial = np.zeros(offsets[-1])
    best = None
    best_loss = float("inf")
    if judge is not None:
        xx,yy,zz,ww = judge

        def check(t):
            nonlocal best, best_loss
            uu,vv,cc = unpack(t)
            f = SiblingFit(uu,vv,xx,zz,sym)
            ry = f.mv(cc) - yy*f.wx
            rw = f.mv(cc,True) - ww*f.wz
            loss = np.vdot(ry,ry)+np.vdot(rw,rw)
            if loss < best_loss:
                best, best_loss = t.copy(), loss
        check(initial)
    else:
        check = None
    opt = minimize(func, initial, jac=True, method="L-BFGS-B", callback=check,
                   options=dict(maxiter=iterations, ftol=2e-9, gtol=0.0, maxcor=6, maxls=15))
    if best is not None:
        return unpack(best)
    if not np.isfinite(opt.x).all():
        return U, V, C
    return unpack(opt.x)


def theory_main(wavelets=False):
    client = HSSOracleClient()
    n, L, k, q = client.N, client.L, client.k, client.budget
    rng = np.random.default_rng(118991+29*n+31*q)
    d = (L+2)*k
    if wavelets and q >= 4*L+d:
        s = min(4*k+16,(q-d)//(2*L))
        r = min(2*k+8,max(1,s//2))
        m, p = s-r,d
    elif q >= 2*L*(4*k+16) + 2*d+2:
        r, m, p = 2*k+8, 2*k+8, 2*d+2
        wavelets = False
    else:
        wavelets = False
        p = min(2*d+2, max(q//3, min(d+2, q-2*L*(k+1))))
        s = max(0, (q-p)//(2*L))
        if s < 2:
            s = q//(2*L+1)
        r = max(1, min(k, s-k))
        m = s-r
        p = q-2*L*s
    if m < 1 or p <= 0:
        t = [np.broadcast_to(np.eye(2*k,k), (1<<j,2*k,k)).copy() for j in range(1,L+1)]
        client.submit(np.zeros((2*k,2*k)), t, t,
                      [np.zeros((1<<j,2*k,2*k)) for j in range(1,L+1)])
        return
    panels, _ = direct_panels(client,rng,[(ell,r,r+m) for ell in range(1,L+1)],False,False)
    U = panels_to_bases({ell:a for ell,(a,_) in panels.items()},L,k)
    V = panels_to_bases({ell:b for ell,(_,b) in panels.items()},L,k)
    if wavelets:
        x,comp,signs = wavelet_test(V,rng)
        target = wavelet_decode(V,client.matvec(x),comp,signs)
    else:
        x = rng.standard_normal((n,p))
        target = path_regression(V,x,client.matvec(x),k)
    coeff = project_targets(U,target)
    client.submit(*packed(U,V,coeff,L,k))


def main():
    client = HSSOracleClient()
    n, k, L, budget = client.N, client.k, client.L, client.budget
    rng = np.random.default_rng(739291+27*n+19*budget)
    d = 2 if budget >= 6*k+4 else 0
    band_mode = int(os.environ.get("HSS_BAND","1"))
    dist = None
    if band_mode and d == 2:
        x0,dist = spaced_probe(rng,n,k)
    else:
        x0 = probe(rng, n, k, d, False)
    y0 = client.matvec(x0)
    w0 = client.rmatvec(x0)
    symmetric = d > 0 and np.linalg.norm(y0-w0) <= 1e-11*max(np.linalg.norm(y0), np.linalg.norm(w0))
    remain = client.remaining()
    est = np.inf
    if band_mode and dist is not None and (symmetric or band_mode > 2):
        est = np.linalg.norm(y0[dist>2*k,1])/max(1e-300,np.linalg.norm(y0[dist>0,1]))
        threshold = float(os.environ.get("HSS_BANDTH","0.17"))
        if est < threshold and remain >= 5*k:
            width = min(remain if band_mode == 1 else remain-2*k,16*k)
            a, xb, yb = colored_band(client,rng,width,symmetric)
            U,V,coeff = compress_dense(a,L,k,symmetric)
            tail = client.remaining()
            if tail:
                if symmetric:
                    xx = probe(rng,n,k,tail)
                    yy = client.matvec(xx)
                    xx,yy = np.concatenate((xx,xb),axis=1),np.concatenate((yy,yb),axis=1)
                    zz,ww = xx,yy
                else:
                    xx,zz = probe(rng,n,k,tail//2),probe(rng,n,k,tail-tail//2)
                    yy,ww = client.matvec(xx),client.rmatvec(zz)
                    xx,yy = np.concatenate((xx,xb),axis=1),np.concatenate((yy,yb),axis=1)
                if min(xx.shape[-1],zz.shape[-1]):
                    coeff = SiblingFit(U,V,xx,zz,symmetric).solve(yy,ww,coeff,45,0.2)
            client.submit(*packed(U,V,coeff,L,k))
            return
    anchors = None
    if os.environ.get("HSS_RADIAL","1") == "1" and symmetric and remain >= 7*k and est > 0.3:
        ss = min(13,remain-5*k)
        ids = rng.choice(n,size=ss,replace=False)
        probe_ids = np.zeros((n,ss))
        probe_ids[ids,np.arange(ss)] = 1.0
        yy = client.matvec(probe_ids[:,:1])
        col = yy[:,0]
        c0 = float(np.max(np.abs(col)))
        mask = np.arange(n) != ids[0]
        frac = np.count_nonzero(col[mask] > c0*1e-13)/max(1,n-1)
        anchors = probe_ids[:,:1],yy
        if c0 > 0 and frac > 0.93 and ss >= 7:
            from radial import radial_fit
            yy = np.concatenate((yy,client.matvec(probe_ids[:,1:])),axis=1)
            anchors = probe_ids,yy
            a, fiterr = radial_fit(yy,ids)
            if a is not None:
                rel = np.linalg.norm(y0[:,0]-a@x0[:,0])/max(1e-300,
                        np.linalg.norm(y0[:,0]-np.median(yy[ids,np.arange(ss)])*x0[:,0]))
                if os.environ.get("HSS_DEBUG") == "1":
                    import sys
                    print("radial fit / pilot:",fiterr,rel,file=sys.stderr)
                if max(fiterr,rel) < float(os.environ.get("HSS_RADIALTH","0.045")):
                    u,v,c = recompress(a,L,k,True,True,int(os.environ.get("HSS_SPECIALPOLISH","3")))
                    width = client.remaining()
                    if width >= 2*k:
                        x = probe(rng,n,k,width)
                        y = client.matvec(x)
                        c = SiblingFit(u,v,x,x,True).solve(y,y,c,35,0.12)
                    client.submit(*packed(u,v,c,L,k))
                    return
            if budget >= 20*k and os.environ.get("HSS_MEAN","1") == "1":
                candidate = mean_probe_proxy(client,rng,n,L,k)
                if candidate is not None:
                    client.submit(*packed(*candidate,L,k))
                    return
        remain = client.remaining()
    spectral = int(os.environ.get("HSS_SPECTRAL","3"))
    if spectral and not symmetric and remain >= 7*k+2 and d and (spectral < 3 or budget >= 20*k):
        j = int(rng.integers(n))
        unit = np.zeros((n,1))
        unit[j,0] = 1.0
        ca,cb = client.matvec(unit),client.rmatvec(unit)
        ra,ma = smoothness(ca[:,0],j,k)
        rb,mb = smoothness(cb[:,0],j,k)
        swapped = ra < rb
        rate,mass = (ra,ma) if swapped else (rb,mb)
        if os.environ.get("HSS_DEBUG") == "1":
            print("smoothness:",ra,ma,rb,mb,file=__import__("sys").stderr)
        accept = rate < float(os.environ.get("HSS_SPECTRALTH","0.16")) and mass > 0.4
        if spectral >= 3 and budget < 20*k:
            accept = False
        if accept or spectral in (2,4):
            lead = client.rmatvec if swapped else client.matvec
            tailq = client.matvec if swapped else client.rmatvec
            ph = max(3*k,round(client.remaining()*0.22))
            pt = max(2*k,round(client.remaining()*0.25))
            pl = min(n//2,client.remaining()-ph-pt)
            col = (ca if swapped else cb)[:,0] if os.environ.get("HSS_FREQADAPT","0") == "1" else None
            qlo = frequencies(n,pl,col,j,k)
            qhi = probe(rng,n,k,ph,False)
            qhi -= qlo @ (qlo.T @ qhi)
            ylo = lead(qlo)
            yhi = lead(qhi)
            zz = probe(rng,n,k,client.remaining())
            ww = tailq(zz)
            D = yhi.reshape(-1,2*k,ph) @ np.linalg.pinv(qhi.reshape(-1,2*k,ph))
            ii = np.arange(n//(2*k))
            ycenter = ylo - (D @ qlo.reshape(-1,2*k,pl)).reshape(n,pl)
            a = ycenter @ qlo.T
            a.reshape(len(ii),2*k,len(ii),2*k)[ii,:,ii,:] += D
            cur = float(os.environ.get("HSS_FREQCUR","0.6"))
            if cur > 0:
                rcur = min(ycenter.shape[1],max(k,int(0.72*zz.shape[1])))
                ug = top(ycenter,rcur)
                test = ug.T@zz
                gram = test@test.T + 0.08*test.shape[1]*np.eye(rcur)
                correction = (ww-a.T@zz) @ np.linalg.solve(gram,test).T
                correction -= qlo @ (qlo.T @ correction)
                a += cur*ug@correction.T
            if swapped:
                a = a.T
            u,v,c = recompress(a,L,k,False,True,int(os.environ.get("HSS_SPECIALPOLISH","3")))
            xx = np.concatenate((qhi,qlo*n**0.5),axis=1)
            yy = np.concatenate((yhi,ylo*n**0.5),axis=1)
            if swapped:
                xx,yy,zz,ww = zz,ww,xx,yy
            xx,yy,zz,ww = (np.concatenate((a,b),axis=1)
                          for a,b in zip((xx,yy,zz,ww),(unit,ca,unit,cb)))
            c = SiblingFit(u,v,xx,zz,False).solve(yy,ww,c,40,0.08)
            if spectral >= 1:
                u,v,c = optimize_bases(u,v,c,xx,yy,zz,ww,False,45,0.2,(x0,y0,x0,w0))
            client.submit(*packed(u,v,c,L,k))
            return
        x0,y0,w0 = (np.concatenate((a,b),axis=1) for a,b in zip((x0,y0,w0),(unit,ca,cb)))
        remain = client.remaining()
    moderate = budget >= 20*k
    glr = int(os.environ.get("HSS_GLR","0"))
    use_glr = glr > 0 and (moderate or glr >= 2)
    use_ensemble = int(os.environ.get("HSS_ENSEMBLE","1" if moderate else "0")) > 0
    nval = max(3,k//2) if use_glr else ((3 if moderate else 2) if use_ensemble else 0)
    valcost = nval*(1 if symmetric else 2)
    remain -= valcost
    td = (L+2)*k
    wd = td if (int(os.environ.get("HSS_WAVELET","0")) and moderate and
                remain >= td + (4*k if symmetric else 8*k)) else 0
    prot = int(os.environ.get("HSS_PROTECT","0"))
    if remain-wd < (prot+4)*k*(1 if symmetric else 2):
        prot = 0
    prot_cost = prot*k*(1 if symmetric else 2)
    ndir = int(os.environ.get("HSS_DIRECT","-1" if moderate else "0"))
    direct = None
    extra = ([], [], [], [])
    if ndir and L > 1:
        divider = 1 if symmetric else 2
        r = int(os.environ.get("HSS_PANEL_R",str(k)))
        s = int(os.environ.get("HSS_PANEL_S",str(2*k+2)))
        layers = [int(t) for t in os.environ.get("HSS_LEVELS","").split(",") if t]
        if not layers:
            layers = list(range(L-1,0,-1)) if ndir > 0 else list(range(1,L))
        nl = min(len(layers),abs(ndir),max(0,((remain-wd-prot_cost)//divider-4*k)//s))
        if nl:
            direct, extra = direct_panels(client, rng, [(i,r,s) for i in layers[:nl]], symmetric, True)
            remain = client.remaining()-valcost
    remain -= wd + prot_cost
    bigger = int(os.environ.get("HSS_PROBEBLOCK","1"))
    probe_block = 2*k
    min_width = remain if symmetric else remain//2
    while bigger and probe_block < min(n,8*k) and 2*probe_block + (2*k if bigger==1 else 0) <= min_width:
        probe_block *= 2
    nested = int(os.environ.get("HSS_NESTPROBE","0"))
    if nested and min_width >= 3*k:
        widths = (remain,remain) if symmetric else (remain//2,remain-remain//2)
        x,y,z,w,added = panel_stack(client,rng,n,L,k,widths,symmetric,nested,
                                   float(os.environ.get("HSS_NESTWEIGHT","0.7")),probe_block)
        if direct:
            added.update(direct)
        direct = added
    elif symmetric:
        x = probe(rng, n, k, remain, block=probe_block)
        y = client.matvec(x)
        z, w = x, y
    else:
        x = probe(rng, n, k, remain//2, block=probe_block)
        z = probe(rng, n, k, remain-remain//2, block=probe_block)
        y, w = client.matvec(x), client.rmatvec(z)
    if min(x.shape[1], z.shape[1]) < 3*k:
        u = [np.broadcast_to(np.eye(2*k, k), (1 << l, 2*k, k)).copy() for l in range(1,L+1)]
        D = [np.zeros((1 << l, 2*k, 2*k)) for l in range(1,L+1)]
        if x.shape[1] >= 2*k:
            D[-1] = y.reshape(-1, 2*k, x.shape[1]) @ np.linalg.pinv(x.reshape(-1, 2*k, x.shape[1]))
        client.submit(np.zeros((2*k,2*k)), u, u, D)
        return
    raw = float(os.environ.get("HSS_RAW","0.7"))
    if raw:
        direct = physical_panels(direct,x,y,z,w,n,L,k,symmetric,raw)
    rfactor = float(os.environ.get("HSS_WIDE","1.7" if moderate else "1.25"))
    rank = min(2*k,max(k,round(k*rfactor)),max(k,min(x.shape[1],z.shape[1])//3))
    training_core = x,y,z,w
    U, V, coeff = compress_sketches(x, y, z, w, L, k, symmetric, direct,
                                   os.environ.get("HSS_BLEND","1") == "1",rank,
                                   float(os.environ.get("HSS_FLUX","0")),
                                   float(os.environ.get("HSS_POOL","0.35")),
                                   float(os.environ.get("HSS_BILAT","0")))
    x,y,z,w = (np.concatenate((a,*aextra,b), axis=1)
               for a,aextra,b in zip((x,y,z,w),extra,(x0,y0,x0,y0 if symmetric else w0)))
    if anchors is not None:
        xa,ya = anchors
        x,y = np.concatenate((x, xa),axis=1),np.concatenate((y, ya),axis=1)
        z,w = x,y
    val = None
    if nval:
        xv = probe(rng,n,k,nval,False)
        yv = client.matvec(xv)
        if symmetric:
            zv,wv = xv,yv
        else:
            zv = probe(rng,n,k,nval,False)
            wv = client.rmatvec(zv)
        val = xv,yv,zv,wv
    if os.environ.get("HSS_BASELINE") != "1":
        vh = int(os.environ.get("HSS_HOLDOUT","0"))
        judge = None
        if vh > 0:
            judge = x[:,-vh:], y[:,-vh:], z[:,-vh:], w[:,-vh:]
            x,y,z,w = x[:,:-vh], y[:,:-vh], z[:,:-vh], w[:,:-vh]
        if rank > k:
            coeff = SiblingFit(U,V,x,z,symmetric).solve(y,w,coeff,45,
                        float(os.environ.get("HSS_WIDEREG","0.08")))
            U,V,coeff = recompress(dense_proxy(U,V,coeff), L,k,symmetric,
                                  int(os.environ.get("HSS_REWEIGHT","1" if moderate else "0")))
        if use_ensemble:
            coeff = SiblingFit(U,V,x,z,symmetric).solve(y,w,coeff,36,0.002)
            if rank == k:
                other_rank = min(2*k, max(k, min(x.shape[-1],z.shape[-1])//3))
            else:
                other_rank = k if not moderate else max(k,round(1.15*k))
            ua,va,ca = compress_sketches(*training_core,L,k,symmetric,direct,True,
                                        other_rank,0.25,0.1)
            ca = SiblingFit(ua,va,x,z,symmetric).solve(y,w,ca,43,0.04 if other_rank>k else 0.002)
            if other_rank > k:
                ua,va,ca = recompress(dense_proxy(ua,va,ca),L,k,symmetric,True)
                ca = SiblingFit(ua,va,x,z,symmetric).solve(y,w,ca,36,0.002)
            if eval_fit(ua,va,ca,val,symmetric) < 0.99*eval_fit(U,V,coeff,val,symmetric):
                U,V,coeff = ua,va,ca
            if not use_glr:
                x,y,z,w = (np.concatenate((a,b),axis=1)
                           for a,b in zip((x,y,z,w),val))
        if wd:
            xw,comp,signs = wavelet_test(V,rng)
            yw = client.matvec(xw)
            wave = project_targets(U,wavelet_decode(V,yw,comp,signs))
            coeff = [0.55*a+0.45*b for a,b in zip(coeff,wave)]
            scale = 0.9*wd**0.5
            x,y = np.concatenate((x,xw*scale),axis=1),np.concatenate((y,yw*scale),axis=1)
            if symmetric:
                z,w = x,y
        if prot:
            xp = protected_test(V,rng,prot)
            yp = client.matvec(xp)
            if symmetric:
                zp,wp = xp,yp
            else:
                zp = protected_test(U,rng,prot)
                wp = client.rmatvec(zp)
            x,y,z,w = (np.concatenate((a,b),axis=1)
                       for a,b in zip((x,y,z,w),(xp,yp,zp,wp)))
        coeff = SiblingFit(U, V, x, z, symmetric).solve(y, w, coeff)
        if use_glr:
            g = global_local_proxy(x,y,z,w,k,symmetric,
                        float(os.environ.get("HSS_GLRRATIO","0.65")),4)
            f = float(os.environ.get("HSS_GLRMIX","0.85"))
            if 0 <= f < 1:
                g = f*g+(1-f)*dense_proxy(U,V,coeff)
            u,v,c = compress_dense(g,L,k,symmetric)
            c = SiblingFit(u,v,x,z,symmetric).solve(y,w,c,45,0.025)
            a0, a1 = eval_fit(U,V,coeff,val,symmetric), eval_fit(u,v,c,val,symmetric)
            if os.environ.get("HSS_DEBUG") == "1":
                import sys
                print("glr / seed on validation:", a1/max(a0,1e-300), file=sys.stderr)
            if glr >= 3 or a1 < 0.99*a0:
                U,V,coeff = u,v,c
            x,y,z,w = (np.concatenate((a,b),axis=1)
                        for a,b in zip((x,y,z,w),val))
            coeff = SiblingFit(U,V,x,z,symmetric).solve(y,w,coeff,32,0.005)
        px = int(os.environ.get("HSS_RPROXY","1" if moderate else "0"))
        for _ in range(px):
            proxy = residual_proxy(U,V,coeff,x,y,z,w,symmetric,
                float(os.environ.get("HSS_RPROXYREG","0.8")),
                float(os.environ.get("HSS_RPROXYSTEP","0.7")))
            U,V,coeff = recompress(proxy,L,k,symmetric,
                                  int(os.environ.get("HSS_REWEIGHT","1" if moderate else "0")))
            coeff = SiblingFit(U,V,x,z,symmetric).solve(y,w,coeff)
        pa = int(os.environ.get("HSS_PATH","0"))
        if pa:
            rr = float(os.environ.get("HSS_PATHRIDGE","0.6"))
            aw = float(os.environ.get("HSS_PATHANC","0.85"))
            for _ in range(pa):
                U,V,coeff = path_refine(U,V,coeff,x,y,z,w,k,symmetric,rr,aw)
                if not symmetric:
                    V,U,cp = path_refine(V,U,transpose_coeff(coeff),z,w,x,y,k,False,rr,aw)
                    coeff = transpose_coeff(cp)
                coeff = SiblingFit(U,V,x,z,symmetric).solve(y,w,coeff)
        it = int(os.environ.get("HSS_ITER","65" if moderate else "45"))
        gn = int(os.environ.get("HSS_GN","0"))
        if gn:
            U,V,coeff = tangent_refine(U,V,coeff,x,y,z,w,symmetric,gn,
                                      int(os.environ.get("HSS_GNSTEPS","9")),
                                      float(os.environ.get("HSS_GNREG","0.25")))
        if it > 0:
            U,V,coeff = optimize_bases(U,V,coeff,x,y,z,w,symmetric,it,
                                       float(os.environ.get("HSS_RIDGE","0.18")),judge)
        shrink = float(os.environ.get("HSS_SHRINK","1.4"))
        if shrink > 0.0:
            U,V,coeff = shrink_noise(U,V,coeff,x,y,z,w,symmetric,shrink)
    client.submit(*packed(U, V, coeff, L, k))


if __name__ == "__main__":
    import sys
    if "--panels" in sys.argv or "--wavelets" in sys.argv:
        theory_main("--wavelets" in sys.argv)
    else:
        main()
