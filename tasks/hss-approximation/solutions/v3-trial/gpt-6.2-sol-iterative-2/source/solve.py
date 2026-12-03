"""Sketch-based hierarchical compression and structured residual fitting."""

import os
import sys
import time
import numpy as np
from scipy.optimize import minimize

import dense
import sparse_proxy
import surrogate
from hss_client import HSSOracleClient
from tree import (tr, sib, pair, as_children, sym, tsym, pack_telescoping,
                  from_telescoping, project, model_apply, adj_coeff, value_grad)


def orthogonal_blocks(rng, nb, b, s):
    if s >= b:
        q, r = np.linalg.qr(rng.standard_normal((nb, s, b)))
        return np.ascontiguousarray(tr(q * np.sign(np.diagonal(r, axis1=-2, axis2=-1))[:, None]) * np.sqrt(s))
    return rng.standard_normal((nb, b, s))


def test_blocks(rng, nb, b, s, design):
    if design == 'stripe':
        # Within any consecutive s indices, the diagnostic channels are disjoint.
        x = np.zeros((nb*b, s))
        ids = np.arange(nb*b)
        x[ids, ids % s] = rng.choice([-1., 1.], size=nb*b) * np.sqrt(s)
        return x.reshape(nb,b,s)
    if design.startswith('tile'):
        count = min(nb, int(design[4:]), max(1,s//b))
        while nb % count:
            count -= 1
        return orthogonal_blocks(rng, nb//count, b*count, s).reshape(nb,b,s)
    return orthogonal_blocks(rng, nb, b, s)


def modes(y, x, k):
    n,b,s = x.shape
    if b == k:
        return np.broadcast_to(np.eye(b),(n,b,b)), np.zeros((n,b,b))
    left, d, right = np.linalg.svd(x, full_matrices=False)
    good = d > np.maximum(d[:, :1]*1.e-12,1.e-200)
    z = (y @ tr(right)) * good[:,None]
    residual = y - z @ right
    inv = np.zeros_like(d)
    np.divide(1.,d,out=inv,where=good)
    u = np.linalg.svd(residual, full_matrices=False)[0][:, :, :k]
    return u, (z*inv[:,None]) @ tr(left)


def initialize(xs, ys, xts, yts, L, k, symmetric=False):
    x, y, xt, yt = xs, ys, xts, yts
    us, vs, ds = ([None] * (L+1) for _ in range(3))
    for d in range(L, 0, -1):
        u, m = modes(y, x, k)
        if symmetric:
            v, n = u, tr(m)
        else:
            v, n = modes(yt, xt, k)
            n = tr(n)
        p, q = u @ tr(u), v @ tr(v)
        # The compressed diagonal is kept for the recursion.
        idn = np.eye(x.shape[1])
        dloc = (idn-p) @ m @ q + p @ n @ (idn-q) + (idn-p) @ ((m+n)*.5) @ (idn-q)
        if symmetric:
            dloc = sym(dloc)
        us[d], vs[d], ds[d] = u, v, dloc
        x, y = pair(tr(v) @ x), pair(tr(u) @ (y - dloc @ x))
        if symmetric:
            xt, yt = x, y
        else:
            xt, yt = pair(tr(u) @ xt), pair(tr(v) @ (yt - tr(dloc) @ xt))
    rt = (y[0] @ np.linalg.pinv(x[0]) + tr(yt[0] @ np.linalg.pinv(xt[0]))) * .5
    c, diag = from_telescoping(us, vs, ds, rt)
    return us, vs, c, diag


def coeff_fit(u, v, c, diag, x, y, xt, yt, symmetric, iterations=70, ridge=.012):
    L = len(u)-1
    g, gt = project(v, x), None if symmetric else project(u, xt)
    ct = [None] * (L+1)
    sh = [a.shape for a in [*c[1:], diag]]
    ix = np.cumsum([0] + [int(np.prod(s)) for s in sh])
    a0 = np.concatenate([a.ravel() for a in [*c[1:], diag]])

    def unpack(a):
        r = [a[ix[i]:ix[i+1]].reshape(s) for i, s in enumerate(sh)]
        return [None] + r[:-1], r[-1]

    def adj(r1, r2):
        e, f = adj_coeff(u, g, x, r1)
        if symmetric:
            return np.concatenate([tsym(a).ravel() for a in e[1:]] + [sym(f).ravel()])
        h, j = adj_coeff(v, gt, xt, r2)
        return np.concatenate([(e[d] + tr(sib(h[d]))).ravel() for d in range(1, L+1)] +
                              [(f + tr(j)).ravel()])

    def apply(a):
        e, f = unpack(a)
        r1 = model_apply(u, e, f, x, g)
        if symmetric:
            return r1, None
        for d in range(1, L+1):
            ct[d] = tr(sib(e[d]))
        return r1, model_apply(v, ct, tr(f), xt, gt)

    # Exact diagonal blocks of the normal equations for two independent views.
    # With symmetry, include the two orientations of each parameter block.
    xgs = [sib(a) for a in g[1:]] + [x]
    ygs = [*(gt[1:] if gt else g[1:]), (x if symmetric else xt)]
    scale = (x.shape[-1] + (0 if symmetric else xt.shape[-1]))
    damping = scale * ridge
    la = [np.linalg.eigh(a @ tr(a)) for a in xgs]
    lb = [np.linalg.eigh(a @ tr(a)) for a in ygs]
    factor = [1. / ((aa[:, None, :] + bb[:, :, None])*(.5 if symmetric else 1.) + damping)
              for (aa, qa), (bb, qb) in zip(la, lb)]

    def pre(a):
        es, f = unpack(a)
        out = [qb @ ((tr(qb) @ z @ qa) * w) @ tr(qa)
               for z, (_, qa), (_, qb), w in zip([*es[1:], f], la, lb, factor)]
        return np.concatenate([a.ravel() for a in out])

    a = a0.copy()
    p1, p2 = apply(a)
    r = adj(y-p1, None if symmetric else yt-p2)
    z = pre(r)
    p = z.copy()
    rz = r @ z
    eps = max(1e-26, rz * 1e-13)
    for _ in range(iterations):
        if rz < eps:
            break
        q1, q2 = apply(p)
        ap = adj(q1, q2) + damping * p
        den = p @ ap
        if not den > 0.:
            break
        alpha = rz / den
        a += alpha*p
        r -= alpha*ap
        z = pre(r)
        new = r @ z
        p = z + (new/rz)*p
        rz = new
    return unpack(a)


def basis_scales(u, c, symmetric):
    L = len(u)-1
    weights = [None] * (L+1)
    floor = max(1.e-12, np.mean(c[L]**2)*u[L].shape[-1] * .04)
    back = np.zeros_like(c[1])
    for d in range(1, L+1):
        s = c[d] @ tr(c[d]) + back
        weights[d] = (np.diagonal(s, axis1=-2, axis2=-1) + floor)[:, None, :] ** (-.5)
        if d < L:
            m = u[d].shape[-1]
            uu = u[d].reshape(-1, 2, m, m)
            back = ((uu @ s[:, None]) @ tr(uu)).reshape(-1, m, m)
    return weights


def nonlinear_fit(u, v, c, diag, x, y, xt, yt, symmetric, steps, deadline,
                  prior=.05):
    L = len(u)-1
    wt = basis_scales(u, c, symmetric)
    ww = wt if symmetric else basis_scales(v, [None]+[tr(sib(a)) for a in c[1:]], False)
    src = [*u[1:], *([] if symmetric else v[1:]), *c[1:], diag]
    sw = [*wt[1:], *([] if symmetric else ww[1:]), *([1.]*L), 1.]
    bounds = np.cumsum([0] + [a.size for a in src])
    start = np.concatenate([(a/w).ravel() for a, w in zip(src, sw)])
    rstrength = prior * (x.shape[-1] + (0 if symmetric else xt.shape[-1]))
    # A weak anchor controls poorly observed directions, without shrinking the matrix.
    rq = np.ones_like(start)*rstrength
    rq[bounds[-2]:] *= .25
    last = start

    def unpack(z):
        es = [z[bounds[j]:bounds[j+1]].reshape(a.shape)*w for j, (a,w) in enumerate(zip(src,sw))]
        uu = [None]+es[:L]
        vv = uu if symmetric else [None]+es[L:2*L]
        cc = [None]+es[-L-1:-1]
        dd = es[-1]
        if symmetric:
            cc = [None]+[tsym(a) for a in cc[1:]]
            dd = sym(dd)
        return uu, vv, cc, dd

    def func(z):
        uu, vv, cc, dd = unpack(z)
        loss, ug, vg, cg, dg = value_grad(uu, vv, cc, dd, x, y)
        if symmetric:
            gs = [*[ug[d]+vg[d] for d in range(1,L+1)], *[tsym(a) for a in cg[1:]], sym(dg)]
        else:
            val, gvt, gut, gct, gdt = value_grad(vv, uu, [None]+[tr(sib(a)) for a in cc[1:]],
                                                 tr(dd), xt, yt)
            loss += val
            gs = [*[ug[d]+gut[d] for d in range(1,L+1)], *[vg[d]+gvt[d] for d in range(1,L+1)],
                  *[cg[d]+tr(sib(gct[d])) for d in range(1,L+1)], dg+tr(gdt)]
        delta = z-start
        return (loss + .5*delta @ (rq*delta),
                np.concatenate([(a*w).ravel() for a,w in zip(gs,sw)]) + rq*delta)

    def callback(xk):
        nonlocal last
        last = xk
        if time.monotonic() > deadline:
            raise TimeoutError

    try:
        res = minimize(func, start, jac=True, method='L-BFGS-B', callback=callback,
                       options={'maxiter': steps, 'ftol': 2e-9, 'maxcor': 8})
        last = res.x
    except TimeoutError:
        pass
    return unpack(last)


def root_probes(o, u, v, k):
    m = o.N//2
    a,d = dense.physical(u)[1], dense.physical(v)[1]
    xx, zz = np.zeros((2*m,2*k)),np.zeros((2*m,2*k))
    for i in range(2):
        ix, jx = slice(i*m,(i+1)*m),slice(i*k,(i+1)*k)
        xx[ix,jx],zz[ix,jx] = d[i],a[i]
    y,w = o.matvec(xx),o.rmatvec(zz)
    scale = np.sqrt(m)
    return (xx*scale,y*scale,zz*scale,w*scale), (a,d,y,w)


def root_candidate(base, local, k, completion=True):
    u,v,y,w = local
    m = len(base)//2
    a = base.copy()
    for i in range(2):
        j = i^1
        ri,rj = slice(i*m,(i+1)*m),slice(j*m,(j+1)*m)
        si,sj = slice(i*k,(i+1)*k),slice(j*k,(j+1)*k)
        y0,w0 = y[ri,sj],w[rj,si].T
        core = u[i].T@y0
        left,right = y0-u[i]@core,w0-core@v[j].T
        a[ri,rj] = y0@v[j].T+u[i]@right
        if completion:
            p,s,q = np.linalg.svd(core,full_matrices=False)
            reg = (s[0]*.12)**2+1.e-200
            a[ri,rj] += ((left@q.T)*(s/(s*s+reg)))@(p.T@right)
    return a


def blend_weights(residuals):
    m = len(residuals)
    f = np.stack([r.ravel() for r in residuals])
    gram = f @ f.T
    ridge = max(1.e-200,.001*np.min(np.diag(gram)))
    gram += ridge*np.eye(m)
    score,best = np.inf,None
    for mask in range(1,1 << m):
        ids = [i for i in range(m) if mask & (1 << i)]
        g = gram[np.ix_(ids,ids)]
        try:
            z = np.linalg.solve(g,np.ones(len(ids)))
        except np.linalg.LinAlgError:
            continue
        if np.any(z<0.) or not z.sum()>0.:
            continue
        z /= z.sum()
        loss = z@g@z
        if loss < score:
            score = loss
            best = np.zeros(m)
            best[ids] = z
    return best


def submit_diagonal(o):
    b, nb, k = 2*o.k, 1 << o.L, o.k
    u = [None]+[np.broadcast_to(np.eye(b,k),(1<<d,b,k)) for d in range(1,o.L+1)]
    c = [None]+[np.zeros((1<<d,k,k)) for d in range(1,o.L+1)]
    diag = np.zeros((nb,b,b))
    if o.remaining() >= b:
        diag = o.matvec(np.tile(np.eye(b),(nb,1))).reshape(nb,b,b)
        diag[~np.isfinite(diag)] = 0.
    o.submit(*pack_telescoping(u,u,c,diag))


def main():
    started = time.monotonic()
    o = HSSOracleClient()
    n, L, k, q = o.N, o.L, o.k, o.budget
    b, nb = 2*k, 1 << L
    if q < 2:
        submit_diagonal(o)
        return
    rng = np.random.default_rng(777 + 31*n + 7*k + q)
    pos = np.arange(n)
    group = max(1,n//8)
    mask = (pos//group) % 2 == 1
    interior = ~mask & (pos%group >= group//4) & (pos%group < 3*group//4)
    probe = rng.standard_normal((n, 1)) * mask[:,None]
    if not np.any(mask):
        probe = rng.standard_normal((n,1))
    s0 = o.matvec(probe)
    t0 = o.rmatvec(probe)
    symmetric = np.linalg.norm(s0-t0) < 2e-12*(np.linalg.norm(s0)+1e-100)
    js = np.nonzero(interior[1:] & interior[:-1])[0]
    energy = np.linalg.norm(s0[interior])+np.linalg.norm(t0[interior])
    far = energy/(np.linalg.norm(s0)+np.linalg.norm(t0)+1e-100)
    variation = (np.linalg.norm(s0[js+1]-s0[js]) +
                 np.linalg.norm(t0[js+1]-t0[js]))/(energy+1e-100)
    near = far < .025
    ultralocal = symmetric and far < .0015 and q >= 8*k+4
    smooth = far >= .005 and variation < .62
    if os.getenv('HSS_SURROGATE') == 'off':
        near = smooth = False
    if os.getenv('HSS_SURROGATE') == 'always':
        smooth = True
    avail = o.remaining()
    val = min(8,max(4,q//18)) if avail >= 6*k+4 else 0
    avail -= val
    s = avail if symmetric else avail//2
    if smooth and not symmetric:
        s = min(avail-max(3*k,avail//4), 3*avail//4)
    t = 0 if symmetric else avail-s
    targeted = (os.getenv('HSS_TARGET','on') == 'on' and not symmetric and
                not smooth and far > .13 and q <= 14*k and min(s,t) >= 5*k)
    if targeted:
        s,t = s-2*k,t-2*k
    if s < b+1 or (not symmetric and t < b+1):
        submit_diagonal(o)
        return
    local_omp = ultralocal and os.getenv('HSS_OMP','on') == 'on'
    design = os.getenv('HSS_DESIGN', 'stripe' if near or not smooth else 'tile2')
    freq_data = None
    if (os.getenv('HSS_FREQ','on') == 'on' and not symmetric
            and smooth and variation < .23 and s >= 4*k):
        m = min(s-b,max(b,s*2//3))
        xf = test_blocks(rng,nb,b,m,'stripe').reshape(n,m)
        xp = surrogate.real_fourier(xf,True)
        yp = o.matvec(xp)
        freq_data = xf,yp
        xg = test_blocks(rng,nb,b,s-m,'stripe').reshape(n,s-m)
        yg = o.matvec(xg)
        x = np.concatenate((xp,xg),axis=1).reshape(nb,b,s)
        y = np.concatenate((yp,yg),axis=1).reshape(nb,b,s)
    else:
        if local_omp:
            a = max(b,min(s-b,int(.65*s)))
            x = np.concatenate((test_blocks(rng,nb,b,a,'stripe'),
                                test_blocks(rng,nb,b,s-a,'tile2')),axis=-1)
        else:
            x = test_blocks(rng, nb, b, s, design)
        y = o.matvec(x.reshape(n,s)).reshape(nb,b,s)
    if symmetric:
        xt, yt = x, y
    else:
        xt = test_blocks(rng, nb, b, t, design)
        yt = o.rmatvec(xt.reshape(n,t)).reshape(nb,b,t)
    if val:
        xv = rng.standard_normal((n,val))
        yv = o.matvec(xv)
        xv3 = xv.reshape(nb,b,val)
    else:
        xv = x.reshape(n,s)
        yv = y.reshape(n,s)
        xv3 = x
    verbose = os.getenv('HSS_DIAGNOSTICS')
    best, best_loss, best_name = None, np.inf, None
    mix_pool = []
    mix = val and os.getenv('HSS_BLEND','on') == 'on'

    def add(result, name):
        nonlocal best, best_loss, best_name
        u,v,c,diag = result
        z = model_apply(u,c,diag,xv3,project(v,xv3)).reshape(yv.shape)-yv
        loss = np.vdot(z,z).real
        if np.isfinite(loss) and loss < best_loss:
            best_loss,best,best_name = loss,result,name
        if mix and np.isfinite(loss):
            mix_pool.append((loss,z,result))
            mix_pool.sort(key=lambda p:p[0])
            del mix_pool[5:]
        if verbose:
            print(f'{name}: {loss:.6g}',file=sys.stderr)

    u, v, c, diag = initialize(x, y, xt, yt, L, k, symmetric)
    c, diag = coeff_fit(u, v, c, diag, x, y, xt, yt, symmetric)
    add((u,v,c,diag),'linear')
    deadline = started+min(21.,o.time_limit_s*.77)
    if targeted:
        extra, local = root_probes(o,u,v,k)
        xe,ye,ze,we = [e.reshape(nb,b,2*k) for e in extra]
        x,y,xt,yt = [np.concatenate(pair,axis=-1)
                     for pair in ((x,xe),(y,ye),(xt,ze),(yt,we))]
        s,t = s+2*k,t+2*k
        a0 = dense.expand(u,v,c,diag)
        for i in (False,True):
            a = root_candidate(a0,local,k,i)
            if time.monotonic() > deadline-1:
                break
            z = dense.compress(a,L,k,passes=9,deadline=deadline-1)
            uu,vv,cc,dd = z
            cc,dd = coeff_fit(uu,vv,cc,dd,x,y,xt,yt,False,iterations=50,ridge=.06)
            add((uu,vv,cc,dd),f'targeted-root-{int(i)}')
        if time.monotonic() < deadline-1:
            u,v,c,diag = initialize(x,y,xt,yt,L,k,False)
            c,diag = coeff_fit(u,v,c,diag,x,y,xt,yt,False,iterations=60)
            add((u,v,c,diag),'targeted-linear')
    if val and os.getenv('HSS_WIDE','on') != 'off' and time.monotonic() < deadline-2:
        s_min = min(s,t if t else s)
        widths = [min(b-1,k+(k+1)//2)]
        if s_min >= 4*k+3:
            widths.append(b)
        for p in widths:
            if p <= k or 2*p+1 >= s_min or time.monotonic() > deadline-2:
                continue
            uz,vz,cz,dz = initialize(x,y,xt,yt,L,p,symmetric)
            cz,dz = coeff_fit(uz,vz,cz,dz,x,y,xt,yt,symmetric,iterations=50,ridge=.05)
            a = dense.expand(uz,vz,cz,dz)
            z = dense.compress(a,L,k,passes=8,deadline=deadline-1)
            add(z,f'wide-{p}')
            uz,vz,cz,dz = z
            cz,dz = coeff_fit(uz,vz,cz,dz,x,y,xt,yt,False,iterations=45,ridge=.17)
            add((uz,vz,cz,dz),f'wide-{p}-fit')
    if ((smooth or near) and val and time.monotonic() < deadline-2):
        xx, yy = x.reshape(n,s), y.reshape(n,s)
        cand = []
        if freq_data is not None:
            for a in surrogate.frequency_bands(*freq_data):
                for c0 in (a, a+surrogate.banded(xx,yy-a@xx,max(b,s//3),True,eps=.008)):
                    r = c0@xv-yv
                    cand.append((np.vdot(r,r).real,c0,'frequency-stripe'))
        if local_omp:
            a = sparse_proxy.greedy_support(xx,yy,min(22,max(5,s//4)),deadline-2,symmetric)
            r = a@xv-yv
            cand.append((np.vdot(r,r).real,a,'sparse'))
        if near:
            for per in (False, True):
                a = surrogate.banded(xx,yy,min(s-1,8*b),per,eps=1.e-10)
                if symmetric:
                    a = .5*(a+a.T)
                r = a@xv-yv
                cand.append((np.vdot(r,r).real,a,'stripe-band'))
        for make, args in (
                (surrogate.pieces, (k,False,0)),
                (surrogate.pieces, (k,True,1)),
                (surrogate.pieces, (k,False,2)),
                (surrogate.near_fourier, (b,True)),
                (surrogate.spectral, (min(10,max(2,s//8)),))):
            if time.monotonic() > deadline-2:
                break
            a = make(xx,yy,*args)
            if symmetric:
                a = (a+a.T)*.5
            r = a@xv-yv
            cand.append((np.vdot(r,r).real, a, make.__name__+str(args)))
        cand.sort(key=lambda p:p[0])
        for _, a, name in cand[:2]:
            if time.monotonic() > deadline-1:
                break
            z = dense.compress(a,L,k,passes=8,deadline=deadline-1)
            add(z,name)
            uz,vz,cz,dz = z
            cz,dz = coeff_fit(uz,vz,cz,dz,x,y,xt,yt,False,iterations=45,ridge=.25)
            add((uz,vz,cz,dz),name+'-fit')
    steps = int(os.getenv('HSS_STEPS', '100'))
    if steps and time.monotonic() < deadline-.4:
        prior = float(os.getenv('HSS_PRIOR', '.08'))
        z = nonlinear_fit(u, v, c, diag, x, y, xt, yt, symmetric, steps,deadline,prior)
        add(z,'nonlinear')
    if (best is not None and val and os.getenv('HSS_ANCHOR','on') == 'on' and q <= 14*k and not symmetric and not smooth
            and min(s,t)>b and time.monotonic() < deadline-2):
        proxy = dense.expand(*best)
        u0 = dense.anchored_frames(proxy,x.reshape(n,s),y.reshape(n,s),L,b)
        v0 = dense.anchored_frames(proxy.T,xt.reshape(n,t),yt.reshape(n,t),L,b)
        c0,d0 = dense.coefficients(proxy,u0,v0,k)
        c0,d0 = coeff_fit(u0,v0,c0,d0,x,y,xt,yt,False,iterations=60,ridge=.06)
        a = dense.expand(u0,v0,c0,d0)
        z = dense.compress(a,L,k,passes=12,deadline=deadline-1)
        add(z,'anchored')
        uz,vz,cz,dz = z
        cz,dz = coeff_fit(uz,vz,cz,dz,x,y,xt,yt,False,iterations=45,ridge=.14)
        add((uz,vz,cz,dz),'anchored-fit')
    if mix and len(mix_pool)>1 and time.monotonic() < deadline-1:
        weights = blend_weights([r for _,r,_ in mix_pool])
        if weights is not None and np.max(weights)<.985:
            a = np.zeros((n,n))
            for w,(_,_,z) in zip(weights,mix_pool):
                if w > 0.:
                    a += w*dense.expand(*z)
            u,v,_,_ = best
            z = dense.compress(a,L,k,passes=12,
                               init=(dense.orthogonal_gauge(u),dense.orthogonal_gauge(v)),
                               deadline=deadline-.25)
            add(z,'validation-blend')
    if verbose:
        print(f'{o.id} sym={symmetric} far={far:.5g} variation={variation:.5g} '
              f'near={near} smooth={smooth} design={design} selected={best_name}\n',file=sys.stderr)
    if best is None:
        submit_diagonal(o)
    else:
        o.submit(*pack_telescoping(*best))


if __name__ == "__main__":
    main()
