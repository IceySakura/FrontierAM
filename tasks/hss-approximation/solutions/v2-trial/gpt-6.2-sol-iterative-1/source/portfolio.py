"""Sample-tested model portfolio using only matvec measurements."""

from time import monotonic

import numpy as np

from explicit import ProxyFit
from hybrid import fit_proxy
from kernel import landmarks, radial_candidate
from model import CouplingFit, compress, materialize, reuse, sym, telescoping
from probes import is_symmetric, local_energy, near_frames, point_band_energy, point_probe, recover_band
from refine import refine
from stencil import smooth_neighbors, stencil_candidate

def proxy_fit(a, depth, k, symmetric, sweeps):
    u, v, _ = compress(a.copy(), depth, k, symmetric)
    return ProxyFit(a, k, depth, symmetric).fit(u, v, sweeps)


def result(m):
    return telescoping(*m)


def psd_proxy(a, flag):
    if flag & 1:
        e,q=np.linalg.eigh(a)
        np.maximum(e,0.,out=e)
        a=(q*e)@q.T
    if flag & 2:
        diag=np.diag(a).copy()
        dd=np.median(diag)
        if dd>0 and np.std(diag)/dd<.35:
            d=diag.clip(.05*dd)
            # Unit-diagonal PSD kernels are plausible with concentrated diagonal.
            scaling=np.sqrt(dd/d)
            a=a*scaling[:,None]*scaling[None,:]
            if flag & 4:
                np.clip(a,0.,dd,out=a)
    return sym(a)


def simplex_fit(gram, ey, start=None, iters=45):
    w=np.zeros(len(ey)) if start is None else start.copy()
    step=1./max(np.linalg.eigvalsh(gram)[-1],1.e-300)
    for _ in range(iters):
        w=np.maximum(0.,w+step*(ey-gram@w))
        if w.sum()>1.:
            ss=np.sort(w)[::-1]
            cs=(np.cumsum(ss)-1)/(np.arange(len(w))+1)
            w=np.maximum(0.,w-max(0.,cs.max()))
    return w


def combine(dense, xv, yv, prior=.05):
    # Estimate only the differences in squared error, with exact Frobenius
    # inner products for the candidate differences themselves.
    if len(dense)==1:
        return dense[0],np.ones(1)
    dif=np.array([a-dense[0] for a in dense[1:]]).reshape(len(dense)-1,-1)
    gram=dif@dif.T
    yc=yv-dense[0]@xv
    val=np.stack([d.reshape(dense[0].shape)@xv for d in dif])
    ey=np.sum(val*yc,axis=(1,2))/xv.shape[1]
    # Safety regularization for a noisy holdout; the anchor is the prior mean.
    gram += np.diag(np.diag(gram)*prior)
    w=simplex_fit(gram,ey)
    return dense[0]+(w@dif).reshape(dense[0].shape), np.r_[1-w.sum(),w]


def blend_levels(dense, xv, yv, depth, ww, temper):
    anchor=dense[0]
    n=anchor.shape[0]
    hold=xv.shape[1]
    resid=yv-anchor@xv
    out=anchor.copy()
    for lev in range(depth+1):
        count=2**min(lev+1,depth)
        size=n//count
        i=np.arange(count)
        j=i ^ 1 if lev < depth else i
        dx=xv.reshape(count,size,hold)[j]
        dy=resid.reshape(count,size,hold)
        diff=np.stack([(a.reshape(count,size,count,size)[i,:,j,:] -
                        anchor.reshape(count,size,count,size)[i,:,j,:])
                       for a in dense[1:]])
        vc=diff.reshape(len(dense)-1,-1)
        gram=vc@vc.T
        ey=np.sum((diff@dx[None,:,:,:])*dy[None,:,:,:],axis=(1,2,3))/hold
        # Coarse blocks are often lower effective rank validation targets.
        # Regularize more there, where fewer disjoint pairs are observed.
        alpha=temper*(1.+4./np.sqrt(count))
        ridge=np.diag(gram)*alpha+1.e-16*max(float(np.trace(gram)),1.e-250)
        w=simplex_fit(gram+np.diag(ridge),ey+ridge*ww[1:],ww[1:],28)
        out.reshape(count,size,count,size)[i,:,j,:] += (w@vc).reshape(count,size,size)
    return out


def laplace_fit(x, y, n, depth, k, remaining, rng, matvec):
    """Spend the remaining columns on a wide periodic signed frame."""
    if remaining < 4*k:
        return None
    xp, sign = point_probe(rng,n,remaining)
    yp=matvec(xp)
    base=sym(recover_band(yp,sign))
    first=proxy_fit(base,depth,k,True,12)
    resid=y-base@x
    scale=np.linalg.norm(resid[:,1:])**2/(x.shape[1]-1)
    rankloss=np.linalg.norm(base-materialize(*first))**2
    if scale < .04*rankloss:
        return result(first)
    # Correct aliasing with a fitted residual model, using the pilot as well.
    xx,yy=np.concatenate((x,xp),axis=1),np.concatenate((resid,yp-base@xp),axis=1)
    r=fit_proxy(xx,yy,xx,yy,depth,k,2*k,True,0,.004,42)
    amp=np.linalg.norm(y[:,1:]-(base+r)@x[:,1:])**2
    if amp < 1.1*np.linalg.norm(resid[:,1:])**2:
        return result(proxy_fit(base+r,depth,k,True,12))
    return result(first)


def solve(n, depth, k, total, matvec, rmatvec):
    moderate=total>=18*k
    # Reserve one constant probe and a few independent validation columns.
    hold = max(4, (3*k)//2) if moderate else max(3,k)
    q=total-hold
    rng=np.random.default_rng(0xA51E+31*n+7*total)
    n0=(q+1)//2 if not moderate else 5*k
    x=near_frames(rng,n,2*k,n0,1 if not moderate else 2)
    probe=np.column_stack((np.ones(n),x[:,:3]))
    obs=matvec(probe)
    stat=np.sum(obs*obs,axis=0)
    if (stat[0] < .01*np.mean(stat[1:]) and is_symmetric(probe,obs)
            and total-4>=4*k):
        return laplace_fit(probe,obs,n,depth,k,total-4,rng,matvec)
    y=np.column_stack((obs[:,1:],matvec(x[:,3:])))
    symmetric=is_symmetric(x,y)
    loc=local_energy(y,x,2*k,0)
    near=loc<.11
    width_diag=point_band_energy(y,x,2*k-2) if near else 1.
    radial = None
    if symmetric and loc > .4 and n <= 4096 and q-n0 >= 8 + 2*k:
        count = min(10+k, q-n0-max(6, 2*k))
        ids = landmarks(rng, n, count)
        landprobe = np.zeros((n, count))
        landprobe[ids, np.arange(count)] = 1.0
        cols = matvec(landprobe)
        q -= count
        radial, raderror = radial_candidate(cols, ids, x, y)
        if radial is not None and raderror > .025:
            radial = None
    if symmetric:
        # True concentrated band matrices are measured with almost no aliasing.
        if near and width_diag < .0002:
            x1, sign = point_probe(rng,n,q-n0)
            y1=matvec(x1)
            band=sym(recover_band(y1,sign))
        else:
            x1=near_frames(rng,n,2*k,q-n0,(2 if moderate else 1) if near else 0)
            y1=matvec(x1)
            band=None
        x,y=np.concatenate([x,x1],axis=1),np.concatenate([y,y1],axis=1)
        w,z=x,y
    else:
        extra=(q+1)//2-n0
        if extra:
            xx=near_frames(rng,n,2*k,extra,(2 if moderate else 1) if near else 0)
            x,y=np.concatenate([x,xx],axis=1),np.concatenate([y,matvec(xx)],axis=1)
        n1=q-x.shape[1]
        w=near_frames(rng,n,2*k,n1,(2 if moderate else 1) if near else 0)
        z=rmatvec(w)
        band=None

    tic=monotonic()
    if radial is not None:
        first = proxy_fit(radial, depth, k, True, 9)
        resid = y - radial @ x
        loss = np.linalg.norm(radial - materialize(*first))**2
        if np.linalg.norm(resid)**2/x.shape[1] < .015*loss:
            return result(first)
        r = min(2*k, x.shape[1]//3)
        a = radial + fit_proxy(x,resid,x,resid,depth,k,r,True,0,
                               .008,iter_count(n))
        return result(proxy_fit(a,depth,k,True,12))
    if band is not None:
        u,v,cs=proxy_fit(band,depth,k,True,8)
        aa=materialize(u,v,cs)
        ee=np.linalg.norm(band-aa)**2
        yr=y-band@x
        est=np.linalg.norm(yr[:,:n0])**2/n0
        if est < .04*ee:
            return result((u,v,cs))
        band+=fit_proxy(x,yr,x,yr,depth,k,2*k,True,0,.002,43)
        m=proxy_fit(band,depth,k,True,7)
    else:
        m=None
        band=None
    r=(2*k if moderate or (symmetric and not near) else (k*3+1)//2)
    r=min(r,min(x.shape[1],w.shape[1])//3)
    if near and not moderate and symmetric:
        r=k
    a0=fit_proxy(x,y,w,z,depth,k,r,symmetric,0,.001 if near else .009,iter_count(n))
    if m is None:
        m=proxy_fit(a0,depth,k,symmetric,8 if moderate else 9)
    mods=[m]
    # Project the proxy to the PSD cone when compatible with the sketch and
    # most of the energy is in the off-diagonal.
    if symmetric and loc > .4 and n<=2048:
        g=sym(x.T@y)
        e=np.linalg.eigvalsh(g)
        if e[0] >= -.005 * max(e[-1],1.e-300):
            mods.append(proxy_fit(psd_proxy(a0,7), depth,k,True,9))
    if not (symmetric and loc>.4) and (not moderate or loc>.10 or width_diag<.0005):
        u,v,c=mods[0]
        f=CouplingFit(u,v,x,w,symmetric)
        c=f.fit(y,z,iters=30,initial=c)
        if width_diag<.0005 or not near:
            u,v,c=refine(u,v,c,x,y,w,z,symmetric,sweeps=6 if not moderate else 3,
                         cg=20,ridge=.25 if moderate else .35)
        mods.append((u,v,c))
    if n<=2048 and band is None:
        if near and width_diag>.0005:
            # Local band component with separate low-rank complement.
            width=int(k*(2.5 if moderate else 1.5))
            p=fit_proxy(x,y,w,z,depth,k,r,symmetric,width,
                        reg=.002,
                        iterations=iter_count(n))
            mods.append(proxy_fit(p,depth,k,symmetric,9))
        if not symmetric and not near:
            ua,va=reuse(x,y,w,z,depth,k,k,False)
            ca=CouplingFit(ua,va,x,w,False).fit(y,z,iters=35)
            mods.append(refine(ua,va,ca,x,y,w,z,False,
                               sweeps=7 if not moderate else 4,cg=20,ridge=.20))
    if (near and not symmetric and n <= 2048 and
            smooth_neighbors(x,y,n) > .36 and monotonic()-tic < 10.):
        thin = min(x.shape[1], max(40,6*k))
        a1,gain = stencil_candidate(x[:,:thin],y[:,:thin],n,k,20 if n<=1024 else 28,
                                    max(10,2*k), 25 if n<=1024 else 22)
        if gain < .46:
            yr,zr=y-a1@x,z-a1.T@w
            a1+=fit_proxy(x,yr,w,zr,depth,k,r,False,0, .006,iter_count(n)-8)
            mods.append(proxy_fit(a1,depth,k,False,10))
    xv=rng.standard_normal((n,hold))
    holdx=xv[:,:-1].copy()
    holdx-=holdx.mean(axis=0)
    holdx*=np.sqrt(hold/(hold-1))
    holdy=matvec(holdx)
    scal=np.sqrt(hold/n)
    xv=np.column_stack((holdx,probe[:,0]*scal))
    yv=np.column_stack((holdy,obs[:,0]*scal))
    if len(mods)>1:
        dense=[materialize(*md) for md in mods]
        b,ww=combine(dense,xv,yv,.07)
        if n<=2048:
            b=blend_levels(dense,xv,yv,depth,ww,.55)
            m=proxy_fit(b,depth,k,symmetric,6)
        elif np.max(ww)>.97:
            m=mods[np.argmax(ww)]
        else:
            m=proxy_fit(b,depth,k,symmetric,4)
    else:
        m=mods[0]
    return result(m)


def iter_count(n):
    return 50 if n<=1024 else 38
