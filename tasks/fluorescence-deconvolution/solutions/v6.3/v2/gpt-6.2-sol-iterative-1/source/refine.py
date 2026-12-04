import time

import numpy as np
from scipy import fft, ndimage


def pad_region(center, rad, shape):
    a = np.maximum(0, center-rad)
    b = np.minimum(shape, center+rad+1)
    return a,b,tuple(slice(i,j) for i,j in zip(a,b))


def candidate_fit(x,c,rad=4):
    a,b,sl = pad_region(c,rad,x.shape)
    xx = x[sl]
    xyz = np.moveaxis(np.indices(xx.shape,dtype=np.float32),0,-1)+(a-c).astype(np.float32)
    rad2 = np.sum(xyz**2,axis=-1)
    bg = max(0,np.quantile(xx[rad2>6.5],.24))
    t = np.maximum(xx-bg,0)
    ac = float(x[tuple(c)]-bg)
    if ac<.028:
        return None
    cols = np.stack([np.ones(t.shape,dtype=np.float32),
                     *[xyz[...,i] for i in range(3)],
                     *[-.5*xyz[...,i]**2 for i in range(3)],
                     *[-xyz[...,i]*xyz[...,j] for i,j in ((0,1),(0,2),(1,2))]],axis=-1)
    mask=(t>.135*ac)&(rad2<=rad*rad+1)
    w0 = t[mask]*np.exp(-rad2[mask]*.115)
    if np.sum(mask)<14:
        return None
    h = (cols[mask]*w0[:,None]).astype(np.float64)
    try:
        theta=np.linalg.solve(h.T@h+np.eye(10)*.00015,h.T@(np.log(t[mask])*w0))
    except np.linalg.LinAlgError:
        return None
    z0,z1,z2=theta[4:7]
    q0,q1,q2=theta[7:10]
    p = np.array([[z0,q0,q1],[q0,z1,q2],[q1,q2,z2]])
    val,vec=np.linalg.eigh(p)
    if val[0]<.086 or val[-1]>8. or val[0]*9<val[-1]:
        return None
    cov = (vec/val)@vec.T
    delta = cov@theta[1:4]
    if np.linalg.norm(delta)>1.6:
        return None
    a0 = np.exp(theta[0]+.5*theta[1:4]@delta)
    if a0 < ac*.75 or a0>ac*2.1:
        return None
    q = a0*np.exp(-.5*np.sum(((xyz-delta)@p)*(xyz-delta),axis=-1))
    w = np.exp(-rad2*.055)
    smooth = np.sum(w*(t-q)**2)/max(1e-8,np.sum(w*(t*t+q*q))*.5)
    if smooth>.19:
        return None
    return delta,p,cov,a0,bg,smooth


def solve_blob(x,psf,raw,weight,res,center,fit,niter=4,trust=.45):
    delta,p,cov,amp,bg,quality=fit
    a,b,sl=pad_region(center,6,x.shape)
    t=x[sl]
    xyz = np.moveaxis(np.indices(t.shape,dtype=np.float32),0,-1)+(a-center).astype(np.float32)
    u = xyz - delta
    rad2 = np.sum((u@p)*u,axis=-1)
    win = np.exp(-.025*np.maximum(0,rad2-1.6)**2).astype(np.float32)
    win = np.maximum(win-.04,0)*np.float32(1/.96)
    win = np.minimum(win,np.exp(-.019*np.maximum(np.sum(u*u,axis=-1)-15,0)**2))
    m0 = (t-bg).astype(np.float32)*win
    shape = tuple(int(fft.next_fast_len(d+k-1,real=True)) for d,k in zip(t.shape,psf.shape))
    edge = tuple(r//2 for r in psf.shape)
    h = fft.rfftn(psf,s=shape)
    c0 = a-np.array(edge)
    c1 = b+np.array(edge)
    obs0 = np.maximum(0,c0)
    obs1 = np.minimum(x.shape,c1)
    obslice=tuple(slice(i,j) for i,j in zip(obs0,obs1))
    cs = tuple(slice(i,j) for i,j in zip(obs0-c0, obs1-c0))
    axes=(-3,-2,-1)

    def con(v):
        out=fft.irfftn(fft.rfftn(v,s=shape,axes=axes)*h,s=shape,axes=axes,overwrite_x=True)
        return out[(Ellipsis,)+cs]

    rr=res[obslice]+con(m0)
    sd=(np.maximum(weight[obslice],1e-6)**.5).astype(np.float32)
    y=rr*sd
    base=np.log(amp)
    sig = np.sqrt(np.diag(cov))
    xyz=xyz.astype(np.float32)
    z0,z1,z2=np.diag(p)
    q0,q1,q2=p[0,1],p[0,2],p[1,2]
    pi=np.r_[z0,z1,z2,q0,q1,q2]
    initial = np.r_[base,delta,pi]
    aold = x[sl]
    theta = initial.copy()
    val = quality
    amp_trust = 1.3
    priorscale=trust*np.array([amp_trust,1.0,1.0,1.0,
                               4*sig[0]**2,4*sig[1]**2,4*sig[2]**2,4*sig[0]*sig[1],
                               4*sig[0]*sig[2],4*sig[1]*sig[2]])
    dpri=np.diag(priorscale)

    def evaluate(theta):
        dc=theta[1:4].astype(np.float32)
        z0,z1,z2=theta[4:7]
        q0,q1,q2=theta[7:10]
        p = np.array([[z0,q0,q1],[q0,z1,q2],[q1,q2,z2]],dtype=np.float32)
        eig = np.linalg.eigvalsh(p)
        if eig[0]<.071 or eig[-1]>9.5 or np.linalg.norm(dc-delta)>1.45 or theta[0]>.18:
            return None,None,None
        u=xyz-dc
        pu=u@p
        gg=(np.exp(theta[0]-.5*np.sum(u*pu,axis=-1)) * win).astype(np.float32)
        return u,pu,gg

    for i in range(niter):
        u,pu,gg=evaluate(theta)
        if gg is None:
            return None
        j = np.stack([np.ones(t.shape,dtype=np.float32),pu[...,0],pu[...,1],pu[...,2],
                      -.5*u[...,0]**2,-.5*u[...,1]**2,-.5*u[...,2]**2,
                      -u[...,0]*u[...,1],-u[...,0]*u[...,2],-u[...,1]*u[...,2]])
        B = (con(j*gg[None]) * sd[None]).reshape((10,-1))
        fi = y.ravel()-B[0]
        normal=B@B.T
        rhs=B@fi
        damp=1. if i else 2.4
        step=np.linalg.solve(normal+dpri*damp+.047*np.diag(np.diag(normal)),
                             rhs-priorscale*(theta-initial))
        oldscore=float(fi@fi)+np.sum(priorscale*(theta-initial)**2)
        for frac in (1.,.45,.18):
            new_theta=theta+step*frac
            uu,pp,z=evaluate(new_theta)
            if z is None:
                continue
            f=(con(z)*sd-y).ravel()
            newscore=float(f@f)+np.sum(priorscale*(new_theta-initial)**2)
            if newscore < oldscore:
                theta = new_theta
                break
        else:
            break

    _,_,f=evaluate(theta)
    if f is None:
        return None
    z=con(f)
    ms = np.sqrt(np.sum((z*sd)**2))
    obj0 = np.sum((res[obslice]*sd)**2)
    ob = np.sum(((rr-z)*sd)**2)
    if ob>=obj0+.25:
        return None
    fz=f-m0
    zz=z-con(m0)
    confidence = np.clip((ms-3.4)/6.4,0,1)*np.clip((.21-quality)/.16,0,1)
    return sl,obslice,fz,zz,float(confidence),float(obj0-ob),float(np.exp(theta[0])/amp)


def refine(x,k,aux,deadline=1e10,num=20,ratio=.65,trust=.45,detail=False):
    op, inv, g, s, pilot, b, v, base, sharp, mid, lam, q = aux
    out=np.array(x,copy=True)
    resid=b-op(x)
    w=1./np.maximum(v,np.median(v)*.34)
    local=(ndimage.maximum_filter(x,5)==x)&(x>max(.065,float(x.max())*.13))
    pos=np.argwhere(local)
    ix=np.argsort(-x[local])
    picked=[]
    for p in pos[ix][:num+6]:
        if time.monotonic()+.024>=deadline:
            break
        if any(np.sum((p-z)**2)<20. for z in picked):
            continue
        fit=candidate_fit(out,p)
        if fit is None:
            continue
        z=solve_blob(out,k,b,w,resid,p,fit,4,trust)
        if z is None:
            continue
        sl,os,d,dz,cf,db,ra=z
        r=ratio*cf
        if r<.02:
            continue
        picked.append(p)
        out[sl] += r*d
        resid[os] -= r*dz
        if detail:
            print(p, round(fit[-1],3), round(r,2), round(db,2), round(ra,2),end='; ',flush=True)
        if len(picked)>=num:
            break
    if detail:
        print()
    return np.maximum(out,0)
