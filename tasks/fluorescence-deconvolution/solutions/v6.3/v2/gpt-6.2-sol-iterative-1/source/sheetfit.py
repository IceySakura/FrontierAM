"""Conservative forward-model fitting for spatially coherent membrane-like objects."""
import time

import numpy as np
from scipy import ndimage


def feature_basis(n, m):
    t=(np.arange(n,dtype=np.float32)+.5)*2/n-1
    a=[np.polynomial.legendre.legval(t, np.eye(m)[j])*np.sqrt(2*j+1) for j in range(m)]
    z=np.stack([(u[:,None]*v[None]).ravel()
                for j,u in enumerate(a) for k,v in enumerate(a) if j+k<=m],axis=1)
    return z.astype(np.float32,copy=False)


BASIS=feature_basis(32,6)
AMPL=feature_basis(32,3)
DIM=np.arange(32,dtype=np.float32)-15.5
GR=np.indices((32,32,32),dtype=np.float32).reshape(3,-1)-15.5
I,J=np.meshgrid(DIM,DIM,indexing="ij")
LIN=np.stack((np.ones(I.size,dtype=np.float32),I.ravel()/11.,J.ravel()/11.),axis=1)


def fit_plane(v,w):
    c=GR@w
    cov=(GR*w)@GR.T - np.outer(c,c)
    ev,evec=np.linalg.eigh(cov)
    n=evec[:,0]
    axis=np.argmax(np.abs(n))
    if ev[1]<=max(ev[0]*3.3,24.) or ev[0]>=25.:
        return axis, None,None,None
    q=-(np.sum(n[:,None]*(GR-c[:,None]),axis=0)).reshape(v.shape)
    q=np.moveaxis(q,axis,0)
    m=DIM[:,None,None]+q/n[axis]
    return axis, m[0].copy(), c, ev


def infer_shape(x,axis,plane,pile):
    a=np.moveaxis(x,axis,0)
    p=np.moveaxis(pile,axis,0)
    grid=DIM[:,None,None]
    b=plane[None]
    max_shift=4.0
    for i in range(6):
        r=grid-b
        w=np.exp(-.5*(r/max_shift)**2)
        hi=np.maximum(p-np.quantile(p,.19),0)*w
        yy=np.sum(hi*grid,axis=0)
        ww=np.sum(hi,axis=0)
        cent=np.clip(yy/np.maximum(1e-8,ww),b[0]-4.,b[0]+4.)
        take=ww>max(.05,float(ww.max()*.16))
        if np.count_nonzero(take)<255:
            return None
        sl=BASIS[take.ravel()]
        v0=cent[take]
        ww0=ww[take]**.8
        A=(sl.T*ww0)@sl+np.diag(.85*np.linspace(.20,1.55,sl.shape[1])**2)
        c=np.linalg.solve(A,sl.T@(v0*ww0)).astype(np.float32)
        phi=(BASIS@c).reshape((32,32))
        b = phi[None]
        max_shift -= .30
    r=grid-b
    ws=np.exp(-.5*(r/2.65)**2)
    contrast=np.sum(np.maximum(a,0)**2*ws)/np.sum(a*a)
    if contrast<.67 or np.std(cent[take]-(b[0])[take])>1.55:
        return None
    strength=(a*ws).sum(axis=0)/np.maximum(.1,ws.sum(axis=0))
    clo=np.maximum(strength,.005)
    vv = np.clip(((a*ws)*r*r).sum(axis=0)/np.maximum(.03,(a*ws).sum(axis=0)),.12,10.)
    amt=(ww/max(.01,float(ww.max())))**.65
    select=(amt>.135)&(b[0]>-14.)&(b[0]<14.)
    q=float(np.median(np.sqrt(vv[select])) if select.any() else 1.)
    q=np.clip(q,.68,2.3)
    strength0 = clo * (2.65/(q+.19))
    Q=(AMPL.T * amt.ravel())@AMPL
    zz=np.linalg.solve(Q+np.eye(Q.shape[0])*.8, AMPL.T@(np.log(strength0).ravel()*amt.ravel()))
    u=np.r_[c,zz,np.log(q)]
    return u, b, float(contrast)


def sheet_refine(x,k,aux,deadline=1e10,debug=False,strength=.85):
    if x.shape!=(32,32,32) or time.monotonic()+.12 > deadline:
        return x
    op,inv,g,s,pilot,b,v,base,sharp,mid,lam,qq=aux
    smooth=ndimage.gaussian_filter(x,1.10)
    w=np.maximum(smooth-np.quantile(smooth,.53),0)**2
    w=w.ravel()
    w/=max(1.e-9,float(w.sum()))
    axis,plane,c,ev=fit_plane(x,w)
    if plane is None:
        if debug:
            print("not plane",flush=True)
        return x
    s0=infer_shape(x,axis,plane,smooth)
    if s0 is None:
        if debug:
            print("not sheet",np.round(ev,2),flush=True)
        return x
    p0,f,fc = s0
    na=BASIS.shape[1]
    nb=AMPL.shape[1]
    grid=DIM[:,None,None]
    cut=np.exp(-.026*np.maximum((grid-f)**2-1.5,0)**2)
    x0=np.moveaxis(x,axis,0)
    wref=np.maximum(inv.w,.03)/np.median(v)
    resid = b-op(x)
    curve = f[0].ravel()
    L=LIN.astype(np.float64)
    lin = L@np.linalg.lstsq(L,curve,rcond=None)[0]
    ev0 = float(np.mean((lin-curve)**2))
    if ev0 > 6.:
        return x
    # Preserve isolated objects that lie near the sheet.
    a0=np.exp((AMPL@p0[na:na+nb]).reshape(32,32))
    cm=np.exp(-.5*((grid-f)/np.exp(p0[-1]))**2)*a0
    rem=cm
    tgt=resid+op(np.moveaxis(rem,0,axis))
    initial=p0.copy()

    weights=np.r_[np.linspace(.15,.66,na),np.linspace(.29,1.05,nb),1.39]
    trace=[]
    best=None

    def evalp(p,grad=True):
        nonlocal best
        p=p.astype(np.float32)
        ff=(BASIS@p[:na]).reshape((32,32))
        amp=(AMPL@p[na:na+nb]).reshape((32,32))
        sig=np.exp(np.clip(p[-1],-1.3,1.52))
        rr=(grid-ff)/sig
        inp=np.exp(np.clip(amp,-7.,.43)-.5*rr**2)
        out=op(np.moveaxis(inp,0,axis))
        R=out-tgt
        weighted = wref*R
        loss = float(np.mean(weighted*R)) * 100.0
        dp = p-initial
        loss += float(np.sum(weights*dp*dp))*.35
        if best is None or best[0]>loss:
            best=(loss,p.copy(),inp.copy(),out.copy())
        if not grad:
            return loss
        grad_img=np.moveaxis(op(weighted,True),axis,0)*inp
        ga = AMPL.T@(np.sum(grad_img,axis=0).ravel())
        gc = BASIS.T@(np.sum(grad_img*rr,axis=0).ravel()/sig)
        gs = np.sum(grad_img*(rr**2))
        q=np.r_[gc,ga,gs] * (200./x.size) + dp*weights*.70
        return loss,q.astype(np.float64)

    def callback(_):
        if time.monotonic()+.025>=deadline:
            raise TimeoutError

    try:
        from scipy import optimize
        optimize.minimize(evalp,p0.astype(np.float64),method='L-BFGS-B',jac=True,
                        callback=callback,options={"maxiter":29,"gtol":.013,"ftol":.000015})
    except TimeoutError:
        pass
    if best is None or not np.isfinite(best[0]):
        return x
    _,pa,fit,oi = best
    dr = oi - op(np.moveaxis(rem,0,axis))
    variance_metric = float(np.sum(wref * dr*dr))
    improve = float(np.sum(wref*(2*resid-dr)*dr))
    cn = np.clip((fc-.66)/.17,0,1)
    if debug:
        print("axis",axis,"eval",np.round(ev,2),"flat",round(ev0,3),"cover",round(fc,3),
              "sig",np.round(np.exp([p0[-1],pa[-1]]),3),"gain",round(improve,3),
              "diff",round(variance_metric,3),flush=True)
    if improve<8 or abs(pa[-1]-initial[-1])>.63:
        return x
    rate=strength*(.38+.62*cn)
    rate *= np.clip(improve/max(25.0,variance_metric*.72),.15,1.0)
    return np.moveaxis(np.maximum(x0+rate*(fit-rem),0),0,axis)
