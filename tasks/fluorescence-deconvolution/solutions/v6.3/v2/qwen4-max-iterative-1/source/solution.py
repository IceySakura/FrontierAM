import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import sys, time, ctypes
import numpy as np
from scipy.fft import rfftn, irfftn
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))

class Op:
    def __init__(self,h,shape):
        self.shape=shape
        self.pad=tuple(a+b-1 for a,b in zip(shape,h.shape))
        self.start=tuple(b//2 for b in h.shape)
        self.sl=tuple(slice(s,s+n) for s,n in zip(self.start,shape))
        hp=np.zeros(self.pad,np.float32); hp[tuple(slice(0,b) for b in h.shape)]=h
        self.H=rfftn(hp)
        htp=np.zeros(self.pad,np.float32); htp[tuple(slice(0,b) for b in h.shape)]=h[::-1,::-1,::-1]
        self.HT=rfftn(htp)
    def f(self,x):
        return irfftn(rfftn(x,self.pad)*self.H,self.pad)[self.sl]
    def t(self,x):
        return irfftn(rfftn(x,self.pad)*self.HT,self.pad)[self.sl]

def estimate_alpha(y):
    hf=y-gaussian_filter(y,1.0)
    return max(float(np.var(hf)/max(float(y.mean()),1e-6)*1.075),1e-4)

def load_lib():
    path=os.path.join(HERE,"libkernel.so")
    if not os.path.exists(path): return None
    lib=ctypes.CDLL(path)
    out=[]
    for name in ("cnn_forward","cnn_forward_dil"):
        f=getattr(lib,name)
        f.argtypes=[ctypes.POINTER(ctypes.c_float)]*7+[ctypes.POINTER(ctypes.c_float),ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
        f.restype=None
        out.append(f)
    return out

def learned(y,h,alpha,deadline):
    wpath=os.path.join(HERE,"model.npz")
    libs=load_lib()
    if libs is None or not os.path.exists(wpath): return None
    w=np.load(wpath)
    dil=int(w["dil"]) if "dil" in w.files else 0
    cnn=libs[1] if dil else libs[0]
    pf=int(w["psf_feat"]) if "psf_feat" in w.files else 0
    steps=w["step"].astype(np.float32)
    K=len(steps)
    ch=int(w["cnns.0.c1.weight"].shape[0])
    share=int(w["share"]) if "share" in w.files else 0
    op=Op(h,y.shape)
    scale=max(float(y.mean()),1e-6)
    yn=y/scale
    x=op.t(yn)
    noise=np.full(y.shape,alpha/scale,np.float32)
    feats=None
    if pf:
        q=np.arange(-(h.shape[0]//2),h.shape[0]//2+1,dtype=np.float32)
        zz,yy,xx=np.meshgrid(q,q,q,indexing="ij")
        hf=h.ravel()
        mz=float((hf*zz.ravel()).sum()); my=float((hf*yy.ravel()).sum()); mx=float((hf*xx.ravel()).sum())
        vz=max(float((hf*(zz.ravel()-mz)**2).sum()),1e-6)
        vy=max(float((hf*(yy.ravel()-my)**2).sum()),1e-6)
        vx=max(float((hf*(xx.ravel()-mx)**2).sum()),1e-6)
        cxz=float((hf*(xx.ravel()-mx)*(zz.ravel()-mz)).sum())/np.sqrt(vx*vz)
        feats=[np.full(y.shape,np.sqrt(vz)/4,np.float32),
               np.full(y.shape,(np.sqrt(vx)+np.sqrt(vy))/8,np.float32),
               np.full(y.shape,cxz,np.float32)]
    ptr=lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    Z,Y,X=y.shape
    for k in range(K):
        if time.monotonic()>deadline-0.25: break
        g=op.t(yn-op.f(x))
        chans=[x,g,yn,noise]+(feats if feats else [])
        if share: chans.append(np.full(y.shape,k/max(K-1,1),np.float32))
        inp=np.stack(chans,axis=0).astype(np.float32)
        dx=np.empty((1,Z,Y,X),np.float32)
        pre="cnns.0." if share else f"cnns.{k}."
        cnn(ptr(inp),ptr(w[pre+"c1.weight"]),ptr(w[pre+"c1.bias"]),
            ptr(w[pre+"c2.weight"]),ptr(w[pre+"c2.bias"]),
            ptr(w[pre+"c3.weight"]),ptr(w[pre+"c3.bias"]),
            ptr(dx),inp.shape[0],ch,Z,Y,X)
        x=np.maximum(x+steps[k]*g+dx[0],0)
    return x*scale

def laplacian(x):
    g=np.zeros_like(x)
    for a in range(3):
        sl0=tuple(slice(0,-1) if j==a else slice(None) for j in range(3))
        sl1=tuple(slice(1,None) if j==a else slice(None) for j in range(3))
        d=x[sl1]-x[sl0]
        g[sl0]-=d; g[sl1]+=d
    return g

def tikh(y,h,lam=.1,n=40):
    op=Op(h,y.shape); b=op.t(y)
    x=np.full_like(y,max(y.mean(),1e-5))
    r=b-op.t(op.f(x))-lam*laplacian(x)
    p=r.copy(); rs=float(np.sum(r*r))
    for i in range(n):
        Ap=op.t(op.f(p))+lam*laplacian(p)
        a=rs/max(float(np.sum(p*Ap)),1e-30)
        x+=a*p; r-=a*Ap
        rs2=float(np.sum(r*r))
        if rs2<1e-20: break
        p=r+(rs2/rs)*p; rs=rs2
    return np.maximum(x,0)

def main():
    t0=time.monotonic()
    budget=float(os.environ.get("TIME_BUDGET_SECONDS","1.25"))
    deadline=float(os.environ.get("DECONV_DEADLINE_MONOTONIC",str(t0+budget)))
    inp,out=sys.argv[1],sys.argv[2]
    with np.load(inp,allow_pickle=False) as z:
        y=z["observed"].astype(np.float32); h=z["psf"].astype(np.float32)
    if float(y.max())<=0.0:
        np.save(out,np.zeros_like(y,dtype=np.float32)); return
    alpha=estimate_alpha(y)
    ans=None
    try:
        ans=learned(y,h,alpha,deadline)
    except Exception:
        ans=None
    if ans is None:
        ans=tikh(y,h)
    else:
        q=np.arange(-(h.shape[0]//2),h.shape[0]//2+1,dtype=np.float32)
        zz,yy,xx=np.meshgrid(q,q,q,indexing="ij")
        hf=h.ravel()
        sxy=float(np.sqrt(((hf*xx.ravel()**2).sum()+(hf*yy.ravel()**2).sum())/2))
        sig=0.4 if sxy<1.0 else 0.2 if sxy<1.35 else 0.0
        if sig>0: ans=gaussian_filter(ans,sig)
    ans=np.asarray(ans,dtype=np.float32)
    ans=np.maximum(np.nan_to_num(ans,nan=0.0,posinf=0.0,neginf=0.0),0)
    np.save(out,ans)

if __name__=="__main__":
    main()
