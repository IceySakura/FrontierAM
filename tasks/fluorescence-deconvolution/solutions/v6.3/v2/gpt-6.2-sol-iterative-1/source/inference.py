import ctypes as ct
from pathlib import Path

import numpy as np
from scipy.linalg import cython_blas


def capsule_ptr(cap):
    name = ct.pythonapi.PyCapsule_GetName
    name.restype = ct.c_char_p
    name.argtypes = [ct.py_object]
    get = ct.pythonapi.PyCapsule_GetPointer
    get.restype = ct.c_void_p
    get.argtypes = [ct.py_object, ct.c_char_p]
    return get(cap,name(cap))


class Inference:
    def __init__(self, filename, libpath=None, winograd=False):
        if libpath is None:
            libpath=Path(__file__).with_name("infer.so")
        self.lib=ct.CDLL(str(libpath))
        self.gemm=capsule_ptr(cython_blas.__pyx_capi__["sgemm"])
        v=ct.c_void_p
        i=ct.c_int
        self.lib.conv3d.argtypes=[v]*7+[i]*8
        self.lib.conv3d.restype=None
        self.lib.up_add.argtypes=[v]*3+[i]*4
        self.lib.up_add.restype=None
        with np.load(filename,allow_pickle=False) as p:
            W=[p[f"w{i}"] for i in range(15)]
            self.bias=[p[f"b{i}"] for i in range(15)]
            self.cuts=np.cumsum([a.size for a in self.bias[:-2]])
            self.g1=p["g1"]
            self.g2=p["g2"]
            self.gb1=p["gb1"]
            self.gb2=p["gb2"]
            self.context=tuple(p[k] for k in ("cw","cb","ocw","ocb","cscale")) if "cw" in p.files else None
        self.dist = {}
        self.shapes=[a.shape for a in W]
        self.w=[np.ascontiguousarray(a) for a in W]
        self.win=None
        if winograd:
            self.lib.wino3d.argtypes=[v]*5+[i]*6
            self.lib.wino3d.restype=i
            G=np.array([[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]],dtype=np.float32)
            self.win=[np.ascontiguousarray(np.einsum("iA,jB,kC,oABCp->ijkop",G,G,G,w,optimize=True))
                      if w.shape[1]==3 and w.shape[0]>=8 else None for w in W]

    def __call__(self, feat, stat, noclamp=False):
        a0=self.g1@stat+self.gb1
        c0=np.maximum(a0,a0*.10)
        b0=self.g2@c0+self.gb2
        bc=[d+r for d,r in zip(np.split(b0,self.cuts),self.bias[:-1])]+[self.bias[-1]]
        a=np.ascontiguousarray(feat.transpose(1,2,3,0))
        pad=np.empty((a.shape[0]+2)*(a.shape[1]+2)*(a.shape[2]+2)*max(s[-1] for s in self.shapes),
                     dtype=np.float32)
        col=np.empty(448*max(s[1]**3*s[-1] for s in self.shapes),dtype=np.float32)

        def conv(i,x,ds=1,lc=1):
            d,h,w,ic=x.shape
            oc,ks,_,_,_=self.shapes[i]
            out=np.empty(((d+ds-1)//ds,(h+ds-1)//ds,(w+ds-1)//ds,oc),dtype=np.float32)
            if self.win is not None and self.win[i] is not None and ds==1 and min(d,h,w)>=16:
                if self.lib.wino3d(self.gemm,x.ctypes.data,self.win[i].ctypes.data,
                                  bc[i].ctypes.data,out.ctypes.data,d,h,w,ic,oc,lc)==0:
                    return out
            self.lib.conv3d(self.gemm,x.ctypes.data,self.w[i].ctypes.data,bc[i].ctypes.data,
                            out.ctypes.data,pad.ctypes.data,col.ctypes.data,d,h,w,ic,oc,ds,ks,lc)
            return out

        def up(x,skip):
            u=np.empty_like(skip)
            self.lib.up_add(x.ctypes.data,skip.ctypes.data,u.ctypes.data,*skip.shape)
            return u

        v=conv(0,a)
        h=v + .8*conv(1,v)
        d=conv(2,h,2)
        u=d+.8*conv(4,conv(3,d))
        d2=conv(5,u,2)
        v=d2+.8*conv(7,conv(6,d2))
        v=v+.65*conv(8,v)
        if self.context is not None:
            v = self.coarse_context(v)
        v=u+.8*conv(10,up(conv(9,v),u))
        v=h+.8*conv(13,conv(12,up(conv(11,v),h)))
        o=conv(14,v,lc=0)[...,0]+feat[0]
        return o if noclamp else np.maximum(o,0)

    def coarse_context(self, x):
        w,b,ow,ob,cs=self.context
        dims=x.shape[:3]
        nc=x.shape[3]
        coords=int(np.prod(dims))
        heads=cs.shape[0]
        m=w.shape[0]//(3*heads)
        if dims not in self.dist:
            zz=np.indices(dims,dtype=np.float32).reshape(3,-1)
            d2=(zz[:,None]-zz[:,:,None])**2
            self.dist[dims]=(np.exp(cs)@d2.reshape(3,-1)).reshape(heads,coords,coords)
        q=(x.reshape(-1,nc)@w.T+b).reshape(coords,heads,3,m)
        q,k,v=q.transpose(2,1,0,3)
        u=(q@k.transpose(0,2,1))*np.float32(m**-.5)-self.dist[dims]
        u-=u.max(axis=-1,keepdims=True)
        np.exp(u,out=u)
        z=(u@v)/np.maximum(u.sum(axis=-1,keepdims=True),1.e-12)
        zz=z.transpose(1,0,2).reshape(coords,heads*m)@ow.T+ob
        return x+.65*zz.reshape(x.shape)
