"""Auxiliary photon-domain inverse features for the convolutional prior."""
import numpy as np
from scipy import ndimage

from baseline import photon_table
from features_v2 import make_features_v2


def photon_bands(y, k, f, stat, scale, aux):
    op,inv,g,read,pilot,b,v,base,sharp,mid,lam,q=aux
    core=float(k.max())
    t,rows,lo,mult=photon_table(y,g,read)
    norm=np.maximum(op.norm,.03)
    sens=np.maximum(op.sensitivity,.03)
    z = np.maximum(.76*base+.24*pilot/norm,.00019)
    peak=max(.019,float(q[-2]))
    rel=np.sqrt(g*peak+read*read)/peak
    # Blur width and noise control the amount of inter-step diffusion.
    d=float(np.clip(.19+.65*core+.16*(rel-.55),.13,.54))
    sig=float(np.clip(.57+.23*core+.10*(rel-.58),.51,.78))
    gamma=float(np.clip(1.48-.61*core-.08*(rel-.75),1.07,1.56))
    early=None
    maxcol=t.shape[1]-1.001
    rms = np.sqrt(np.sum(k*k))
    support=np.maximum(op(pilot,True)/sens-q[1],0)
    wave=.0015+.009*np.exp(-support/(max(1e-6,np.sqrt(np.mean(v)))*1.42))
    for i in range(18):
        u=np.clip((np.log(np.maximum(op(z),1.e-7))-lo)*mult,0,maxcol)
        ix=u.astype(np.intp)
        val=t[rows,ix]
        val += (t[rows,ix+1]-val)*(u-ix).astype(np.float32)
        step=np.clip(op(val,True)/sens-wave,.008,2.8)
        z *= step**gamma
        z = (1.-d)*z+d*ndimage.gaussian_filter(z,sig,mode='reflect')
        if i==6:
            early=z.copy()
    residual=op(inv.w*(b-op(z)),True)/sens
    band=np.stack((early/scale,(z-early)/scale,(z-base)/scale,residual/scale)).astype(np.float32)
    return np.concatenate((f,np.clip(band,-7.,10.)),axis=0)


def make_features_pg(y,k,noise=None,return_aux=False):
    f,stat,scale,aux=make_features_v2(y,k,noise,True)
    out=photon_bands(y,k,f,stat,scale,aux)
    return (out,stat,scale,aux) if return_aux else (out,stat,scale)
