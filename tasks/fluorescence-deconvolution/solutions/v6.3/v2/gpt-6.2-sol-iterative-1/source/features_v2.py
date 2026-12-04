"""Evidence maps and bounded inverse corrections for the richer prior."""
import numpy as np
from scipy import ndimage, fft

from features import make_features, poisson_features


def make_features_v2(y,k,noise=None,return_aux=False):
    f,c,scale,aux=make_features(y,k,noise=noise,return_aux=True)
    op,inv,g,s,pilot,b,v,base,sharp,mid,lam,q=aux
    mu=np.maximum(op(base),0)
    b2,v2=poisson_features(y,mu,g,s)
    r=op(inv.w*(b2-mu),True)
    cf=op(inv.w,True)
    safe=np.maximum(cf,.045)
    power=inv.sw*inv.h2
    F=inv.op.freq
    filt=1./(power+inv.ds*lam*.73+.0045)
    zz=fft.irfftn(fft.rfftn(r,s=op.shape)*filt,s=op.shape)[op.crop]
    dev=ndimage.gaussian_filter(np.maximum(base,0),2.05,mode="reflect")
    # Coherent evidence for a compact bright feature above the broad local context.
    bg=(1.-.20)*ndimage.minimum_filter(dev,size=5)+.20*dev
    bg=ndimage.gaussian_filter(bg,.83)
    bge=op(inv.w*op(bg),True)
    t=inv.target-bge
    I=np.sqrt(np.maximum(.004,cf))*np.sqrt(np.maximum(.000025,np.quantile(v,.58)))
    sm0=ndimage.gaussian_filter(t,.75,mode="constant")/I
    sm1=ndimage.gaussian_filter(t,1.62,mode="constant")/I
    e=np.stack((zz/scale,r/(safe*scale),(b2-b)/scale, bg/scale, sm0*4, sm1*4)).astype(np.float32)
    e=np.clip(e,-7.,7.)
    # Marginal MTF in axial and lateral directions; squared response is even.
    n=op.shape[0]
    def logt(i,j,l):
        return np.log(max(.007,float(abs(F[i,j,l]))))
    st=np.asarray([logt(n//8,0,0),logt(0,n//8,0),logt(0,0,n//8),
                   logt(n//4,0,0),logt(0,n//4,0),logt(0,0,n//4),
                   np.log(np.sqrt(np.sum(k*k))/.14)],np.float32)
    ff=np.concatenate((f,e),axis=0)
    cc=np.r_[c,st]
    if return_aux:
        return ff,cc,scale,aux
    return ff,cc,scale
