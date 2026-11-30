"""Small Gaussian Hermite tail controls with identically zero mean."""

from itertools import combinations_with_replacement

import numpy as np

from common import ridge


class HigherHermite:
    def __init__(self,x,y,W,size=7):
        d = x.shape[1]
        self.W = W[:,:min(size,d)]
        self.k = self.W.shape[1]
        self.tags = np.array([np.bincount(v,minlength=self.k)
                              for i in (3,4) for v in combinations_with_replacement(range(self.k),i)
                              if i==3 or len(set(v))<=2])
        self.coef = np.zeros(len(self.tags))
        self.keep = False
        if len(y)<280:
            return
        idx = np.arange(len(y))
        fit = (idx%5)!=0
        good = np.abs(y-np.median(y)) < max(.03,5.*np.median(abs(y-np.median(y))))
        if np.sum(fit&good)<180 or np.sum((~fit)&good)<45:
            return
        a=self.features(x)
        jj=(~fit)&good
        ok=fit&good
        center=float(np.mean(y[ok]))
        lam=.020+.028*(self.tags.sum(axis=1)-3)
        c = ridge(a[ok],y[ok]-center,lam)
        r=y[jj]-center
        if np.mean((r-a[jj]@c)**2)<.91*np.mean(r*r):
            self.keep=True
            self.coef=ridge(a[good],y[good]-center,lam)

    def features(self,x):
        u=x@self.W
        v=u*u
        p=np.stack((np.ones_like(u),u,(v-1)*.7071067811865475,
                    u*(v-3)/np.sqrt(6),((v-6)*v+3)/np.sqrt(24)),axis=2)
        a = p[:,0,self.tags[:,0]].copy()
        for j in range(1,self.k):
            a *= p[:,j,self.tags[:,j]]
        return a

    def __call__(self,x):
        if not self.keep:
            return 0.
        out=np.empty(len(x))
        for j in range(0,len(x),2048):
            i=min(len(x),j+2048)
            out[j:i]=self.features(x[j:i])@self.coef
        return out
