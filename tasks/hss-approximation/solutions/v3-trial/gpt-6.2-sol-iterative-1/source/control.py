"""Residual-corrected basis estimates using an existing HSS fit."""
from __future__ import annotations

import numpy as np


def tr(a):
    return a.swapaxes(-1,-2)


def control_tree(a, x, f, t, g, depth, k, sym, gain):
    from solve import local_regress, compress

    u,v,c = [None]*depth,[None]*depth,[None]*(depth+1)
    f=f-a@x
    g=f if sym else g-a.T@t
    for lev in reversed(range(depth)):
        m=1 << (lev+1)
        b=a.shape[0]//m
        idx=np.arange(m)
        a4=a.reshape(m,b,m,b)
        diag=a4[idx,:,idx,:].copy()
        a4[idx,:,idx,:]=0.0
        xb,fb=x.reshape(m,b,-1),f.reshape(m,b,-1)
        tb,gb=t.reshape(m,b,-1),g.reshape(m,b,-1)
        df,rf=local_regress(xb,fb)
        bf=local_regress(xb,(a@x).reshape(m,b,-1))[1]
        ao=a.reshape(m,b,-1)
        gram=ao@tr(ao)
        gram += (gain/max(1,x.shape[1]-b))*(rf@tr(rf)+rf@tr(bf)+bf@tr(rf))
        up=np.linalg.eigh(gram)[1][:,:,-k:]
        if sym:
            vp=up
            dr=tr(df)
        else:
            dr0,rg=local_regress(tb,gb)
            dr=tr(dr0)
            bg=local_regress(tb,(a.T@t).reshape(m,b,-1))[1]
            ao=a.T.reshape(m,b,-1)
            gram=ao@tr(ao)
            gram += (gain/max(1,t.shape[1]-b))*(rg@tr(rg)+rg@tr(bg)+bg@tr(rg))
            vp=np.linalg.eigh(gram)[1][:,:,-k:]
        u[lev],v[lev]=up,vp
        p,q=up@tr(up),vp@tr(vp)
        er=dr-df
        d=df+0.5*(er+p@er-er@q)
        if sym:
            d=0.5*(d+tr(d))
        diag+=d
        if lev==depth-1:
            c[-1]=diag
        else:
            c[lev+1]=np.stack((diag[:,:k,k:],diag[:,k:,:k]),axis=1).reshape(-1,k,k)
        f=compress((fb-d@xb).reshape(x.shape),up)
        g=f if sym else compress((gb-tr(d)@tb).reshape(t.shape),vp)
        x=compress(x,vp)
        t=x if sym else compress(t,up)
        a=((tr(up)[:,None]@a4.transpose(0,2,1,3))@vp[None,:]).transpose(0,2,1,3).reshape(m*k,m*k)
    df=local_regress(x,f)[0]
    dr=df.T if sym else local_regress(t,g)[0].T
    root=a+0.5*(df+dr)
    c[0]=np.stack((root[:k,k:],root[k:,:k]))
    return u,v,c


def control_refit(u,v,c,x,f,t,g,k,sym,deadline):
    from solve import dense, TreeDesign

    a=dense(u,v,c)
    u,v,c=control_tree(a,x,f,t,g,len(u),k,sym,0.8)
    c=TreeDesign(u,v,x,t,sym).fit(f,g,c,45,0.5,deadline)
    return u,v,c
