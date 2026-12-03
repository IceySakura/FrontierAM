"""Fit smooth far interactions in fixed local polynomial coordinates."""
from __future__ import annotations

import numpy as np


def polycoarse(x, f, t, g, n, k, depth, sym, deadline):
    from solve import (
        tr, local_regress, sketch_tree, TreeDesign, dense, dense_compress,
    )

    b = 4*k
    r = 2*k
    m = n//b
    grid = np.linspace(-1.0,1.0,b)
    basis = np.linalg.qr(np.polynomial.legendre.legvander(grid,r-1), mode="reduced")[0]
    p = basis @ basis.T
    xb, fb = x.reshape(m,b,-1), f.reshape(m,b,-1)
    tb, gb = t.reshape(m,b,-1), g.reshape(m,b,-1)
    df = local_regress(xb,fb)[0]
    dg = tr(df) if sym else tr(local_regress(tb,gb)[0])
    diff = dg-df
    d = 0.5*(df+dg) + 0.5*(p@diff-diff@p)
    d -= p@d@p
    if sym:
        d = 0.5*(d+tr(d))
    xc=(basis.T@xb).reshape(m*r,-1)
    tc=xc if sym else (basis.T@tb).reshape(m*r,-1)
    fc=(basis.T@(fb-d@xb)).reshape(m*r,-1)
    gc=fc if sym else (basis.T@(gb-tr(d)@tb)).reshape(m*r,-1)
    qk = min(2*k, max(k, (min(xc.shape[1], tc.shape[1])-1)//3))
    u,v,c = sketch_tree(xc,fc,tc,gc,depth-1,qk,sym)
    c = TreeDesign(u,v,xc,tc,sym).fit(fc,gc,c,48,0.10,deadline)
    z = dense(u,v,c).reshape(m,r,m,r).transpose(0,2,1,3)
    a = (basis@z@basis.T).transpose(0,2,1,3).reshape(n,n)
    ind=np.arange(m)
    a.reshape(m,b,m,b)[ind,:,ind,:]+=d
    u,v,c = dense_compress(a,depth,k,sym)
    c = TreeDesign(u,v,x,t,sym).fit(f,g,c,48,0.5,deadline)
    return u,v,c
