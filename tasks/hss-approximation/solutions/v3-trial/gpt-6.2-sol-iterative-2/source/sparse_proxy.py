"""Row-sparse candidates from the same training sketches."""

import time
import numpy as np


def greedy_support(x, y, max_size, deadline, symmetric):
    n,s = x.shape
    norm = np.linalg.norm(x,axis=1)
    xx = (x / np.maximum(norm[:,None],1.e-200)).astype(np.float32)
    xt = np.ascontiguousarray(xx.T)
    i = np.arange(n)
    penalty = (1 + (np.abs(i[:,None] - i)/max(1,s))**.25)*.5
    penalty = np.asarray(1./penalty,dtype=np.float32)
    penalty[i,i] = 1.
    used = np.empty((n,max_size),dtype=np.intp)
    q = np.empty((n,max_size,s))
    r = y.copy()
    step = 0
    while step < max_size:
        if step and time.monotonic() > deadline:
            break
        if step < 3:
            js = np.clip(i + (0,-1,1)[step],0,n-1)
            if step == 1:
                js[0] = 1
            if step == 2:
                js[0],js[-1] = 2,n-3
        else:
            g = r.astype(np.float32)@xt
            np.abs(g,out=g)
            g *= penalty
            g[i[:,None],used[:,:step]] = -1.
            js = np.argmax(g,axis=1)
        w = x[js].copy()
        if step:
            sub = q[:,:step]
            for _ in range(2):
                v = (sub @ w[:,:,None]).transpose(0,2,1)
                w -= (v @ sub)[:,0]
        dn = np.linalg.norm(w,axis=1)
        good = dn > 1.e-11 * max(1.,np.sqrt(s))
        w[good] /= dn[good,None]
        w[~good] = 0.
        r -= np.sum(r*w,axis=1)[:,None]*w
        q[:,step], used[:,step] = w,js
        step += 1
    out = np.zeros((n,n))
    m = np.zeros((n,n),dtype=bool)
    m[i[:,None],used[:,:step]] = True
    if symmetric:
        m |= m.T
    for j in range(n):
        jj = np.flatnonzero(m[j])
        if len(jj)==0:
            continue
        if len(jj)>s*.85:
            jj = np.unique(used[j,:step])
        out[j,jj] = np.linalg.lstsq(x[jj].T,y[j],rcond=1.e-11)[0]
    if symmetric:
        out = .5*(out+out.T)
    return out
