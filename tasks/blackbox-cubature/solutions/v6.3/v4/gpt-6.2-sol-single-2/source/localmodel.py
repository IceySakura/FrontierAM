"""Small dictionary of localized smooth basis functions with known means."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf


def atom(x, c, l, kind):
    s = (x-c)/l
    if kind==0:
        return np.exp(-.5*np.sum(s*s,axis=1))
    return np.prod(1/(1+s*s),axis=1)


def mean_atom(c,l,kind):
    if kind==0:
        z=(erf((1-c)/(np.sqrt(2)*l))+erf(c/(np.sqrt(2)*l)))*l*np.sqrt(np.pi/2)
    else:
        z=l*(np.arctan((1-c)/l)+np.arctan(c/l))
    return np.prod(z)


def pursue(x, y, base, imp, limit=3):
    n,d=x.shape
    if n<260:
        return []
    if n>1150:
        i=np.linspace(0,n-1,1150,dtype=int)
        x,y,base=x[i],y[i],base[i]
    n=len(y)
    centers=[]
    strength=np.maximum(.12,imp/(max(imp.max(),1e-20)))
    scale=strength**(-.37)
    for k in range(limit):
        A=np.column_stack([np.ones(n),base])
        q,r=np.linalg.qr(A,mode="reduced")
        good=abs(r.diagonal())>1e-8
        q=q[:,good]
        qt=q.T.copy()
        y0=y-q@(qt@y)
        energy=float(y0@y0)
        if energy<1e-16*n or np.max(abs(y0))<np.sqrt(energy/n)*2.15:
            break
        rank=np.argsort(-abs(y0))
        cc=[]
        for j in rank:
            if not cc or np.min(np.linalg.norm(x[cc]-x[j],axis=1))>.105:
                cc.append(j)
            if len(cc)>=15:
                break
        grid=[]
        pars=[]
        for j in cc:
            for l0 in (.057,.105,.177,.28):
                for kind in (0,1):
                    l=np.clip(l0*scale,.045,.69)
                    z=atom(x,x[j],l,kind)
                    if np.sum(z*z)**2 < 7*np.sum(z**4):
                        continue
                    grid.append(z)
                    pars.append((x[j],l,kind))
        if not grid:
            break
        G=np.column_stack(grid)
        R=G-q@(qt@G)
        norm=(R*R).sum(axis=0)+.000009*n
        cov=y0@R
        ss=cov**2/norm
        j=int(np.argmax(ss))
        if ss[j]<(.036 if k==0 else .048)*energy:
            break
        c0,l0,kind=pars[j]
        st=np.r_[c0,np.log(l0)]
        low=np.r_[np.maximum(-.1,c0-.32),np.full(d,np.log(.043 if d<=3 else .055))]
        top=np.r_[np.minimum(1.1,c0+.32),np.full(d,np.log(2.2))]
        def fun(a):
            c=a[:d]
            l=np.exp(a[d:])
            s=(x-c)/l
            t=s*s
            if kind==0:
                F=np.exp(-.5*t.sum(axis=1))
                u=np.column_stack([s/l,t])
            else:
                z=1/(1+t)
                F=np.prod(z,axis=1)
                u=2*np.column_stack([s/l*z,t*z])
            R=F-q@(qt@F)
            h=R@R+.000009*n
            r=y0@R
            beta=r/h
            err=y0-beta*R
            df=-2*beta*((err*F)@u)/energy
            return 1-r*r/(h*energy),df
        opt=minimize(fun,st,jac=True,method="L-BFGS-B",bounds=list(zip(low,top)),
                     options={"maxiter":34 if k==0 else 24,"maxls":14,"gtol":1.5e-5,"ftol":2e-8})
        if not np.isfinite(opt.fun):
            break
        c,l=opt.x[:d],np.exp(opt.x[d:])
        A=atom(x,c,l,kind)
        if np.sum(A*A)**2 < 9*np.sum(A**4):
            break
        if np.min(l)<.045 and np.max(A)<.08:
            break
        centers.append((c,l,kind))
        base=np.column_stack([base,A])
    return centers
