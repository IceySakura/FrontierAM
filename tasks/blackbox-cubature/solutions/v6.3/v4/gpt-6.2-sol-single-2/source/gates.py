"""Local measurements of the size of a jump on an axis-aligned interface."""

import numpy as np

from design import gauss, tensor
from regression import legendre_basis, poly_powers, solve_spd


class GateControl:
    def __init__(self,p,a,t,base,powers,beta):
        self.p,self.a,self.t,self.base=p,a,t,base
        self.powers,self.beta=powers,beta
        self.mean = base * (1-t if p.normal[a]>0 else t)

    def control(self,x):
        shape=x.shape[:-1]
        x=x.reshape(-1,x.shape[-1])
        ans=np.zeros(len(x))
        mask=self.p.cut(x)>0
        if mask.any():
            y=legendre_basis(np.delete(x[mask],self.a,axis=1),self.powers)@self.beta
            ans[mask]=self.base+y
        return ans.reshape(shape)


def axis_gate_models(q,planes,scale,limit):
    prepared=[]
    for p in planes:
        active=np.flatnonzero(p.normal!=0)
        if not p.jump or len(active)!=1 or p.variation<.008:
            continue
        a=int(active[0])
        t=.5+p.offset/p.normal[a]
        if not (1e-5<t<1-1e-5):
            continue
        if p.strength*p.variation < scale*.009:
            continue
        h=max(4e-8,p.precision*7)
        if h>8e-5:
            continue
        prepared.append((p.strength*min(p.variation,3.)*np.sqrt(t*(1-t)),p,a,t,h))
    prepared.sort(key=lambda z:-z[0])
    start=q.used
    results=[]
    for within,p,a,t,delta in prepared[:3]:
        budget=min(q.left,limit-q.used+start)
        if budget<76:
            break
        d=q.d-1
        dims=np.arange(q.d)!=a
        if d==2:
            n=min(9,int(np.sqrt(budget//2)))
            nodes,w=tensor([gauss(n)]*d)
        else:
            n=min(120,budget//2)
            nodes=q.sobol(n)[:,dims]
            w=np.full(n,1/n)
        x0=np.empty((len(nodes),q.d))
        x0[:,dims]=nodes
        x0[:,a]=t-delta
        x1=x0.copy()
        x1[:,a]=t+delta
        yl,yr=q(np.stack([x0,x1]))
        yy=(yr-yl)*np.sign(p.normal[a])-p.jump
        if np.max(abs(yy))>20*max(scale,abs(p.jump)):
            continue
        mu=w@yy
        degree=2*n-3 if d==2 else 5 if d<=4 else 4
        if d==2:
            pw=poly_powers(d,n-1,2,n-1)
            # Tensor Legendre projection remains well-conditioned at the Gauss nodes.
            mat=legendre_basis(nodes,pw)
            coeff=(w*(yy-mu))@mat
            dm=pw.sum(axis=1)
            coeff*=np.exp(-.018*np.maximum(dm-n+3,0)**3)
        else:
            pw=poly_powers(d,degree,2,degree)
            mat=legendre_basis(nodes,pw)
            tr=np.arange(len(yy))%5!=2
            x=mat[tr]; z=mat[~tr]
            yh=yy[tr]
            pen=np.exp(.65*(pw.sum(axis=1)-1)+.7*((pw>0).sum(axis=1)-1))
            avg=x.mean(axis=0)
            x=x-avg
            y0=np.mean(yh)
            h=x.T@x/len(yh)
            rhs=(yh-y0)@x/len(yh)
            err0=np.mean((yy[~tr]-y0)**2)
            best=(err0*1.005,None)
            for lam in (.004,.038,.22,1.2):
                beta=solve_spd(h,rhs,lam,pen)
                test=np.mean((yy[~tr]-y0-(z-avg)@beta)**2)
                if test<best[0]:
                    best=(test,lam)
            avg=mat.mean(axis=0)
            if best[1] is None:
                coeff=np.zeros(len(pw))
            else:
                mat=mat-avg
                coeff=solve_spd(mat.T@mat/len(yy),(yy-mu)@mat/len(yy),best[1],pen)
                mu -= avg@coeff
        results.append(GateControl(p,a,t,mu,pw,coeff))
    return results
