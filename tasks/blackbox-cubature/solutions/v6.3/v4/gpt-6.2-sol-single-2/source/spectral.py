"""Sparse, nonperiodic-box Fourier regression with learned wavevectors."""

import numpy as np
from scipy.optimize import minimize


def pair(x, w):
    t=x@w
    return np.column_stack([np.cos(t),np.sin(t)])


def expectation(ws):
    mm=np.prod(np.sinc(ws/(2*np.pi)),axis=1)
    return np.column_stack([mm,np.zeros(len(ws))]).ravel()


def refine(x, y, basis, freq, maxiter=30):
    Q,R=np.linalg.qr(np.column_stack([np.ones(len(x)),basis]))
    keep=abs(R.diagonal())>1e-7
    Q=Q[:,keep]
    QT=Q.T.copy()
    yr=y-Q@(QT@y)
    scale=max(1e-20, yr@yr)
    def cost(w):
        a=pair(x,w)
        ant=a-Q@(QT@a)
        H=ant.T@ant+np.eye(2)*(.0001*len(x))
        coef=np.linalg.solve(H,ant.T@yr)
        res=yr-ant@coef
        loss=(res@res+.0001*len(x)*(coef@coef))/scale
        deriv=(-2/scale)*(x.T@(res*(coef[1]*a[:,0]-coef[0]*a[:,1])))
        return loss,deriv
    rng=min(23.,max(4.5,np.linalg.norm(freq)*.39))
    box=np.column_stack([np.maximum(-115.,freq-rng),np.minimum(115.,freq+rng)])
    fit=minimize(cost,freq,jac=True,method='L-BFGS-B',bounds=box,
                 options={'maxiter':maxiter,'gtol':1.5e-5,'ftol':2e-8,'maxls':15})
    return fit.x if np.isfinite(fit.fun) else freq


def find_waves(x, y, base, seeds, limit=6):
    if len(y)<240:
        return np.empty((0,x.shape[1]))
    if len(y)>1050:
        i=np.linspace(0,len(y)-1,1050,dtype=int)
        x, y, base=x[i],y[i],base[i]
    x=x-.5
    d=x.shape[1]
    # Test many frequencies only against residuals orthogonal to the background.
    seeds=np.vstack([np.eye(d),seeds[:58]])
    freqs=np.array([7.,9.6,12.5,16.,20.,24.5,30.,36.,43.,51.,60.,70.,83.])
    cand=(seeds[:,None,:]*freqs[None,:,None]).reshape(-1,d)
    Ang=x@cand.T
    C,S=np.cos(Ang),np.sin(Ang)
    C-=C.mean(axis=0)
    S-=S.mean(axis=0)
    v1=(C*C).sum(axis=0)
    v2=(S*S).sum(axis=0)
    v3=(C*S).sum(axis=0)
    vdet=np.maximum(v1*v2-v3*v3,1e-10)
    keys=[]
    allowed=np.ones(len(cand),bool)
    b0=base.copy()
    for j in range(limit):
        B=np.column_stack([np.ones(len(y)),base])
        reg=.00017*len(y)
        cc=np.linalg.solve(B.T@B+np.eye(B.shape[1])*reg,B.T@y)
        r=y-B@cc
        if (r@r)<len(y)*1e-9:
            break
        c=r@C
        s=r@S
        score=(c*c*v2+s*s*v1-2*c*s*v3)/vdet
        score[~allowed]=0
        k=int(np.argmax(score))
        if score[k] < (.021 if j==0 else .028)*(r@r):
            break
        w=refine(x,y,base,cand[k],maxiter=(38 if j<2 else 24))
        keys.append(w)
        base=np.column_stack([base,pair(x,w)])
        allowed &= np.minimum(np.linalg.norm(cand-w,axis=1),np.linalg.norm(cand+w,axis=1))>3.8
        allowed[k]=False
    for j in range(min(3,len(keys))):
        keep=[w for i,w in enumerate(keys) if i!=j]
        if keep:
            fit=np.column_stack([b0,*(pair(x,w) for w in keep)])
            keys[j]=refine(x,y,fit,keys[j],maxiter=24)
    return np.asarray(keys).reshape(-1,d)
