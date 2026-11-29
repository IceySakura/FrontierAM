"""Crease localization and quadratic-hinge control variates."""

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, roots_hermitenorm

from numerics import eigbasis, fit_design, gradient_design, normal_pdf


def locate_kinks(session, rng, y, scan):
    d = session.d
    D,r,Y = scan
    t = np.broadcast_to(r,(len(D),len(r)))
    scale = max(np.quantile(y,.88)-np.quantile(y,.12), 1.e-10)
    prior = None
    for steps in range(5):
        n = len(D)
        sp = np.maximum(1.e-13,np.diff(t, axis=1))
        slopes = np.diff(Y,axis=1)/sp
        dd = np.diff(slopes,axis=1)
        # Select the locally steepest change of slope.
        k = 1+np.abs(dd/((sp[:,:-1]+sp[:,1:])**.20)).argmax(axis=1)
        jj = np.arange(n)
        low, high = t[jj,k-1], t[jj,k+1]
        strength = np.abs(dd[jj,k-1])
        if steps in (2,3,4):
            keep = (strength > .28*prior) & (strength > .023*scale)
            if keep.sum() < 7:
                return None
            D,low,high,strength = D[keep],low[keep],high[keep],strength[keep]
            n = len(D)
        prior = strength
        t = low[:,None]+(high-low)[:,None]*np.linspace(0.,1.,9)
        Y = session.query((D[:,None]*t[:,:,None]).reshape(-1,d)).reshape(n,-1)
    h = np.maximum(.0006, (high-low)/8.)
    mid = t[np.arange(n),1+np.abs(np.diff(Y,n=2,axis=1)).argmax(axis=1)]
    t = mid[:,None]+h[:,None]*np.array([-4.,-3.,-2.,2.,3.,4.])
    Y = session.query((D[:,None]*t[:,:,None]).reshape(-1,d)).reshape(n,6)
    L, R = Y[:,:3][:,::-1], Y[:,3:]
    a = (R-L) @ np.array([6.,-8.,3.])
    b = ((R+L) @ np.array([-3.5,6.,-2.5]))/h
    good = (np.abs(a) <= 1.45*h*np.abs(b)) & (np.abs(b) >= .065*scale)
    if good.sum() < 7:
        return None
    # Preserve several rays with weak but resolvable creases.  Keeping
    # only the largest jumps can make the recovered subspace rank-deficient.
    ll = np.flatnonzero(good)
    sign = np.sign(np.median(b[ll]))
    good &= b*sign > 0
    nh = min(32, max(10, 2900//(4*(d+1))))
    ll = np.flatnonzero(good)
    if len(ll) < 7:
        return None
    if len(ll) > nh:
        ll = rng.choice(ll, nh, replace=False)
    roots = mid[ll]-a[ll]/b[ll]
    h0 = np.clip(2.0*h[ll], .0018, .018)
    roots0 = roots[:,None]*D[ll]
    offs = h0[:,None]*D[ll]
    _, g = gradient_design(session,np.r_[roots0-2*offs, roots0-offs,
                                        roots0+offs, roots0+2*offs],h=3.e-5)
    g1,g2,g3,g4 = np.split(g,4)
    dg = 2*g3-g4-2*g2+g1
    along = (dg*D[ll]).sum(axis=1)
    keep = (np.abs(along-b[ll]) <= .14*np.abs(b[ll])+2.e-4*scale)
    if keep.sum() < 7:
        return None
    return roots0[keep], sign*dg[keep], sign


class QuadFeatures:
    def __init__(self, d, k, iso):
        self.d,self.k,self.iso = d,k,iso
        self.i, self.j = np.triu_indices(k)
        self.r = np.arange(len(self.i))+1+k
        self.size = 1+k+len(self.i)+int(iso)

    def tables(self, x):
        n = len(x)
        k,d = self.k,self.d
        s = x[:,:k]
        A = [np.ones((n,1)), s, s[:, self.i]*s[:, self.j]]
        J = np.zeros((n,d,self.size))
        z = np.arange(k)
        J[:,z,1+z] = 1.
        J[:,self.i,self.r] += s[:,self.j]
        J[:,self.j,self.r] += s[:,self.i]
        if self.iso:
            A.append((x[:,k:]**2).sum(axis=1)[:,None])
            J[:,k:,-1] = 2*x[:,k:]
        return np.column_stack(A), J

    def matrix(self, beta):
        A = np.zeros((self.d,self.d))
        a = np.r_[beta[1:1+self.k], np.zeros(self.d-self.k)]
        A[self.i,self.j] = beta[self.r]*np.where(self.i==self.j,1.,.5)
        A[self.j,self.i] = A[self.i,self.j]
        if self.iso:
            A[self.k:,self.k:] = beta[-1]*np.eye(self.d-self.k)
        return A,a,beta[0]


def fit_quadratic(X, G, basis):
    n,d = X.shape
    keep = n-min(7,max(3,n//4))
    gscale = max(np.mean((G[keep:]**2).sum(axis=1)), 1.e-17)
    eig,_ = eigbasis(G[:keep].T @ G[:keep])
    rank = max(1, (eig > 3.e-4*eig[0]).sum())
    x,g = X@basis, G@basis
    best = None
    for k in sorted(set([min(d,rank), min(d,max(3,min(14,keep-1))), d if d <= 20 else min(12,d)])):
        for iso in ((False, True) if k < d else (False,)):
            H = QuadFeatures(d,k,iso)
            A,J = H.tables(x)
            w = 1.8
            D = np.vstack((w*A[:keep],J[:keep].reshape(-1,H.size)))
            target = np.r_[np.zeros(keep), g[:keep].ravel()]
            for ridge in (.000003,.012):
                p = np.r_[1.e-10,np.full(k,ridge*keep*.08),np.full(H.size-k-1,ridge*keep)]
                beta = fit_design(D,target,p)
                dq = J[keep:]@beta-g[keep:]
                r = A[keep:]@beta
                err = ((dq*dq).sum(axis=1)+1.8*r*r).mean()/gscale
                if best is None or err < best[0]:
                    best = err,H,A,J,w,p
    err,H,A,J,w,p = best
    if err > .058:
        return None, float(err)
    beta = fit_design(np.vstack((A*w,J.reshape(-1,H.size))), np.r_[np.zeros(n),g.ravel()],p)
    M,a,c = H.matrix(beta)
    return (basis@M@basis.T,basis@a,c), float(err)


def positive_quadratic_mean(eigenvalues, line, c):
    """Integral of the positive part from the characteristic function."""
    raw = float(eigenvalues.sum()+c)
    var = float(2*eigenvalues@eigenvalues + line@line)
    scale = max((raw*raw+var)**.5, 1.e-14)
    a = eigenvalues/scale
    b = (line/scale)**2
    c0 = c/scale
    mu = raw/scale
    e2 = (raw*raw+var)/(scale*scale)
    signif = np.abs(a)[np.abs(a) > .002]
    signif = np.sort(signif)[::-1]
    if len(signif):
        q = np.arange(1,len(signif)+1)/2
        at = (-np.cumsum(np.log(2*signif))/2-np.log((q+1)*1.e-9))/(q+1)
        end = min(7000., max(80., float(np.exp(min(at.min(),9.)))))
    else:
        end = 380.
    def fun(t):
        if t < 1.e-7:
            return .5*e2
        z = 1.-2.j*t*a
        phase = -.5*np.log(z).sum()-.5*t*t*(b/z).sum()+1.j*c0*t
        return -np.real(np.expm1(phase))/(t*t)
    out = quad(fun, 0.,end,epsabs=1.5e-8,epsrel=1.5e-8,limit=420,full_output=True)
    if out[1] > 2.e-6:
        return None
    value = scale*(.5*mu+(out[0]+1/end)/np.pi)
    return max(0., value)


class HingeControl:
    def __init__(self,M,a,c,s):
        self.M,self.a,self.c,self.s = M,a,c,s
        e,V = eigbasis(M)
        self.axes = V
        self.eigenvalues = e
        self.mean = positive_quadratic_mean(e,a@V,c)
        if self.mean is not None:
            self.mean *= s

    def quad(self,x):
        return ((x@self.M)*x).sum(axis=1)+x@self.a+self.c

    def __call__(self,x):
        return self.s*np.maximum(self.quad(x),0.)

    def gradient(self,x):
        return self.s*(2*x@self.M+self.a)*(self.quad(x)>0)[:,None]


def graph_features(w,Knots,band,with_grad=False):
    n,k=w.shape
    i,j=np.triu_indices(k,1)
    D=w[:,None]-Knots[None]
    kernel=np.exp(-.5*np.sum(D*D,axis=2)/(band*band))
    hs=np.column_stack((np.ones(n),w,w*w-1.,w[:,i]*w[:,j],w*(w*w-3.),kernel))
    if not with_grad:
        return hs
    nidx=1+2*k+len(i)
    g=np.zeros((n,k,hs.shape[1]))
    v=np.arange(k)
    g[:,v,1+v]=1.
    g[:,v,1+k+v]=2*w
    g[:,i,1+2*k+np.arange(len(i))]=w[:,j]
    g[:,j,1+2*k+np.arange(len(i))]=w[:,i]
    g[:,v,nidx+v]=3*(w*w-1)
    g[:,:,nidx+k:]=np.transpose(-D*kernel[:,:,None]/(band*band),(0,2,1))
    return hs,g


class RidgeHinge:
    def __init__(self,axes,loc,beta,amp,band,sign,flip):
        self.axes,self.loc,self.beta,self.amp,self.band,self.sign,self.flip=(
            axes,loc,beta,amp,band,sign,flip)
        self.coeff=beta
        zz,wt=roots_hermitenorm(38)
        n=axes.shape[1]-1
        Z=np.stack(np.meshgrid(*([zz]*n),indexing='ij'),axis=-1).reshape(-1,n)
        W=np.prod(np.stack(np.meshgrid(*([wt/np.sqrt(2*np.pi)]*n),
                                      indexing='ij'),axis=-1),axis=-1).ravel()
        b,h=self.cut(Z)
        b=flip*b
        self.mean=float(sign*(W@(h*(normal_pdf(b)-b*ndtr(-b)))))

    def cut(self,w):
        P=graph_features(np.clip(w,-5.,5.),self.loc,self.band)
        b=np.clip(P@self.beta,-5.9,5.9)
        amp=np.maximum(.05*self.amp[0],P[:,:len(self.amp)]@self.amp)
        return b,np.minimum(3.5*self.amp[0],amp)

    def local(self,s):
        b,amp=self.cut(s[:,1:])
        return self.sign*amp*np.maximum(self.flip*(s[:,0]-b),0.)

    def __call__(self,x):
        return self.local(x@self.axes)

    def gradient(self,x):
        s=x@self.axes
        E=1.e-5*np.eye(s.shape[1])
        return np.column_stack([(self.local(s+w)-self.local(s-w))/2.e-5 for w in E])@self.axes.T


def curved_hinge(x,y,Q,G,sign,V):
    n,d=G.shape
    k=V.shape[1]
    _,R=eigbasis((G@V).T@(G@V))
    V=V@R
    s=Q@V
    g=G@V
    keep=np.abs(g[:,0]) >= .39*np.linalg.norm(g,axis=1)
    if keep.sum()<12 or keep.mean()<.62:
        return None
    w,t=s[keep,1:],s[keep,0]
    slope=-g[keep,1:]/g[keep,:1]
    amp=np.abs(g[keep,0])
    n=len(w)
    n0=n-max(4,n//4)
    best=None
    for band in (.72,1.25,2.15):
        M,J=graph_features(w,w[:n0],band,True)
        ww=0.75/(1.+.06*(w*w).sum(axis=1))
        penalty=np.full(M.shape[1],.065)
        penalty[:1+k]=np.r_[.003,np.full(k,.013)]
        P=np.r_[M[:n0],(J[:n0]*ww[:n0,None,None]).reshape(-1,M.shape[1])]
        z=np.r_[t[:n0],(slope[:n0]*ww[:n0,None]).ravel()]
        beta=fit_design(P,z,penalty)
        e=M[n0:]@beta-t[n0:]
        ed=J[n0:]@beta-slope[n0:]
        val=np.mean(e*e+.16*(ed*ed).sum(axis=1))
        if best is None or val < best[0]:
            best=val,band
    val,band=best
    if val>.09 or val>1.25*(np.var(t)+.12*np.mean(slope*slope)):
        return None
    P,J=graph_features(w,w,band,True)
    ww=0.75/(1.+.06*(w*w).sum(axis=1))
    A=np.r_[P,(J*ww[:,None,None]).reshape(-1,P.shape[1])]
    coef=fit_design(A,np.r_[t,(slope*ww[:,None]).ravel()],.046)
    m=1+2*(k-1)+int(k==3)
    strength=fit_design(P[:,:m],amp,np.r_[.01,np.full(m-1,1.23)])
    if strength[0]<=0.:
        return None
    X=x@V
    e=np.std(y)
    best=None
    for flip in (1.,-1.):
        model=RidgeHinge(V,w,coef,strength,band,sign,flip)
        err=np.std(y-model.local(X))
        if err<.76*e and (best is None or err<best[0]):
            best=err,model
    return best[1] if best is not None else None


def acquire_hinge(session,rng,x,y,scan):
    if session.remaining < 11500 or session.seconds_left < 22.:
        return None, None
    fit = locate_kinks(session,rng,y,scan)
    if fit is None:
        return None,None
    Q,G,sign = fit
    e, basis = eigbasis(G.T@G)
    rank = int((e > .001*e[0]).sum())
    subspace = basis[:,:rank] if rank in (2,3) and len(Q) >= rank+4 else None
    model, err = fit_quadratic(Q,G,basis)
    if model is None:
        model=curved_hinge(x,y,Q,G,sign,subspace) if subspace is not None else None
        return model, subspace
    M,a,c = model
    q = ((x@M)*x).sum(axis=1)+x@a+c
    sp = np.std(y-sign*np.maximum(q,0.))
    sn = np.std(y-sign*np.maximum(-q,0.))
    if min(sp,sn) > .69*np.std(y):
        return None,subspace
    if sn < sp:
        M,a,c=-M,-a,-c
    model = HingeControl(M,a,c,sign)
    if model.mean is None or not np.isfinite(model.mean):
        return None,subspace
    return model,subspace
