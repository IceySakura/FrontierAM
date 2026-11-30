"""A validation-gated control for a kink on a quadratic level set."""
import math
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import minimize
from scipy.special import expit, ndtr


def hinge_features(t, rank):
    ii,jj = np.triu_indices(rank,1)
    return np.column_stack((np.ones(len(t)), t, (t*t-1.)/math.sqrt(2.), t[:,ii]*t[:,jj]))


def positive_quadratic_mean(q, d, rank):
    """Standard Gaussian expectation of max(q(Z),0) for a quadratic q."""
    lin = q[1:d+1]
    A = np.diag(q[d+1:2*d+1]/math.sqrt(2.))
    i,j = np.triu_indices(rank,1)
    A[i,j] = A[j,i] = q[2*d+1:]*.5
    diag, U = np.linalg.eigh(A)
    b2 = (lin @ U)**2
    sd = math.sqrt(float(2.*(diag @ diag)+b2.sum()))
    m = float(q[0])
    if sd <= 1e-10*max(1.,abs(m)):
        return max(m,0.)
    if np.linalg.norm(diag) < 1e-8*sd:
        return float(m*ndtr(m/sd)+sd*math.exp(-.5*(m/sd)**2)/math.sqrt(2.*math.pi))
    if m > 22.*sd:
        return m
    if m < -22.*sd:
        return 0.
    sc = max(sd,abs(m))
    diag = diag/sc
    b2 = b2/(sc*sc)
    m0 = m/sc
    c = m0-np.sum(diag)
    def logcf(t):
        a = -2j*t*diag
        return 1j*t*c-.5*np.log1p(a).sum()-.5*t*t*np.sum(b2/(1.+a))
    def fun(t):
        return -float(np.expm1(logcf(t)).real)/(t*t)
    upper = 32.
    while upper < 32768. and float(np.exp(logcf(upper).real))/upper > 2e-8:
        upper *= 2.
    total = 0.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',IntegrationWarning)
        a,b = 0.,2.
        while a < upper:
            total += quad(fun,a,b,epsabs=2e-9,epsrel=1e-7,limit=130)[0]
            a,b = b,min(upper,b*4.)
    return max(0.,sc*(.5*m0+(total+1./upper)/math.pi))


def gaussian_bump_mean(q,d,k):
    a = np.diag(q[1+d:1+2*d]/np.sqrt(2.))
    i,j = np.triu_indices(k,1)
    a[i,j] = a[j,i] = .5*q[1+2*d:]
    w,u = np.linalg.eigh(a)
    b = (q[1:1+d] @ u)**2
    c = q[0]-np.trace(a)
    def fun(t):
        w0 = -2j*t*w
        cf = 1j*t*c-.5*np.log1p(w0).sum()-.5*t*t*np.sum(b/(1.+w0))
        return np.exp(cf-.5*t*t).real
    return float(np.clip(np.sqrt(2./np.pi)*quad(fun,0.,9.,epsabs=4e-10,limit=350)[0],0.,1.))


def _solve(F, y, lam):
    A = F.T @ F
    A.flat[::len(A)+1] += lam
    return np.linalg.solve(A,F.T @ y)


def feature_derivatives(t, rank, high=False):
    n,d = t.shape
    k,l = np.triu_indices(rank,1)
    p = min(d,5) if high else 0
    X = np.zeros((n,d,1+2*d+len(k)+2*p))
    i = np.arange(d)
    X[:,i,1+i] = 1.
    X[:,i,1+d+i] = np.sqrt(2.)*t
    pos = 1+2*d+np.arange(len(k))
    X[:,k,pos] = t[:,l]
    X[:,l,pos] = t[:,k]
    if p:
        j = np.arange(p)
        off = 1+2*d+len(k)
        X[:,j,off+j] = 3.*(t[:,:p]**2-1.)/np.sqrt(6.)
        X[:,j,off+p+j] = (4.*t[:,:p]**3-12.*t[:,:p])/np.sqrt(24.)
    return X


def fit_hinge(t, B, y, nt, best, pinit, grads=None):
    """Validate one or two quadratic hinges against the smooth controls."""
    n,d = t.shape
    scale = max(float(np.std(y)), 1e-13)
    y0 = float(np.median(y[:nt]))
    h = (y-y0)/scale
    m = B.shape[1]
    p = pinit/scale
    p[0] -= y0/scale
    b0 = B @ p
    if np.std(h[nt:]-b0[nt:]) < .015:
        return None
    kappa = .023
    regb = np.full(m,1.9)
    regb[0]=.012
    win = primary = None
    ep = math.inf
    init = []
    for sgn in (1.,-1.):
        e = sgn*(h-b0)
        # Fit the baseline conservatively, before trying to explain the upper residuals.
        base = p.copy()
        for _ in range(2):
            lim = np.quantile(e[:nt],.61)
            mask = e[:nt]<=lim
            base = _solve(B[:nt][mask],h[:nt][mask],10.*regb)
            e = sgn*(h-B @ base)
        ispos = e[:nt]>.09
        if not .08 < ispos.mean() < .94:
            continue
        targ = np.where(ispos,e[:nt],np.minimum(e[:nt]-.12,-.14))
        init.append((sgn,base,targ))
    modes = [(min(d,10),False)]
    if grads is not None and len(grads)>=8:
        modes.append((d if d<=24 else min(d,15),True))
    def configure(k, useg):
        X = hinge_features(t,k)
        regq = np.full(X.shape[1],1.25)
        regq[0] = .018
        if useg:
            ng = len(grads)
            gradscale = grads/scale
            wt = 6.*np.minimum(1., 6./np.maximum(np.linalg.norm(gradscale,axis=1),1e-20))
            db = feature_derivatives(t[:ng],min(8,d),True).reshape(ng*d,-1)
            dq = feature_derivatives(t[:ng],k).reshape(ng*d,-1)
        def fit(n0, signs, pstart, maxit):
            M,A,v = B[:n0],X[:n0],h[:n0]
            signs = np.asarray(signs)
            reg = np.r_[regb,np.tile(regq,len(signs))]
            def loss(a):
                ba,qa = a[:m],a[m:].reshape(len(signs),-1)
                u = A @ qa.T
                r = M @ ba+kappa*(np.logaddexp(0.,u/kappa) @ signs)-v
                sigm = expit(u/kappa)
                gb,gq = M.T @ r,(sigm*(r[:,None]*signs)).T @ A
                cost = r@r + np.dot(reg*a,a)
                if useg:
                    gx = (dq @ qa.T).reshape(ng,d,-1)
                    sg = sigm[:ng]
                    gg = (db @ ba).reshape(ng,d) + np.sum((sg*signs)[:,None,:]*gx,axis=2)-gradscale
                    ggw = gg*wt[:,None]
                    cost += np.sum(gg*ggw)
                    gb += db.T @ ggw.ravel()
                    gq += ((ggw[:,:,None]*sg[:,None,:]).reshape(ng*d,-1).T @ dq+
                           ((sg*(1.-sg)/kappa)*np.sum(ggw[:,:,None]*gx,axis=1)).T @ A[:ng])*signs[:,None]
                return .5*cost, np.r_[gb,gq.ravel()]+reg*a
            return minimize(loss,pstart,jac=True,method="L-BFGS-B",
                            options={"maxiter":maxit,"ftol":3e-8,"maxls":18}).x
        return X,regq,fit
    for k,useg in modes:
        X,regq,fit = configure(k,useg)
        for sgn, base, targ in init:
            q0 = _solve(X[:nt],targ,2.*regq)
            x = fit(nt,(sgn,),np.r_[base,q0],83)
            pred = B[nt:] @ x[:m]+sgn*np.maximum(0.,X[nt:] @ x[m:])
            g = (pred-h[nt:])*scale
            err = (g@g)/len(g)
            if err < ep:
                ep = err
                primary = sgn,k,x,fit,X,regq
            if err < best*.89:
                win = (sgn,),k,x,fit
                best = err
    if primary is not None and .00045*scale*scale < ep < 1.27*best:
        sgn,k,x,fit,X,regq = primary
        # Initialize a second surface from the unexplained first-surface residual.
        residual = h - B @ x[:m] - sgn*np.maximum(0.,X @ x[m:])
        for s2 in (1.,-1.):
            target = s2*residual[:nt]
            target -= np.quantile(target,.31)
            q2 = _solve(X[:nt],target-.10*np.std(residual[:nt]),4.*regq)
            signs = (sgn,s2)
            opt = fit(nt,signs,np.r_[x,q2],104)
            pred = B[nt:] @ opt[:m]+np.maximum(0.,X[nt:] @ opt[m:].reshape(2,-1).T) @ signs
            e = scale*scale*np.mean((pred-h[nt:])**2)
            if e < best*.86:
                win = signs,k,opt,fit
                best = e
    if win is None:
        return None
    signs,k,x,fit = win
    x = fit(n,signs,x,96)
    bc = x[:m]*scale
    bc[0] += y0
    qc = x[m:].reshape(len(signs),-1)*scale
    v = sum(s*positive_quadratic_mean(q,d,k) for s,q in zip(signs,qc))
    if not np.isfinite(v) or abs(bc[0]+v-y0) > 5.*scale:
        return None
    return bc, (np.asarray(signs),k,qc), v


def fit_bump(t, B, y, nt, best, pinit):
    d = t.shape[1]
    scale = max(float(np.std(y)),1e-14)
    y0 = float(np.median(y[:nt]))
    h = (y-y0)/scale
    p = pinit/scale
    p[0] -= y0/scale
    m = B.shape[1]
    regb = np.full(m,2.6)
    regb[0] = .006
    res = h-B @ p
    if np.quantile(res[:nt],.96)-np.quantile(res[:nt],.5)<.27:
        return None
    win = None
    for sgn in (1.,-1.):
        if np.quantile(sgn*res[:nt],.98) < 1.25*np.std(res[:nt]):
            continue
        base = p.copy()
        for _ in range(2):
            e = sgn*(h[:nt]-B[:nt] @ base)
            keep = e <= np.quantile(e,.68)
            base = _solve(B[:nt][keep],h[:nt][keep],2*regb)
        e = sgn*(h[:nt]-B[:nt] @ base)
        hi = np.quantile(e,.995)
        if hi < .65 or np.count_nonzero(e > .34*hi) < 30:
            continue
        k = min(5,d)
        X = hinge_features(t,k)
        Z = t[:nt,:k]
        ww = np.maximum(e-.20*hi,0.)**2
        ww /= ww.sum()
        b = ww @ Z
        cov = (Z-b).T @ ((Z-b)*ww[:,None])
        sv,u = np.linalg.eigh(cov)
        regq = np.full(X.shape[1],1.7)
        regq[:1+d] = .12
        def fit(N,start,nit):
            F, S, v = B[:N],X[:N],h[:N]
            def loss(x):
                beta,mult,q = x[:m],x[m],x[m+1:]
                sh = S @ q
                v0 = np.exp(-.5*sh*sh)
                r = F @ beta+sgn*mult*v0-v
                return .5*(r@r + np.dot(beta*regb,beta)+np.dot(q*regq,q)+.05*mult*mult), np.r_[
                    F.T @ r + regb*beta,
                    sgn*(r@v0)+.05*mult,
                    -(sgn*mult)*(S.T @ (r*v0*sh))+regq*q]
            return minimize(loss,start,jac=True,method="L-BFGS-B",
                            options={"maxiter":nit,"maxls":18,"ftol":8e-8}).x
        for v0 in (u[:,0],u[:,1]):
            for w in (max(.24,np.sqrt(max(.0,sv[0]))),.69):
                w0 = np.zeros(X.shape[1])
                w0[0] = -(v0 @ b)/w
                w0[1:1+k] = v0/w
                opt = fit(nt,np.r_[base,hi,w0],80)
                pred = B[nt:] @ opt[:m] + sgn*opt[m] * np.exp(-.5*(X[nt:] @ opt[m+1:])**2)
                r = (pred-h[nt:])*scale
                err = (r @ r)/len(r)
                if err < best*.88:
                    best = err
                    win = sgn,k,opt,fit
    if win is None:
        return None
    sgn,k,opt,fit = win
    opt = fit(len(y),opt,100)
    bc = opt[:m]*scale
    bc[0] += y0
    mult = sgn*opt[m]*scale
    q = opt[m+1:]
    v = bc[0]+mult*gaussian_bump_mean(q,d,k)
    return bc,k,mult,q,float(v)


def refine_hinges(t, B, y, nt, bc, signs, k, qc, best):
    """Refine an already validated surface model on an independent QMC block."""
    n,d = t.shape
    k0 = k
    k = min(d,32 if d<=32 else 23)
    k = max(k,k0)
    i0,j0 = np.triu_indices(k0,1)
    i1,j1 = np.triu_indices(k,1)
    scale = max(float(np.std(y)),1e-13)
    med = float(np.median(y))
    y = (y-med)/scale
    Q = np.zeros((len(qc),1+2*d+len(i1)))
    Q[:,:1+2*d] = qc[:,:1+2*d]/scale
    a = np.zeros((len(qc),k,k))
    a[:,i0,j0] = qc[:,1+2*d:]/scale
    Q[:,1+2*d:] = a[:,i1,j1]
    p = bc/scale
    p[0] -= med/scale
    m = len(p)
    start = np.r_[p,Q.ravel()]
    X = hinge_features(t,k)
    # Keep poorly identified coefficients near the independent pilot fit.
    reg = np.r_[np.full(m,4.),np.tile(np.r_[np.full(1+2*d,2.),np.full(len(i1),8.)],len(Q))]
    reg[0] = .01
    eps = .012
    def fit(size,x0,steps):
        P,Z,v = B[:size],X[:size],y[:size]
        def fun(z):
            qa = z[m:].reshape(len(signs),-1)
            u = Z @ qa.T
            err = P @ z[:m] + (eps*np.logaddexp(0.,u/eps)) @ signs - v
            pdiff = z-start
            w = expit(u/eps)*(err[:,None]*signs)
            jac = np.r_[P.T @ err,(w.T @ Z).ravel()] + reg*pdiff
            return .5*(err @ err+np.dot(reg*pdiff,pdiff)),jac
        return minimize(fun,x0,method="L-BFGS-B",jac=True,
                        options={"maxiter":steps,"maxls":14,"ftol":6e-8}).x
    x = fit(nt,start,58)
    p1 = B[nt:] @ x[:m]+np.maximum(0.,X[nt:] @ x[m:].reshape(len(signs),-1).T) @ signs
    if scale*scale*np.mean((p1-y[nt:])**2) > best*.93:
        return None
    x = fit(n,x,58)
    p = x[:m]*scale
    p[0] += med
    q = x[m:].reshape(len(signs),-1)*scale
    mu = p[0]+sum(s*positive_quadratic_mean(b,d,k) for s,b in zip(signs,q))
    if not np.isfinite(mu):
        return None
    return p,k,q,float(mu)
