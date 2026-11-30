"""Low-dimensional smooth controls with exact Gaussian means."""
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from hinge import fit_bump, fit_hinge, hinge_features, refine_hinges
from payoff_control import choose_payoff
from phase_control import fit_phase_model


def _ridge(F, y, lam):
    A = F.T @ F
    A.flat[::len(A)+1] += lam
    return np.linalg.solve(A, F.T @ y)


def hermite(t):
    d = t.shape[1]
    k = min(8,d)
    j, l = np.triu_indices(k,1)
    u = t[:,:k]
    p = min(5,d)
    v = t[:,:p]
    return np.column_stack((np.ones(len(t)),t,(t*t-1.)/math.sqrt(2),u[:,j]*u[:,l],
                            v*(v*v-3.)/math.sqrt(6),
                            (v**4-6.*v*v+3.)/math.sqrt(24)))


def _mse(a, b):
    u = a-b
    return np.mean(u*u)


def _rbf(a,b):
    return np.exp(-.5*cdist(a,b,"sqeuclidean"))


def _kfit(a, y, reg):
    z = _rbf(a,a)
    z.flat[::len(z)+1] += reg
    return cho_solve(cho_factor(z,lower=True,check_finite=False),y,check_finite=False)


def angular_control(u, r, base, uv, rv):
    """Smooth the residual log radius on a low-dimensional sphere."""
    z = np.log(r/base(u))
    ref = np.mean(np.abs(rv-base(uv))**1.4)
    win = None
    for width in (.30,.52,.83,1.28):
        a,b = u/width,uv/width
        V = _rbf(b,a)
        for reg in (2e-5, .002, .040):
            c = _kfit(a,z,reg)
            p = base(uv)*np.exp(np.clip(V @ c,-2.,2.))
            e = np.mean(np.abs(p-rv)**1.4)
            if e < ref*.97:
                ref = e
                win = width,reg
    if win is None:
        return None
    width,reg = win
    uu, rr = np.vstack((u,uv)),np.r_[r,rv]
    # Use the same base across the holdout and final fit.
    c = _kfit(uu/width,np.log(rr/base(uu)),reg)
    def predict(v):
        p = base(v)
        for i in range(0,len(v),2048):
            p[i:i+2048] *= np.exp(np.clip(_rbf(v[i:i+2048]/width,uu/width) @ c,-2.,2.))
        return p
    provisional = _kfit(u/width,z,reg)
    predicted = base(uv)*np.exp(np.clip(_rbf(uv/width,u/width) @ provisional,-2.,2.))
    return predict, np.abs(predicted-rv)


def projected_control(t, values, k, rot, base, yval, zval):
    """Fit a correction on a structural projection; validate off that plane."""
    train = t[:, :k]
    valid = zval[:, :k]
    dy = values-base(t)
    dv = yval-base(zval)
    best = np.mean(dv*dv)
    wins = None
    shape = np.clip((max(rot[0],1e-16)/np.maximum(.025*rot[0]+1e-16,rot[:k]))**.21,1.,2.4)
    for l in (.25,.42,.69,1.17):
        width = shape*l
        u,v = train/width,valid/width
        K = _rbf(u,u)
        S = _rbf(v,u)
        for reg in (5e-5,.004,.065):
            G = K.copy()
            G.flat[::len(G)+1] += reg
            c = cho_solve(cho_factor(G,lower=True,check_finite=False),dy,check_finite=False)
            p = S @ c
            damp = np.clip((p @ dv)/(p @ p+1e-30),0.,1.25)
            e = np.mean((dv-damp*p)**2)
            if e < best*.91:
                best = e
                wins = u,width,damp*c
    if wins is None:
        return None
    u,width,c = wins
    gvar = width*width+1.
    mean = np.prod(width/np.sqrt(gvar))*np.exp(-.5*np.sum(train*train/gvar,axis=1)) @ c
    def evaluate(z):
        y = base(z)
        for i in range(0,len(y),2048):
            y[i:i+2048] += _rbf(z[i:i+2048,:k]/width,u) @ c
        return y
    for key in ("hinges","bump"):
        if hasattr(base,key):
            setattr(evaluate,key,getattr(base,key))
    return float(mean),evaluate


def _feature_corrector(t, residual, nt, k, active, rvalid, best):
    """Fit a kernel dictionary using all training rows, not only its centres."""
    if nt < 1600 or k > 4:
        return None
    ncent = min(384,nt//4)
    centers = t[(np.arange(ncent)*nt//ncent),:k]
    s = t[:,:k]
    if active is None:
        shape = np.ones(k)
    else:
        shape = np.clip((max(active[0],1e-16)/np.maximum(.023*active[0]+1e-16,active[:k]))**.19,1.,2.6)
    choose = None
    for w0 in (.27,.44,.74):
        w = shape*w0
        K = _rbf(s/w,centers/w)
        v = residual[:nt]
        G = K[:nt].T @ K[:nt]
        q = K[:nt].T @ v
        for lam in (.011,.16):
            H = G.copy()
            H.flat[::ncent+1] += lam
            b = cho_solve(cho_factor(H,lower=True,check_finite=False),q,check_finite=False)
            V = K[nt:] @ b
            damp = np.clip((V @ rvalid)/(V @ V+1e-21),0.,1.20)
            err = np.mean((rvalid-damp*V)**2)
            if err < .91*best:
                best = err
                choose = w,lam,float(damp)
    if choose is None:
        return None
    w,lam,damp = choose
    K = _rbf(s/w,centers/w)
    coef = _ridge(K,residual,lam)*damp
    v = 1.+w*w
    mu = (np.prod(w/np.sqrt(v))*np.exp(-.5*np.sum(centers*centers/v,axis=1))) @ coef
    def evaluate(z):
        ans = np.empty(len(z))
        for i in range(0,len(z),2048):
            ans[i:i+2048] = _rbf(z[i:i+2048,:k]/w,centers/w) @ coef
        return ans
    return float(mu),evaluate


def fit_control(t, y, active=None, allow_rbf=True, allow_hinge=True, grads=None):
    """Fit a Gaussian polynomial plus, if validated, a nonlinear ridge control."""
    phi = hermite(t)
    n, d = t.shape
    hold = min(128,n//3)
    nt = n-hold
    na = phi.shape[1]
    reg = np.ones(na)
    reg[0] = 1e-7
    reg[1:d+1] = .8
    reg[1+d:1+2*d] = 2.0
    reg[-2*min(5,d):] = 4.0
    best = math.inf
    for value in (1., 5., 18.):
        trial = _ridge(phi[:nt],y[:nt],value*reg)
        e = _mse(phi[nt:] @ trial,y[nt:])
        if e < best:
            best,pcoef,lam = e,trial,value
    py = phi @ pcoef
    resid = y-py
    choice = None
    if allow_rbf and nt >= 160 and float(np.std(resid)) > 1e-13:
        kvals = tuple(k for k in (1,2,3,4,6,8) if k <= d)
        for k in kvals:
            if active is None:
                shape = np.ones(k)
            else:
                cut = max(active[0]*.025,1e-12)
                shape = np.clip((max(active[0],cut)/np.maximum(cut,active[:k]))**.21,1.,2.1)
            for l in (.48,.88,1.48):
                width = shape*l
                x = t[:,:k]/width
                kernel = _rbf(x[:nt], x[:nt])
                evaluation = _rbf(x[nt:],x[:nt])
                for r in (.013,.14):
                    K = kernel.copy()
                    K.flat[::nt+1] += r
                    c = cho_solve(cho_factor(K,lower=True,check_finite=False),
                                  resid[:nt],check_finite=False)
                    f = evaluation @ c
                    damp = float(np.clip(np.dot(f,resid[nt:])/(np.dot(f,f)+1e-30),.0,1.))
                    e = _mse(damp*f,resid[nt:])
                    if e < best*.97:
                        choice = k, width, r, damp
                        best = e
    coef = _ridge(phi,y,lam*reg)
    if allow_hinge and nt >= 180:
        model = fit_hinge(t,phi,y,nt,best,pcoef,grads)
        if model is not None:
            bc, (s,k,qc), qm = model
            def predict(z):
                return hermite(z) @ bc + np.maximum(0.,hinge_features(z,k) @ qc.T) @ s
            predict.hinges = bc,s,k,qc
            return float(bc[0]+qm), predict
        bump = fit_bump(t,phi,y,nt,best,pcoef)
        if bump is not None:
            bc,k,mult,q,mean = bump
            def predict(z):
                return hermite(z) @ bc+mult*np.exp(-.5*(hinge_features(z,k) @ q)**2)
            predict.bump = bc,k,mult,q
            return mean,predict
    if not allow_hinge and np.min(y)==0. and np.max(y)>0.:
        pay = choose_payoff(t,y,nt,best,grads)
        if pay is not None:
            return pay
    if choice is None:
        return float(coef[0]), lambda z: hermite(z) @ coef
    k,width,r,damp = choice
    x = t[:,:k]/width
    c = damp*_kfit(x,y-phi @ coef,r)
    gvar = width*width+1.
    expected = np.prod(width/np.sqrt(gvar))*np.exp(-.5*np.sum(t[:,:k]**2/gvar,axis=1))
    def predict(z):
        p = hermite(z) @ coef
        for i in range(0,len(z),2048):
            p[i:i+2048] += _rbf(z[i:i+2048,:k]/width,x) @ c
        return p
    return float(coef[0]+expected @ c), predict


def cross_control(t, y, mean, control, active, can_refine, project_rank=0):
    """Learn a correction from a different scramble than the one being integrated."""
    n,d = t.shape
    if n < 1700:
        return mean,control
    if n > 4300:
        t,y = t[:4300],y[:4300]
        n = len(y)
    hold = min(n//5,384)
    nt = n-hold
    r = y-control(t)
    r0 = r.copy()
    best = np.mean(r[nt:]**2)
    energy = np.cumsum(np.maximum(active,0.))
    k0 = np.searchsorted(energy,.967*energy[-1])+1
    k0 = project_rank or max(3,k0)
    if can_refine and 2 <= k0 <= 4:
        trial = None
        if hasattr(control,"hinges"):
            bc,signs,k,qc = control.hinges
            trial = "hinge",bc,signs,k,qc,None
        elif hasattr(control,"bump"):
            bc,k,mult,q = control.bump
            trial = "bump",bc,[np.sign(mult)],k,[q],[abs(mult)]
        if trial is not None:
            val = fit_phase_model(t,hermite(t),y,nt,k0,trial,best,hermite)
            if val is not None:
                return val
    if can_refine and hasattr(control,"hinges"):
        bc,signs,k,qc = control.hinges
        fit = refine_hinges(t,hermite(t),y,nt,bc,signs,k,qc,best)
        if fit is not None:
            p,k,q,mu = fit
            return mu, lambda z: hermite(z) @ p+np.maximum(0.,hinge_features(z,k) @ q.T) @ signs
    if np.min(y)==0. and np.max(y)>0. and can_refine:
        p = choose_payoff(t,y,nt,best,None)
        if p is not None:
            return p
    # Additional Hermite correction, optionally paired with a small ridge kernel.
    A = hermite(t)
    coeff = _ridge(A[:nt],r[:nt],16.)
    coeff[0] = 0.
    err = np.mean((r[nt:] - A[nt:] @ coeff)**2)
    if err < best*.94:
        pc = _ridge(A,r,16.)
        pc[0] = 0.
        smooth = lambda z: control(z)+hermite(z) @ pc
        r0 = r-A @ pc
        best = err
    else:
        smooth = control
    # Only use nonlinear correction if the activity can be seen in a few axes.
    k = project_rank or (np.searchsorted(energy,.96*energy[-1])+1)
    if k > 6 or not can_refine or best < 1e-18:
        return mean,smooth
    k = max(2,k)
    train_n = min(nt,880)
    train = t[:train_n,:k]
    vv = t[nt:,:k]
    r0v = y[nt:]-smooth(t[nt:])
    compact = _feature_corrector(t,r0,nt,k,active,r0v,best)
    if compact is not None:
        dm, correction = compact
        return mean+dm, lambda z: smooth(z)+correction(z)
    choice = None
    for width in (.36,.62,1.05):
        w = np.full(k,width)
        u,v = train/w,vv/w
        K = _rbf(u,u)
        V = _rbf(v,u)
        for lam in (.018,.085):
            H = K.copy()
            H.flat[::train_n+1] += lam
            c = cho_solve(cho_factor(H,lower=True,check_finite=False),
                          r0[:train_n],check_finite=False)
            pred = V @ c
            damp = np.clip((pred @ r0v)/(pred@pred+1e-30),0.,1.2)
            err = np.mean((r0v-damp*pred)**2)
            if err < best*.88:
                choice = u,w,damp*c
                best = err
    if choice is None:
        return mean,smooth
    u,w,c = choice
    gvar = w*w+1.
    m = np.prod(w/np.sqrt(gvar))*np.exp(-.5*np.sum(train*train/gvar,axis=1)) @ c
    def evaluate(z):
        y = smooth(z)
        for i in range(0,len(z),2048):
            y[i:i+2048] += _rbf(z[i:i+2048,:k]/w,u) @ c
        return y
    return float(mean+m),evaluate
