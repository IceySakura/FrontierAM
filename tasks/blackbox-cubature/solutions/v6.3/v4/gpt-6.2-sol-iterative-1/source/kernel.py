"""Marginal-likelihood fitted, integrated ANOVA kernels."""

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import erf, gamma, roots_legendre


def validation_error(a, cross, y, yt, nugget):
    a.flat[::len(a)+1] += nugget
    l = cholesky(a,lower=True,check_finite=False)
    co,u = cho_solve((l,True),np.c_[y,np.ones(len(y))],check_finite=False).T
    c = co.sum()/u.sum()
    pred = c+cross@(co-c*u)
    return float(np.sqrt(np.mean((pred-yt)**2)))


def matern(r, nu):
    if nu == 0:
        return np.exp(-.5*r*r)
    ex = np.exp(-r)
    if nu == 5:
        return ex * (1 + r + r*r / 3)
    if nu == 7:
        return ex * (1 + r + r*r*(.4+r/15))
    if nu == 9:
        return ex * (1 + r + r*r*(3/7+r*(2/21+r/105)))
    if nu == 3:
        return ex * (1 + r)
    return ex


def primitive(r, nu):
    # Integral from zero to r of the unit-scale Matérn correlation.
    if nu == 0:
        return np.sqrt(np.pi/2)*erf(r/np.sqrt(2))
    if nu == 5:
        return (-np.expm1(-r) * 8 - np.exp(-r) * (5*r + r*r)) / 3
    if nu == 7:
        return (-np.expm1(-r)*48-np.exp(-r)*r*(33+r*(9+r)))/15
    if nu == 9:
        return (-np.expm1(-r)*384-np.exp(-r)*r*(279+r*(87+r*(14+r))))/105
    if nu == 3:
        return -2 * np.expm1(-r) - r * np.exp(-r)
    return -np.expm1(-r)


def blocks(terms, rho):
    d = len(terms)
    first = terms.sum(axis=0)
    second = (first*first - np.einsum("i...,i...->...", terms, terms)) * 0.5
    prod = np.prod(terms, axis=0)
    return (first/d, second*(2/(d*(d-1))), prod)


def partition_labels(x, cuts):
    if cuts is None:
        return None
    return np.array([np.searchsorted(c[1:-1], t) for c,t in zip(cuts,x.T)])


def masks(left, right):
    return (left[:, :, None] == right[:, None, :]) * .83 + .17


def radial_part(r, nu, mask):
    rt = np.sqrt(np.einsum("i...,i...->...",r,r))
    full = matern(rt,nu)
    prodmask = mask.prod(axis=0) if mask is not None else 1.
    return full*prodmask,rt,prodmask


class Likelihood:
    def __init__(self, x, y, nu, cuts=None, radial=False, profiles=None):
        self.d = x.shape[1]
        self.y = y
        self.n = len(y)
        self.nu = nu
        self.radial = radial and nu!=0
        self.r = np.ascontiguousarray(np.abs(x.T[:, :, None] - x.T[:, None, :]))
        self.ones = np.ones(self.n)
        self.lower_indices = np.tril_indices(self.n,-1)
        self.profile = profiles.gram(x) if profiles is not None else None
        self.strength = profiles.strength if profiles is not None else None
        self.mask = None
        if cuts is not None and any(len(c)>2 for c in cuts):
            labels = partition_labels(x,cuts)
            self.mask = masks(labels,labels)

    def __call__(self, p):
        d, n = self.d, self.n
        scales = np.exp(p[:d])
        w = np.exp(p[d:d+3])
        nug = np.exp(p[d+3])
        r = self.r * scales[:, None, None]
        if self.nu == 0:
            m = np.exp(-.5*r*r)
            dm = -m*r*r
        else:
            ex = np.exp(-r)
            if self.nu == 5:
                m = ex * (1 + r + r*r/3)
                dm = -ex * (r*r/3 * (1+r))
            elif self.nu == 7:
                m = ex * (1 + r + r*r*(.4+r/15))
                dm = -ex * (r*r*.2*(1+r+r*r/3))
            elif self.nu == 9:
                m = ex * (1 + r + r*r*(3/7+r*(2/21+r/105)))
                dm = -ex * (r*r/7*(1+r+r*r*(.4+r/15)))
            elif self.nu == 3:
                m = ex * (1 + r)
                dm = -ex * r*r
            else:
                m = ex
                dm = -ex*r
        if self.mask is not None:
            m *= self.mask
            dm *= self.mask
        if self.profile is not None:
            a = np.exp(p[d+4])*self.strength[:,None,None]
            tr = (self.profile-m)*a/(1+a)**2
            m = (m+a*self.profile)/(1+a)
            dm /= 1+a
        b = blocks(m, None)
        if self.radial:
            full,rt,mm = radial_part(r,self.nu,self.mask)
            b = b[:2]+(full,)
            dr = -np.exp(-rt)*mm
            if self.nu==5:
                dr *= (1+rt)/3
            elif self.nu==7:
                dr *= .2*(1+rt+rt*rt/3)
            elif self.nu==9:
                dr *= (1+rt+rt*rt*(.4+rt/15))/7
            elif self.nu==1:
                dr /= np.maximum(rt,1e-28)
        k = w[0]*b[0] + w[1]*b[1] + w[2]*b[2]
        k.flat[::n+1] += nug
        try:
            l = cholesky(k, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros_like(p)
        a, u = cho_solve((l, True), np.stack([self.y, self.ones], axis=1), check_finite=False).T
        u1 = u.sum()
        c = a.sum() / u1
        a -= c*u
        loss = 0.5*((self.y-c) @ a) + np.log(l.diagonal()).sum() + 0.5*np.log(u1)
        z,_ = dpotri(l,lower=1,overwrite_c=1)
        i,j = self.lower_indices
        z[j,i] = z[i,j]
        da = 0.5*(z - np.outer(a, a) - np.outer(u, u)/u1)
        dw1 = w[0]/d
        dw2 = w[1]*(2/(d*(d-1)))
        dw3 = w[2]
        fm = m.sum(axis=0)
        g = np.empty_like(p)
        t = dw3*b[2]
        if self.profile is not None:
            g[d+4] = 0.
        for j in range(d):
            v = dw1 + dw2*(fm-m[j])
            if self.radial:
                dk = v*dm[j]+dw3*dr*r[j]**2
            else:
                f = v+(t/np.maximum(m[j],1e-250) if self.profile is None else
                       np.divide(t,m[j],out=np.zeros_like(t),where=abs(m[j])>1e-18))
                dk = f*dm[j]
                if self.profile is not None:
                    g[d+4] += np.einsum("ij,ij->", da,f*tr[j])
            g[j] = np.einsum("ij,ij->", da, dk)
        for j in range(3):
            g[d+j] = w[j]*np.einsum("ij,ij->", da, b[j])
        g[d+3] = nug*np.trace(da)
        # Weak regularization when an interaction block or length is unidentifiable.
        diff = p[:d] - np.log(max(self.nu, 1)**0.5 * 2.3)
        pen = 0.16*np.sum(diff**2) + 0.12*np.sum((p[d:d+3]+2)**2)
        g[:d] += .32*diff
        g[d:d+3] += .24*(p[d:d+3]+2)
        return (loss+pen)/n, g/n


def fit(x, y, nu=5, maxiter=35, cuts=None, radial=False, init=None, profiles=None):
    n, d = x.shape
    f = Likelihood(x, y, nu, cuts,radial,profiles)
    limits = [(np.log(0.18), np.log(96.0))]*d + [(-16, 7)]*3 + [(-26, -0.7)]
    p = np.r_[np.full(d, np.log(np.sqrt(max(nu, 1))*2.3)), np.log([.8, .45, .7, .0005])] if init is None else init
    if profiles is not None:
        if len(p)==d+4:
            p = np.r_[p,-1.35]
        limits += [(-8.,2.8)]
    res = minimize(f, p, method="L-BFGS-B", jac=True, bounds=limits,
                   options={"maxiter": maxiter, "ftol": 8e-6, "gtol": 3e-5})
    return res.x, res.fun


def embedding(xt,scales,nu,cuts,labels):
    e = (primitive(xt*scales[:, None], nu) + primitive((1-xt)*scales[:, None], nu)) / scales[:, None]
    if labels is not None:
        for j, c in enumerate(cuts):
            if len(c) > 2:
                a, b = c[labels[j]], c[labels[j]+1]
                s = scales[j]
                em = (primitive((xt[j]-a)*s,nu)+primitive((b-xt[j])*s,nu))/s
                e[j] = e[j]*.17+.83*em
    return e


def radial_embedding(xt,scales,nu,cuts,labels):
    t,w = roots_legendre(66)
    lo,hi = -18.,4.4
    a = np.exp((t*(hi-lo)+hi+lo)*.5)
    wt = (hi-lo)*.5*w*a**(nu/2)*np.exp(-a)/gamma(nu/2)
    ans = np.zeros(xt.shape[1])
    for z,v in zip(a,wt):
        e = embedding(xt,scales/np.sqrt(2*z),0,cuts,labels)
        ans += v*np.prod(e,axis=0)
    return ans


def polynomial_constraints(x,degree):
    d = x.shape[1]
    t = (2*x-1)
    t2 = (t*t*3-1)*.5*np.sqrt(5)
    t1 = t*np.sqrt(3)
    if degree<=1:
        return np.c_[np.ones(len(x)),t1]
    i,j = np.triu_indices(d,1)
    f2 = np.c_[np.ones(len(x)),t1,t2,t1[:,i]*t1[:,j]]
    if degree==2:
        return f2
    t3 = (5*t*t-3)*t*(np.sqrt(7)*.5)
    return np.c_[f2,t3,t2[:,i]*t1[:,j],t1[:,i]*t2[:,j]]


def gram(xa, xb, p, nu, cuts=None, radial=False, profiles=None):
    d = xa.shape[1]
    scale = np.exp(p[:d])
    w = np.exp(p[d:d+3])
    a,b = xa.T,xb.T
    r = np.abs(a[:,:,None]-b[:,None,:])*scale[:,None,None]
    m = matern(r,nu)
    mask = None
    if cuts is not None and any(len(c)>2 for c in cuts):
        mask = masks(partition_labels(xa,cuts),partition_labels(xb,cuts))
        m *= mask
    if profiles is not None:
        strength = np.exp(p[d+4])*profiles.strength[:,None,None]
        m = (m+strength*profiles.gram(xa,xb))/(1+strength)
    term = blocks(m,None)
    if radial and nu!=0:
        term = term[:2]+(radial_part(r,nu,mask)[0],)
    return sum(a*b for a,b in zip(w,term))


def weights(x, p, nu=5, cuts=None, radial=False, degree=0, profiles=None, proj=None):
    n, d = x.shape
    scales = np.exp(p[:d])
    w = np.exp(p[d:d+3])
    nug = np.exp(p[d+3])
    xt = x.T
    use_radial = radial and nu!=0
    labels = None
    if cuts is not None and any(len(c)>2 for c in cuts):
        labels = partition_labels(x,cuts)
    e = embedding(xt,scales,nu,cuts,labels)
    if profiles is not None:
        strength = np.exp(p[d+4])*profiles.strength[:,None,None]
        e = (e+.55*strength[:,:,0])/(1+strength[:,:,0])
        ep = profiles.features(x)
    b = blocks(e,None)
    if use_radial:
        b = b[:2]+(radial_embedding(xt,scales,nu,cuts,labels),)
    k_mean = sum(a*z for a,z in zip(w,b))
    k = np.empty((n, n), order="F")
    for i in range(0, n, 192):
        r = np.abs(xt[:, i:i+192, None] - xt[:, None, :])*scales[:, None, None]
        terms = matern(r, nu)
        mask = None
        if labels is not None:
            mask = masks(labels[:,i:i+192],labels)
            terms *= mask
        if profiles is not None:
            prof = .55+ep[:,i:i+192,:]@ep.transpose(0,2,1)
            terms = (terms+strength*prof)/(1+strength)
        b = blocks(terms,None)
        if use_radial:
            b = b[:2]+(radial_part(r,nu,mask)[0],)
        k[i:i+192] = sum(a*z for a,z in zip(w,b))
        if proj is not None:
            k[i:i+192] *= proj.base
            k[i:i+192] += proj.gram(x[i:i+192],x)
    if proj is not None:
        k_mean = proj.base*k_mean+proj.embedding(x)
        nug = proj.base*nug+proj.nug
    k.flat[::n+1] += nug + 1e-13
    l = cholesky(k, lower=True, overwrite_a=True, check_finite=False)
    a, u = cho_solve((l, True), np.c_[k_mean, np.ones(n)], check_finite=False).T
    baseline = a+(1-a.sum())/u.sum()*u
    if degree<=0:
        return baseline
    f = polynomial_constraints(x,degree)
    u = cho_solve((l,True),f,check_finite=False)
    g = f.T@u
    r = -f.T@baseline
    r[0] = 0
    # Numerical regularizer here only relaxes nearly redundant constraints.
    g.flat[::len(g)+1] += 1e-12*np.maximum(1,g.diagonal())
    try:
        c = cho_solve((cholesky(g,lower=True,check_finite=False),True),r,check_finite=False)
        w = baseline+u@c
    except np.linalg.LinAlgError:
        return baseline
    if np.sum(abs(w)) > max(2.8,1.7*np.sum(abs(baseline))):
        return baseline
    return w


def predict_integral(x, y, p, nu=5, cuts=None, radial=False, degree=0, profiles=None, proj=None):
    return float(weights(x,p,nu,cuts,radial,degree,profiles,proj)@y)


def check_fit(x, y, xt, yt, p, nu, cuts=None, radial=False, profiles=None):
    d = x.shape[1]
    s = np.exp(p[:d])
    w = np.exp(p[d:d+3])
    r = np.abs(x.T[:,:,None]-x.T[:,None,:])*s[:,None,None]
    rr = np.abs(xt.T[:,:,None]-x.T[:,None,:])*s[:,None,None]
    a = matern(r,nu)
    b = matern(rr,nu)
    ma = mb = None
    if cuts is not None and any(len(c)>2 for c in cuts):
        labels = partition_labels(x,cuts)
        ma = masks(labels,labels)
        mb = masks(partition_labels(xt,cuts),labels)
        a *= ma
        b *= mb
    if profiles is not None:
        st = np.exp(p[d+4])*profiles.strength[:,None,None]
        a = (a+st*profiles.gram(x))/(1+st)
        b = (b+st*profiles.gram(xt,x))/(1+st)
    aa,bb = blocks(a,None),blocks(b,None)
    if radial and nu!=0:
        aa = aa[:2]+(radial_part(r,nu,ma)[0],)
        bb = bb[:2]+(radial_part(rr,nu,mb)[0],)
    k = sum(v*z for v,z in zip(w,aa))
    k.flat[::len(k)+1] += np.exp(p[d+3])+1e-13
    cross = sum(v*z for v,z in zip(w,bb))
    l = cholesky(k,lower=True,check_finite=False)
    a,u = cho_solve((l,True),np.c_[y,np.ones(len(y))],check_finite=False).T
    c = a.sum()/u.sum()
    pred = c+cross@(a-c*u)
    return float(np.sqrt(np.mean((pred-yt)**2)))


def integrate(x, y, cuts=None, n_uniform=None, eig=None, extra=True, jets=None, profiles=None):
    try:
        return _integrate(x,y,cuts,n_uniform,eig,extra,jets,profiles)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError):
        if not extra:
            raise
        return _integrate(x,y,cuts,n_uniform,None,False,None,None)


def _integrate(x, y, cuts, n_uniform, eig, extra, jets, profiles):
    mu = np.mean(y)
    sd = np.std(y)
    if sd < 1e-14*max(abs(mu), 1.0):
        return float(mu)
    z = (y-mu)/sd
    if n_uniform is None:
        n_uniform = len(y)
    nfit = min(n_uniform, 384)
    nu = 5
    radial = False
    degree = 2 if len(y)>=320 else 0
    prof_used = None
    projection = None
    initial = None
    p, ml = fit(x[:nfit], z[:nfit], nu, cuts=cuts, maxiter=33)
    if extra and n_uniform >= nfit+260:
        sl = slice(nfit, nfit+256)
        rmse = check_fit(x[:nfit],z[:nfit],x[sl],z[sl],p,5,cuts)
        initial = (p,rmse)
        if rmse < .60:
            s, nl = fit(x[:nfit], z[:nfit], 0, maxiter=29, cuts=cuts)
            loss = check_fit(x[:nfit],z[:nfit],x[sl],z[sl],s,0,cuts)
            if loss < .84*rmse:
                nu,p,ml,rmse = 0,s,nl,loss
        if nu==5 and .006<rmse<.20 and np.exp(p[x.shape[1]+3]) < .03*rmse**2:
            r = p.copy()
            r[:x.shape[1]] += .5*np.log(9/5)
            s,nl = fit(x[:nfit],z[:nfit],9,maxiter=20,cuts=cuts,init=r)
            loss = check_fit(x[:nfit],z[:nfit],x[sl],z[sl],s,9,cuts)
            if loss < .885*rmse:
                nu,p,ml,rmse = 9,s,nl,loss
        if nu == 5 and .027 < rmse < .8:
            r, ll = fit(x[:nfit],z[:nfit],5,maxiter=21,cuts=cuts,radial=True,init=p)
            loss = check_fit(x[:nfit],z[:nfit],x[sl],z[sl],r,5,cuts,True)
            if loss < .90*rmse:
                p,ml,rmse,radial = r,ll,loss,True
        if nu==5 and rmse>.19 and len(x)>=1024 and np.exp(p[x.shape[1]+3]) > .013:
            sta = p.copy()
            sta[:x.shape[1]] += .5*np.log(3/5)
            r,ll = fit(x[:nfit],z[:nfit],3,maxiter=17,cuts=cuts,radial=True,init=sta)
            loss = check_fit(x[:nfit],z[:nfit],x[sl],z[sl],r,3,cuts,True)
            if loss<.90*rmse:
                p,ml,rmse,radial,nu = r,ll,loss,True,3
        if profiles is not None and x.shape[1]>=5 and .009 < rmse < .87:
            seed = p if nu==5 else None
            s,ll = fit(x[:nfit],z[:nfit],5,maxiter=24,init=seed,profiles=profiles)
            loss = check_fit(x[:nfit],z[:nfit],x[sl],z[sl],s,5,profiles=profiles)
            if loss < .89*rmse and ll < ml+.035:
                p,ml,rmse,radial,nu,prof_used = s,ll,loss,False,5,profiles
        d = x.shape[1]
        if d>=5 and eig is not None and .010<rmse<.44 and len(x)-n_uniform>=22*d:
            skew = np.std(p[:d])
            strength = eig[0]
            if skew > .43 or strength[1]<.61*strength[0]:
                count = min(len(x)-n_uniform,11*d)
                tr = np.r_[np.arange(nfit),n_uniform+np.linspace(0,len(x)-n_uniform-1,count,dtype=int)]
                q,ll = fit(x[tr],z[tr],nu,maxiter=15,cuts=cuts,radial=radial,
                           init=p,profiles=prof_used)
                err = check_fit(x[tr],z[tr],x[sl],z[sl],q,nu,cuts,radial,prof_used)
                if err < .90*rmse:
                    p,ml,rmse = q,ll,err
        trend = None
        wave = None
        cv_error = np.inf
        if eig is not None and rmse < .85:
            from spectral import learn
            model = learn(x,z,n_uniform,eig)
            if model is not None:
                trend, cv_error = model
        if jets is not None and (cv_error > .16*rmse or rmse > .20):
            from ridge import learn as pursue
            model = pursue(x,z,n_uniform,jets[0],jets[1]/sd,max_seconds=1.6)
            if model is not None and model[1] < cv_error:
                trend,cv_error = model
        if jets is not None and x.shape[1]>=5 and cv_error>.27*rmse:
            from waves import learn as wave_learn
            hess = jets[2]/sd if len(jets)>2 and jets[2] is not None else None
            model = wave_learn(x,z,n_uniform,jets[0],jets[1]/sd,hess,max_seconds=1.45)
            if model is not None:
                wave = model[0]
            if model is not None and model[1] < cv_error:
                trend,cv_error = model
        if jets is not None and x.shape[1]>=5 and eig is not None and rmse>.015 and cv_error>.30*rmse:
            from projected import fit as fit_projected
            d = x.shape[1]
            directions = []
            hess = jets[2] if len(jets)>2 else None
            if wave is not None:
                directions += [(v, .70*np.sum(abs(v))) for v in wave.omega[:5]]
            l,u = eig
            if hess is not None:
                from waves import curvature_directions
                directions += [(v, 2.3*np.linalg.norm(v*np.exp(p[:d]))*sum(abs(v)))
                               for v in curvature_directions(hess)[:3]]
            for k in range(min(3,d)):
                if l[k] > .07*l[0]:
                    v = u[:,k]
                    directions.append((v,max(3.,np.linalg.norm(v*np.exp(p[:d]))*sum(abs(v)))))
            K = gram(x[:nfit],x[:nfit],p,nu,cuts,radial,prof_used)
            Kt = gram(x[sl],x[:nfit],p,nu,cuts,radial,prof_used)
            model = fit_projected(x[:nfit],z[:nfit],x[sl],z[sl],K,Kt,np.exp(p[d+3]),
                                  directions,min(rmse,max(cv_error*1.3,.52*rmse)))
            if model is not None:
                projection, rmse = model
        crit = (.59 if x.shape[1] <= 3 else .75)*rmse
        if trend is not None and cv_error < crit:
            residual = z-trend.evaluate(x)
            a = trend.integral() + integrate(x,residual,cuts,n_uniform,extra=False)
            return mu+sd*a
        if prof_used is None and eig is not None and x.shape[1]>=5 and projection is None and n_uniform>=1270:
            l,u = eig
            r = np.count_nonzero(l > .018*l[0])
            if 1<=r<=3 and l[r]<.04*l[r-1] and rmse < .30:
                from rotkernel import fit as fit_rotated
                nn = min(880,n_uniform-288)
                ss = slice(nn,nn+288)
                a = gram(x[:nn],x[:nn],p,nu,cuts,radial)
                b = gram(x[ss],x[:nn],p,nu,cuts,radial)
                cv = validation_error(a,b,z[:nn],z[ss],np.exp(p[x.shape[1]+3])+1e-13)
                rot = fit_rotated(x,z,nfit,x[ss],z[ss],eig,cv,validation_size=nn)
                if rot is not None:
                    val,r0,_ = rot
                    correction = predict_integral(x,r0,p,nu,cuts,radial,degree,prof_used)
                    return mu+sd*(val+correction)
    result = predict_integral(x,z,p,nu,cuts,radial,degree,prof_used,projection)
    if initial is not None and projection is None:
        p0, r0 = initial
        d = x.shape[1]
        if d==3 and nu==5 and n_uniform>=1024 and .025<rmse<.42:
            nf = min(512,n_uniform-300)
            pp,_ = fit(x[:nf],z[:nf],nu,maxiter=15,cuts=cuts,radial=radial,init=p)
            r1 = check_fit(x[:nfit],z[:nfit],x[sl],z[sl],pp,nu,cuts,radial)
            if r1<1.04*rmse:
                other = predict_integral(x,z,pp,nu,cuts,radial,degree)
                result = .55*result+.45*other
        elif p0 is not p and rmse > .78*r0:
            base_val = predict_integral(x,z,p0,5,cuts,degree=degree)
            result = .73*result+.27*base_val
    return mu + sd * result
