import itertools
import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.chebyshev import cheb2poly, chebval
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def compos(d, total):
    if d == 1:
        yield (total,)
    else:
        for v in range(total+1):
            for sub in compos(d-1,total-v):
                yield (v,)+sub


@lru_cache(maxsize=48)
def poly_powers(d, degree, max_interaction, univariate):
    out = []
    for k in range(1,min(degree,max_interaction,d)+1):
        for s in range(k,degree+1):
            for axes in itertools.combinations(range(d),k):
                for deg in compos(k,s-k):
                    dd = np.zeros(d,np.int16)
                    dd[list(axes)] = np.array(deg)+1
                    out.append(dd)
    for s in range(degree+1,univariate+1):
        for a in range(d):
            dd = np.zeros(d,np.int16)
            dd[a] = s
            out.append(dd)
    out = np.asarray(out)
    return out[np.argsort(out.sum(axis=1),kind='stable')]


def legendre_basis(x, powers):
    n,d = x.shape
    deg = powers.max()
    z = 2*x-1
    pp = np.empty((deg+1,n,d))
    pp[0],pp[1] = 1.,z
    for k in range(1,deg):
        pp[k+1] = ((2*k+1)*z*pp[k]-k*pp[k-1])/(k+1)
    pp *= np.sqrt(2*np.arange(deg+1)+1)[:,None,None]
    out = np.ones((n,len(powers)))
    for k in range(d):
        jj = np.flatnonzero(powers[:,k])
        out[:,jj] *= pp[powers[jj,k],:,k].T
    return out


def cheb_vander(z, degree, derivative=False):
    n = len(z)
    T = np.empty((degree+1,n))
    T[0],T[1] = 1.,z
    if derivative:
        D = np.empty_like(T)
        D[0],D[1] = 0.,1.
    for k in range(1,degree):
        T[k+1] = (2*z)*T[k]-T[k-1]
        if derivative:
            D[k+1] = (2*z)*D[k]-D[k-1]+2*T[k]
    return (T.T,D.T) if derivative else T.T


@lru_cache(maxsize=24)
def cheb_power_mat(p):
    ans = np.zeros((p+1,p+1), np.longdouble)
    for i in range(p+1):
        a = np.zeros(i+1,np.longdouble)
        a[-1] = 1.
        ans[i,:i+1] = cheb2poly(a)
    return ans


def ridge_mean(v, p):
    # Coefficients of products of sinh(t*w)/(t*w) are centered box moments / k!.
    w = np.asarray(v,dtype=np.longdouble)
    w /= np.sum(abs(w))
    m = np.zeros(p+1,np.longdouble)
    m[0] = 1.
    k = np.arange(0,p+1,2)
    div = np.array([math.factorial(j+1) for j in k],np.longdouble)
    for a in w:
        c = np.zeros(p+1,np.longdouble)
        c[k] = (a**k)/div
        m = np.convolve(m,c)[:p+1]
    m *= np.array([math.factorial(j) for j in range(p+1)],np.longdouble)
    return np.asarray(cheb_power_mat(p)@m,dtype=float)


def projected_means(a, degree, powers):
    """Joint Chebyshev moments of a few linear projections of independent uniforms."""
    d,r = a.shape
    shape = (degree+1,)*r
    mom = np.zeros(shape,dtype=np.longdouble)
    mom[(0,)*r] = 1.
    fac = np.array([math.factorial(i) for i in range(degree+1)],np.longdouble)
    even = [(np.array(ix),s) for s in range(2,degree+1,2) for ix in compos(r,s)]
    slices = [(tuple(slice(j,None) for j in ix),tuple(slice(None, -j or None) for j in ix))
              for ix,s in even]
    w = np.asarray(a,dtype=np.longdouble) / np.sum(abs(a),axis=0)
    for row in w:
        cp = mom.copy()
        for (ix,s),(jj,kk) in zip(even,slices):
            c = np.prod(row**ix/fac[ix])/(s+1)
            if c:
                cp[jj] += c*mom[kk]
        mom = cp
    for j in range(r):
        rs = (1,)*j+(-1,)+(1,)*(r-1-j)
        mom *= fac.reshape(rs)
    t = cheb_power_mat(degree)
    for j in range(r):
        mom = np.moveaxis(np.tensordot(t,mom,axes=(1,j)),0,j)
    return np.array(mom[tuple(powers.T)],dtype=float)


def proj_basis(x, a, degree, powers):
    v = (2*x-1) @ (a/np.sum(abs(a),axis=0))
    mat = [cheb_vander(row,degree) for row in v.T]
    z = np.ones((len(x),len(powers)))
    for j,v in enumerate(mat):
        z *= v[:,powers[:,j]]
    return z


def solve_spd(G,rhs,alpha=0.,penalty=1.):
    H = G.copy()
    stride = H.shape[0]+1
    H.flat[::stride] += alpha*penalty
    fac = cho_factor(H,lower=True,overwrite_a=True,check_finite=False)
    return cho_solve(fac,rhs,check_finite=False)


def normalized_w(w):
    return np.asarray(w,dtype=float)/max(1.,np.sum(w))


def centered_gram(X,y,w):
    avg = w @ X
    ym = float(w@y)
    z = (X-avg)*np.sqrt(w)[:,None]
    rr = (y-ym)*np.sqrt(w)
    return z.T@z,z.T@rr,avg,ym


def improve_direction(x, y, base, direction, degree=9, maxiter=28):
    """Variable-projection step for a smooth univariate ridge profile."""
    o = direction / np.linalg.norm(direction)
    anchor = int(np.argmax(abs(o)))
    mask = np.arange(len(o)) != anchor
    base = base.copy()
    base -= base.mean(axis=0)
    base = np.column_stack([np.ones(len(x)),base])
    # This fixed projection lets the nonlinear problem marginalize the background.
    b, hh, _ = np.linalg.svd(base,full_matrices=False)
    b = b[:,hh>hh[0]*2e-6]
    projection = b.T.copy()
    y = y-b@(projection@y)
    z0 = x @ o
    dd = x[:,mask].copy()
    scale = max(1.,np.sum(abs(o))*1.12)
    z0 /= scale
    dd /= scale
    penalty = 3e-7*1.75**np.arange(degree-1)
    def objective(delta):
        t = z0+dd@delta
        V,D = cheb_vander(t,degree,True)
        V, D = V[:,2:],D[:,2:]
        A = V-b@(projection@V)
        n = len(t)
        beta = solve_spd(A.T@A,A.T@y,n,penalty)
        r = y-A@beta
        val = (np.dot(r,r)/n + np.dot(penalty,beta**2))
        der = -2*(dd.T @ (r*(D@beta))) / n
        return val, der
    prior = np.zeros(mask.sum())
    yvar = np.mean(y*y)
    if yvar <= 1e-23:
        return o
    def opt_loss(delta):
        loss,grad = objective(delta)
        return loss/yvar,grad/yvar
    fit = minimize(opt_loss,prior,jac=True,method='L-BFGS-B',
                   bounds=[(-.43,.43)]*len(prior),
                   options={'maxiter':maxiter,'ftol':3e-10,'gtol':4e-6,'maxls':15})
    if np.isfinite(fit.fun):
        o[mask] += fit.x
    return o/np.linalg.norm(o)


def choose_ridges(x, y, base, seeds, limit=5):
    if not len(seeds):
        return np.empty((0,x.shape[1])),base
    z = 2*x-1
    idx = np.arange(len(y))
    if len(y)>1150:
        idx = np.linspace(0,len(y)-1,1150,dtype=int)
    xx = z[idx]
    yy = y[idx]
    scale = np.sum(abs(seeds),axis=1)
    pv = xx @ (seeds/scale[:,None]).T
    models = [cheb_vander(t,9)[:,2:].copy() for t in pv.T]
    grams = [a.T@a for a in models]
    pool = list(range(len(seeds)))
    out = []
    for i in range(limit):
        bb = np.column_stack([np.ones(len(idx)),base[idx]])
        coef = solve_spd(bb.T@bb,bb.T@yy,1e-4,.1+np.ones(bb.shape[1]))
        rr = yy-bb@coef
        ms = (rr@rr)
        if ms < np.var(yy)*len(yy)*1e-10 or not pool:
            break
        tally = []
        for j in pool:
            kj=models[j].T@rr
            c = solve_spd(grams[j],kj,0.00035,2.**np.arange(len(kj)))
            tally.append(np.dot(c,kj))
        k = int(np.argmax(tally))
        if tally[k] < (.018 if i==0 else .028)*ms:
            break
        j = pool[k]
        # Coarse candidate ranking is done on the residual; the final direction
        # is optimized jointly against already included components.
        v = improve_direction(xx,yy,base[idx],seeds[j], degree=9 if i>1 else 12)
        if out and np.max(abs(np.asarray(out)@v))>.9995:
            v = seeds[j]
        out.append(v)
        block = cheb_vander(z@(v/np.sum(abs(v))),9)[:,2:]
        base = np.column_stack([base,block])
        pool = [k for k in pool if abs(seeds[k]@v) < .997 and j!=k]
    return np.asarray(out).reshape(-1,x.shape[1]),base


class Bank:
    def __init__(self):
        self.X, self.means, self.penalty = [], [], []
        self.width = 0

    def add(self, data, mean, pen):
        n=data.shape[1]
        self.X.append(data)
        self.means.append(np.broadcast_to(mean,(n,)))
        self.penalty.append(np.broadcast_to(pen,(n,)))
        j=self.width
        self.width+=n
        return np.arange(j,j+n)

    def arrays(self):
        return np.hstack(self.X),np.concatenate(self.means),np.concatenate(self.penalty)


def axis_features(x, planes, powers, vals):
    blocks = []
    from numpy.polynomial.legendre import legint,legval
    for p in planes:
        a = np.flatnonzero(abs(p.normal)>1e-12*np.max(abs(p.normal)))
        if len(a)!=1:
            continue
        a = a[0]
        t = .5+p.offset/p.normal[a]
        if not (.002<t<.998):
            continue
        z = x[:,a]-t
        zmax = np.maximum(0,z)
        ii = np.flatnonzero((powers.sum(axis=1) <= 3) & (powers[:,a]<=2))
        pp = powers[ii]
        block = [np.ones(len(x))]
        mean = [1.]
        for k in range(0 if p.jump else 1, 4):
            v = (z>0) if k==0 else (zmax**k)
            if k==0:
                w = np.full(len(pp),0.)
                for j,a_order in enumerate(pp[:,a]):
                    if np.sum(pp[j])==a_order:
                        c=np.zeros(a_order+1)
                        c[-1]=np.sqrt(2*a_order+1)
                        prim=legint(c)
                        w[j]=.5*(legval(1.,prim)-legval(2*t-1.,prim))
                shift=1-t
            else:
                from design import gauss
                cc, ww = gauss(6)
                xx = np.full((len(cc),x.shape[1]),.5)
                xx[:,a]=t+(1-t)*cc
                tmp = legendre_basis(xx,pp)
                w=((1-t)**(k+1)*(cc**k)*ww) @ tmp
                w[np.sum(pp,axis=1)!=pp[:,a]]=0
                shift=(1-t)**(k+1)/(k+1)
            cols = np.arange(len(pp)) if k<2 else np.flatnonzero(pp.sum(axis=1)<=1)
            block.extend([v,v[:,None]*vals[:,ii[cols]]])
            mean.extend([shift,w[cols]])
        zz = np.column_stack(block[1:])
        mm = np.hstack(mean[1:])
        adj = np.maximum(np.std(zz,axis=0),.018)
        blocks.append((zz/adj,mm/adj,np.full(len(adj),1.20)))
    return blocks


def integration_model(x, y, main, rng, planes, grad, hess, direction_seeds, vs, ss,
                      quick=False, debug=None, spectral=False, qweights=None, derivatives=None,
                      known_profiles=(), local=False):
    d = x.shape[1]
    rng = rng
    num = len(y)
    mu = np.mean(y[main])
    sd = max(np.std(y[main]),np.ptp(y)*1e-6,1e-15)
    y = (y-mu)/sd
    main_idx = np.flatnonzero(main)
    fold = rng.permutation(main_idx)
    nv = min(len(fold)//4,360)
    va = fold[:nv]
    tr = np.ones(num,dtype=bool)
    tr[va]=False
    wt = np.where(main,1.,.34)
    # Densely clustered finite-difference and crossing probes should not
    # dominate the fit over the space-filling sample.
    _, groups, counts = np.unique(np.floor(x*1024).astype(np.int32),axis=0,return_inverse=True,return_counts=True)
    wt /= counts[groups]**.77
    if d==2:
        degree, univariate, inter = 21,24,2
    elif d==3:
        degree, univariate, inter = 13,21,3
    elif d==5:
        degree, univariate, inter = 7,19,3
    else:
        degree, univariate, inter = 5,17,3
    powers = poly_powers(d,degree,inter,univariate)
    dtot = powers.sum(axis=1)
    act = (powers>0).sum(axis=1)
    val = legendre_basis(x,powers)
    importance = np.mean(grad**2,axis=0)**.5 if len(grad) else np.ones(d)
    importance /= max(importance.max(),1e-20)
    ip = np.prod(np.where(powers>0, np.maximum(.18,importance),1.),axis=1)
    pen = np.exp(.30*np.maximum(dtot-2,0)+.69*np.maximum(act-1,0))/ip
    pen = np.minimum(pen,1e5)

    bank = Bank()
    bids = bank.add(val,0.,pen)
    bsmall = bids[(dtot<=3) | ((act==1)&(dtot<=8))]
    bmid = bids[(dtot<=(8 if d<=3 else 5 if d==5 else 4)) | ((act==1)&(dtot<=15))]
    extras = []
    for v, m, p in axis_features(x,planes,powers,val):
        extras.extend(bank.add(v,m,p))
    extras = np.asarray(extras,dtype=int)
    directions = []
    rid = np.empty(0,dtype=int)
    learn = tr & main
    if len(direction_seeds) and not quick and learn.sum()>220:
        directions,_=choose_ridges(x[learn],y[learn],val[learn][:,bsmall],direction_seeds,
                                     limit=5 if d>=5 else 4)
        blocks = []
        for a in directions:
            p = 18 if d>=5 else 23
            z = (2*x-1) @ (a/np.sum(abs(a)))
            T = cheb_vander(z,p)[:,2:]
            mm = ridge_mean(a,p)[2:]
            pp = np.exp(.23*np.arange(p-1))
            blocks.extend(bank.add(T,mm,pp))
        rid = np.asarray(blocks,dtype=int)

    spec=np.empty(0,dtype=int)
    vals_spec=np.empty((len(x),0))
    if spectral and learn.sum()>240:
        from spectral import find_waves, pair, expectation
        batch0=bsmall[dtot[bsmall]<= (3 if d<8 else 2)]
        wv=find_waves(x[learn],y[learn],val[learn][:,batch0],
                      np.vstack([np.asarray(directions).reshape(-1,d),direction_seeds]),limit=6 if d<8 else 5)
        if len(wv):
            vals_spec=np.column_stack([pair(x-.5,w) for w in wv])
            spec=bank.add(vals_spec,expectation(wv),np.full(vals_spec.shape[1],1.05))
        if debug is not None:
            debug["waves"]=np.round(wv,3)

    local_ids=np.empty(0,dtype=int)
    if local and learn.sum()>=300 and not known_profiles:
        from localmodel import pursue, atom, mean_atom
        bg=bsmall[dtot[bsmall]<=(4 if d<=3 else 3)]
        B=np.column_stack([val[learn][:,bg],vals_spec[learn]])
        pars=pursue(x[learn],y[learn],B,importance,limit=3 if d<=5 else 2)
        if pars:
            feats=np.column_stack([atom(x,*v) for v in pars])
            means=np.array([mean_atom(*v) for v in pars])
            normalizer=np.maximum(.015,np.std(feats[learn],axis=0))
            local_ids=bank.add(feats/normalizer,means/normalizer,np.full(len(pars),1.2))
        if debug is not None:
            debug["localized"]=len(pars)

    act_rank = int(np.sum(ss > max(ss[0],1e-20)*1e-5)) if len(ss) else d
    projections = []
    if 0 < act_rank < d and act_rank <= 4 and not quick:
        r = act_rank
        n = 26 if r==1 else 17 if r==2 else 11 if r==3 else 8
        a = vs[:r].T
        ps = poly_powers(r,n,r,n)
        pv = proj_basis(x,a,n,ps)
        mm = projected_means(a,n,ps)
        s = ps.sum(axis=1)
        pi = bank.add(pv,mm,np.exp(.19*(s-1)+.32*((ps>0).sum(axis=1)-1)))
        projections.append((pi, np.concatenate([pi, rid, extras])))

    sp=np.empty(0,dtype=int)
    if known_profiles:
        from scipy.interpolate import BSpline
        from profile import projection_rule
        ids=[]
        for a, bounds in known_profiles:
            tt=np.clip(.5+(x-.5)@a,0.,1.)
            extra_knots=np.quantile(tt[main],np.linspace(.015,.985,16))
            cuts=np.unique(np.r_[0.,1.,bounds,extra_knots])
            cuts=cuts[np.r_[True,np.diff(cuts)>.0024]]
            cuts[0],cuts[-1]=0.,1.
            degree_s=4
            t=np.r_[[0.]*degree_s,cuts,[1.]*degree_s]
            rule=projection_rule(a,cuts,degree_s)
            if rule is None:
                continue
            V=BSpline.design_matrix(tt,t,degree_s).toarray()
            W=BSpline.design_matrix(rule[0],t,degree_s)
            spline_means=rule[1]@W
            # Penalize weakly observed tails in the rejected/extrapolated model.
            wt0=np.maximum(.018,np.std(V[main],axis=0))
            ids.extend(bank.add(V/wt0,spline_means/wt0,np.full(len(spline_means),1.1)))
        sp=np.asarray(ids,dtype=int)

    A, exact, penalty = bank.arrays()
    AF=None
    df=None
    if derivatives is not None:
        PM, h = derivatives
        bind = {row.tobytes(): i for i, row in enumerate(x)}
        ii = [np.array([bind.get(row.tobytes(),-1) for row in rows.reshape(-1,d)],dtype=int)
              for rows in PM]
        take=(ii[0]>=0)&(ii[1]>=0)
        ids, jds = ii[0][take], ii[1][take]
        f1 = (y[ids]-y[jds])/(2*h)
        if len(f1)>12:
            level=max(1.,np.quantile(abs(f1),.80))
            good = np.isfinite(f1)&(abs(f1)<max(70.,16*level))
            if good.sum()>12:
                af=(A[ids[good]]-A[jds[good]])/(2*h)
                vv=f1[good]
                den=np.sqrt(len(vv)*max(1.,np.mean(vv*vv)))
                AF,df=af/den,vv/den
    candidates = [bsmall, np.r_[bmid,extras], np.r_[bids,extras]]
    if len(rid):
        candidates += [np.r_[bsmall,rid,extras], np.r_[bmid,rid,extras],np.r_[bids,rid,extras]]
    if len(spec):
        candidates += [np.r_[bsmall,spec,extras],np.r_[bmid,spec,extras],
                       np.r_[bmid,rid,spec,extras],np.r_[bids,rid,spec,extras]]
    if len(sp):
        candidates.extend([sp,np.r_[bsmall,sp,extras],np.r_[bmid,sp,spec,extras]])
    if len(local_ids):
        candidates.extend([np.r_[bsmall,spec,local_ids,extras],
                           np.r_[bmid,rid,spec,local_ids,extras],
                           np.r_[bids,rid,spec,local_ids,extras]])
    for pi,j in projections:
        candidates += [pi,j]
    maxcols = min(1480, max(70,int(1.20*len(fold))))
    options = []
    for ind in candidates:
        if len(ind)>maxcols:
            ind = np.sort(ind[np.argsort(penalty[ind])[:maxcols]])
        if len(ind)==0:
            continue
        pred = A[:,ind].copy()
        xa = pred[tr]
        G,rhs,xa0,y0 = centered_gram(xa,y[tr],normalized_w(wt[tr]))
        vv = pred[va]-xa0
        modifiers=[(0.,G,rhs)]
        if AF is not None and len(ind)>12:
            am=.24*AF[:,ind]
            modifiers.append((.24,G+am.T@am,rhs+am.T@(df*.24)))
        for eta, H, rr in modifiers:
            for alpha in (2e-12,3e-9,1e-6,.00008,.002,.018) if not quick else (1e-8,3e-5,.002):
                try:
                    co = solve_spd(H,rr,alpha,penalty[ind])
                except np.linalg.LinAlgError:
                    continue
                res = y[va]-y0-vv@co
                var = np.mean(res**2)
                qvar = np.mean((y[tr]-y0-(xa-xa0)@co)**2)
                if not np.isfinite(var):
                    continue
                valscore = (var+.11*min(var*4,qvar))*(1+.028*len(ind)/len(fold))
                options.append((valscore,var,ind,alpha,eta))
    if not options:
        return mu,sd,None
    options.sort(key=lambda z: z[0])
    if debug is not None:
        debug.update(options=[(round(math.sqrt(v),7),len(i),a,e) for _,v,i,a,e in options[:8]],
                     directions=directions,rank=act_rank, base=mu)
    if qweights is None:
        uniform_mean = A[main].mean(axis=0)
    else:
        uniform_mean = qweights@A[main]
    estimates = []
    coefs = []
    min_score = max(options[0][0],1e-28)
    for s,v,ind,alpha,eta in options:
        if (s > min_score*1.19 and estimates) or len(estimates)>=4:
            break
        G,rhs,aa,b0 = centered_gram(A[:,ind],y,normalized_w(wt))
        if eta:
            am=eta*AF[:,ind]
            G+=am.T@am
            rhs+=am.T@(eta*df)
        try:
            beta = solve_spd(G,rhs,alpha,penalty[ind])
        except np.linalg.LinAlgError:
            continue
        estimate = (exact[ind]-uniform_mean[ind])@beta
        estimates.append(estimate)
        full = np.zeros(A.shape[1])
        full[ind] = beta
        coefs.append(full)
    if len(estimates)==0:
        return mu,sd,None
    co = np.average(coefs,axis=0)
    residual = y-A@co
    sig = float(np.sqrt(options[0][1]))*sd
    baseline = (mu if qweights is None else mu+sd*(qweights@y[main]))+sd*np.mean(estimates)
    return float(baseline),sig,(residual*sd,directions,co, A,exact)
