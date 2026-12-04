"""Detect and verify first-derivative discontinuities from line samples."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from scipy.special import roots_legendre

from edges import contribution, cube_positive_part, cut_anchors


@dataclass
class Kink:
    axis: int
    intercept: float
    slope: float
    coefficients: tuple

    @property
    def normal(self):
        n = np.zeros(2)
        n[self.axis] = 1
        n[1-self.axis] = -self.slope
        return n

    def __call__(self, x):
        u = x[:, 1-self.axis]
        v = np.maximum(0, x[:, self.axis]-self.intercept-self.slope*u)
        return sum(poly(u)*v**k for k, poly in enumerate(self.coefficients, 1))

    def integral(self):
        if all(len(p.coef)==1 for p in self.coefficients):
            return sum(p.coef[0]*cube_positive_part(self.normal, self.intercept, k)
                       for k, p in enumerate(self.coefficients, 1))
        t, w = roots_legendre(12)
        z = [-1., 1.]
        if self.slope:
            z += [2*k-1 for k in (-self.intercept/self.slope, (1-self.intercept)/self.slope) if 0 < k < 1]
        total = 0.
        for l, r in zip(sorted(z)[:-1], sorted(z)[1:]):
            x = (t*(r-l)+l+r+2)*.25
            c = self.intercept+self.slope*x
            for k, p in enumerate(self.coefficients, 1):
                part = (np.maximum(0, 1-c)**(k+1)-np.maximum(0, -c)**(k+1))/(k+1)
                total += (r-l)*.25 * (w @ (p(x)*part))
        return float(total)


def candidates(t, traces):
    """Second differences with quadratic/cubic background removed."""
    q = np.diff(traces, n=2, axis=1)
    q = np.pad(q, ((0, 0), (1, 1)), mode="edge")
    a = q[:,1:-2] - (2*q[:,:-3]+q[:,3:])/3
    b = q[:,2:-1] - (q[:,:-3]+2*q[:,3:])/3
    v = a+b
    n = len(t)
    take = np.zeros((len(traces), n-1), dtype=bool)
    take[:,1:-1] = a*b > 0
    scores = np.zeros((len(traces), n-1))
    scores[:,1:-1] = np.where(a*b>0, abs(v), 0.)
    center = np.broadcast_to((t[:-1]+t[1:])*.5, scores.shape).copy()
    center[:,1:-1] = t[None,1:-2] + np.divide(b, v, out=np.full(v.shape,.5), where=v!=0).clip(.03,.97)*np.diff(t)[None,1:-1]
    scores[~take] = 0
    return center, scores


def jet(oracle, point, axis, width, correction):
    """Compare quadratic extrapolants on the two sides of `point`."""
    axis = np.broadcast_to(axis, (len(point),))
    width = np.broadcast_to(width, (len(point),))
    n, d = point.shape
    pts = np.broadcast_to(point[:,None,:], (n, 6, d)).copy()
    steps = np.array([-3, -2, -1, 1, 2, 3])
    pts[np.arange(n), :, axis] += width[:, None]*steps[None, :]
    pts = pts.reshape(-1, d)
    val = oracle(pts)
    if correction is not None:
        val = val-correction(pts)
    l3, l2, l1, r1, r2, r3 = val.reshape(n,6).T
    dv = (3*r1-3*r2+r3)-(3*l1-3*l2+l3)
    ds = (-2.5*(r1+l1)+4*(r2+l2)-1.5*(r3+l3))/width
    dd = ((r1-2*r2+r3)-(l1-2*l2+l3))/(2*width**2)
    return dv, ds, dd


def scout_kinks(oracle, t, traces, anchor, axis, correction, sd, count=28, per_line=3):
    root, score = candidates(t, traces)
    nt = len(t)
    axis = np.broadcast_to(axis, (len(traces),))
    h = (t[-1]-t[0])/(nt-1)
    # Suppress nearby alternates on the same trace; add wider spatial coverage.
    for k in (1, 2):
        peak = score.copy()
        score[:, k:] = np.where(peak[:, k:] < peak[:, :-k], 0., score[:, k:])
        score[:, :-k] = np.where(peak[:, :-k] < peak[:, k:], 0., score[:, :-k])
    filtered = score.copy()
    priority = np.argpartition(filtered.ravel(), -min(filtered.size, count*3))[-min(filtered.size,count*3):]
    # Favor the most informative line candidates without giving an entire
    # axis to a steep smooth trend.
    chosen = []
    for q in priority[np.argsort(-filtered.ravel()[priority])]:
        j, i = divmod(q, nt-1)
        if filtered[j, i] < .0011*sd or len(chosen) >= count:
            break
        if sum(a==j for a, _ in chosen)>=per_line:
            continue
        chosen.append((j, i))
    if not chosen:
        return np.empty((0, anchor.shape[1])), np.empty(0, int), np.empty(0)
    j, i = np.array(chosen).T
    ax = axis[j]
    p = anchor[j].copy()
    idp = np.arange(len(p))
    p[idp, ax] = root[j,i]
    margin = np.minimum(p[idp,ax],1-p[idp,ax])
    width = np.minimum(.29*h, margin*.31)
    s_guess = filtered[j,i]/h
    old_s = s_guess
    for it in range(3):
        if not len(p):
            break
        dv, ds, dd = jet(oracle, p, ax, width, correction)
        shift = np.divide(-dv, ds, out=np.full(len(p), np.inf), where=ds!=0)
        keep = ((abs(shift) < (1.45 if it==0 else .89)*width)
                & (abs(ds) > (.22 if it==0 else .34)*old_s)
                & (abs(ds) > .005*sd))
        if it == 2:
            keep &= abs(dd)*width < .17*abs(ds)
        p = p[keep]
        ax, width, ds, shift = [v[keep] for v in (ax, width, ds, shift)]
        p[np.arange(len(p)),ax] += shift
        old_s = abs(ds)
        width = np.minimum(width/(3.1 if it == 0 else 5.8), .0017)
    return p, ax, ds


def confirm(oracle, axis, c, slope, expected, sd, correction, rng, known=False):
    if slope == 0:
        a, b = 0., 1.
    else:
        a, b = sorted(((-c+.012)/slope,(.988-c)/slope))
        a, b = max(0., a), min(1., b)
    if b-a < .09:
        return None
    nn = 5 if known else 8
    u = a + (b-a) * ((np.arange(nn)+rng.uniform(.15,.85,nn))/nn)
    p = np.empty((len(u),2))
    p[:,axis] = c+slope*u
    p[:,1-axis] = u
    width = (.00019 if known else .00075)*max(1,abs(slope))
    dv, ds, dd = jet(oracle, p, axis, width, correction)
    step = np.divide(-dv, ds, out=np.full(len(ds),np.inf), where=ds!=0)
    good = (np.abs(step) < width*.74)&(abs(ds) > max(.007*sd, expected*.11))&(abs(dd)*width < .13*abs(ds))
    if good.sum() < (4 if known else 6):
        return None
    u, p, step, ds = [v[good] for v in (u,p,step,ds)]
    p[:,axis] += step
    dv, ds, dd = jet(oracle, p, axis, .00009 if known else .00012, correction)
    fine = np.divide(-dv, ds, out=np.zeros_like(dv), where=ds!=0)
    target = p[:,axis]+fine
    co = Polynomial.fit(u, target, 1).convert()
    if np.max(abs(co(u)-target)) > 2.2e-6:
        return None
    c, slope = co.coef
    estimates = []
    for j, v in enumerate([ds, dd]):
        if j and abs(v).max() < 0.025*abs(ds).max()+.01*sd:
            break
        best = None
        for deg in range(4):
            fit = Polynomial.fit(u, v, deg, domain=[0,1])
            er = np.sqrt(np.mean((fit(u)-v)**2))
            penalty = sd*(.00008 if j==0 else .0015)*(4**deg)
            if best is None or er+penalty < best[0]:
                best = (er+penalty, fit.convert())
        if best[0] > .08*max(abs(v).max(),.01*sd):
            if j == 0:
                return None
            break
        estimates.append(best[1])
    return Kink(axis,float(c),float(slope),tuple(estimates))


def find_kinks(oracle, scout, sd, correction, rng, reserve=960, max_planes=4):
    p, ax, val = scout
    models = []
    while len(p) >= 3 and oracle.left >= reserve+105 and len(models) < max_planes:
        i, j = np.triu_indices(len(p), 1)
        cand = p[i]-p[j]
        l = np.linalg.norm(cand,axis=1)
        good = (l>.16) & (val[i]*val[j] > 0)
        if not good.any():
            break
        i, j, cand, l = [v[good] for v in (i,j,cand,l)]
        vn = cand[:,::-1].copy()
        vn[:,0] *= -1
        vn /= l[:,None]
        b = np.einsum("ij,ij->i", vn, p[i])
        dis = p@vn.T - b
        acts = abs(vn[:, ax].T)
        slopes = abs(val[:,None])/np.maximum(.07, acts)
        same = (abs(dis)<.00052)&(acts>.13)&(val[:,None]*val[i]>0)
        hs = np.array([slopes[i[k],k] for k in range(len(i))])
        same &= (slopes < hs*4) & (slopes > hs*.25)
        strength = same.sum(axis=0)
        ranking = np.sqrt(np.minimum(hs, 80*sd))*(strength-1.7)
        ranking[strength<3] = -1
        k = np.argmax(ranking)
        if ranking[k] <= 0:
            break
        keep = same[:,k]
        cen = p[keep].mean(axis=0)
        _,_,v = np.linalg.svd(p[keep]-cen,full_matrices=False)
        n = v[-1]
        a = int(np.argmax(abs(n)))
        initial = n@cen/n[a]
        slope = -n[1-a]/n[a]
        m = confirm(oracle, a, initial, slope, hs[k]*abs(n[a]), sd, correction, rng)
        if m is not None:
            models.append(m)
        p, ax, val = [v[~keep] for v in (p,ax,val)]
    p,ax,val = scout
    proposals = 0
    for k in np.argsort(-abs(val)):
        if oracle.left < reserve+95 or len(models)>=max_planes or proposals>=2:
            break
        if any(abs(p[k]@m.normal-m.intercept)<.0012 for m in models):
            continue
        proposals += 1
        hint = hint_hinge(oracle,p[k],ax[k],val[k],correction,sd)
        if hint is None:
            continue
        n,b,amp = hint
        j = int(np.argmax(abs(n)))
        m = confirm(oracle,j,b/n[j],-n[1-j]/n[j],abs(amp*n[j]),sd,correction,rng,known=True)
        if m is not None:
            models.append(m)
    return models


def follow_kinks(oracle, models, sd, correction, rng, reserve=825):
    if not models or oracle.left < reserve+170:
        return []
    normals = []
    for m in models:
        n = m.normal/np.linalg.norm(m.normal)
        if all(abs(n@v)<.9998 for v in normals):
            normals.append(n)
    extra = []
    for n in normals:
        if oracle.left < reserve+170 or len(extra)>=5:
            break
        t = np.linspace(0,1,59)
        base = (n<0).astype(float)
        direction = np.sign(n)
        direction[direction==0] = 1
        span = direction@n
        x = base+t[:,None]*direction
        z = oracle(x)-correction(x)

        def f1(t):
            x = base+t*direction
            return oracle(x)-correction(x)

        p, _, strength = scout_kinks(f1,t,z[None,:],np.zeros((1,1)),0,None,sd,count=9,per_line=9)
        axis = np.argmax(abs(n))
        slope = -n[1-axis]/n[axis]
        for j in np.argsort(-abs(strength)):
            if oracle.left < reserve+65 or len(extra)>=5:
                break
            root = base@n + p[j,0]*span
            if any(abs(m.normal@n/np.linalg.norm(m.normal))>.9999 and
                   abs(root-(m.offset if hasattr(m,"offset") else m.intercept) /
                       (m.normal@n)) < 5e-5 for m in models+extra):
                continue
            expected = abs(strength[j]*n[axis]/span)
            k = confirm(oracle,axis,root/n[axis],slope,expected,sd,correction,rng,known=True)
            if k is not None:
                extra.append(k)
    return extra


@dataclass
class Hinge:
    normal: np.ndarray
    offset: float
    linear: float
    quadratic: float = 0.

    def __call__(self,x):
        u = (x @ self.normal-self.offset).clip(0.)
        return u*(self.linear+self.quadratic*u)

    def integral(self):
        ans = self.linear*cube_positive_part(self.normal,self.offset,1)
        if self.quadratic:
            ans += self.quadratic*cube_positive_part(self.normal,self.offset,2)
        return ans


def hint_hinge(oracle,p,ax,ds,correction,sd):
    d = len(p)
    h = min(.00056,.21*min(np.minimum(p,1-p)))
    if h < 1e-6:
        return None
    e = np.eye(d)
    t = p+np.array([-2.,-1.,1.,2.])[:,None]*(h*e[ax])
    u = h*.023
    x = (t[:,None,:]+np.r_[np.zeros((1,d)),e][None,:,:]*u).reshape(-1,d)
    y = (oracle(x)-correction(x)).reshape(4,d+1)
    g = (y[:,1:]-y[:,:1])/u
    vec = 2*(g[2]-g[1])-(g[3]-g[0])
    if abs(vec[ax]-ds) > .13*abs(ds)+.004*sd:
        return None
    length = np.linalg.norm(vec)
    if length <= 1e-15:
        return None
    n = vec*(np.sign(vec[ax])/length)
    n[abs(n) < 6e-5] = 0
    n /= max(np.linalg.norm(n),1e-15)
    return n, float(n@p), float(np.sign(vec[ax])*length)


def verify_hinge(oracle, n, b, amp, sd, correction, rng, parallel=False):
    d = len(n)
    x = cut_anchors(n,b,5 if parallel else d+4,rng)
    if x is None:
        return None
    j = int(np.argmax(abs(n)))
    width = .00018 if parallel else .00115
    dv,ds,dd = jet(oracle,x,j,width,correction)
    step = np.divide(-dv,ds,out=np.full(len(ds),np.inf),where=ds!=0)
    expected = amp*abs(n[j])
    good = (abs(step)<width*.86)&(abs(ds-expected)<.26*abs(expected)+.006*sd)
    good &= abs(dd)*width < .2*abs(ds)
    if np.count_nonzero(good) < (4 if parallel else d+1):
        return None
    v,step = x[good],step[good]
    v[:,j] += step
    dv,ds,dd = jet(oracle,v,j,.000085,correction)
    delta = np.divide(-dv,ds,out=np.full(len(ds),np.inf),where=ds!=0)
    if np.any(abs(delta)>.000066):
        return None
    v[:,j] += delta
    if parallel:
        bn = np.median(v@n)
        if max(abs(v@n-bn)) > 1.1e-6:
            return None
    else:
        c = v.mean(axis=0)
        _,_,vt = np.linalg.svd(v-c,full_matrices=False)
        m = vt[-1]*np.sign(vt[-1]@n)
        if abs(m@n) < .9999 or np.max(abs((v-c)@m))>1.1e-6:
            return None
        if abs(m[j])>1-2e-11 and np.ptp(v[:,j]) < 2e-7:
            m = np.eye(d)[j]*np.sign(m[j])
        n = m
        bn = float(c@n)
    a = np.median(ds)/abs(n[j])
    if max(abs(ds-a*abs(n[j]))) > .011*abs(a*n[j])+.0012*sd:
        return None
    q = float(np.median(dd)/n[j]**2)
    if abs(q) < .018*abs(a)+.014*sd or max(abs(dd-q*n[j]**2)) > .009*abs(q)+.022*sd:
        q = 0.
    elif n[j] < 0:
        q = -q
    return Hinge(n,float(bn),float(a),q)


def highdim_hinges(oracle, xp, yp, models, seed):
    d = xp.shape[1]
    if d > 5 or oracle.left < 1480:
        return []
    rng = np.random.default_rng(seed ^ 0x5f12022f)
    s = len(xp)//11
    ax = np.repeat(np.arange(d),s//d)
    lines = xp.reshape(s,11,d)
    mid = lines[:,5].copy()
    yp = yp-contribution(models,xp)
    val = yp.reshape(s,11)
    sd = np.std(yp)
    if sd < 1e-13:
        return []
    # Densify the most informative trace in each coordinate, plus a
    # few independent alternates of comparable strength.
    signals = np.max(abs(np.diff(val,n=4,axis=1)),axis=1)
    if np.max(signals) < .006*sd:
        return []
    ii = [np.argmax(signals[j:j+s//d])+j for j in range(0,s,s//d)]
    for j in np.argsort(-signals):
        if len(ii) >= (8 if d==3 else 7):
            break
        if j not in ii:
            ii.append(j)
    t = np.linspace(0,1,21)
    pts = np.broadcast_to(mid[ii,None],(len(ii),10,d)).copy()
    pt0 = pts.reshape(-1,d)
    pts[np.arange(len(ii)),:,ax[ii]] = t[None,1::2]
    vals = np.empty((len(ii),21))
    vals[:,::2] = val[ii]
    vals[:,1::2] = (oracle(pt0)-contribution(models,pt0)).reshape(len(ii),10)
    correction = lambda z: contribution(models,z)
    r,j,ds = scout_kinks(oracle,t,vals,mid[ii],ax[ii],correction,sd,count=18,per_line=4)
    result = []
    rejected = []
    maxcost = 4*(d+1)+12*(d+4)
    for k in np.argsort(-abs(ds)):
        if oracle.left < 1000+maxcost or len(result)>=3 or len(rejected)>=3:
            break
        if any(abs(r[k]@m.normal-m.offset)<.0004 for m in result):
            continue
        if any(np.linalg.norm(r[k]-p)<.2 for p in rejected):
            continue
        test = hint_hinge(oracle,r[k],j[k],ds[k],correction,sd)
        if test is None:
            continue
        n,b,a = test
        m = verify_hinge(oracle,n,b,a,sd,correction,rng)
        if m is not None:
            result.append(m)
        else:
            rejected.append(r[k])
    return result
