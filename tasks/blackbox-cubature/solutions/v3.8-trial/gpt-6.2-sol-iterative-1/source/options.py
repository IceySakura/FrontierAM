"""Conditional sampling and positive-payoff importance sampling."""

import math

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp, ndtr

from common import (Quadratic, basis, boundary_normals, gaussian, gradient, log,
                    logistic, main_net, nominal, normal, ridge, rotation_from_first, sobol, unit)


def _line(s, w, t, v):
    z = w + t[:, None]*v
    return s.query(z)


def _root(s, w, v, lo, hi, it, label):
    for _ in range(it):
        md = (lo + hi)*.5
        yes = label(_line(s, w, md, v))
        lo[~yes] = md[~yes]
        hi[yes] = md[yes]
    return lo, hi


def _unbiased_digital_block(s, V, root_model, width, u, value, it):
    x = gaussian(u[:, :-2])
    w = x @ V[:, 1:].T
    v = V[:, 0]
    guess = np.clip(root_model(x), -6., 6.)
    lo = np.maximum(-7.5, guess-width)
    hi = np.minimum(7.5, guess+width)
    y0, y1 = _line(s, w, lo, v), _line(s, w, hi, v)
    bad = (y0 > 0) | (y1 == 0)
    lo[bad] = -7.8
    hi[bad] = 7.8
    lo, hi = _root(s, w, v, lo, hi, it, lambda y: y > 0)
    a, b = ndtr(lo), ndtr(hi)
    mass = b - a
    ui = a + mass*u[:, -2]
    uo = (1-mass)*u[:, -1]
    uo += mass*(uo > a)
    yi, yo = _line(s, w, gaussian(ui), v), _line(s, w, gaussian(uo), v)
    # A step at the upper endpoint has known mean; both subdomains are corrected.
    return value*(1-b) + mass*yi + (1-mass)*(yo - value*(uo > b))


def digital(s, x, y, n):
    if not np.any(y > 0):
        return None
    d = s.d
    value = float(np.median(y[y > 0]))
    ybin = y > 0
    coef = logistic(np.column_stack((np.ones(len(x)), x)), ybin, lam=np.r_[1.e-5, np.full(d, .00016)])
    if np.linalg.norm(coef[1:]) < .02:
        return None
    V = rotation_from_first(coef[1:])
    v = V[:, 0]
    shift = -coef[0] / np.linalg.norm(coef[1:])
    refs = None
    ng = None
    nst = max(0, min(10, (s.remaining-12500) // max(d*7, 1)))
    if nst >= 3 and abs(shift) < 4.5:
        w = normal(s.rng, nst, d-1) @ V[:, 1:].T
        lo, hi = _root(s, w, v, np.full(nst, shift-3.), np.full(nst, shift+3.),
                       12, lambda y: y > 0)
        zz = w + ((lo+hi)*.5)[:, None]*v
        norms, sat = boundary_normals(s, zz, v, lambda _, y: y > 0, width=.018, it=7)
        if np.sum(sat < .31) >= 3:
            refs = zz[sat < .31]
            norms = norms[sat < .31]
            vv = unit(norms).mean(axis=0)
            if vv @ v > .5:
                V = basis(norms, first=vv)
                v = V[:, 0]
                shift *= np.dot(unit(coef[1:]), v)
                ng = norms
    ntrain = 64 if d <= 32 else 48
    xt = normal(s.rng, ntrain, d-1)
    w = xt @ V[:, 1:].T
    lo, hi = _root(s, w, v, np.full(ntrain, shift-2.3), np.full(ntrain, shift+2.3),
                   10, lambda y: y > 0)
    rt = (lo + hi)*.5
    k = min(7,d-1)
    H = np.zeros((d-1,d-1))
    b = np.zeros(d-1)
    if ng is not None and len(ng)>=4:
        from payoff import _estimate_hess

        w0 = refs@V[:,1:]
        den = np.maximum(.35,ng@v)
        deriv = -(ng@V[:,1:])/den[:,None]
        H0,b0 = _estimate_hess(w0,deriv,.32)
        if np.linalg.norm(H0)<.80:
            H = .78*H0
            b = b0*.82
    dr = rt-np.median(rt)-xt@b-.5*np.sum((xt@H)*xt,axis=1)
    ia,ib = np.triu_indices(min(5,k),1)
    def features(x):
        return np.column_stack((np.ones(len(x)),x[:,:k],x[:,:k]**2-1,x[:,ia]*x[:,ib]))
    c = ridge(features(xt),dr,.065)

    def root_model(xx):
        return np.median(rt)+xx@b+.5*np.sum((xx@H)*xx,axis=1)+features(xx)@c

    width = np.clip(np.quantile(np.abs(rt-root_model(xt)), .90)*1.9 + .04, .12, 2.)
    cv = Quadratic(xt,value*ndtr(-rt),lam=.12,full=False)
    smooth_cv = (np.linalg.norm(H)>.002 and np.mean((rt-root_model(xt))**2)<.84*np.var(rt))
    cheap = cv.center
    if smooth_cv:
        raw=sobol(s.rng,65536,d-1)
        tot=0.
        for i in range(0,len(raw),4096):
            tot+=ndtr(-root_model(gaussian(raw[i:i+4096]))).sum()
        cheap=value*tot/len(raw)
    log("digital direction", np.round(np.quantile(rt, [0, .1,.5,.9,1]),4),
        "bracket", float(width))
    total, count = 0., 0
    for it in (7, 7, 6, 6, 5, 4):
        m = min(1024, s.remaining // (it+4))
        if m < 16:
            break
        m = int(1 << (m.bit_length() - 1))
        u = main_net(s.rng,m//2,d+1)
        u = np.vstack((u, 1-u))
        yy = _unbiased_digital_block(s, V, root_model, width, u, value, it)
        w0=gaussian(u[:, :-2])
        if smooth_cv:
            yy += cheap-value*ndtr(-root_model(w0))
        else:
            yy += cheap-cv(w0)
        if np.isfinite(yy).all():
            total += yy.sum()
            count += m
            s.backup = float(total/count)
        if s.seconds_left < 5:
            break
    return s.backup if count else None


def option_basis(s, x, y, n):
    take = np.flatnonzero(y[:n] > 0)
    if len(take) < 16:
        take = np.flatnonzero(y > 0)
    if len(take) < 3:
        return None
    nt = min(59 if s.d >= 48 else 61, len(take), s.remaining // (s.d*5))
    if nt < 3:
        return None
    # Far from the strike, finite differences are less likely to change phase.
    order = take[np.argsort(y[take])]
    step = max(1, len(order)//max(1,nt))
    take = order[-1::-step][:nt]
    h = .008
    g = gradient(s, x[take], y[take], h=h)
    clean = (np.min(y[take, None] + h*g, axis=1) > 0)
    clean &= (np.max(abs(g), axis=1) < 3 * (100 + y[take]))
    if np.sum(clean) < 2:
        return None
    a = g[clean]/(100+y[take[clean], None])
    v = unit(a).mean(axis=0)
    return basis(a, first=v), (x[take[clean]],y[take[clean]],g[clean])


def density(z):
    return np.exp(-.5*z*z) * (.5/math.pi)**.5


def _price_spline(tdata, ydata, l, r, t):
    # A smooth control need not be positive. Gaussian integration is exact
    # for each cubic segment; constant extrapolation bounds the tails.
    tdata, idx = np.unique(tdata, return_index=True)
    ydata = ydata[idx]
    m = len(tdata)
    if m == 1 or r <= l:
        z = np.zeros(len(t))
        if m:
            z[(t >= l) & (t <= r)] = ydata[0]
        return float(ydata[0]*(ndtr(r)-ndtr(l))) if m else 0., z
    spline = CubicSpline(tdata, ydata, bc_type="not-a-knot")
    # Constant extrapolation is only used far away from the queried window.
    y = spline(np.clip(t, tdata[0], tdata[-1]))
    y[(t < l) | (t > r)] = 0
    a = np.maximum(tdata[:-1], l)
    b = np.minimum(tdata[1:], r)
    valid = b > a
    a, b, k, c = a[valid], b[valid], tdata[:-1][valid], spline.c[:, valid]
    pa, pb = density(a), density(b)
    j0 = ndtr(b)-ndtr(a)
    j1 = pa-pb
    j2 = j0 + a*pa-b*pb
    j3 = 2*j1 + a*a*pa-b*b*pb
    area = float(np.sum(j0*c[3] + (j1-k*j0)*c[2] +
                        (j2-2*k*j1+k*k*j0)*c[1] +
                        (j3-3*k*j2+3*k*k*j1-k*k*k*j0)*c[0]))
    area += float(ydata[0]*(ndtr(min(r, tdata[0]))-ndtr(l))) if l < tdata[0] else 0.
    area += float(ydata[-1]*(ndtr(r)-ndtr(max(l,tdata[-1])))) if r > tdata[-1] else 0.
    return area, y


def option_line(s, V, shift, is_barrier, u):
    w = gaussian(u[:, :-3]) @ V[:, 1:].T
    v = V[:, 0]
    m = len(u)
    nodes = np.clip(shift + np.array([-2.25, -1., -.15, .65, 1.6, 2.85, 4.1]), -6.5, 6.8)
    tt = np.broadcast_to(nodes, (m,len(nodes))).copy()
    ya = s.query((w[:, None, :] + tt[:, :, None] * v).reshape(-1, s.d)).reshape(tt.shape)
    pos = ya > 0
    good = np.any(pos, axis=1)
    first = np.argmax(pos, axis=1)
    last = len(nodes) - 1 - np.argmax(pos[:, ::-1], axis=1)
    row = np.arange(m)
    bot, top = tt[row, first].copy(), tt[row, last].copy()
    blo = np.where(first == 0, -7.5, tt[row, np.maximum(first-1, 0)])
    thi = np.where(last == len(nodes)-1, 7.5, tt[row, np.minimum(last+1,len(nodes)-1)])
    j = np.minimum(first + 1, len(nodes)-1)
    a0, a1 = ya[row, first], ya[row, j]
    slope = (a1-a0)/(np.maximum(tt[row, j]-bot, 1.e-10))
    K = 100.
    logslope = (np.log1p(a1/K) - np.log1p(a0/K)) / (np.maximum(tt[row, j]-bot, 1.e-10))
    rl = bot - np.where(logslope > .015, np.log1p(a0/K) / np.maximum(logslope, .015),
                       a0 / np.maximum(slope, 1.))
    rl = np.clip(rl, blo, bot)
    test = np.minimum(bot - 1.e-4, rl + (bot-rl)*.12 + .011)
    yy = _line(s, w, test, v)
    jmp = good & ((yy == 0) & (test > rl+.005) | (a1 < a0))
    if is_barrier:
        jmp = good & (first > 0)
    # On low-edge discontinuities, preserve the positive-side limit.
    low_hi = bot.copy()
    low_lo = blo.copy()
    close = good & (first > 0)
    low_hi[close & (yy>0)] = test[close & (yy>0)]
    low_lo[close & (yy==0)] = test[close & (yy==0)]
    if np.any(jmp):
        i = np.flatnonzero(jmp)
        ll, lh = _root(s, w[i], v, low_lo[i], low_hi[i],
                       4 if is_barrier else 3, lambda a: a>0)
        low_lo[i], low_hi[i] = ll, lh
    uhi, ulo = thi.copy(), top.copy()
    upper = good & (last < len(nodes)-1)
    if np.any(upper):
        i = np.flatnonzero(upper)
        ll, lh = _root(s, w[i], -v, -uhi[i], -ulo[i], 4, lambda a: a>0)
        uhi[i], ulo[i] = -ll, -lh
    llo = np.where(jmp, low_lo, np.where(close, np.maximum(blo, rl-.23), -8.0))
    lhi = np.where(jmp, low_hi, np.where(close, np.minimum(bot+.04, rl+.23), -7.9))
    l = np.where(jmp, (low_lo+low_hi)*.5, np.where(first==0, -8., rl))
    r = np.where(upper, (uhi+ulo)*.5, 8.)
    # Mix a nominal point with a point in the lower-edge band. The nominal
    # component corrects errors even on lines with no detected positive node.
    a, b = ndtr(llo), ndtr(lhi)
    mass = b-a
    ui = a+mass*u[:, -2]
    uo = (1-mass)*u[:, -1]
    uo += mass*(uo > a)
    ts = np.column_stack((gaussian(ui), gaussian(uo)))
    ys = s.query((w[:, None, :] + ts[:, :, None]*v).reshape(-1,s.d)).reshape(m,2)
    out = np.empty(m)
    for i in range(m):
        if not good[i]:
            out[i] = mass[i]*ys[i,0] + (1-mass[i])*ys[i,1]
            continue
        t, y = tt[i,pos[i]], ya[i,pos[i]]
        if yy[i] > 0 and test[i] >= l[i] and test[i] < t[0]-1.e-5:
            t, y = np.r_[test[i], t], np.r_[yy[i], y]
        if not jmp[i] and first[i] > 0 and l[i] < t[0]-1.e-5:
            t, y = np.r_[l[i], t], np.r_[0., y]
        if t[0] > l[i]+1.e-5 and len(t) >= 2:
            f = max(0., y[0] - (t[0]-l[i])*(y[1]-y[0])/(t[1]-t[0]))
            t, y = np.r_[l[i], t], np.r_[f, y]
        if r[i] > t[-1]+1.e-5 and (upper[i] or r[i]-t[-1] < 1.4) and len(t) >= 2:
            f = max(0., y[-1] + (r[i]-t[-1])*(y[-1]-y[-2])/(t[-1]-t[-2]))
            t, y = np.r_[t,r[i]], np.r_[y,f]
        q, corr = _price_spline(t, y, l[i], r[i], ts[i])
        out[i] = q + mass[i]*(ys[i,0]-corr[0]) + (1-mass[i])*(ys[i,1]-corr[1])
    return out


def option_is(s, x, y, n, V):
    """Shrinkage importance proposal for a small positive region."""
    d = s.d
    hits = x[y>0]
    if len(hits) < 5:
        return nominal(s, V)
    xx = hits @ V
    mean = xx.mean(axis=0) * len(hits)/(len(hits)+10)
    U = np.eye(d)
    var = np.ones(d)
    q = min(d, max(4, len(hits)//4))
    ew, ev = linalg.eigh(np.cov(xx.T)+.10*np.eye(d), check_finite=False)
    U[:, :] = ev
    shrink = len(hits)/(len(hits)+1.8*d)
    var[:] = np.clip(1.+shrink*(ew-1), .37, 1.30)
    R = V @ U
    mean = mean @ U
    sd = np.sqrt(var)
    logdet = np.log(sd).sum()
    if s.remaining>=9200 and s.seconds_left>14. and np.mean(y[:n]>0)<.16:
        from rareis import Proposal

        # Target the Gaussian weighted by payoff during training. The fitted
        # proposal is subsequently used only with its known Gaussian density.
        pp=np.maximum(1.e-100,y[y>0])**.61
        pp/=pp.sum()
        sel=s.rng.choice(len(hits),size=16,p=pp,replace=True)
        cur=hits[sel]@R
        fp=y[y>0][sel].copy()
        st=.47
        acc=.42
        train=[]
        for j in range(91):
            z=cur*np.sqrt(1-st*st)+st*s.rng.standard_normal(cur.shape)
            yy=s.query(z@R.T)
            ok=s.rng.random(len(cur))*fp<yy
            cur[ok],fp[ok]=z[ok],yy[ok]
            acc=.81*acc+.19*float(ok.mean())
            st=float(np.clip(st*np.exp(.25*(acc-.40)),.12,.89))
            if j>=17 and j%2==0:
                train.append(cur.copy())
            if s.seconds_left<11.0 and len(train)>8:
                break
        if train:
            Z=np.vstack(train)
            mu=Z.mean(axis=0)
            g=Z-mu
            C=g.T@g/len(Z)
            a=np.clip(np.mean(np.diag(C)),.33,1.06)
            C=.68*C+.32*a*np.eye(d)
            C=.84*C+.16*np.diag(var)
            q1=Proposal(.84*mu+.16*mean,C*1.06)
            q2=Proposal(mean,np.diag(var))
            val,nt=0.,0
            while s.remaining>=64 and s.seconds_left>4.8:
                m=1<<((s.remaining//7).bit_length()-1)
                n1,n2=4*m,2*m
                a=gaussian(main_net(s.rng,m,d))
                b=q1.draw(gaussian(main_net(s.rng,n1,d)))
                c=q2.draw(gaussian(main_net(s.rng,n2,d)))
                Z=np.vstack((a,b,c))
                f=s.query(Z@R.T)
                logw=np.log(7.)-logsumexp(np.vstack((np.zeros(len(Z)),
                    np.log(4.)+q1.ratio(Z),np.log(2.)+q2.ratio(Z))),axis=0)
                val+=float(np.exp(logw)@f)
                nt+=len(Z)
                s.backup=val/nt
            if nt:
                log("conditional option mixture","accept",acc,"queries",nt)
                return s.backup
    total, nsum = 0., 0
    while s.remaining >= 32:
        m = 1 << (s.remaining.bit_length()-1)
        if m + m//8 > s.remaining:
            m //= 2
        m = min(m, 8192)
        n0 = m//8
        a = gaussian(main_net(s.rng,n0,d))
        b = mean+sd*gaussian(main_net(s.rng,m,d))
        z = np.concatenate((a,b))
        yy = s.query(z @ R.T)
        log_r = .5*np.sum(z*z-((z-mean)/sd)**2, axis=1)-logdet
        ww = 1/(1+8*np.exp(np.clip(log_r, -100, 100))) * 9
        total += float(yy @ ww)
        nsum += len(z)
        s.backup = total/nsum
        if s.seconds_left < 4:
            break
    return s.backup


def option(s, x, y, n):
    d = s.d
    est = option_basis(s,x,y,n)
    if est is None:
        return None
    V,grads = est
    w = normal(s.rng, 128, d-1) @ V[:,1:].T
    pos_2 = _line(s, w, np.full(128,2.), V[:,0])
    pos_4 = _line(s, w, np.full(128,4.), V[:,0])
    rate = np.mean(y[:n]>0)
    high = np.mean(pos_4>0)
    if high < .39 or (high < .65 and rate < .07):
        log("option importance", float(high), float(rate))
        return option_is(s,x,y,n,V)
    if high >= .98 and rate > .15 and np.mean(pos_2>0) >= .85:
        from payoff import call_fit

        ans = call_fit(s,x,y,n,V,grads)
        if ans is not None:
            return ans
    f = y[:n] > 0
    z = x[:n] @ V[:,0]
    c = logistic(np.column_stack((np.ones(n), z)), f, lam=.0001)
    shift = float(np.clip(-c[0]/max(.25,c[1]), -.7, 2.2))
    barrier = high < .975
    pv = (x @ V[:,0] > shift + 1.5) & (y == 0)
    if np.sum(pv) > .015*len(x):
        barrier = True
    log("option line", barrier, float(high), float(rate), shift)
    # A small independent run trains a control for the smoother line integral.
    mu, count = 0., 0
    prev = None
    for k in range(5):
        cost = 19
        m = min(1024, s.remaining//cost)
        if k == 0:
            m = min(m, 96)
        if m < 16 or s.seconds_left < 4:
            break
        m = 1 << (m.bit_length()-1)
        u = sobol(s.rng,m//2,d+2) if k==0 else main_net(s.rng,m//2,d+2)
        u = np.vstack((u, 1-u))
        val = option_line(s,V,shift,barrier,u)
        yo = gaussian(u[:, :-3])
        if k == 0:
            prev = Quadratic(yo, val, lam=.16, full=False)
            s.backup = float(val.mean())
            continue
        if prev is not None:
            val = val - prev(yo) + prev.center
        mu += val.sum()
        count += len(val)
        s.backup = float(mu/count)
    if count >= 512 and s.remaining > 800 and s.seconds_left > 4.5:
        # Additional lines, not unsmoothed payoff points.
        m = 1 << ((s.remaining//19).bit_length()-1)
        u = main_net(s.rng,m//2,d+2)
        u = np.vstack((u,1-u))
        val = option_line(s,V,shift,barrier,u)
        if prev is not None:
            val += prev.center - prev(gaussian(u[:, :-3]))
        s.backup = float((mu + val.sum())/(count+m))
    return s.backup
