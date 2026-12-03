from dataclasses import dataclass
import numpy as np

from design import BudgetError, halfspace_volume


@dataclass
class Plane:
    normal: np.ndarray
    offset: float
    jump: float
    strength: float
    precision: float
    variation: float = 0.

    def cut(self, x):
        return (x-0.5) @ self.normal - self.offset

    def control(self, x):
        return self.jump * (self.cut(x) > 0)

    @property
    def mean(self):
        return self.jump * (1 - halfspace_volume(self.normal, self.offset))


def axis_points(anchor, a, grid):
    out = np.broadcast_to(anchor, (len(grid), len(anchor))).copy()
    out[:, a] = grid
    return out


def coarse_scan(q, n=None, anchors=None):
    d = q.d
    if n is None:
        n = 29 if d == 2 else 13 if d == 3 else 11
    if anchors is None:
        if d == 2:
            anchors = np.array([[.178, .214], [.517, .503], [.823, .791]])
        else:
            anchors = .08 + .84*q.sobol(3 if d==3 else 2)
    t = np.linspace(0., 1., n)
    points = np.array([[axis_points(z, a, t) for a in range(d)] for z in anchors])
    vals = q(points)
    scale = max(np.std(vals), np.max(np.abs(vals))*3e-14, 1e-15)
    return line_candidates(points, vals, scale), scale, points, vals


def line_candidates(points, vals, scale):
    d = points.shape[-1]
    n = points.shape[-2]
    t = np.linspace(0., 1., n)
    dif = np.diff(vals, n=4, axis=-1)
    cands = []
    for i in range(len(points)):
        for a in range(d):
            anc = points[i,a,0]
            s = np.abs(dif[i, a]).copy()
            for j in range(4):
                k = s.argmax()
                h = t[1]-t[0]
                v = s[k]
                typical = np.median(np.abs(dif[i, a]))
                if v < max(scale*(0.00032 if d==2 else .0008 if d==3 else .004), 2.2*typical):
                    break
                priority = v/(1+6*(typical/max(v, 1e-30))) / (1+.23*j)
                cands.append((priority, a, anc.copy(), max(0,t[k+1]-.65*h),
                              min(1,t[k+3]+.65*h), v))
                s[max(0,k-3):k+4] = 0
    cands.sort(key=lambda z: -z[0])
    return cands


def localize(probe, lo, hi, coarse_strength, scale):
    """Zoom on the nonsmoothest stencil, then distinguish a jump from a slope break."""
    v0 = coarse_strength
    for level in range(2):
        t = np.linspace(lo, hi, 9)
        y = probe(t)
        dd = np.diff(y, n=4)
        j = np.argmax(np.abs(dd))
        v = abs(dd[j])
        if v < max(v0*(.13 if level==0 else .10), scale*2e-7):
            return None
        h = t[1]-t[0]
        lo, hi, v0 = t[j+1]-.25*h, t[j+3]+.25*h, v

    t = np.linspace(lo, hi, 9)
    y = probe(t)
    s = np.diff(y)
    dd = np.diff(s)
    j = int(np.argmax(np.abs(dd)))+1
    h = t[1]-t[0]
    # For a jump, most of one first difference is absent from adjacent intervals.
    work = np.arange(max(1, j-1), min(7, j+1))
    jm = s[work] - .5*(s[work-1]+s[work+1])
    k = np.argmax(abs(jm))
    l = work[k]
    coeff = jm[k]
    if abs(coeff) > max(.22*v0, .0015*scale) and (
            abs(np.diff(y,n=4)).max() > .65*v0 and
            abs(s[l]-s[l-1]) > .55*abs(coeff) and abs(s[l]-s[l+1]) > .55*abs(coeff)):
        return ("jump", t[l], t[l+1], coeff, float(y[l]), float(y[l+1]))
    if abs(dd[j-1]) < max(.11*v0, 2e-6*scale):
        return None
    other = 0.
    if j > 1 and dd[j-2]*dd[j-1] > 0:
        other = dd[j-2]
        jm = j-1
    else:
        jm = j
    if j < 7 and dd[j]*dd[j-1] > 0 and abs(dd[j])>abs(other):
        other = dd[j]
        jm = j+1
    ds = dd[j-1]+other
    root = (t[j]*dd[j-1]+t[jm]*other)/ds
    return ("kink", root, 1.4*h, ds/h, 0., 0.)


def kink_root_batch(q, anchors, a, roots, h, slope, repeats):
    zs = np.array([-2.5, -1.25, -.5, .5, 1.25, 2.5])
    last = np.asarray(roots).copy()
    n = len(last)
    h = np.broadcast_to(h, (n,)).copy()
    ok = np.ones(n, bool)
    # Extrapolate two local quadratics and intersect the continuous branches.
    inv1 = np.linalg.inv(np.column_stack([np.ones(3), zs[:3], zs[:3]**2]))
    inv2 = np.linalg.inv(np.column_stack([np.ones(3), zs[3:], zs[3:]**2]))
    amp = np.zeros(n)
    for level in range(repeats):
        p = np.broadcast_to(anchors[:, None, :], (n, 6, q.d)).copy()
        p[:, :, a] = last[:, None]+h[:, None]*zs
        keep = ok & (p[:,:,a].min(axis=1)>0) & (p[:,:,a].max(axis=1)<1)
        ok &= keep
        if not keep.any():
            break
        y = q(p[keep])
        y -= y[:, :1].copy()
        diff = y[:, 3:]@inv2.T - y[:, :3]@inv1.T
        slopeh = slope*h[keep]
        t = -diff[:, 0]/np.where(abs(diff[:, 1])>1e-30,diff[:, 1],1e-30)
        for _ in range(3):
            t -= (diff[:, 0]+t*(diff[:, 1]+t*diff[:, 2])) / np.where(
                abs(diff[:, 1]+2*t*diff[:, 2])>1e-30, diff[:, 1]+2*t*diff[:, 2],1e-30)
        ratio = (diff[:, 1]+2*t*diff[:,2])/slopeh
        good = (abs(t)<.60) & (ratio>.23) & (ratio<4.4)
        ok[keep] = good
        sel = np.flatnonzero(keep)[good]
        last[sel] += h[sel]*t[good]
        amp[sel] = (ratio*slope)[good]
        h[sel] *= .16 if level==0 else .11
    return last, amp, ok


def jump_root_batch(q, anchors, a, lo, hi, yl, yh, its):
    lo, hi, yl, yh = (np.asarray(v).copy() for v in [lo, hi, yl, yh])
    anc = np.asarray(anchors).copy()
    for _ in range(its):
        mid = (lo+hi)*.5
        anc[:,a] = mid
        yy = q(anc)
        side = abs(yy-yl) < abs(yy-yh)
        lo[side] = mid[side]
        hi[~side] = mid[~side]
        yl[side] = yy[side]
        yh[~side] = yy[~side]
    return (lo+hi)*.5, yh-yl, hi-lo


def compact_trace(q,a,anchor,cen,amp,wid,maxcost):
    d=q.d
    if maxcost<18+12*d or abs(amp)<1e-30:
        return None
    axes=np.flatnonzero(np.arange(d)!=a)
    signed=np.where(anchor[axes]<.5,1.,-1.)
    dz=signed*min(.092,max(.014,.58*min(cen,1-cen)))
    lo=np.full(d-1,cen)
    hi=lo.copy()
    yl=np.zeros(d-1)
    yh=yl.copy()
    ans=np.zeros(d-1)
    width=np.ones(d-1)
    ok=np.zeros(d-1,bool)
    base=q.used
    ac=np.tile(anchor,(d-1,1))
    for attempt in range(2):
        take=np.flatnonzero(~ok)
        if not len(take):
            break
        rad=min(.31,max(.049,np.max(abs(dz[take]))*(2.1 if attempt==0 else 3.8)))
        grid=np.linspace(max(0.,cen-rad),min(1.,cen+rad),7)
        ac[take,axes[take]]=anchor[axes[take]]+dz[take]
        vals=q(np.array([axis_points(ac[j],a,grid) for j in take]))
        rr=np.diff(vals,axis=1)/amp
        med=np.median(rr,axis=1)
        q0=(grid[1:]+grid[:-1])*.5
        merit=np.minimum(abs(rr-1),abs((rr-med[:,None])-1))
        merit+=.16*abs(q0-cen)[None,:]/rad
        merit[rr<.28] = np.inf
        jj=np.argmin(merit,axis=1)
        gt = np.min(merit,axis=1)<.85
        ids=take[gt]
        jj=jj[gt]
        if len(ids):
            h0=vals[np.flatnonzero(gt),jj]
            h1=vals[np.flatnonzero(gt),jj+1]
            its=min(16 if d<=5 else 14,(maxcost-(q.used-base)-d*8-17)//len(ids))
            its=max(5,its)
            rr,va,wi=jump_root_batch(q,ac[ids],a,grid[jj],grid[jj+1],h0,h1,its)
            yes = (va/amp>.23)&(va/amp<4.2)
            ix=ids[yes]
            ans[ix]=rr[yes]
            width[ix]=wi[yes]
            ok[ix]=True
        if ok.all():
            break
        if q.used-base+11*np.sum(~ok)+22>maxcost:
            return None
        dz[~ok] *= -.48
    if not ok.all():
        return None
    nn=np.zeros(d)
    nn[a]=1.
    v0,v1=q(axis_points(anchor,a,[cen-wid*.5,cen+wid*.5]))
    root,amp0,ww=jump_root_batch(q,anchor[None],a,[cen-wid*.5],[cen+wid*.5],[v0],[v1],12)
    nn[axes]=(root[0]-ans)/dz
    bound=root[0]-.5+(anchor[axes]-.5)@nn[axes]
    scale=max(6e-5,4*width.max()*(1+np.linalg.norm(nn,1)))
    if scale>0.008:
        return None
    qp=q.sobol(9)
    qp[4:]=.68*anchor+.32*qp[4:]
    loc=.5+bound-(qp[:,axes]-.5)@nn[axes]
    take=(loc>scale)&(loc<1-scale)
    if np.sum(take)<3:
        return None
    vv=q(np.array([axis_points(z,a,[c-scale,c+scale]) for z,c in zip(qp[take],loc[take])]))
    dv=vv[:,1]-vv[:,0]
    ok=(dv/amp0[0]>.21)&(dv/amp0[0]<4.7)
    if ok.sum()<len(dv)-1:
        return None
    return Plane(nn,bound,amp0[0],abs(amp0[0]),scale,float(np.max(abs(dv/amp0[0]-1))))


def trace_feature(q, a, anchor, data, scale, maxcost):
    d = q.d
    used = q.used
    kind, x0, x1, val, yl, yh = data
    # Check for coordinate-aligned surfaces before spending queries on tilts.
    if kind == "jump":
        if q.left < 8 or maxcost < 8:
            return None
        center, v, width = jump_root_batch(q, anchor[None], a, [x0],[x1],[yl],[yh], 8)
        cen, amp, wid = center[0], v[0], width[0]
        if abs(amp) < max(.23*abs(val), 4e-6*scale):
            return None
        hit=anchor.copy()
        hit[a]=cen
        q.crossings.append((hit,a,float(abs(amp))))
    else:
        cen, amp, ok = kink_root_batch(q, anchor[None], a, [x0], x1, val, 3)
        if not ok[0]:
            return None
        cen, amp, wid = cen[0], amp[0], max(4e-7, .0006*x1)
    ax = np.arange(d) != a
    n = np.zeros(d)
    n[a] = 1
    valid = q.sobol(3)
    valid[:,a] = cen
    if kind == "jump":
        hh = max(wid*1.4, 3e-6)
        grid = np.clip(cen + hh*np.array([-1,1]),0,1)
        vy = q(np.array([axis_points(z,a,grid) for z in valid]))
        ratio = (vy[:,1]-vy[:,0])/amp
        axis_ok = np.all(abs(ratio)>.145) and np.all(abs(ratio)<7.5)
        if axis_ok:
            its = 22 if d<=3 else 16
            ans, vs, w = jump_root_batch(q, anchor[None], a,[cen-.5*wid],[cen+.5*wid],
                                         q(axis_points(anchor,a,[cen-.5*wid])),
                                         q(axis_points(anchor,a,[cen+.5*wid])),its)
            var = np.max(abs(vy[:,1]-vy[:,0]-vs[0])) / max(abs(vs[0]),1e-30)
            return Plane(n, ans[0]-.5, vs[0], abs(vs[0]), w[0], var)
    else:
        roots, vv, oks = kink_root_batch(q, valid, a, np.repeat(cen,3), 8*wid, amp, 1)
        if np.all(oks) and np.max(np.abs(roots-cen)) < 1.3*wid:
            rr,_,ok = kink_root_batch(q, anchor[None], a, [cen], 5*wid, amp, 1)
            if ok[0]:
                cen = rr[0]
            return Plane(n, cen-.5, 0., abs(amp), wid)
        if d > 3:
            return None

    # Independently displace the other coordinates and measure the crossing.
    if kind=="jump" and d>=5:
        return compact_trace(q,a,anchor,cen,amp,wid,maxcost-(q.used-used))
    if q.used-used+ (d-1)*13 > maxcost or min(cen,1-cen) < .006:
        return None
    anc = np.tile(anchor, (d-1, 1))
    idx = np.flatnonzero(ax)
    shift = (.030 if d==2 else .052 if d==3 else .16) if kind=="jump" else (.07 if d==2 else .15)
    delta = np.where(anchor[ax] < .5, 1., -1.) * shift
    radius = (min(.31,max(.09,min(cen,1-cen)*.84)) if d>=5 else
              min(.19, max(.052, min(cen,1-cen)*(.20 if kind=="jump" else .49))))
    for phase in range(3 if d==2 else 2):
        anc[np.arange(d-1),idx] = anchor[ax]+delta
        grid = np.linspace(max(0,cen-radius), min(1,cen+radius), 15 if kind=="kink" else 9)
        vals = q(np.array([axis_points(z,a,grid) for z in anc]))
        if kind == "jump":
            raw = np.diff(vals,axis=1)/amp
            rat = raw.copy()
            rat[:,1:-1] -= .5*(raw[:,:-2]+raw[:,2:])
            rat[:,0] -= np.median(raw[:,1:4],axis=1)
            rat[:,-1] -= np.median(raw[:,-4:-1],axis=1)
            use = (abs(rat-1)<abs(raw-1))
            rat = np.where(use,rat,raw)
            ok = (rat>.40)&(rat<1.65)&(raw>.35)
            poss = np.where(ok, abs(rat-1)+.13*np.abs((grid[1:]+grid[:-1])*.5-cen)/radius, np.inf)
            good = np.any(ok,axis=1)
            j = np.argmin(poss,axis=1)
        else:
            hh = grid[1]-grid[0]
            ddy = np.diff(vals, n=2, axis=1)
            r = ddy/(amp*hh)
            k = np.argmax(r,axis=1)
            k2 = np.clip(k+np.where(r[np.arange(d-1),np.minimum(k+1,r.shape[1]-1)]>
                                    r[np.arange(d-1),np.maximum(k-1,0)],1,-1),0,r.shape[1]-1)
            v1 = r[np.arange(d-1),k]
            v2 = np.where(k==k2, 0., np.maximum(0.,r[np.arange(d-1),k2]))
            pred = (v1*grid[k+1]+v2*grid[k2+1])/np.maximum(v1+v2,1e-20)
            good = (v1>.27)&(v1<3)
        if np.all(good):
            break
        if phase==(2 if d==2 else 1) or q.used-used+(d-1)*30>maxcost:
            return None
        delta = np.where(good,delta,-.67*delta)
    if kind == "jump":
        target = 24 if d<=3 else 15
        its = min(target, (maxcost-(q.used-used)-14)//d)
        if its < 7:
            return None
        rs, vs, ws = jump_root_batch(q, np.vstack([anchor, anc]), a,
                     np.r_[cen-wid*.5,grid[j]], np.r_[cen+wid*.5,grid[j+1]],
                     np.r_[q(axis_points(anchor,a,[cen-wid*.5])),vals[np.arange(d-1),j]],
                     np.r_[q(axis_points(anchor,a,[cen+wid*.5])),vals[np.arange(d-1),j+1]], its)
        if np.any(vs/amp<.23) or np.any(vs/amp>4.2):
            return None
        cen, wid = rs[0], np.max(ws)
        rs = rs[1:]
    else:
        if q.used-used+(d-1)*18>maxcost:
            return None
        rs, vs, oks = kink_root_batch(q, anc, a, pred, 1.48*hh, amp, 3)
        if not np.all(oks):
            return None
        wid = max(wid,hh*.00038)
    n[ax] = (cen-rs)/delta
    b = cen-.5 + (anchor[ax]-.5)@n[ax]
    # Validate the fitted affine geometry on independently chosen crossings.
    valanc = np.vstack([valid, np.tile(anchor,(3,1))])
    valanc[3:,ax] = .72*anchor[ax]+.28*valid[:,ax]
    r = b+.5 - (valanc[:,ax]-.5)@n[ax]
    take = (r>.001)&(r<.999)
    if np.sum(take)<2:
        return None
    if kind=="jump":
        hh = min(.004,max(8*wid*(1+np.linalg.norm(n,1)), 2.5e-6 if d<=3 else 5e-5))
        vals = q(np.array([axis_points(z,a,[u-hh,u+hh]) for z,u in zip(valanc[take],r[take])]))
        ratio = np.diff(vals,axis=1).ravel()/amp
        if np.sum((ratio>.24)&(ratio<4.2)) < max(2,len(ratio)-1):
            return None
        var = np.max(abs(np.r_[vs,(vals[:,1]-vals[:,0])]-np.median(vs))) / max(abs(amp),1e-30)
        return Plane(n,b,float(np.median(vs)),abs(amp),hh,var)
    rr,_,ok = kink_root_batch(q,valanc[take],a,r[take],max(2e-5,15*wid),amp,1)
    if not np.all(ok) or np.max(abs(rr-r[take]))>max(3e-6,4*wid):
        return None
    return Plane(n,b,0.,abs(amp),wid)


def parallel_scan(q, plane, planes, scale, limit):
    """A line joining extreme projections crosses all parallel hyperplanes."""
    d = q.d
    start = q.used
    ans = []
    n = plane.normal
    axis = np.argmax(np.abs(n))
    v = np.sign(n)
    v[abs(n)<1e-8*np.max(abs(n))] = 0
    rng = np.sum(abs(n))
    if limit < 50 or rng <= 0:
        return ans
    if plane.jump:
        return parallel_jumps(q,plane,planes,scale,limit)
    size = 37 if d<=3 else 29
    if plane.jump == 0:
        size = 33
    grid = np.linspace(0, 1, size)
    coords = lambda t: .5+(np.asarray(t)[:,None]-.5)*v
    def evaluate(t):
        x = coords(t)
        return q(x)-sum(p.control(x) for p in planes+ans)
    y = evaluate(grid)
    h = grid[1]-grid[0]
    metric = np.diff(y,n=4)
    mx = np.max(abs(metric))
    tried = 0
    while q.used-start+37 < limit and tried < 8:
        k = np.argmax(abs(metric))
        a0 = abs(metric[k])
        if a0 < max(scale*.0009, mx*.022) or a0<2.45*np.median(abs(metric)):
            break
        tried += 1
        metric[max(0,k-3):k+4] = 0
        lo, hi = max(0, grid[k+1]-h*.65), min(1,grid[k+3]+h*.65)
        f = localize(evaluate,lo,hi,a0,scale)
        if f is None:
            continue
        typ,z0,z1,coef,yy,zz = f
        if any(lo-.1*h < p.offset/rng+.5 < hi+.1*h for p in ans):
            continue
        if typ == 'jump':
            its = 23 if d<=3 else 17
            for _ in range(its):
                u = (z0+z1)*.5
                fu = evaluate([u])[0]
                if abs(fu-yy)<abs(fu-zz):
                    z0,yy=u,fu
                else:
                    z1,zz=u,fu
            t, slope, jump = (z0+z1)*.5, 0., (zz-yy)
            b = (t-.5)*rng
        else:
            if d > 3:
                continue
            zz = np.array([-2.5,-1.25,-.5,.5,1.25,2.5])
            c1 = np.linalg.inv(np.column_stack([np.ones(3),zz[:3],zz[:3]**2]))
            c2 = np.linalg.inv(np.column_stack([np.ones(3),zz[3:],zz[3:]**2]))
            rad = z1
            t = z0
            good = True
            for _ in range(3):
                if t-2.5*rad <= 0 or t+2.5*rad >= 1:
                    good = False
                    break
                vv = evaluate(t+zz*rad)
                vv = vv-vv[0]
                dd = c2@vv[3:]-c1@vv[:3]
                ix = -dd[0]/(dd[1]+1e-60)
                if abs(ix)>.55 or not .20 < dd[1]/(coef*rad) < 5:
                    good=False
                    break
                t += rad*ix
                rad *= .14
            if not good:
                continue
            jump,slope=0.,coef/rng*n[axis]
            b = (t-.5)*rng
        x = .4*q.sobol(5)+.6*coords([t])
        ob = (plane.precision*.8+1e-8)*np.linalg.norm(n,1)
        r = x[:,axis]+(b-(x-.5)@n)/n[axis]
        mask = (r>.0003)&(r<.9997)
        if np.sum(mask)<3:
            continue
        x,r=x[mask],r[mask]
        hh = min(.0018, max(2e-6,ob))
        if typ=='jump':
            yy = q(np.array([axis_points(z,axis,[u-hh,u+hh]) for z,u in zip(x,r)]))
            jr = (yy[:,1]-yy[:,0])*np.sign(n[axis])/jump
            if np.all((jr>.24)&(jr<4.2)):
                ans.append(Plane(n.copy(),b,jump,abs(jump),hh,np.max(abs(jr-1))))
        else:
            rr, amp, ok = kink_root_batch(q,x,axis,r,hh*6,slope,1)
            if np.all(ok) and np.max(abs(rr-r))<max(4*hh,2e-6):
                ans.append(Plane(n.copy(),b,0.,np.max(abs(amp)),hh))
        if len(ans)>=5:
            break
    return ans


def parallel_jumps(q, plane, planes, scale, limit):
    n = plane.normal
    rng = np.sum(abs(n))
    axis = int(np.argmax(abs(n)))
    d = q.d
    start = q.used
    size = min(129 if d==2 else 89 if d==3 else 53, max(28,int(limit*.41)))
    if size+28>limit:
        return []
    v = np.sign(n)
    v[abs(n)<1e-9*np.max(abs(n))]=0.
    def pos(t):
        return .5+(np.asarray(t)[:,None]-.5)*v
    ideas=[]
    t0=plane.offset/rng+.5
    grid=np.unique(np.r_[np.linspace(0.,1.,size),np.clip(t0+np.array([-2.,-1.,-.4,.4,1.,2.])/size,0.,1.)])
    x=pos(grid)
    y=q(x)
    blocked=[]
    trials=0
    while q.used-start+27 < limit and trials < 15:
        trials+=1
        ps=planes+ideas
        f=y-sum(p.control(x) for p in ps if p.variation<.24)
        h=np.diff(grid)
        s=np.diff(f)
        rate=s/h
        med=np.array([np.median(np.delete(rate[max(0,j-3):j+4],min(j,3)))
                      for j in range(len(s))])
        diff=s-med*h
        score=abs(diff)*np.minimum(1.4, abs(s)/(abs(diff)*.60+scale*1e-15))
        for j in blocked:
            score[j]=0.
        j=int(np.argmax(score))
        if score[j]<max(.00075*scale, 5.6*np.median(score)):
            break
        blocked.append(j)
        lo,hi=grid[j:j+2]
        fg,fh=f[j:j+2]
        if fg==fh:
            continue
        its=25 if d<=3 else 18
        for _ in range(its):
            mid=(lo+hi)*.5
            pp=pos([mid])
            fm=q(pp)[0]-sum(p.control(pp)[0] for p in ps if p.variation<.24)
            if abs(fm-fg)<abs(fm-fh):
                lo,fg=mid,fm
            else:
                hi,fh=mid,fm
        t=(lo+hi)*.5
        amp=fh-fg
        if abs(amp) < max(.19*abs(diff[j]),scale*.00055):
            continue
        b=(t-.5)*rng
        if any(abs(p.offset*np.sign(p.normal@n)/np.linalg.norm(p.normal)-b/np.linalg.norm(n))<2e-5
               and abs(p.normal@n)>.9999*np.linalg.norm(p.normal)*np.linalg.norm(n) for p in ps):
            continue
        z=.40*q.sobol(6)+.60*pos([t])
        zz=z[:,axis]+(b-(z-.5)@n)/n[axis]
        mask=(zz>.0003)&(zz<.9997)
        if mask.sum()<2:
            z=.16*q.sobol(5)+.84*pos([t])
            zz=z[:,axis]+(b-(z-.5)@n)/n[axis]
            mask=(zz>.00015)&(zz<.99985)
        if mask.sum()<2:
            continue
        hh=min(.0018,max(3e-7 if d<=3 else 4e-5,plane.precision*rng*.68))
        yy=q(np.array([axis_points(p,axis,[zz0-hh,zz0+hh]) for p,zz0 in zip(z[mask],zz[mask])]))
        ja=(yy[:,1]-yy[:,0])*np.sign(n[axis])
        agreed=(ja/amp>.25)&(ja/amp<4)
        if sum(agreed) < max(2,len(agreed)-1):
            continue
        var=float(np.max(abs(ja[agreed]/amp-1)))
        ideas.append(Plane(n.copy(),b,amp,abs(amp),hh,var))
        if var<.24:
            blocked.remove(j)
        if len(ideas)>=11:
            break
    return ideas


def discover(q, limit, candidates, scale, max_planes=8, scan=None):
    planes = []
    start = q.used
    # Failed candidates can share the same structure on a different scan line.
    attempted = []
    totry = list(candidates)
    while totry:
        if q.d>=5 and not planes and not q.crossings and q.used-start>205:
            break
        priority, a, anchor, lo, hi, v = totry.pop(0)
        room = limit-q.used+start
        if room<54 or len(planes)>=max_planes:
            break
        guess = axis_points(anchor,a,[(lo+hi)*.5])[0]
        if any(p.normal[a] != 0 and lo-.001 < guess[a]-p.cut(guess)/p.normal[a] < hi+.001
               for p in planes if not p.jump):
            continue
        if any(a==aa and np.linalg.norm(an-anchor)<.12 and lo-.02<t<hi+.02 for aa,an,t in attempted):
            continue
        try:
            fixed = [p for p in planes if p.jump and p.variation < .20]
            def evaluate(t):
                x = axis_points(anchor,a,t)
                return q(x)-sum(p.control(x) for p in fixed)
            data = localize(evaluate, lo, hi, v, scale)
            if data is None:
                continue
            attempted.append((a,anchor,data[1]))
            if data[0]=="jump" and fixed:
                a1,b1,c1,d1,*_ = data
                yf = q(axis_points(anchor,a,[b1,c1]))
                data = (a1,b1,c1,d1,yf[0],yf[1])
            plane = trace_feature(q, a, anchor, data, scale, min(245, room-27))
            if plane is not None:
                if any(abs(p.normal@plane.normal)>.9999*np.linalg.norm(p.normal)*np.linalg.norm(plane.normal)
                       and abs(p.offset/np.linalg.norm(p.normal)-np.sign(p.normal@plane.normal)*
                               plane.offset/np.linalg.norm(plane.normal))<4e-5 for p in planes):
                    continue
                planes.append(plane)
                if plane.jump and not any(abs(p.normal@plane.normal)>.999*np.linalg.norm(p.normal)*np.linalg.norm(plane.normal)
                                          for p in planes[:-1]):
                    more = min(430 if q.d==2 else 325 if q.d==3 else 210,limit-q.used+start-25)
                    planes.extend(parallel_scan(q,plane,planes,scale,more))
                if scan is not None and plane.jump:
                    pts,vals = scan
                    clean = vals-sum(p.control(pts) for p in planes if p.jump and p.variation<.2)
                    totry = line_candidates(pts,clean,scale)
        except BudgetError:
            break
    return planes
