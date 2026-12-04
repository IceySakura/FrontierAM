"""Scout discontinuities with line probes and validate planar jump models."""

from dataclasses import dataclass
import math

import numpy as np


def crossings(oracle, axis, anchors, t, values, sd, max_candidates=48):
    """Return refined brackets for jumps on a collection of parallel lines.

    `anchors` holds one point per line; values[j] is the sampled trace on line j.
    """
    change = np.diff(values, axis=1)
    ext = np.pad(change, ((0, 0), (2, 2)), mode="edge")
    base = (ext[:, 1:-3] + ext[:, 3:-1])*0.5
    score = np.abs(change-base)
    score[:, 0] = np.abs(change[:, 0] - (2*change[:, 1] - change[:, 2]))
    score[:, -1] = np.abs(change[:, -1] - (2*change[:, -2] - change[:, -3]))
    score /= .25*sd + .4*np.abs(base)
    # Exclude immediate neighbors until the stronger of the two has been tested.
    good = np.ones_like(score, dtype=bool)
    for u in (1, 2):
        good[:, u:] &= score[:, u:] >= (1.00000001 if u==1 else .92)*score[:, :-u]
        good[:, :-u] &= score[:, :-u] >= (1 if u==1 else .92)*score[:, u:]
    ll, ii = np.where(good & (score > .018))
    priority = np.argsort(-score[ll, ii])[:max_candidates]
    ll, ii = ll[priority], ii[priority]
    a = anchors[ll].copy()
    ax = np.broadcast_to(axis, (len(anchors),))[ll]
    lo, hi = t[ii].copy(), t[ii+1].copy()
    yl, yr = values[ll, ii].copy(), values[ll, ii+1].copy()
    coarse = hi-lo
    slope = base[ll, ii]/coarse
    # Selection is based on differences from the estimated smooth background.
    # Track at two scales: a smooth discrepancy contracts as the bracket shrinks.
    for j in range(8):
        if not len(lo):
            break
        p = a.copy()
        mid = (lo+hi)*.5
        p[np.arange(len(p)), ax] = mid
        m = oracle(p)
        dl = m-yl - slope*(mid-lo)
        dr = yr-m - slope*(hi-mid)
        right = np.abs(dr) > np.abs(dl)
        lo, hi = np.where(right, mid, lo), np.where(right, hi, mid)
        yl, yr = np.where(right, m, yl), np.where(right, yr, m)
        if j in (3, 5, 7):
            delta = np.abs(yr-yl - (hi-lo)*slope)
            sufficient = delta > (.018 if j == 7 else .009)*sd
            sufficient &= delta > (2.7 if j == 3 else 3.5)*np.abs(slope)*(hi-lo)
            a, ax, lo, hi, yl, yr, slope, coarse = (
                v[sufficient] for v in (a, ax, lo, hi, yl, yr, slope, coarse)
            )
    a[np.arange(len(a)), ax] = (lo+hi)*.5
    return a, ax, lo, hi, yl, yr


def bisect(oracle, a, vector, lo, hi, yl, yr, jump, iterations):
    """Refine sign-consistent brackets around a jump, jointly in each round."""
    lo, hi, yl, yr = [np.array(v, ndmin=1, copy=True) for v in (lo, hi, yl, yr)]
    for _ in range(iterations):
        mid = (lo+hi)*.5
        f = oracle(a + mid[:, None]*vector)
        right = (f - (yl+yr)*.5)*jump < 0
        lo, hi = np.where(right, mid, lo), np.where(right, hi, mid)
        yl, yr = np.where(right, f, yl), np.where(right, yr, f)
    return (lo+hi)*.5, yr-yl


def cube_positive_part(w, b, power=0):
    """E[(w.X-b)_+**power] for independent unit-uniform coordinates X."""
    w = np.array(w, dtype=np.longdouble)
    b = np.longdouble(b) - np.minimum(w, 0).sum()
    w = np.abs(w)
    # Average analytically over large widths, numerically integrate only the
    # vanishingly small widths when cancellation would be extreme.
    active = w > 1e-7*w.max(initial=0)
    b -= .5*w[~active].sum()
    w = w[active]
    high = w.sum()
    flip = power == 0 and b < high*.5
    t = b if flip else high-b
    if t <= 0 and power == 0:
        return float(flip)
    d = len(w)
    if d == 0:
        return float(b < 0) if power == 0 else float(max(0, -b)**power)
    nodes = np.array([0], dtype=np.longdouble)
    signs = np.array([1], dtype=np.longdouble)
    for v in w:
        nodes = np.r_[nodes, nodes+v]
        signs = np.r_[signs, -signs]
    local = (signs * (np.maximum(0, t-nodes)**(d+power))).sum(dtype=np.longdouble)
    scale = (math.factorial(d+power)/math.factorial(power))*w.prod()
    # Re-evaluate with scalar multiprecision if long-double lost digits.
    if abs(scale) < 1e-10*max(0., t)**(d+power):
        from decimal import Decimal, localcontext
        with localcontext() as ctx:
            ctx.prec = 52
            exact_t = Decimal(str(t))
            weights = [Decimal(str(v)) for v in w]
            exact_scale = Decimal(math.factorial(d+power)//math.factorial(power))
            exact_nodes = [(Decimal(0), 1)]
            for wp in weights:
                exact_nodes += [(ni+wp, -s) for ni, s in exact_nodes]
                exact_scale *= wp
            local = sum(s*(exact_t-ni)**(d+power) for ni, s in exact_nodes if ni < exact_t)
            q = float(local/exact_scale)
    else:
        q = float(local/scale)
    return min(1, max(0, 1-q if flip else q)) if power == 0 else max(0., q)


@dataclass
class Jump:
    normal: np.ndarray
    offset: float
    height: float
    varying: bool = False

    def __call__(self, x):
        return self.height*(x @ self.normal > self.offset)

    def integral(self):
        return self.height*cube_positive_part(self.normal, self.offset)


def cut_anchors(normal, offset, count, rng):
    """Random, well separated points across a planar section of the cube."""
    d = len(normal)
    j = np.argmax(np.abs(normal))
    s = rng.random((max(256, count*40), d))
    s[:, j] = 0
    s[:, j] = (offset - s @ normal)/normal[j]
    s = s[np.all((s > .014) & (s < .986), axis=1)]
    if len(s) < count:
        # Rejection sampling is poor for small corner sections. Move inside
        # the section by hit-and-run steps from a known feasible point.
        b = (normal<0).astype(float)
        step = 1-2*b
        tau = (offset-b@normal)/(step@normal)
        margin = min(.012,.17*tau,.17*(1-tau))
        if margin <= .000015:
            return None
        center = b+tau*step
        pts = [center.copy()]
        for k in range(11*count + 3*d):
            v = rng.normal(size=d)
            v -= (v@normal)*normal
            inds = abs(v) > 1e-14
            ulo = (margin-center[inds])/v[inds]
            uhi = (1-margin-center[inds])/v[inds]
            lo,hi = np.max(np.minimum(ulo,uhi)), np.min(np.maximum(ulo,uhi))
            if lo < hi:
                center = center+rng.uniform(lo,hi)*v
            if k>3*d and k%3==0:
                pts.append(center.copy())
        s = np.r_[s,pts]
    ix = [np.argmax(np.min(np.minimum(s, 1-s), axis=1))]
    ds = np.full(len(s), np.inf)
    for _ in range(1, count):
        ds = np.minimum(ds, np.sum((s-s[ix[-1]])**2, axis=1))
        ix.append(np.argmax(ds))
    return s[ix]


def validate_plane(oracle, normal, offset, height, sd, rng, tolerance=.002, rounds=15,
                   skip=(), varying_allowed=False):
    d = len(normal)
    x = cut_anchors(normal, offset, d+4, rng)
    if x is None:
        return None
    vect = np.broadcast_to(normal, x.shape)
    tolerance = min(tolerance,.75*np.min(np.minimum(x,1-x)))
    l = np.full(len(x), -tolerance)
    r = -l
    yl, yr = oracle(np.concatenate([x+l[:, None]*vect, x+r[:, None]*vect])).reshape(2, -1)
    if skip:
        yl -= contribution(skip, x+l[:, None]*vect)
        yr -= contribution(skip, x+r[:, None]*vect)
    axis = np.argmax(abs(normal))
    coordinate = abs(normal[axis]) > .99998
    flexible = coordinate or varying_allowed
    if flexible:
        keep = np.abs(yr-yl) > max(.045*abs(height), .003*sd)
    else:
        keep = np.abs(yr-yl-height) <= .22*abs(height) + tolerance*2.0*sd
    if keep.sum() < d+2:
        return None
    x, vect, l, r, yl, yr = [v[keep] for v in (x, vect, l, r, yl, yr)]
    def probe(p):
        y = oracle(p)
        return y-contribution(skip, p) if skip else y
    orig = yr-yl
    t, h = bisect(probe, x, vect, l, r, yl, yr, orig if flexible else height, rounds)
    p = x+t[:, None]*vect
    cen = p.mean(axis=0)
    _, s, v = np.linalg.svd(p-cen, full_matrices=False)
    n = v[-1] * np.sign(v[-1] @ normal)
    b = float(n @ cen)
    if np.abs(p@n-b).max() > max(8e-7, tolerance*6/2**rounds):
        return None
    if coordinate and abs(n[axis]) > 1-5e-11:
        spread = np.ptp(p[:,axis])
        if spread < max(2e-6, tolerance*4/2**rounds):
            n = np.eye(d)[axis]*np.sign(n[axis])
            b = float(np.median(p@n))
    amp = np.median(h)
    varying = bool(np.max(np.abs(amp-h)) > .0007*abs(amp) + .00005*sd)
    if varying and not ((np.count_nonzero(n) == 1 or varying_allowed)
                        and np.median(abs(h)) > .003*sd
                        and np.all(abs(h) > .18*abs(orig))):
        return None
    return Jump(n, b, float(amp), varying)


def confirm_parallel(oracle, normal, offset, height, sd, rng, models, tol=.00003):
    """Validate an additional jump parallel to an already confirmed plane."""
    x = cut_anchors(normal, offset, 5, rng)
    if x is None:
        return None
    vec = np.broadcast_to(normal, x.shape)
    tol = min(tol,.7*np.min(np.minimum(x,1-x)))
    p = np.r_[x-tol*vec, x+tol*vec]
    y = oracle(p)-contribution(models, p)
    yl, yr = y.reshape(2, -1)
    coordinate = np.count_nonzero(normal)==1
    if coordinate:
        valid = abs(yr-yl) > max(.026*abs(height),.0013*sd)
    else:
        valid = abs(yr-yl-height) < .11*abs(height)+.001*sd
    if np.count_nonzero(valid) < 4:
        return None

    def probe(p):
        return oracle(p)-contribution(models, p)

    x, vec, yl, yr = [v[valid] for v in (x, vec, yl, yr)]
    l = np.full(len(yl), -tol)
    r = -l
    original = yr-yl
    t, h = bisect(probe, x, vec, l, r, yl, yr, original if coordinate else height, 9)
    b = offset + np.median(t)
    amp = np.median(h)
    varying = bool(max(abs(amp-h)) > .0005*abs(amp)+.00002*sd)
    if max(abs(t-np.median(t))) > 1.3e-6 or (varying and
            (not coordinate or np.any(abs(h) < .6*abs(original)))):
        return None
    return Jump(normal, float(b), float(amp), varying)


def follow_parallel(oracle, models, sd, rng, reserve=1020, limit=8, samples=45):
    """Search across the cube along previously validated normals."""
    if not models or oracle.left < reserve+samples+75 or len(models) >= limit:
        return
    normals = []
    for m in models:
        if all(abs(m.normal@v)<.9998 for v in normals):
            normals.append(m.normal)
    d = len(normals[0])
    t = np.linspace(0, 1, samples)
    for n in normals:
        if len(models) >= limit or oracle.left < reserve+samples+75:
            break
        base = (n<0).astype(float)
        vector = 1-2*base
        span = vector@n
        x = base + t[:, None]*vector
        f = oracle(x)
        tested = []
        for _ in range(2):
            if oracle.left < reserve+75 or len(models) >= limit:
                break
            z = f-contribution(models, x)
            signal = max(.24*sd,min(sd,np.std(z)))
            dif = np.diff(z)
            prev = np.r_[dif[0],dif[:-1]]
            aft = np.r_[dif[1:],dif[-1]]
            pv2 = np.r_[dif[0],dif[0],dif[:-2]]
            af2 = np.r_[dif[2:],dif[-1],dif[-1]]
            smooth = (prev+aft)*(2/3)-(pv2+af2)/6
            smooth = np.where(abs(dif-smooth)>abs(dif-(prev+aft)*.5)*2.5,
                              (prev+aft)*.5,smooth)
            ranking = np.argsort(-abs(dif-smooth))
            if oracle.left < reserve+140:
                ranking = ranking[:4]
            # Track plausible jumps on the reference line at successively
            # smaller scales, including closely spaced consecutive jumps.
            a = []
            for i in ranking:
                if len(a) >= 13 or abs(dif[i]-smooth[i]) < .0021*signal:
                    break
                if not any(abs(i-j)<.5 for j in tested):
                    a.append(i)
            if not a:
                break
            tested.extend(a)
            a = np.array(a)
            lo = t[a].copy()
            hi = t[a+1].copy()
            yl = z[a].copy()
            yr = z[a+1].copy()
            slope = smooth[a]*(samples-1)
            for m in range(14):
                mid = (lo+hi)*.5
                p = base+mid[:, None]*vector
                y = oracle(p)-contribution(models, p)
                kd = np.abs(yr-y-slope*(hi-mid)) > np.abs(y-yl-slope*(mid-lo))
                lo, hi = np.where(kd, mid, lo), np.where(kd, hi, mid)
                yl, yr = np.where(kd, y, yl), np.where(kd, yr, y)
                if m == 4 or m == 8:
                    good = abs(yr-yl) > np.maximum(.0021*signal, 2.0*abs(slope)*(hi-lo))
                    lo, hi, yl, yr, slope = [v[good] for v in (lo, hi, yl, yr, slope)]
                    if not len(lo):
                        break
            for i in np.argsort(-abs(yr-yl)):
                if oracle.left < reserve+60 or len(models) >= limit:
                    break
                b = base@n + (lo[i]+hi[i])*.5*span
                if any(abs(abs(m.normal@n)-1) < 3e-5 and
                       abs(m.offset - (m.normal@n)*b) < 1e-5 for m in models):
                    continue
                jump = confirm_parallel(oracle, n, b, yr[i]-yl[i], sd, rng, models,
                                        tol=(.000018 if d==2 else .00004))
                if jump is not None:
                    models.append(jump)


def guess_plane(oracle, point, axis, lo, hi, yl, yr, sd, rng, models):
    """Estimate a tangent plane by binary searches on small coordinate circles."""
    d = len(point)
    amp = yr-yl
    if abs(amp) < .014*sd:
        return None
    e = np.eye(d)
    a = point.copy()
    a[axis] = 0.0

    def probe(p):
        y = oracle(p)
        return y-contribution(models, p) if models else y

    if models:
        yl -= contribution(models, (a+lo*e[axis])[None])[0]
        yr -= contribution(models, (a+hi*e[axis])[None])[0]
        amp = yr-yl
    center, local = bisect(probe, a[None], e[axis:axis+1], lo, hi, yl, yr, amp, 11)
    point = a + center[0]*e[axis]
    # First try already confirmed orientations, for nearby parallel boundaries.
    for m in models:
        if abs(m.normal[axis]) < .07:
            continue
        sg = np.sign(amp*m.normal[axis])
        n = m.normal*sg
        b = float(point@n)
        test = confirm_parallel(oracle, n, b, abs(local[0]), sd, rng, models)
        if test is not None:
            return test
    margin = np.minimum(point, 1-point)
    if margin[axis] < 2e-6:
        return None
    # Coordinate-dependent radii let the probe stay interior at shallow crossings.
    radius = np.minimum(margin*.8, np.clip(.006*abs(amp)/sd, .0002, .006))
    radius = np.maximum(radius, 1e-7)
    yy = probe(point + np.array([-1, 1])[:, None]*radius[axis]*e[axis])
    if abs(yy[1]-yy[0]-amp) > .23*abs(amp):
        return None
    mid_y = (yy[0]+yy[1])*.5
    others = np.flatnonzero(np.arange(d)!=axis)
    l = np.zeros(d-1)
    h = np.full(d-1, np.pi)
    er = radius[:, None]*e
    for _ in range(10):
        mid = (l+h)*.5
        p = point + np.cos(mid)[:, None]*er[axis] + np.sin(mid)[:, None]*er[others]
        y = probe(p)
        update = (y-mid_y)*amp > 0
        l, h = np.where(update, mid, l), np.where(update, h, mid)
    theta = np.clip((l+h)*.5, .0013, np.pi-.0013)
    n = np.empty(d)
    n[axis] = 1.
    n[others] = -1/np.tan(theta) * (radius[axis]/radius[others])
    n[others[(l <= np.pi/2+4e-15)&(h >= np.pi/2-4e-15)]] = 0
    n *= np.sign(amp)/np.linalg.norm(n)
    b = float(n@point)
    # The loose bracket is narrowed before estimating the plane globally.
    return validate_plane(oracle, n, b, abs(local[0]), sd, rng,
                          tolerance=.0045, rounds=14, skip=models)


def highdim_scout(oracle, d, rng, pilot_anchors=3, max_models=3):
    nt = 11
    t = np.linspace(0, 1, nt)
    m = d*pilot_anchors
    axes = np.repeat(np.arange(d), pilot_anchors)
    anchors = rng.uniform(.055, .945, (m, d))
    pts = np.broadcast_to(anchors[:, None, :], (m, nt, d)).copy()
    pts[np.arange(m), :, axes] = t[None]
    flat = pts.reshape(-1, d)
    vals = oracle(flat)
    sd = np.std(vals)
    if sd < 1e-13 * max(1, abs(np.mean(vals))):
        return flat, vals, []
    c = crossings(oracle, axes, anchors, t, vals.reshape(m, nt), sd, max_candidates=min(2*d+5, 20))
    models = []
    p, ax, lo, hi, yl, yr = c
    ranking = np.argsort(-np.abs(yr-yl))
    rejected = []
    max_cost = 34 + 10*(d-1) + (d+4)*16
    for i in ranking:
        if oracle.left < 1030 + max_cost or len(models) >= max_models or len(rejected) >= 3:
            break
        if min(np.minimum(p[i], 1-p[i])) < .005:
            continue
        if any(abs(p[i]@m.normal-m.offset) <= .0006 for m in models):
            continue
        if any(abs(abs(yr[i]-yl[i])-amp) < .004*sd and np.linalg.norm(p[i]-site)<.25
               for site, amp in rejected):
            continue
        jump = guess_plane(oracle, p[i], ax[i], lo[i], hi[i], yl[i], yr[i], sd, rng, models)
        if jump is not None:
            models.append(jump)
        else:
            rejected.append((p[i], abs(yr[i]-yl[i])))
    follow_parallel(oracle, models, sd, rng, reserve=936, limit=8, samples=53)
    return flat, vals, models


def find_planes_2d(oracle, crossings, sd, rng, total=6):
    points, axes, lo, hi, yl, yr = crossings
    val = yr-yl
    models = []
    for _ in range(total+3):
        if len(points) < 3 or len(models) >= total or oracle.left < 1000:
            break
        i, j = np.triu_indices(len(points), 1)
        vecs = points[i]-points[j]
        norms = np.linalg.norm(vecs, axis=1)
        cand = (norms > .21) & (np.abs(abs(val[i])-abs(val[j])) < .105*abs(val[i])+.0014*sd)
        if not cand.any():
            break
        i, j, vecs, norms = [z[cand] for z in (i, j, vecs, norms)]
        normals = vecs[:, ::-1].copy()
        normals[:, 0] *= -1
        normals /= norms[:, None]
        normals *= (np.sign(val[i])*np.sign(normals[np.arange(len(i)), axes[i]]))[:, None]
        offsets = np.einsum("ij,ij->i", points[i], normals)
        dist = points @ normals.T - offsets[None, :]
        amps = val[:, None]*np.sign(normals.T[axes])
        found = (np.abs(dist) < .0012) & (np.abs(amps - np.abs(val[i])) < .105*abs(val[i]) + .0014*sd)
        ranking = (found.sum(axis=0)-1.99)*np.sqrt(abs(val[i]))
        ranking[found.sum(axis=0) < 3] = -1
        if ranking.max(initial=-1) < 0:
            break
        loc = np.argmax(ranking)
        same = found[:, loc]
        center = points[same].mean(axis=0)
        _, _, v = np.linalg.svd(points[same]-center, full_matrices=False)
        n = v[-1]*np.sign(v[-1]@normals[loc])
        b = float(n@center)
        # Confirm with independently located crossings on the proposed plane.
        model = validate_plane(oracle, n, b, np.median(amps[same,loc]), sd, rng,
                               tolerance=.0009, rounds=14, skip=models)
        if model is not None:
            models.append(model)
        points, axes, val = points[~same], axes[~same], val[~same]
    if oracle.left>=1115 and len(points)>=5 and len(models)<total:
        i,j = np.triu_indices(len(points),1)
        delta = points[i]-points[j]
        norm = np.linalg.norm(delta,axis=1)
        sel = norm > .29
        if sel.any():
            vec = delta[sel,::-1].copy()
            vec[:,0] *= -1
            vec /= norm[sel,None]
            strength = abs(vec[:,axes]).T
            b = np.einsum("ij,ij->i",vec,points[i[sel]])
            good = (np.abs(points@vec.T-b)<.00066)&(strength>.22)
            known = np.zeros(len(b),dtype=bool)
            for m in models:
                same = vec@m.normal
                known |= (abs(same)>.99995)&(abs(b-same*m.offset)<.0011)
            score = np.where(known,0,good.sum(axis=0))
            k = np.argmax(score)
            if score[k]>=5:
                use = good[:,k]
                p = points[use]
                center = p.mean(axis=0)
                _,_,q = np.linalg.svd(p-center,full_matrices=False)
                n = q[-1]
                if n[np.argmax(abs(n))] < 0:
                    n = -n
                h = np.median(abs(val[use]))
                proposal = validate_plane(oracle,n,float(n@center),h,sd,rng,
                                          tolerance=.00085,rounds=14,skip=models,
                                          varying_allowed=True)
                if proposal is not None:
                    models.append(proposal)
    return models


def contribution(models, x):
    ans = np.zeros(len(x))
    for m in models:
        ans += m(x)
    return ans


def coordinate_splits(models, d):
    cuts = [[] for _ in range(d)]
    for m in models:
        if isinstance(m, Jump) and m.varying and np.count_nonzero(m.normal) == 1:
            j = np.argmax(abs(m.normal))
            cut = m.offset/m.normal[j]
            if .00001 < cut < .99999:
                cuts[j].append(cut)
    return [np.array(sorted([0.]+v+[1.])) for v in cuts]
