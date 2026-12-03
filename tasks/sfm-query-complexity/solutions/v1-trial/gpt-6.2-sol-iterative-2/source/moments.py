"""Complementary contextual moments for a rapidly saturating objective."""
from __future__ import annotations

import numpy as np

from dynamics import balanced_mask, best_context, conditional_moves, smooth_center
from mnp import optimize
from region import one_sided_regions
from repair import refine, uncross
from structure import cscale, kmeans
from partition import minimize_coarse


def moments_order(search, q0, q1, rate):
    w = search.width
    hi = search.high
    f0 = np.clip((q0-hi)/w, .00005, .99995)
    f1 = np.clip((q1-hi)/w, .00005, .99995)
    exps = np.linspace(1., 11., 201)
    r = np.clip(rate,.17,.83)
    moment = r ** exps + (1-r) ** exps
    order = np.interp(np.clip(f0+f1,1e-4,1.),moment[::-1],exps[::-1])
    # Correct for an imbalance in the local occupancy when both estimates
    # are well within the technically informative range.
    c = np.argmin(np.abs(f0[:,None]**(1/exps[None,:]) + f1[:,None]**(1/exps[None,:]) - 1.), axis=1)
    correction = .43 * np.clip(np.minimum(f0,f1)*20,0.,1.) * np.clip((1.-f0-f1)*5,0.,1.)
    eff = order * (1. - correction) + exps[c] * correction
    b = -hi / w
    raw = [1. / (eff + p) - b for p in (.7,1.1,1.6)]
    raw += [1. / (eff + 1.) - .6*b, 1. / (eff+1.) - 1.35*b, -eff]
    raw += [-eff - 3.3*b - .45*smooth_center(-eff,np.log(w))]
    return raw, eff


def moment_optimize(search):
    o,n = search.o,search.n
    p = .30
    low_s = balanced_mask(search,p)
    g0 = search.frame(low_s)
    g1 = search.frame(o.full ^ low_s)
    if np.any(~np.isfinite(g0)) or np.any(~np.isfinite(g1)):
        return
    fields, strength = moments_order(search,g0,g1,p)
    search.scan(fields,grid=5,lo=.19,hi=.81,extra=(-3,3))
    scan2 = []
    for j,v in enumerate(fields[:5]):
        ord_global = np.argsort(v)
        for prop in (.41,.5,.59):
            scan2.append(sum(o.bits[i] for i in ord_global[:round(prop*n)]))
        if j%2==1:
            for frac in (.42,.55):
                s = 0
                for part in np.array_split(np.argsort(search.width),max(5,n//29)):
                    local = np.argsort(v[part])[:round(frac*len(part))]
                    s |= sum(o.bits[i] for i in part[local])
                scan2.append(s)
    o.query(scan2)
    rem = o.remaining()
    if rem > n + n//3:
        ww = (search.width / np.median(search.width))**.24
        F = np.stack([.62*cscale(np.log(search.width)),cscale(strength),.33*cscale(search.mid/search.width)],axis=1)
        k = min(14,max(8,n//20))
        lab = kmeans(F,k,ww,search.rng,tries=3)
        groups = [o.from_mask(lab==j) for j in np.unique(lab)]
        minimize_coarse(search,groups,min(n//4,rem-n-n//4))
    s = o.best if o.best not in (0,o.full) else best_context(search,scan2,[low_s],.02)
    if (s^low_s).bit_count()<n//16 or s in search.frames:
        opts = [v for v in scan2 if (v^low_s).bit_count()>=n//9 and v not in search.frames and v in o.cache]
        if opts:
            s = best_context(search,opts,[low_s],.026)
    search.report("moments",o.used, s.bit_count(),o.value)
    tight = o.budget<8*n
    for it in range(2 if tight else 5):
        if s in search.frames or o.remaining()<n+25 or s in (0,o.full):
            break
        g = search.frame(s)
        if np.any(~np.isfinite(g)):
            break
        _,opts = conditional_moves(search,s,g,count=4,dim_type="nonlinear")
        if not tight and o.remaining()>n//3:
            uncross(search,min(n//8,o.remaining()//9))
        if o.best not in search.frames and o.best not in (0,o.full):
            s = o.best
        else:
            alt = [p for p in opts if all((p^a).bit_count()>=n//12 for a in search.frames)]
            if not alt or (it>=2 and o.value<0):
                break
            s = best_context(search,alt,search.frames,.026)
    if not tight and o.remaining()>2*n and o.value >= -.001 * sum(search.width):
        optimize(o,fields[1],o.remaining()-n//2,search.width)
    search.polish(min(o.remaining(),n+n//4))
    if o.remaining()>n//3:
        one_sided_regions(search,min(o.remaining(),n+n//3))
        refine(search,o.remaining(),thorough=not tight)
        search.polish(o.remaining())
