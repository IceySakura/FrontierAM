"""Route the query budget using measured complement and marginal responses."""
from __future__ import annotations

import numpy as np

from dynamics import (best_context, conditional_moves, hyper_dynamics,
                      nonsym_dynamics, random_envelope)
from mnp import chain, optimize
from partition import cut_polarity, directed_repair
from repair import refine, uncross
from structure import cscale, exact_quadratic, modular_complement_test


def context_scales(search, grads):
    G = np.array(grads)
    L = np.min(G,axis=0)
    U = np.max(G,axis=0)
    span = U-L
    floor = max(1e-10,np.median(span)*.19)
    mag = np.maximum(span,np.maximum(np.abs(G).mean(axis=0)*.55,floor))
    lo = np.maximum(U+.30*mag,.15*mag)
    hi = np.minimum(L-.26*mag,-.15*mag)
    search.set_endpoints(lo,hi)


def anchor(search, p):
    o,n = search.o,search.n
    r = search.rng.permutation(n)
    return sum(o.bits[i] for i in r[:int(round(p*n))])


def endpoint_profile(search):
    o,n = search.o,search.n
    r = np.random.default_rng(n * 1777 + o.budget * 89)
    ids = r.choice(n,min(19,n),replace=False)
    a = o.query([o.bits[i] for i in ids])
    b = o.query([o.full ^ o.bits[i] for i in ids])
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        return False
    d = a+b
    if np.any(d <= 0) or np.any(b <= 0):
        return False
    rho = b/d
    _, count = np.unique(np.round(rho,7),return_counts=True)
    cc = np.corrcoef(np.log(d),np.log(b))[0,1]
    return bool(np.max(count) <= max(3,len(a)//5) and
                np.quantile(rho,.90)<.43 and .13<np.median(rho)<.33 and cc>.91)


def interior_route(search):
    o,n = search.o,search.n
    start_rng = search.rng.bit_generator.state
    if modular_complement_test(search):
        search.endpoints()
        search.test_structure()
        search.quadratic = search.symmetric and exact_quadratic(search)
        if search.quadratic:
            cut_polarity(search)
        elif search.symmetric:
            hyper_dynamics(search)
        else:
            nonsym_dynamics(search)
        return
    if endpoint_profile(search):
        search.rng.bit_generator.state = start_rng
        search.endpoints()
        search.test_structure()
        if o.budget >= 8*n:
            from moments import moment_optimize
            moment_optimize(search)
            return
        nonsym_dynamics(search)
        return
    search.width = np.ones(n)
    peak, env = random_envelope(search)
    if env[1] < 1.03 * env[5]:
        search.endpoints()
        optimize(o,search.base_scores[0],o.remaining()-n//2,search.width)
        search.polish(o.remaining())
        return
    p = np.clip(peak - .025,.23,.59)
    s = anchor(search,p)
    g = search.frame(s)
    if not np.all(np.isfinite(g)):
        return
    gs = [g]
    t = o.full ^ s
    h = search.frame(t)
    if not np.all(np.isfinite(h)):
        return
    gs.append(h)
    context_scales(search,gs)
    u = (g+h)/2
    d = search.width
    search.scan([g/d**.4,h/d**.4,u/d**.45,u/d,g/d,h/d,
                 cscale(g/d) + .55*cscale(h/d)],grid=6,lo=.24,hi=.77,extra=(-3,3))
    if o.remaining() >= n+n//2:
        v = .65*cscale(g/d**.55) + .35*cscale(h/d**.55)
        bas = chain(o,np.argsort(v))
        if np.all(np.isfinite(bas)):
            context_scales(search,gs+[bas])
    phase = 0
    before = o.value
    while o.remaining() > n + n//2 and phase < (2 if o.budget==6*n else 5):
        s = o.best
        if o.value >= 0 or s in search.frames:
            s = search.best_interior(.19)
            known = [z for z in o.cache if .20*n<=z.bit_count()<=.80*n and z not in search.frames]
            if known:
                s = best_context(search,known,search.frames,novelty=.025)
        if s in search.frames or s in (0,o.full):
            break
        g = search.frame(s)
        if not np.all(np.isfinite(g)):
            return
        gs.append(g)
        context_scales(search,gs)
        conditional_moves(search,s,g,count=6,dim_type="nonlinear")
        uncross(search,min(o.remaining()//8,n//12))
        phase += 1
        if o.value < 0 and (o.best == s or (o.value-before >= -.0002*sum(search.width) and phase>=3)):
            break
        before = o.value
    if o.remaining() >= 2*n and o.best in (0,o.full):
        search.endpoints()
        optimize(o,search.base_scores[0],o.remaining()-n//3,search.width)
    if o.remaining() >= n+n//3 and o.best not in (0,o.full):
        directed_repair(search,1)
    search.polish(min(o.remaining(), n+n//4))
    if o.remaining() > n//3:
        refine(search,o.remaining(),thorough=o.budget>=8*n)
        search.polish(o.remaining())
