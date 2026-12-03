"""Budgeted, cached search for critically balanced submodular functions."""
import json
import os
import sys

import numpy as np

from oracle import BudgetEnd, Oracle
import profiles as pf
import groups as gr


def note(o, name):
    if os.environ.get("SFM_TRACE"):
        print(name, o.used, o.bestval, o.best.bit_count(), file=sys.stderr)


def greedy(o, order):
    out = np.empty(o.n)
    v = np.asarray(o.query(o.chain(order)))
    out[order] = np.diff(v)
    return out


def minnorm(columns):
    """Minimum norm in a small convex hull (Wolfe minor cycles)."""
    scale = max(1e-60, np.linalg.norm(columns[0]))
    a = np.asarray(columns, dtype=float) / scale
    active = [0]
    weights = np.ones(1)
    eps = 2e-12
    x = a[0]
    for _ in range(120):
        dots = a @ x
        j = int(np.argmin(dots))
        if j in active or dots[j] >= np.dot(x, x) - eps:
            break
        active.append(j)
        weights = np.r_[weights, 0.]
        while True:
            aa = a[active]
            dif = aa[1:] - aa[0]
            z = np.linalg.lstsq(dif.T, -aa[0], rcond=1e-11)[0]
            w = np.r_[1 - z.sum(), z]
            if np.all(w >= -eps):
                weights = np.maximum(0, w)
                weights /= weights.sum()
                x = weights @ aa
                break
            neg = w < -eps
            t = np.min(weights[neg] / (weights[neg] - w[neg]))
            weights = (1 - t) * weights + t * w
            keep = weights > eps
            active = [i for i, yes in zip(active, keep) if yes]
            weights = weights[keep]
            weights /= weights.sum()
    return x * scale


def weighted_minnorm(cols, weights):
    root = np.sqrt(weights)
    return minnorm([c / root for c in cols]) * root


def focused_chain(o, order, zero, allowance):
    path = o.chain(order)
    n = len(order)
    lo, hi = int(.11*n), int(.89*n)+1
    piv = sorted(set(range(lo, hi, max(2, n//max(8, allowance//2)))) |
                 set(range(max(1, zero-3), min(n, zero+4))))
    take = list(dict.fromkeys(path[j] for j in piv if path[j] not in o.cache))[:allowance]
    o.query(take)
    candidates = sorted((j for j in piv if path[j] in o.cache), key=lambda j: o.cache[path[j]])
    dense = [path[k] for rad in range(1, 18) for j in candidates[:4]
             for k in (j-rad, j+rad) if 0 < k < n and path[k] not in o.cache]
    o.query(list(dict.fromkeys(dense))[:min(o.left, max(0, allowance-len(take)))])


def probe_neighborhood(o, x):
    return np.asarray(o.query([x ^ b for b in o.bits])) - o.cache[x]


def descent(o, rng):
    """Parallel descent, followed by restricted sweeps on uncertain coordinates."""
    x = o.best
    ref = max(1.0, abs(o.bestval))
    threshold = ref * 5e-12
    priorities = None
    while o.left >= o.n:
        diff = probe_neighborhood(o, x)
        add, remove = 0, 0
        for i in np.flatnonzero(diff < -threshold):
            b = o.bits[i]
            if x & b:
                remove |= b
            else:
                add |= b
        if add and remove:
            o.query([x | add, x ^ remove, (x | add) ^ remove], partial=True)
        elif (add or remove) and (add or remove).bit_count() > 1:
            o.query([x ^ (add or remove)], partial=True)
        priorities = diff
        if o.best == x:
            break
        x = o.best
    if not o.left:
        return
    if priorities is None:
        priorities = np.zeros(o.n)
    if priorities.size and o.left >= .80*o.n and o.best:
        x = o.best
        q = min(o.n, o.left - 4)
        ii = np.argsort(priorities + 1e-10*rng.random(o.n))[:q]
        vals = o.query([x ^ o.bits[i] for i in ii])
        add = rem = 0
        for i, val in zip(ii, vals):
            b = o.bits[i]
            if val < o.cache[x] - threshold:
                if x & b:
                    rem |= b
                else:
                    add |= b
        o.query([x | add, x ^ rem, (x | add) ^ rem], partial=True)
        if not o.left:
            return
    order = np.argsort(priorities + 1e-10 * rng.random(o.n))
    for i in order:
        if not o.left:
            break
        o.query([o.best ^ o.bits[i]])
    if not o.left or not o.best:
        return
    # Safe to try groups even when all singleton changes are non-improving.
    x = o.best
    near = order[:min(o.n, max(10, o.left // 3))]
    candidates = [x ^ o.bits[i] ^ o.bits[j] for t, i in enumerate(near)
                  for j in near[max(t + 1, t):] if bool(x & o.bits[i]) == bool(x & o.bits[j])]
    o.query(candidates, partial=True)


def chain_search(o, weighted=False):
    n = o.n
    rng = np.random.default_rng(813373 + n * 591 + o.budget)
    perm = rng.permutation(n)
    a = greedy(o, perm)
    b = greedy(o, perm[::-1])
    cols = [a, b]
    note(o, "reverse")
    center = (a + b) * .5
    mag = np.abs(a) + np.abs(b)
    weights = np.maximum(.16*np.median(mag), mag) \
        if weighted and np.median(mag) > 1e-30 else np.ones(n)
    # Rank by the centered greedy gradient, whose two halves have opposite contexts.
    cols.append(greedy(o, np.argsort(center / np.sqrt(weights), kind="stable")))
    note(o, "center")
    for it in range(3 if o.budget < 9 * n else 7):
        if o.left < n:
            break
        x = weighted_minnorm(cols, weights)
        s = sum(o.bits[i] for i in np.flatnonzero(x < 0))
        if (s in o.cache and o.cache[s] - np.minimum(x, 0).sum()
                < 1e-9 * max(1, abs(o.bestval))):
            return
        order = np.argsort(x / weights, kind="stable")
        if (1.33*n < o.left < 1.90*n
                and (it >= 1 or o.budget >= 9*n)):
            focused_chain(o, order, int(np.sum(x < 0)), o.left - n - 6)
            note(o, "focused")
            break
        cols.append(greedy(o, order))
        note(o, "mnp")
        if o.bestval < 0 and o.left < (1.95 if o.budget < 9 * n else 2.8) * n:
            break
    descent(o, rng)
    note(o, "refine")


def quadratic_search(o):
    n = o.n
    rng = np.random.default_rng(51651 + n*173 + o.budget)
    upper = np.array(o.query(o.bits))
    lower = -np.array(o.query([o.full ^ b for b in o.bits]))
    width = np.maximum(upper - lower, 1e-13 * max(1., np.mean(np.abs(upper-lower))))
    mid = (upper + lower)*.5
    z = mid/width
    w = np.sqrt(width)
    X = pf.mask(o, mid < 0)
    if not (.17*n <= X.bit_count() <= .83*n):
        X = pf.mask(o, z < np.median(z))
    g = pf.gradient(o, X)
    m = (g-mid)/width
    pf.ranks(o, [g, g/w, g/width, m, m+.33*z, m+2*z, (g-mid)/w, mid, z], n//2)
    for features, k in (
            ([(m, 1.8),(np.log(width),.6),(z,.30)], 11),
            ([(m,1.35),(np.log(width),1.1),(z,.60),(g/w,.4)], 13)):
        if o.left < n + k*k//2 + k:
            break
        gr.quadratic_groups(o, gr.partition(o, features, k, rng), k*(k+2))
    base, diff = X, g * np.where(pf.unpack(o, X), -1, 1)
    pf.compound(o, base, diff, width)
    if not o.best and o.left >= (3*n)//2 + 8:
        # A coarse surrogate sometimes has no improving cut. The previously
        # queried endpoint profiles can be reused for an independent search.
        profile_search(o)
        return
    while o.left >= n+8 and o.best not in (0, base):
        base = o.best
        diff = pf.changes(o, base)
        g = diff * np.where(pf.unpack(o, base), -1, 1)
        pf.compound(o, base, diff, width, stride=False)
        m = (g-mid)/width
        if o.left > n//4:
            pf.restricted_trials(o, o.best, [g,g/w,g/width,m,z], min(n//3, o.left//3))
        if o.left > 90 and base == o.best:
            break
    if o.best and o.left >= 12:
        k = min(n, int(np.sqrt(max(0.,2*o.left)))-2, 46)
        if k >= 2:
            score = diff / w if o.best == base else np.abs(g) / w
            free = [o.bits[i] for i in np.argsort(score)[:k]]
            gr.quadratic_groups(o, free, o.left, base=(o.best & ~sum(free)))
    pf.finish(o, rng, diff, base, width)


def anchored_chains(o, maxround=None):
    n = o.n
    rng = np.random.default_rng(6186931+103*n+o.budget)
    if o.left < 2*n + 5:
        descent(o,rng)
        return
    P = o.best or pf.best_interior(o,.15,.85)
    perm = rng.permutation(n)
    mem = pf.unpack(o, P)
    first = perm[mem[perm]]
    second = perm[~mem[perm]]
    order = np.r_[first, second]
    cols = [greedy(o,order), greedy(o,np.r_[first[::-1],second[::-1]])]
    avg = (cols[0]+cols[1])*.5
    if all(b in o.cache and o.full^b in o.cache for b in o.bits):
        width = np.array([o.cache[b]+o.cache[o.full^b] for b in o.bits])
    else:
        width = np.abs(cols[0])+np.abs(cols[1])
    floor = max(1e-50,.04*np.mean(np.abs(width)))
    width = np.maximum(width,floor)
    variants = (0.,.32,0.,.55,.16,.45)
    for step in range(maxround if maxround is not None else 6):
        if o.left < n:
            break
        power = variants[step%len(variants)]
        weight = width**power
        y = weighted_minnorm(cols,weight)
        pred = sum(o.bits[i] for i in np.flatnonzero(y<0))
        gap = o.bestval - np.minimum(y,0).sum()
        if gap <= 2e-11*max(1,abs(o.bestval)):
            return
        if step == 0 and np.linalg.norm(y) < 1e-15*np.linalg.norm(avg):
            y = avg
        order = np.argsort(y/weight, kind="stable")
        left = o.left
        if left < 1.95*n:
            focused_chain(o,order,int(np.sum(y<0)),max(0,left-max(20,int(.74*n))))
            break
        cols.append(greedy(o,order))
        note(o,"anchored")
        if left==o.left:
            cols.append(greedy(o,np.argsort(y/np.sqrt(width)+
                     .045*np.std(y/np.sqrt(width))*rng.standard_normal(n))))
    if o.left > 25 and o.best:
        X = o.best
        if o.left < n:
            pf.restricted_trials(o,X,[avg,avg/width,cols[-1]/width],min(o.left//3,n//5))
    descent(o,rng)


def one_sided_chains(o):
    n = o.n
    rng = np.random.default_rng(87631+83*n+o.budget)
    P = o.best or pf.best_interior(o,.17,.83)
    if not P or P==o.full or o.left<2*n+10:
        return anchored_chains(o)
    up = np.array([o.cache.get(b,0.) for b in o.bits])
    lo = -np.array([o.cache.get(o.full ^ b,0.) for b in o.bits])
    width = up-lo
    width = np.maximum(width,max(1e-40,.05*np.mean(np.abs(width))))
    mem = pf.unpack(o,P)
    v = o.cache[P]
    g = (up+lo)*.5
    for i,b in enumerate(o.bits):
        if (P^b) in o.cache:
            g[i] = (o.cache[P^b]-v)*(-1. if mem[i] else 1.)
    plans = []

    def record(R, order, base):
        path = o.chain(R[order],base)
        if sum(S not in o.cache for S in path)>o.left:
            return None
        vals = np.asarray(o.query(path))
        best = path[int(np.argmin(vals))]
        ans = np.empty(len(order))
        ans[order] = np.diff(vals)
        return ans,best

    for part,cap,B in ((mem,up,0),(~mem,lo,P)):
        R = np.flatnonzero(part)
        w = width[R]
        # Do not split off a part whose labels are already nearly forced.
        if not len(R):
            continue
        axis = (cap[R]+g[R])*.5
        pr = np.argsort(axis/np.sqrt(w),kind="stable")
        c0 = record(R,pr,B)
        c1 = record(R,pr[::-1],B)
        if c0 is None or c1 is None:
            break
        plans.append(dict(R=R,w=w,B=B,cols=[c0[0],c1[0]],cnt=0,
                          best=min([c0[1],c1[1]],key=o.cache.get)))
    for it in range(14):
        if o.left<22:
            break
        pool = []
        for z in plans:
            if len(z["cols"])<1 or z["cnt"]>=8:
                continue
            w = z["w"]**[0.,.43,0.,.62,.21][z["cnt"]%5]
            y = weighted_minnorm(z["cols"],w)
            lb = o.cache[z["B"]]+np.minimum(y,0).sum()
            if o.cache[z["best"]]-lb < 1e-10*max(1,abs(o.cache[z["best"]])):
                continue
            pool.append((lb,z["cnt"],z,y/w))
        if not pool:
            break
        score,_,z,y = min(pool,key=lambda x:x[:2])
        if it%3==2 and len(pool)>1:
            _,_,z,y = max(pool,key=lambda x:x[:2])
        R,B = z["R"],z["B"]
        order = np.argsort(y,kind="stable")
        if len(R)>o.left-6:
            path = o.chain(R[order],B)
            q = max(6,o.left//3)
            k = int(np.sum(y<0))
            pivot = list(dict.fromkeys([k]+list(range(0,len(R),max(2,len(R)//q)))))
            o.query([path[j] for j in pivot],partial=True)
            pivot.sort(key=lambda j:o.cache.get(path[j],float("inf")))
            nbs = [path[p] for rad in range(1,10) for j in pivot[:3]
                   for p in (j-rad,j+rad) if 0<p<len(R)]
            o.query(nbs[:o.left],partial=True)
            break
        start = o.used
        col,best = record(R,order,B)
        if o.cache[best] < o.cache[z["best"]]:
            z["best"] = best
        if start==o.used:
            # A nearly identical order gives no information for the next cut.
            st = np.std(y)
            c2 = record(R,np.argsort(y+.095*st*rng.standard_normal(len(y))),B)
            if c2 is not None:
                col,best = c2
                if o.cache[best]<o.cache[z["best"]]:
                    z["best"] = best
        z["cols"].append(col)
        z["cnt"] += 1
    if len(plans)==2 and o.left:
        o.query([plans[0]["best"] | (plans[1]["best"] & ~P)])
    descent(o,rng)


def two_sided_portfolio(o):
    n = o.n
    full_budget = o.budget
    o.budget = min(o.budget, (53*n)//10)
    try:
        profile_search(o)
    except BudgetEnd:
        pass
    finally:
        o.budget = full_budget
    if o.left:
        one_sided_chains(o)


def profile_search(o):
    """Search with scale-normalized marginals at selected contexts."""
    n = o.n
    rng = np.random.default_rng(17073 + n * 77 + o.budget)
    if o.budget < 5 * n:
        return chain_search(o)
    tight = o.budget < 9 * n
    upper = np.array(o.query(o.bits))
    lower = -np.array(o.query([o.full ^ b for b in o.bits]))
    width = np.maximum(upper - lower, 1e-12 * max(np.max(upper-lower), 1.))
    z = upper / width
    mid = (lower + upper) / 2
    sym = pf.symmetry_probe(o, rng, mid, width)
    pref = [z-.5, mid, upper, lower, np.log(width)]
    pf.ranks(o, pref, n//3, density=10, both=True)
    pf.structured_trials(o, [z, np.log(width), mid], n//4, k=6)
    note(o, "endpoints")
    anchor = pf.best_interior(o, .20, .80)
    if sym:
        anchor = pf.mask(o, z < .5)
        if not (.25*n <= anchor.bit_count() <= .75*n):
            anchor = pf.mask(o, z <= np.median(z))
    if not anchor:
        anchor = pf.mask(o, z <= np.median(z))
    norm = np.sqrt(width)
    grad = pf.gradient(o, anchor)
    base, diff = anchor, grad * np.where(pf.unpack(o, anchor), -1, 1)
    pf.compound(o, base, diff, width, stride=True)
    effect = (grad - mid) / width
    if sym:
        vectors = [grad, grad/norm, grad/width, effect, effect+.4*(z-.5),
                   effect+1.8*(z-.5), effect+.12*(z-.5), z-.5]
    else:
        vectors = [grad, grad/norm, grad/width, effect, effect+.5*(z-.5),
                   effect+1.8*(z-.5), effect+.1*(z-.5), upper-grad, z]
    pf.ranks(o, vectors, n//2, density=13)
    pf.structured_trials(o, [effect, grad/width, z], n//4, k=6)
    note(o, "profile1")
    history = [anchor]
    track = [grad, grad/width, effect, z-.5, np.log(width)]
    if o.best:
        pf.restricted_trials(o, o.best, track, n//5)
    max_profiles = 2 if tight else 7
    for it in range(1, max_profiles):
        if o.left < n + max(24, n//4):
            break
        p = o.best
        if not (.12*n <= p.bit_count() <= .88*n) or p == base:
            p = pf.best_interior(o, .18, .82)
        if p in history:
            reference = o.best or base
            pf.restricted_trials(o, reference,
                                 [grad, grad/norm, grad/width, effect, z-.5, np.log(width)],
                                 min(o.left-n, n//3))
            pf.uncross(o, reference, min(n//5, o.left-n))
            p = o.best
            if p in history or not p:
                p = min((s for s in o.cache if .13*n < s.bit_count() < .87*n and
                         all((s ^ t).bit_count() > max(4, n//(8+2*it)) for t in history)),
                        key=o.cache.get, default=0)
        if not p or p in history:
            break
        history.append(p)
        old_effect = effect
        base = p
        diff = pf.changes(o, base)
        grad = diff * np.where(pf.unpack(o, base), -1, 1)
        pf.compound(o, base, diff, width, stride=(it <= 2))
        effect = (grad - mid) / width
        if it == 1 or o.bestval >= 0:
            vectors = [grad, grad/norm, grad/width, effect, .4*old_effect+.6*effect,
                       effect+.5*(z-.5), effect+1.6*(z-.5)]
            if not sym:
                vectors.extend([effect+.2*(z-.5), (grad-lower)/width])
            pf.ranks(o, vectors, n//4, density=10)
        if o.left > n//5 and o.best:
            pf.restricted_trials(o, o.best, [grad/width, effect, z-.5, old_effect], n//6)
        note(o, "profile2+")
    pf.finish(o, rng, diff, base, width)
    note(o, "refine")


def optimize(o):
    route = choose_route(o)
    if route in ("quadratic", "chain") and o.n >= 32 and o.budget >= 5*o.n:
        quadratic_search(o)
    elif route == "profile":
        profile_search(o)
    elif route == "hyper" and o.budget >= 9*o.n:
        two_sided_portfolio(o)
    elif route == "hyper":
        profile_search(o)
    else:
        chain_search(o)


def choose_route(o):
    n = o.n
    if n < 32 or o.budget < 5*n:
        return "chain"
    pilot = np.random.default_rng(813373 + n * 591 + o.budget).permutation(n)
    path = o.chain(pilot)
    disjoint = [(path[int(n*l)], o.full ^ path[n-int(n*r)])
                for l, r in ((.16,.23),(.29,.18),(.20,.35))]
    qa = list(dict.fromkeys(s for a,b in disjoint for p in (a,b,a|b) for s in (p, o.full ^ p)))
    o.query(qa)
    lhs = sum(o.cache[s] - o.cache[o.full ^ s] for a,b in disjoint for s in (a,b))
    total = sum(abs(o.cache[s]) + abs(o.cache[o.full ^ s]) for a,b in disjoint for s in (a,b))
    asym = lhs/max(total, 1e-50)
    defect = max(abs((o.cache[a|b] - o.cache[o.full ^ (a|b)]) -
                     (o.cache[a] - o.cache[o.full ^ a]) -
                     (o.cache[b] - o.cache[o.full ^ b])) for a,b in disjoint)
    if defect > 2e-9 * max(total,1e-50):
        if asym > .075:
            note(o, "asymmetric profile")
            return "profile"
        if asym < .035:
            note(o, "chain (odd defect)")
            return "chain"
    rng = np.random.default_rng(70187 + n)
    ids = rng.choice(n, 16, replace=False)
    bits = [o.bits[i] for i in ids]
    ep = o.query(bits + [o.full ^ b for b in bits])
    single = np.asarray(ep[:len(bits)])
    comp = np.asarray(ep[len(bits):])
    scale = max(np.mean(np.abs(single+comp)), 1e-50)
    anchors = [pf.mask(o, rng.random(n) < p) for p in (.22, .33) for _ in range(5)]
    vals = np.asarray(o.query([x for a in anchors for x in (a, o.full ^ a)]))
    tail_skew = np.sum(vals[::2] - vals[1::2]) / max(1e-50, np.sum(np.abs(vals)))
    if tail_skew > .082 and np.median((single-comp)/np.maximum(scale*.01, single+comp)) > .065:
        note(o, "asymmetric profile")
        return "profile"
    smalls = [sum(bits[j] for j in k) for k in np.array_split(rng.permutation(len(bits)), 3)]
    odd = o.query(smalls + [o.full ^ a for a in smalls])
    for j, a in enumerate(smalls):
        prediction = sum(s-t for b, s, t in zip(bits, single, comp) if a & b)
        if abs(odd[j] - odd[len(smalls)+j] - prediction) > 2e-8 * n * scale:
            note(o, "chain (nonlinear skew)")
            return "chain"
    base = anchors[-1] & ~sum(bits)
    pairs = list(zip(bits[::2], bits[1::2]))
    plain = o.query([b|c for b,c in pairs])
    more = o.query([base] + [base|x for b,c in pairs for x in (b, c, b|c)])
    for j, (b, c) in enumerate(pairs):
        dd = o.cache[b] + o.cache[c] - plain[j]
        d2 = more[3*j+1] + more[3*j+2] - more[3*j+3] - more[0]
        if abs(dd - d2) > 2e-8*n*scale or abs(dd) < 1e-10*scale:
            note(o, "symmetric profile")
            return "hyper"
    note(o, "quadratic")
    return "quadratic"


def main():
    line = sys.stdin.readline()
    if not line:
        return
    o = Oracle(json.loads(line))
    try:
        optimize(o)
    except BudgetEnd:
        pass
    o.output()


if __name__ == "__main__":
    main()
