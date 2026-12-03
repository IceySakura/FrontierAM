#!/usr/bin/env python3
"""Batched black-box submodular minimization."""

import base64
import json
import sys
import time

import numpy as np


class StopSearch(Exception):
    pass


class Oracle:
    def __init__(self, init):
        self.n = n = int(init["n"])
        self.budget = int(init["budget"])
        self.used = 0
        self.nbytes = (n + 7) // 8
        self.full = (1 << n) - 1
        self.bits = tuple(1 << i for i in range(n))
        self.values = {0: 0., self.full: 0.}
        self.best = 0
        self.bestval = 0.
        self.deadline = time.monotonic() + max(0.1, min(27., float(init["time_limit_s"]) - 3.))
        self.rng = np.random.default_rng(81179 + n * 449 + self.budget)

    @property
    def left(self):
        return self.budget - self.used

    def ask(self, masks):
        masks = tuple(masks)
        miss = list(dict.fromkeys(m for m in masks if m not in self.values))
        if len(miss) > self.left or time.monotonic() >= self.deadline:
            raise StopSearch
        for start in range(0, len(miss), 256):
            if time.monotonic() >= self.deadline:
                raise StopSearch
            batch = miss[start:start+256]
            data = b"".join(m.to_bytes(self.nbytes, "little") for m in batch)
            print(json.dumps({"op": "eval_bits", "count": len(batch),
                              "bits_b64": base64.b64encode(data).decode("ascii")},
                             separators=(",", ":")), flush=True)
            reply = json.loads(sys.stdin.readline())
            y = reply["values"]
            if len(y) != len(batch):
                raise RuntimeError("short oracle response")
            self.used += len(batch)
            self.values.update(zip(batch, y))
            k = min(range(len(y)), key=y.__getitem__)
            if y[k] < self.bestval:
                self.best, self.bestval = batch[k], y[k]
        return np.fromiter((self.values[m] for m in masks), dtype=np.float64, count=len(masks))

    def mask(self, pred):
        return int.from_bytes(np.packbits(pred, bitorder="little").tobytes(), "little")

    def indicator(self, mask):
        return np.unpackbits(np.frombuffer(mask.to_bytes(self.nbytes, "little"), dtype=np.uint8),
                             bitorder="little")[:self.n].astype(bool)

    def chain(self, order, lo=0):
        order = np.asarray(order, dtype=np.intp)
        cur = lo
        path = [lo]
        for i in order:
            cur |= self.bits[i]
            path.append(cur)
        vals = self.ask(path)
        g = np.zeros(self.n)
        g[order] = np.diff(vals)
        return g

    def star(self, mask, at=None):
        if at is None:
            at = np.arange(self.n)
        vals = self.ask([mask] + [mask ^ self.bits[i] for i in at])
        signs = np.array([1 if not (mask & self.bits[i]) else -1 for i in at])
        return (vals[1:] - vals[0]) * signs

    def threshold(self, scores, num=13, extra=()):
        order = np.argsort(scores)
        indices = set(np.linspace(0, self.n, num + 2, dtype=int)[1:-1])
        indices.add(int(np.searchsorted(scores[order], 0.)))
        indices.update(extra)
        cur, path = 0, []
        for j, i in enumerate(order, 1):
            cur |= self.bits[i]
            if j in indices:
                path.append(cur)
        if path:
            vals = self.ask(path)
            k = int(np.argmin(vals))
            return float(vals[k]), path[k]
        return 0., 0


def affine_min_norm(bases, scale=None):
    """Fully corrective projection onto the convex hull of a few greedy bases."""
    a = np.asarray(bases)
    if scale is not None:
        a = a / scale
    m = len(a)
    w = np.zeros(m)
    active = [int(np.argmin(np.sum(a*a, axis=1)))]
    w[active[0]] = 1.
    for _ in range(4 * m + 4):
        h = w @ a
        dots = a @ h
        k = int(np.argmin(dots))
        if k in active or dots[k] >= (h @ h) - 1.e-12 * max(1., dots.max()):
            break
        active.append(k)
        while len(active) > 1:
            rows = a[active]
            affine = rows[1:] - rows[0]
            t = np.linalg.lstsq(affine.T, -rows[0], rcond=1.e-12)[0]
            u = np.r_[1.-t.sum(), t]
            if min(u) >= -1.e-12:
                w[:] = 0.
                w[active] = np.maximum(u, 0.)
                w /= w.sum()
                break
            oldw = w[active]
            ids = np.flatnonzero(u < -1.e-12)
            gamma = np.min(oldw[ids] / (oldw[ids] - u[ids]))
            w[active] = (1.-gamma)*oldw + gamma*u
            active = [i for i in active if w[i] > 1.e-12]
            w[np.abs(w) <= 1.e-12] = 0.
    return w @ np.asarray(bases)


def polish(o, score=None):
    n = o.n
    last = None
    for _ in range(1 + o.left // max(1, n//5)):
        if o.left <= 0:
            return
        mask = o.best
        if last == mask:
            break
        last = mask
        active = min(n, o.left)
        present = o.indicator(mask)
        if active == n:
            ids = np.arange(n)
        elif score is not None:
            ids = np.argsort(score * (1-2*present.astype(int)))[:active]
        else:
            ids = o.rng.permutation(n)[:active]
        g = o.star(mask, ids)
        flips = g * np.where(present[ids], -1., 1.)
        if o.left == 0:
            return
        tol = 1.e-10 * max(1., abs(o.values[mask]))
        ideas = []
        for sel in [flips < -tol, (flips < -tol) & present[ids],
                    (flips < -tol) & ~present[ids]]:
            if sel.sum() >= 2:
                ideas.append(mask ^ sum(o.bits[i] for i in ids[sel]))
        if len(ideas) <= o.left:
            o.ask(ideas)
        if not np.any(flips < -tol):
            # Search a few collective exchanges near the ambiguous coordinates.
            rem = [ids[i] for i in np.argsort(flips) if present[ids[i]]]
            add = [ids[i] for i in np.argsort(flips) if not present[ids[i]]]
            proposals = []
            for group in (rem, add):
                cur = mask
                for i in group[:max(12, n//6)]:
                    cur ^= o.bits[i]
                    proposals.append(cur)
            o.ask(proposals[:o.left])
            if o.best == mask:
                break
        score = np.zeros(n)
        score[ids] = g
    # Use previous flips to prioritize an asynchronous last sweep.
    mask = o.best
    for j, i in enumerate(o.rng.permutation(n)):
        if o.left <= 0:
            break
        cand = mask ^ o.bits[i]
        if o.ask([cand])[0] < o.values[mask] - 1.e-12:
            mask = cand


def diagnose(o):
    """Small structural tests; all diagnostics are themselves oracle queries."""
    order = o.rng.permutation(o.n)
    groups = [sum(o.bits[i] for i in part) for part in np.array_split(order, 4)]
    values = o.ask([sum(g for i, g in enumerate(groups) if k & (1 << i))
                    for k in range(16)])
    amp = max(1.e-90, max(abs(values)))
    h = values - values[::-1]
    sym = max(abs(h[1 << i] + h[1 << j] - h[(1 << i) | (1 << j)])
              for i in range(4) for j in range(i))
    cubic = sum(values[k]*(-1)**(3-k.bit_count()) for k in range(8))
    if sym < 1.e-7*amp:
        return "quadratic" if abs(cubic) < 1.e-7*amp else "symmetric"
    if sym < .038*amp and abs(cubic) < .065*amp:
        return "nearsymmetric"
    # Completely monotone coverage kernels have nonnegative third differences.
    triples = [o.rng.choice(o.n, 3, replace=False) for _ in range(12)]
    masks = [sum(o.bits[i] for i, yes in zip(tri, (k & 1, k & 2, k & 4)) if yes)
             for tri in triples for k in range(1, 8)]
    vals = o.ask(masks).reshape(-1, 7)
    contrast = vals @ np.array([1, 1, -1, 1, -1, -1, 1], dtype=float)
    if np.min(contrast) < -1.e-8*amp:
        return "dense"
    # Modular terms cancel in these differences. A common value lattice
    # favors a discrete-overlap model over a continuous concave one.
    sec = np.array([values[(1 << i) | (1 << j)] - values[1 << i] - values[1 << j]
                    for i in range(4) for j in range(i)])
    significant = sec[abs(sec) > amp*1.e-7]
    for unit in (1., 10., 100., 1.e3, 1.e4, 1.e5):
        x = unit*significant
        if len(x) > 2 and np.max(abs(x-np.rint(x))) < max(1.e-6, 4.e-13*unit*amp):
            return "discrete-saturation"
    return "saturating"


def symmetric_search(o):
    """Use changes relative to the recovered modular field as a group signal."""
    n = o.n
    g0, gv = o.star(0), o.star(o.full)
    a, d = (g0+gv)*.5, (g0-gv)*.5
    o.threshold(a, 21)
    anchor = o.mask(a < 0.)
    d = np.maximum(d, .12*np.median(d) + 1.e-100)
    o.threshold(a/d, 19)
    g = a
    # Favor a cluster if its interactions, not just its own field, support it.
    for k in range(3 if o.budget < 9*n else 6):
        if o.left < n + max(35, n//4) + n//2:
            break
        old = o.best
        g = o.star(anchor)
        h = g - a
        for mix in (0., .3, 1.):
            o.threshold((h + mix*a) / d, 11)
        o.threshold(h, 7)
        o.ask([o.best | o.mask(g < 0), o.best & o.mask(g < 0)])
        if o.best != old and o.best not in (0, o.full, anchor):
            anchor = o.best
        elif k%3 == 1 and o.best.bit_count() not in (0,n):
            anchor = o.best | o.mask(a < 0.)
        else:
            field = (h + .10*a) / d
            m = anchor.bit_count()
            if o.left > n:
                indicator = np.zeros(n, dtype=bool)
                order = np.argsort(field)
                indicator[order[:m]] = True
                newanchor = o.mask(indicator)
                if newanchor == anchor:
                    break
                o.ask([newanchor])
                anchor = newanchor
    if o.left > n*2 and o.bestval >= -0.001*d.sum():
        b = o.chain(np.argsort(a))
        if o.left > n*1.6:
            conditioned_mnp(o, [b], b, .82)
    focused_refine(o, g)


def conditioned_mnp(o, bases, score, reserve_factor):
    n = o.n
    reserve = int(reserve_factor*n)
    seen = set()
    while o.left > reserve+n:
        order = np.argsort(score, kind="stable")
        if order.tobytes() in seen:
            order = np.argsort(score + o.rng.normal(0., max(np.std(score), 1.e-10)*.08, n))
        seen.add(order.tobytes())
        bases.append(o.chain(order))
        score = affine_min_norm(bases)
        if o.bestval <= np.minimum(score, 0.).sum() + 1.e-10 * max(1., abs(o.bestval)):
            break
    return score


def huber_projection(bases, diag, threshold):
    """Maximize the smoothed dual lower envelope on the current bases."""
    from scipy.optimize import minimize
    G = np.array(bases)
    norm = max(np.max(np.linalg.norm(G,axis=1)), 1.e-95)
    G = G/norm
    proj = affine_min_norm(G, np.sqrt(diag))
    width = np.maximum(1.e-10, threshold*np.quantile(abs(proj)/diag,.65)*diag)
    if len(G) <= 2:
        return proj*norm

    def fg(w):
        y = w @ G
        x = np.clip(-y/width,-.5,.5)
        return -float(y @ x + .5 * np.sum(width*x*x)), -G@x

    m = len(G)
    opt = minimize(fg, np.full(m,1./m), jac=True, method="SLSQP",
                   bounds=[(0.,1.)]*m, constraints=[{"type":"eq",
                        "fun":lambda w: np.sum(w)-1., "jac":lambda w: np.ones(m)}],
                   options={"ftol":1.e-10,"maxiter":75})
    weights = np.maximum(0., opt.x)
    if np.any(~np.isfinite(weights)) or weights.sum() < .1:
        return proj*norm
    return (weights/weights.sum()) @ (G*norm)


def weighted_search(o):
    n = o.n
    o1 = o.rng.permutation(n)
    bases = [o.chain(o1),o.chain(o1[::-1])]
    y = (bases[0]+bases[1])*.5
    seen = {tuple(o1),tuple(o1[::-1])}
    reserve = int(n*1.55)
    d = np.ones(n)
    while o.left >= n + reserve:
        spread = np.max(np.abs(bases), axis=0)
        d = np.maximum(spread, np.median(spread)*.12+1.e-95)
        d = (d/np.median(d))**.65
        order = np.argsort(y/d)
        if tuple(order) in seen:
            order = np.argsort(y/d + o.rng.normal(0.,np.std(y/d)*.16+1.e-95,n))
        if tuple(order) in seen:
            break
        seen.add(tuple(order))
        bases.append(o.chain(order))
        y = huber_projection(bases,d, 1.8)
        bound = np.minimum(0.,y).sum()
        if o.bestval <= bound + 1.e-10*max(1.,abs(o.bestval)):
            return
    if o.left > 32:
        o.threshold(y, 9)
        o.threshold(y/d, 9)
    focused_refine(o, y)


def diverse_elites(o, count, radius, exclude=None):
    seen = [] if exclude is None else list(exclude)
    picks = []
    for S, _ in sorted(o.values.items(), key=lambda z:z[1]):
        if all((S ^ T).bit_count() >= radius for T in seen):
            seen.append(S)
            picks.append(S)
            if len(picks) >= count:
                break
    return picks


def combine_elites(o, count=11, rounds=2):
    """Test unions and intersections of independently good cuts."""
    for _ in range(rounds):
        if o.left < 8:
            return
        best = o.best
        others = diverse_elites(o, count, max(3, o.n//28), [best])
        options = [s for T in others for s in (best|T,best&T)]
        pool = [best,*others[:6]]
        for i,A in enumerate(pool):
            for B in pool[:i]:
                options.extend((A|B,A&B))
        options = list(dict.fromkeys(s for s in options if s not in o.values))
        o.ask(options[:o.left])
        if o.best == best:
            return


def bundle_search(o):
    """Greedy bases plus lattice combinations and mostly local finish."""
    n = o.n
    order = o.rng.permutation(n)
    bases = [o.chain(order)]
    y = np.mean(bases, axis=0)
    seen = {tuple(order)}
    lower = np.minimum(y,0).sum()
    while o.left >= n:
        pos = o.best.bit_count()
        good = pos not in (0,n) and lower < 0. and o.bestval/lower > .15
        reserve = (.78 if good else .48)*n
        if o.left < n + reserve:
            break
        amplitude = np.max(np.abs(bases), axis=0)
        d = np.maximum(amplitude, np.median(amplitude)*.12+1.e-95)
        d = (d/np.median(d))**.35
        key = y/d
        order = np.argsort(key)
        if tuple(order) in seen:
            noise = (np.quantile(abs(key),.80)*.24+1.e-95)*o.rng.normal(size=n)
            order = np.argsort(key + noise)
        if tuple(order) in seen:
            break
        seen.add(tuple(order))
        bases.append(o.chain(order))
        y = affine_min_norm(bases, np.sqrt(d))
        lower = np.minimum(y,0).sum()
        if o.bestval <= lower + 1.e-10*max(1., -o.bestval):
            return
        neg = o.mask(y < 0)
        if neg not in o.values and o.left > n//3:
            o.ask([neg])
    if o.left > 24:
        o.threshold(y, 10)
    if o.left > 40 and o.bestval < 0.:
        combine_elites(o, 9, rounds=2)
    focused_refine(o,y)


def coarse_base(o, order, forecast, amplitude, offset):
    """Approximate a greedy base via exact sums on blocks of its permutation."""
    blocks = []
    begin = 0
    for j in range(len(order)):
        if (j+offset+1)%2 == 0 or j+1 == len(order):
            blocks.append(order[begin:j+1])
            begin = j+1
    masks = [0]
    for ix in blocks:
        masks.append(masks[-1] | sum(o.bits[i] for i in ix))
    v = o.ask(masks)
    estimates = forecast.copy()
    mass = np.diff(v)
    for ix,z in zip(blocks, mass):
        a = amplitude[ix]
        estimates[ix] += (z-estimates[ix].sum()) * a/a.sum()
    return estimates


def compressed_search(o):
    n = o.n
    init = o.rng.permutation(n)
    bases = [o.chain(init),o.chain(init[::-1])]
    seen = {tuple(init),tuple(init[::-1])}
    lo = np.min(bases,axis=0)
    hi = np.max(bases,axis=0)
    amp = np.maximum(hi-lo, np.quantile(hi-lo,.65)*.26+1.e-95)
    amp /= np.median(amp)
    prior = .38*lo + .07*hi
    w = amp ** .35
    qreserve = int(n*.73)
    y = np.mean(bases,axis=0)
    for i in range(35):
        if o.left < qreserve + (n+1)//2 + 3:
            break
        order = np.argsort(y/w)
        if tuple(order) in seen:
            order = np.argsort(y/w + o.rng.normal(0., .10*np.std(y/w)+1.e-95,n))
        seen.add(tuple(order))
        bases.append(coarse_base(o,order,prior,amp**.56,i%2))
        y = affine_min_norm(bases,np.sqrt(w))
        neg = o.mask(y < 0)
        if o.left > qreserve+12:
            o.ask([neg])
    if o.left > 25:
        o.threshold(y/w,14)
    if o.left > 40:
        combine_elites(o,9,1)
    focused_refine(o,y)


def choose_k(o, score, k):
    if k <= 0:
        return 0
    if k >= o.n:
        return o.full
    return sum(o.bits[i] for i in np.argpartition(score, k-1)[:k])


def local_bundles(o, mask, grad, reserve=0, width=1.):
    """Cheap proposals at an anchor: one-sided bundles and a joint update."""
    present = o.indicator(mask)
    flips = np.where(present, -grad, grad)
    ideas = [o.mask(grad < 0)]
    order = np.argsort(flips)
    n = o.n
    for base in (True, False):
        side = order[present[order] == base]
        neg = int(np.sum(flips[side] < 0))
        if neg:
            for k in (neg, max(1, neg//2), min(len(side), neg+2)):
                ideas.append(mask ^ sum(o.bits[i] for i in side[:k]))
        upto = min(len(side), int(n*.30*width))
        if upto > 0:
            cur = mask
            ks = {min(upto, k) for k in (2, 3, 4, 6, 8, 10, 14, 18, 24, 32, 48, 64)}
            for k, i in enumerate(side[:upto], 1):
                cur ^= o.bits[i]
                if k in ks:
                    ideas.append(cur)
    o.ask(ideas[:max(0, o.left-reserve)])


def small_quadratic(o, mask, ids, perturb=True):
    """Fit and minimize a local submodular quadratic on the uncertain bits."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow, breadth_first_order

    ids = np.asarray(ids, dtype=np.intp)
    k = len(ids)
    if k < 2:
        return
    v0 = o.values[mask]
    bits = [o.bits[i] for i in ids]
    pairs = [(i, j) for i in range(k) for j in range(i)]
    x0 = np.array([(mask & b) != 0 for b in bits])
    f1 = o.ask([mask ^ b for b in bits])
    f2 = o.ask([mask ^ bits[i] ^ bits[j] for i, j in pairs])
    diff = np.where(x0, v0-f1, f1-v0)
    w = np.zeros((k,k))
    for (i,j),fij in zip(pairs,f2):
        delta = (fij - f1[i] - f1[j] + v0) * (1 if x0[i] == x0[j] else -1)
        w[i,j] = w[j,i] = max(0., -.5*delta)
    unary = diff + w @ (2*x0.astype(float) - 1)
    cap = np.zeros((k+2,k+2))
    normalizer = 8.e7/max(1.e-100, np.max(abs(unary)), np.max(w))
    candidates = []
    for factor in ((1., .9, 1.10) if perturb else (1.,)):
        cap[:k,:k] = w*factor
        cap[k,:k] = np.maximum(-unary, 0.)
        cap[:k,k+1] = np.maximum(unary, 0.)
        icap = csr_matrix(np.rint(cap*normalizer).astype(np.int64))
        res = maximum_flow(icap, k, k+1)
        rs = icap-res.flow
        rs.eliminate_zeros()
        reach = breadth_first_order(rs, k, return_predecessors=False)
        cand = mask & ~sum(bits)
        cand |= sum(bits[i] for i in reach if i < k)
        candidates.append(cand)
    o.ask(candidates[:o.left])


def focused_refine(o, initial_score=None):
    """Refine around the incumbent, giving priority to ambiguous coordinates."""
    n = o.n
    score = initial_score
    last_full = None
    for _ in range(14):
        if o.left <= 4:
            break
        mask = o.best
        if last_full and mask == last_full[0]:
            break
        if o.left < n + 8:
            break
        g = o.star(mask)
        last_full = (mask, g)
        local_bundles(o, mask, g)
        if o.best == mask:
            break
        score = g
    if last_full is not None:
        mask, g = last_full
        x = o.indicator(mask)
        score = g
        if o.best == mask and o.left >= 14:
            # The two sides are included separately: mixed moves can be modeled
            # by the same cut but cannot be the only source of improvement.
            k = min(22, int(np.sqrt(2*max(0, o.left-8))))
            while k*(k-1)//2 + 6 > o.left:
                k -= 1
            cand = np.argsort(np.where(x, -g, g))
            small_quadratic(o, mask, cand[:k])
    # Asynchronous final sweep with true accepted differences.
    mask = o.best
    if score is None:
        order = o.rng.permutation(n)
    else:
        x = o.indicator(mask)
        order = np.argsort(np.where(x, -score, score))
    prior = None
    for _ in range(2):
        if o.left <= 0 or prior == mask:
            break
        prior = mask
        for i in order:
            if o.left <= 0:
                break
            cand = mask ^ o.bits[i]
            if o.ask([cand])[0] < o.values[mask] - 1.e-11*max(1., abs(o.bestval)):
                    mask = cand


def dense_search(o):
    n = o.n
    order = o.rng.permutation(n)
    p, q = .43, .57
    low = sum(o.bits[i] for i in order[:int(p*n)])
    g0 = o.star(low)
    o.threshold(g0, 19)
    if o.bestval < -.045*abs(o.values[low]):
        focused_refine(o, g0)
        if o.left >= n+n//3:
            curr = o.best
            next_anchor = o.full ^ low
            elite = [T for T in diverse_elites(o, 3, n//11, [curr]) if o.values[T] < 0.]
            if elite:
                next_anchor = elite[0]
            h = o.star(next_anchor)
            for score in (h, .45*g0+.55*h):
                o.threshold(score,15)
            local_bundles(o,next_anchor,h)
            focused_refine(o,h)
        return
    high = o.full ^ low
    g1 = o.star(high)
    g = (g0+g1)*.5
    o.threshold(g1, 13)
    o.threshold(g, 21)
    # At different sizes the curvature can change the entire order, not
    # just the threshold. Compare several interpolants against true values.
    ideas = []
    for k in np.unique(np.linspace(.14*n, .86*n, 22, dtype=int)):
        t = np.clip((k/n-p)/(q-p), -.5, 1.5)
        ideas.append(choose_k(o, g0 + t*(g1-g0), k))
    o.ask(ideas)
    focused_refine(o, g)


def contracted_mnp(o, groups, limit, scale_power=.3):
    """Run short greedy chains on a coarsening of the ground set."""
    k = len(groups)
    if k < 2:
        return
    used_start = o.used

    def chain(order):
        prefix = [0]
        for j in order:
            prefix.append(prefix[-1] | groups[j])
        vals = o.ask(prefix)
        g = np.empty(k)
        g[order] = np.diff(vals)
        return g

    size = np.array([g.bit_count() for g in groups], dtype=float)
    vals = o.ask(groups + [o.full^g for g in groups])
    a = (vals[:k]-vals[k:])*0.5
    order = np.argsort(a/size**.75)
    b = [chain(order), chain(order[::-1])]
    seen = {tuple(order), tuple(order[::-1])}
    loops = max(2, limit//k)
    for _ in range(loops):
        if o.used+k > used_start+limit:
            break
        score = affine_min_norm(b, size**scale_power)
        if o.bestval <= np.minimum(score,0.).sum() + 1.e-9*max(1., -o.bestval):
            break
        order = np.argsort(score/size**(2*scale_power))
        if tuple(order) in seen:
            order = np.argsort(score/size**(2*scale_power) + .22*np.std(score)*o.rng.normal(size=k))
        if tuple(order) in seen:
            break
        seen.add(tuple(order))
        b.append(chain(order))


def consolidate_groups(o, groups, priority, queries):
    """Try dropping uncertain edges of groups before evaluating their unions."""
    limit = o.used + min(o.left, queries)
    order = sorted(groups, key=lambda S: o.values.get(S, 0.0))
    previous = o.best
    independent = 0
    for S in order:
        ids = np.flatnonzero(o.indicator(S))
        if len(ids) == 0:
            continue
        rank = ids[np.argsort(-priority[ids])]
        before = o.best
        base = before & ~S
        clip = max(2, len(rank)//3)
        selected = np.unique(np.linspace(clip,len(rank),min(11,len(rank)),dtype=int))
        parts = [sum(o.bits[i] for i in rank[:j]) for j in selected]
        if 2*len(parts) + 2 > limit-o.used:
            break
        v = o.ask(parts + [base | part for part in parts])
        j = int(np.argmin(v[:len(parts)]))
        if v[j] < 0.:
            independent |= parts[j]
            o.ask([independent | o.best, independent])
    if o.used < min(limit,o.budget) and previous != o.best:
        combine_elites(o, 7, 1)


def agglomerate(o):
    """Merge groups using measured overlap of their oracle costs."""
    n = o.n
    g0 = o.star(0)
    gv = o.star(o.full)
    d = np.maximum(g0-gv, np.median(g0-gv)*.04+1.e-95)
    per = -gv/d
    X = np.array([np.log(d), per*.44]).T
    active = list(o.bits)
    x = [X[i].copy() for i in range(n)]
    cost = [d[i] for i in range(n)]
    unit = [-gv[i] for i in range(n)]
    touched = set()
    start = o.used
    merge_budget = min(o.left - int(n*1.38), int(n*5.7))
    priority = np.full(n, 3.)
    threshold = .20
    for _ in range(34):
        remaining = start + merge_budget - o.used
        k = len(active)
        if remaining < 4 or k <= 3:
            break
        data = np.array(x)
        dist = np.linalg.norm(data[:,None,:]-data[None,:,:],axis=-1)
        size = np.array([m.bit_count() for m in active])
        np.fill_diagonal(dist, np.inf)
        for i in range(k):
            for j in range(i):
                if (min(active[i],active[j]),max(active[i],active[j])) in touched:
                    dist[i,j] = dist[j,i] = np.inf
        dmin = dist.min(axis=1)
        best = dist.argmin(axis=1)
        cand = {}
        for i,j in enumerate(best):
            if not np.isfinite(dmin[i]):
                continue
            a,b = sorted((i,int(j)))
            # Prefer consolidating a plausible multi-item seed, but keep
            # discovering new groups whenever the affinities are uncertain.
            bias = .063*np.log(max(size[i],size[j]))
            cand[a,b] = dmin[i]-bias
        if not cand:
            break
        sorted_pairs = sorted(cand, key=cand.get)[:min(remaining, max(k//2, min(n//3,k)))]
        union = [active[i]|active[j] for i,j in sorted_pairs]
        values = o.ask(union)
        score = []
        for (i,j),mask,f in zip(sorted_pairs,union,values):
            touched.add((min(active[i],active[j]),max(active[i],active[j])))
            shared = o.values[active[i]] + o.values[active[j]] - f
            low = max(1.e-95,min(cost[i],cost[j]))
            high = max(low,max(cost[i],cost[j]))
            overlap = shared / (low**.67*high**.33)
            need = threshold + .025*np.log(max(size[i],size[j]))
            # Cross-overlap alone can be high on a tiny low-degree item.
            # Require additional cohesion for merges of large unequal cells.
            need += .012*np.log1p(abs(size[i]-size[j]))
            if overlap >= need:
                score.append((overlap-need, i, j, mask, f))
        taken = set()
        new = []
        for quality,i,j,mask,f in sorted(score,reverse=True):
            if i in taken or j in taken:
                continue
            weight = size[i]+size[j]
            data0 = (x[i]*size[i]+x[j]*size[j])/weight
            taken.add(i)
            taken.add(j)
            if size[i] < size[j]:
                priority[o.indicator(active[i])] = np.minimum(priority[o.indicator(active[i])],quality)
            else:
                priority[o.indicator(active[j])] = np.minimum(priority[o.indicator(active[j])],quality)
            combined_unit = unit[i]+unit[j]
            new.append((mask, data0, max(1.e-95,f+combined_unit), combined_unit))
        next_state = [(mask,x[i],cost[i],unit[i]) for i,mask in enumerate(active) if i not in taken]
        next_state.extend(new)
        active,x,cost,unit = map(list,zip(*next_state))
    k = len(active)
    if o.left >= 4*k+2:
        contracted_mnp(o,active,min(14*k,max(4*k,o.left-n//2)))
    else:
        costs = o.ask([o.full^s for s in active][:o.left])
        if len(costs) == len(active):
            order = np.argsort([(o.values[s]-c) / s.bit_count() for s,c in zip(active,costs)])
            cur = 0
            chain = []
            for j in order:
                cur |= active[j]
                chain.append(cur)
            o.ask(chain[:o.left])
    combine_elites(o,8,1)
    if o.left >= int(.70*n):
        consolidate_groups(o,active,priority,min(n,o.left-n//3))
    if o.left >= n+25 and o.bestval < 0.:
        anchor = 0
        for S in active:
            if (S & o.best).bit_count() >= (S.bit_count()+1)//2:
                ids = np.flatnonzero(o.indicator(S))
                rank = ids[np.argsort(-priority[ids])[:max(1,len(ids)//4)]]
                anchor |= sum(o.bits[i] for i in rank)
        v = o.star(anchor)
        for s in (v, v/d, (v-gv)/d, (v-g0)/d):
            o.threshold(s,13)
    focused_refine(o,(g0+gv)*.5)


def chain_search(o):
    order = o.rng.permutation(o.n)
    bases = [o.chain(order), o.chain(order[::-1])]
    score = (bases[0] + bases[1]) * 0.5
    seen = {order.tobytes(), order[::-1].tobytes()}
    reserve = (.80 if o.budget < 9*o.n else 1.80)*o.n
    while o.left > reserve+o.n:
        order = np.argsort(score, kind="stable")
        if order.tobytes() in seen:
            order = np.argsort(score + o.rng.normal(0., max(np.std(score), 1.e-10)*.08, o.n))
        seen.add(order.tobytes())
        bases.append(o.chain(order))
        score = affine_min_norm(bases)
        if o.bestval <= np.minimum(score, 0.).sum() + 1.e-10 * max(1., abs(o.bestval)):
            return
    o.threshold(score, min(13, max(1, o.left//8)))
    polish(o, score)


def solve(o):
    # Probes are charged normally, but their randomization is independent of
    # the subsequent search order.
    state = o.rng.bit_generator.state
    kind = diagnose(o)
    o.rng.bit_generator.state = state
    tight = o.budget < 9*o.n
    if kind == "dense":
        dense_search(o)
    elif kind == "nearsymmetric" or (kind == "symmetric" and tight):
        symmetric_search(o)
    elif kind == "symmetric":
        weighted_search(o)
    elif kind == "discrete-saturation":
        (compressed_search if tight else agglomerate)(o)
    elif kind == "saturating" and tight:
        bundle_search(o)
    else:
        chain_search(o)


def main():
    line = sys.stdin.readline()
    if not line:
        return
    o = Oracle(json.loads(line))
    try:
        solve(o)
    except StopSearch:
        pass
    subset = [i for i, bit in enumerate(o.bits) if o.best & bit]
    print(json.dumps({"op": "result", "subset": subset}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
