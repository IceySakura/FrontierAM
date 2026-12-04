"""Budgeted submodular minimization using only cached value queries."""
from __future__ import annotations

import base64
import json
import os
import sys

import numpy as np
from defect import defect_pair, sided_round
from kernels import local_kernel, reward_closure


class QueryBudgetError(RuntimeError):
    """Raised before writing a request that would exceed the query budget."""


class Oracle:
    def __init__(self):
        init = json.loads(sys.stdin.readline())
        self.n = int(init["n"])
        self.budget = int(init["budget"])
        self.used = 0
        self.full = (1 << self.n) - 1
        self.width = (self.n + 7) // 8
        self.bits = [1 << i for i in range(self.n)]
        self.cache = {0: 0.0, self.full: 0.0}
        self.best = 0
        self.low = 0.0
        self.lower = -float("inf")
        self.use_envelope = False

    @property
    def left(self):
        return self.budget - self.used

    def cost(self, masks):
        return len(set(masks).difference(self.cache))

    def eval(self, masks):
        todo = list(dict.fromkeys(s for s in masks if s not in self.cache))
        if len(todo) > self.left:
            raise QueryBudgetError("candidate batch exceeds the remaining budget")
        for start in range(0, len(todo), 512):
            group = todo[start:start + 512]
            raw = b"".join(s.to_bytes(self.width, "little") for s in group)
            req = {"op": "eval_bits", "count": len(group),
                   "bits_b64": base64.b64encode(raw).decode("ascii")}
            print(json.dumps(req, separators=(",", ":")), flush=True)
            rep = json.loads(sys.stdin.readline())
            values = rep["values"]
            if len(values) != len(group):
                raise ValueError("incorrect oracle response length")
            self.used += len(group)
            for s, val in zip(group, values):
                self.cache[s] = val
                if val < self.low:
                    self.best, self.low = s, val
        return np.asarray([self.cache[s] for s in masks])

    def affordable(self, masks, limit=None):
        """Evaluate as much of a priority list as fits, including cached values."""
        if limit is None:
            limit = self.left
        else:
            limit = min(limit, self.left)
        todo = []
        taken = set()
        for s in masks:
            if s in self.cache or s in taken:
                todo.append(s)
            elif limit:
                limit -= 1
                taken.add(s)
                todo.append(s)
        return todo, self.eval(todo)

    def subset(self, mask):
        return [i for i, bit in enumerate(self.bits) if mask & bit]

    def mask(self, coords):
        return sum(self.bits[int(i)] for i in coords)

    def done(self):
        print(json.dumps({"op": "result", "subset": self.subset(self.best)}), flush=True)


def prefix_masks(o, order, start=0):
    out = [start]
    for i in order:
        start |= o.bits[int(i)]
        out.append(start)
    return out


def chain(o, order, start=0):
    masks = prefix_masks(o, order, start)
    vals = o.eval(masks)
    g = np.zeros(o.n)
    g[order] = np.diff(vals)
    return g


def ray(o, score, steps, start=0, allowed=None, extra=()):
    if allowed is None:
        order = np.argsort(score, kind="stable")
    else:
        order = allowed[np.argsort(score[allowed], kind="stable")]
    masks = prefix_masks(o, order, start)
    k = len(order)
    if steps >= k:
        idx = np.arange(k + 1)
    else:
        idx = np.round(np.linspace(0, k, steps + 1)).astype(int)
    idx = list(dict.fromkeys([*extra, *idx]))
    a = [masks[t] for t in idx if 0 <= t <= k]
    if o.cost(a) <= o.left:
        vals = o.eval(a)
        at = idx[int(np.argmin(vals))]
        if steps < k and len(idx) >= 4:
            step = max(1, int(np.ceil(k / steps)))
            around = range(max(0, at-step+1), min(k, at+step-1)+1)
            o.affordable([masks[i] for i in around], 2*step)
    else:
        o.affordable(a)


def min_norm(gradients):
    """Tiny convex QP over the acquired base vectors (fully corrective)."""
    G = np.asarray(gradients)
    H = G @ G.T
    k = len(G)
    largest = max(np.linalg.norm(H, 2), 1e-300)
    H = H / largest
    # Projected accelerated gradient is adequate at this small dimension.
    a = np.full(k, 1.0 / k)
    b = a.copy()
    for t in range(1, 121):
        z = b - H @ b
        zs = np.sort(z)[::-1]
        mu = np.max((np.cumsum(zs) - 1) / np.arange(1, k+1))
        new = np.maximum(z - mu, 0)
        b = new + (t-1)/(t+2) * (new-a)
        a = new
    return a @ G


def neighborhood(o, s, order=None, cap=None):
    """Query exact one-coordinate marginal costs in the given priority order."""
    if order is None:
        order = np.arange(o.n)
    toggles = [s ^ o.bits[int(i)] for i in order]
    mapping = dict(zip(toggles, order))
    choices, value = o.affordable(toggles, cap)
    coords = np.asarray([mapping[t] for t in choices], dtype=int)
    d = value - o.cache[s]
    return coords, d


def descent(o, score, rng):
    """Sequential local search, skipping flips already evaluated at the same set."""
    cur = o.best
    scale = max(float(np.median(abs(score))), 1e-10)
    order = np.argsort(score * np.array([(-1 if cur & b else 1) for b in o.bits]),
                       kind="stable")
    while o.left:
        moved = False
        for i in order:
            t = cur ^ o.bits[i]
            if t not in o.cache and not o.left:
                return
            val = o.eval([t])[0]
            if val < o.cache[cur] - 1e-11 * max(1.0, abs(val)):
                cur = t
                moved = True
        if not moved:
            break
        order = np.argsort(score * np.array([(-1 if cur & b else 1) for b in o.bits])
                           + 0.08*scale*rng.standard_normal(o.n))

    while o.left:
        cur = o.best
        sigma = score * np.array([(-1 if cur & b else 1) for b in o.bits])
        L = np.argsort(sigma, kind="stable")[:min(o.n, 24)]
        masks = [cur ^ o.bits[i] ^ o.bits[j] for k, i in enumerate(L) for j in L[k+1:]]
        if not o.cost(masks):
            break
        rng.shuffle(masks)
        old = o.best
        o.affordable(masks, min(o.left, 128))
        if old == o.best and o.left < 8:
            break


def endpoint_seed(o):
    a = o.eval(o.bits)
    b = -o.eval([o.full ^ v for v in o.bits])
    width = np.maximum(a - b, 1e-9)
    midpoint = (a + b)/2
    balance = midpoint / width
    return a, b, width, midpoint, balance


def centered_sweep(o, a, b, width, proposals=60, cap=None, base=None, rng=None):
    """Estimate both interval midpoints and scan for multi-coordinate moves."""
    if base is None:
        base = o.best
    obs = base != 0 and base != o.full
    if obs:
        inside = np.array([bool(base & v) for v in o.bits])
        order = None
        if cap is not None:
            sigma0 = (a + b) * (1 - 2*inside) / width
            order = np.argsort(sigma0, kind="stable")
        coords, delta = neighborhood(o, base, order, cap)
        m = (a + b)/2
        m[coords] = np.where(inside[coords], -delta, delta)
        if o.use_envelope and len(coords)==o.n:
            envelope_move(o,base,m,width)
        ts, rs = np.flatnonzero(inside), np.flatnonzero(~inside)
        rm = (a[ts] + m[ts]) / 2
        ad = (b[rs] + m[rs]) / 2
        down_w = np.maximum(a[ts] - m[ts], 1e-9)
        up_w = np.maximum(m[rs] - b[rs], 1e-9)
        for power in (1, .45, 0):
            ray(o, translate(o.n, ts, rm / down_w**power),
                max(5, proposals//8), allowed=ts)
            ray(o, translate(o.n, rs, ad / up_w**power),
                max(5, proposals//8), start=base, allowed=rs)
        ray(o, m/width**.66, max(8, proposals//3),
            extra=(int((m < 0).sum()),))
        return m
    return (a + b) / 2


def translate(n, idx, vals):
    out = np.zeros(n)
    out[idx] = vals
    return out


def orient(o, rng, variant, seed=None, kernel=False):
    n = o.n
    a, b, width, mid, ratio = seed if seed is not None else endpoint_seed(o)
    ranks = [ratio, mid / width**.5, mid, -a, b]
    for j, score in enumerate(ranks):
        ray(o, score, 25 if j == 0 else (16 if j < 3 else 12),
            extra=(int(np.count_nonzero(score < 0)),))
    if os.environ.get("SFM_TRACE"):
        print(f"endpoints q={o.used} a=[{a.min():.3g},{a.max():.3g}] "
              f"b=[{b.min():.3g},{b.max():.3g}] rat={np.quantile(ratio,[0,.1,.5,.9,1])} "
              f"best={o.low:.12g} k={o.best.bit_count()}", file=sys.stderr)
    if variant == "orient-mn":
        h = []
        g = ratio
        for _ in range(2 if o.budget < 9*n else 5):
            h.append(chain(o, np.argsort(g, kind="stable")))
            g = min_norm(h)
            ray(o, g, 22, extra=(int((g < 0).sum()),))
        if o.left >= n+64:
            g = centered_sweep(o, a, b, width)
    else:
        g = mid
        for j in range(2 if o.budget < 9*n else 5):
            if o.left < n+110:
                break
            base = o.best
            if not base:
                v = ratio
                k = int(.5*n)
                base = o.mask(np.argsort(v)[:k])
                o.eval([base])
            g = centered_sweep(o, a, b, width, base=base)
            if os.environ.get("SFM_TRACE"):
                print(f"interval q={o.used} best={o.low:.12g} k={o.best.bit_count()}",
                      file=sys.stderr)
            if o.best == base:
                break
    if kernel and o.left >= 50 and o.best not in (0, o.full):
        s = o.best
        inside = np.asarray([bool(s & bit) for bit in o.bits])
        score = g/width**.45
        p = score*np.where(inside,-1,1)
        ids, vals = neighborhood(o,s,np.argsort(p)[:max(20,int(n*.3))],
                                 min(o.left//5, max(20,int(n*.3))))
        p[ids] = vals/width[ids]**.45
        local_kernel(o,s,p,int(o.left*.75))
    descent(o, g/width**.5, rng)


def paired_test(o, mid, rng):
    masks = [o.mask(rng.choice(o.n, size=int(o.n*p), replace=False)) for p in (.18,.43,.74)]
    v = o.eval([*masks, *(o.full ^ s for s in masks)])
    linear = np.array([mid[o.subset(s)].sum() for s in masks])
    err = np.linalg.norm(v[:3] - v[3:] - 2*linear)
    scale = np.linalg.norm(v)+np.linalg.norm(linear)
    return err / max(1e-9, scale)


def acquire(o, s, a, b):
    """Marginals at a landmark set, including leave-one-out on the set."""
    o.eval([s])
    coords, d = neighborhood(o, s)
    inside = np.asarray([bool(s & x) for x in o.bits])
    m = np.where(inside, -d, d)
    j = np.clip((a-m)/np.maximum(a-b, 1e-9),0,1)
    if o.use_envelope:
        envelope_move(o,s,m,np.maximum(a-b,1e-9))
    return m, j


def midrays(o, a, b, steps=20):
    width = np.maximum(a-b, 1e-9)
    mid = (a+b)/2
    q = mid/width
    ray(o, q, steps, extra=(int((q<0).sum()),))
    ray(o, mid / np.sqrt(width), max(8, steps//2), extra=(int((mid<0).sum()),))
    ray(o, mid, max(8, steps//2))
    return q


def interior(o, s=None, nmin=.15, nmax=.85):
    if s is None:
        s = o.best
    if nmin*o.n <= s.bit_count() <= nmax*o.n:
        return s
    opts = ((val, u) for u,val in o.cache.items() if nmin*o.n <= u.bit_count() <= nmax*o.n)
    return min(opts, default=(0, s))[1]


def weighted_min_norm(history, width, power):
    w = (width / max(np.median(width),1e-20))**(.5*power)
    return min_norm(np.array(history)/w)*w


def refine_interval(o, center, active, rank, width, iterations, power=1., symmetric=False):
    """Optimize a pinned interval using low-dimensional fully corrective models."""
    n = o.n
    active = np.asarray(active, dtype=int)
    active_mask = o.mask(active)
    start = center & (o.full ^ active_mask)
    h = []
    score = rank.copy()
    inside = np.array([bool(center & bit) for bit in o.bits])
    rank = rank / width**power
    order = active[np.argsort(rank[active] + 1e6*(~inside[active]), kind="stable")]
    for j in range(iterations):
        if j == 1 and symmetric:
            # Keep the pivot but reverse its two constituent paths.
            left = order[inside[order]]
            right = order[~inside[order]]
            order = np.r_[left[::-1], right[::-1]]
        if o.cost(prefix_masks(o, order, start)) > o.left:
            break
        d = chain(o, order, start)
        h.append(d)
        score = weighted_min_norm(h, width, power) if len(h) > 1 else d
        scale = np.maximum(width**power, 1e-20)
        order = active[np.argsort((score/scale)[active], kind="stable")]
        exact = start | o.mask(active[score[active] < 0])
        if exact not in o.cache and o.left:
            o.eval([exact])
        if len(h)>1 and np.linalg.norm(h[-1]-h[-2],np.inf) <= 1e-11*max(1., np.max(width)):
            break
    pred = rank * width**power
    pred[active] = score[active]
    return pred


def probe_mix(o, rng, seed, sym):
    n = o.n
    a,b,width,mid,ratio = seed
    ranks = [ratio, mid / width**.5, mid]
    for j, s in enumerate(ranks):
        ray(o,s,(32,15,12)[j],extra=(int((s<0).sum()),))
    strong = o.budget >= 9*n
    start = interior(o)
    power = 0.8
    loops = 2 if not strong else 5
    h = []
    j = 0
    d = mid
    next_order = np.argsort(ratio,kind="stable")
    if sym > 1e-6:
        next_order = np.argsort(.70*ratio + .17*rng.standard_normal(n))
    while j < loops and o.left >= 1.35*n:
        if o.cost(prefix_masks(o, next_order)) > o.left:
            break
        g = chain(o, next_order)
        h.append(g)
        d = weighted_min_norm(h, width, power)
        if len(h) >= 2:
            ray(o, d/width**power, 13, extra=(int((d<0).sum()),))
        if sym > .00001 and j == 0:
            inside = np.asarray([bool(start & bit) for bit in o.bits])
            next_order = np.argsort((d/width**power)+.08*(~inside),kind="stable")
        else:
            next_order = np.argsort(d/width**power,kind="stable")
        j += 1
    if os.environ.get("SFM_TRACE"):
        print(f"mix sym={sym:.4g} q={o.used} low={o.low:.10g} k={o.best.bit_count()}",
              file=sys.stderr)
    if o.left > n+64 and o.best != 0:
        m = centered_sweep(o,a,b,width,proposals=36)
        d = .65*m + .35*d
    if o.left > 96:
        start = interior(o)
        inside = np.asarray([bool(start & bit) for bit in o.bits])
        priority = d / width**power * (1-2*inside)
        active = np.argsort(priority)[:min(int(.45*n), max(8,int(.36*o.left)))]
        pred = refine_interval(o,start, active, d,width, 2,power,symmetric=True)
        d = .4*d + .6*pred
    descent(o,d/width**power,rng)


def diagnose(o, rng, seed):
    a,b,w,m,r = seed
    sym = paired_test(o,m,rng)
    size = max(1, o.n//6)
    ids = rng.permutation(o.n)
    A,B,C = [o.mask(ids[j*size:(j+1)*size]) for j in range(3)]
    vs = o.eval([A,B,C,A|B,A|C,B|C,A|B|C])
    cubic = abs(vs[:3].sum() - vs[3:6].sum() + vs[6])
    cubic /= max(1e-9,np.linalg.norm(vs))
    k = int(o.n*.10)
    batch = [o.mask(rng.choice(o.n, k, replace=False)) for _ in range(4)]
    vs = o.eval([*batch, *(o.full ^ s for s in batch)])
    saturation = float(np.mean(vs[:4]+vs[4:]) / max(k/o.n*w.sum(), 1e-10))
    variation = float(np.std(w) / max(np.mean(w),1e-10))
    if os.environ.get("SFM_TRACE"):
        print(f"diag sym={sym:.6g} cubic={cubic:.6g} sat={saturation:.5g} var={variation:.5g} "
              f"rw={np.quantile(r, [.1,.5,.9])}",file=sys.stderr)
    return sym,cubic,saturation,variation


def early_dense(o,rng):
    n = o.n
    I = rng.choice(n, size=min(n,24),replace=False)
    S = [o.bits[i] for i in I]
    a = o.eval(S)
    b = o.eval([o.full ^ x for x in S])
    w = a+b
    cv = np.std(w)/max(np.mean(w),1e-20)
    if cv > .63 or np.min(w) <= 0:
        return False
    J = rng.permutation(len(I))
    P = [S[i] | S[j] for i,j in zip(J,np.roll(J,1)) if i != j]
    inter = (a[J]+a[np.roll(J,1)]-o.eval(P))
    density = np.mean(inter > 1e-9*np.mean(w))
    large = np.max(inter)/max(np.mean(w),1e-20)
    frac = np.std((a-b)/w)
    if os.environ.get("SFM_TRACE"):
        print(f"early cv={cv:.4g},ly={density:.4g},hi={large:.4g},ratio-std={frac:.4g}",
              file=sys.stderr)
    return density >= .96 and frac < .40 and large < .18


def delta_paths(o,s,m,step=22):
    inside = np.array([bool(s & b) for b in o.bits])
    projected = o.mask(np.flatnonzero(m < 0))
    plus = projected & (o.full ^ s)
    minus = s & (o.full ^ projected)
    masks = [projected,s|plus,s^minus]
    for region, cost in ((np.flatnonzero(inside), -m), (np.flatnonzero(~inside),m)):
        order = region[np.argsort(cost[region],kind="stable")]
        l = len(region)
        d = int(np.count_nonzero(cost[region]<0))
        indices = sorted(set(np.r_[np.arange(1,min(5,l)+1),
            np.arange(max(1,d-2),min(l,d+3)+1),
            np.round(np.linspace(1,l,max(2,step//2))).astype(int)]))
        cur = s
        for j,i in enumerate(order):
            cur ^= o.bits[i]
            if j+1 in indices:
                masks.append(cur)
    o.affordable(masks)


def dense_search(o,rng,seed=None):
    n = o.n
    m = None
    anchor = o.mask(rng.choice(n, n//2, replace=False))
    if seed is not None:
        a,b,w,mid,r=seed
        midrays(o,a,b,24)
        anchor = interior(o)
    else:
        w = None
    prior = {}
    strong = o.budget >= 9*n
    loops = 4 if not strong else 8
    displaced = 0
    proportions = [.68,.32,.57,.43,.75,.25]
    for k in range(loops):
        if o.left < n+85:
            break
        o.eval([anchor])
        cur = anchor
        _,d = neighborhood(o,cur)
        inside = np.asarray([bool(cur & b) for b in o.bits])
        m = np.where(inside,-d,d)
        prior[cur] = m
        if o.use_envelope:
            envelope_move(o,cur,m,w)
        ray(o,m,40 if k==0 else 18,extra=(int((m<0).sum()),))
        if w is not None:
            ray(o,m/w**.58,19,extra=(int((m<0).sum()),))
        delta_paths(o,cur,m,18)
        # In a settled solution spend the balance on marginal rechecks rather than another full sweep.
        if o.best != 0 and o.best not in prior:
            anchor = o.best
        elif o.best == 0 or o.best.bit_count() < .11*n or o.best.bit_count() > .89*n:
            # Try alternate locations along the observed central ordering.
            s = interior(o)
            if s not in prior:
                anchor = s
            else:
                p = proportions[displaced % len(proportions)]
                displaced += 1
                anchor = o.mask(np.argsort(m)[:int(n*p)])
        else:
            p = max(.15, min(.85, o.best.bit_count()/n + (.18 if displaced % 2 == 0 else -.20)))
            displaced += 1
            # A wide, nested perturbation can reach a different basin.
            at = o.best
            dm = prior[at]
            if n*p >= at.bit_count():
                add = np.array(o.subset(o.full ^ at),dtype=int)
                anchor = at | o.mask(add[np.argsort(dm[add])][:int(n*p)-at.bit_count()])
            else:
                rem = np.array(o.subset(at),dtype=int)
                anchor = o.mask(rem[np.argsort(dm[rem])][:int(n*p)])
        if anchor in prior:
            p = proportions[displaced % len(proportions)]
            displaced += 1
            anchor = o.mask(np.argsort(m)[:int(n*p)])
            if anchor in prior:
                break
        if os.environ.get("SFM_TRACE"):
            print(f"dense {k} q={o.used} k={o.best.bit_count()} best={o.low:.12g}",file=sys.stderr)
    if m is None and seed is not None:
        m = mid
    if m is not None:
        m = prior[min(prior,key=lambda s:(s ^ o.best).bit_count())] if prior else m
        # First polish flips nearest to changing sign. The same exact cache
        # services both the full sweeps and the subsequent 1- and 2-opt probes.
        polish(o,m,rng)


def polish(o,m,rng):
    n=o.n
    m = m.copy()
    rounds = 0
    while o.left and rounds < 12 and o.best not in (0,o.full):
        s = o.best
        inside = np.asarray([bool(s & b) for b in o.bits])
        pri = m*np.where(inside,-1,1)
        order = np.argsort(pri,kind="stable")
        cool = min(n, min(o.left, 36+rounds*9))
        for j in range(0,n,16):
            coord,d = neighborhood(o,s,order[j:j+16],cool)
            cool -= len(coord)
            m[coord] = np.where(inside[coord],-d,d)
            if o.best != s or cool <= 0:
                break
        if o.best == s:
            break
        rounds += 1
    if o.left:
        descent(o,m,rng)


def group_candidates(o, order, count):
    return [o.mask(c) for c in np.array_split(order,min(count,len(order))) if len(c)]


def envelope_move(o,base,m,width):
    """Run the analyzed two-sided move after a complete marginal sweep."""
    import random
    if o.left < 7:
        return
    n=o.n
    if width is not None:
        rank=abs(m)/np.sqrt(width)
    else:
        rank=abs(m)
    # Whole sides are covered. Enumerate larger blocks only near the
    # boundary; all singleton values are already known from the sweep.
    triples=min(max(2,n//42),7,(o.left-3)//4)
    both = [[],[]]
    for i in np.argsort(rank,kind="stable"):
        bit=o.bits[i]
        both[0 if base & bit else 1].append(bit)
    windows=[]
    remain=triples
    for j,side in enumerate(both):
        k=min(len(side)//3, (remain+1)//2 if j==0 else remain)
        remain-=k
        left=3*k
        windows.append([side[t:t+3] for t in range(0,left,3)] +
                       [[bit] for bit in side[left:]])
    rng=random.Random((base ^ (base>>41))+n*14159)
    before=o.low
    start=o.used
    D,A=sided_round(o,base,windows[0],windows[1],3,rng,certificate=True)
    bound=D[3]+A[3]-D[4]-A[4]-o.cache[base]
    o.lower=max(o.lower,bound)
    if os.environ.get("SFM_TRACE"):
        print(f"envelope q+={o.used-start} prev={before:.12g} "
              f"best={o.low:.12g} df={D[4]+A[4]:.12g} lb={bound:.12g}",
              file=sys.stderr)


def theory_step(o, base, g, w, rng, limit):
    """Complete small-window envelope searches in both directions of a minor."""
    if (not base or base == o.full or limit < 18 or
            os.environ.get("SFM_NO_ENVELOPE")):
        return
    import random
    srng = random.Random(int(rng.integers(1<<30)))
    order = np.argsort(abs(g)/np.sqrt(w),kind="stable")
    # The complete table on a window of size 3 has at most seven new
    # nonempty values. No coarsening is interrupted by a budget check.
    window_count = min(12, (limit-4)//7)
    if window_count < 2:
        return
    n0 = int(window_count*.55)
    windows = []
    for remove, kmax in ((False,n0),(True,window_count-n0)):
        pool = [o.bits[i] for i in order if bool(base & o.bits[i]) == remove]
        k = min(len(pool),3*kmax)
        windows.append([pool[i:min(i+3,k)] for i in range(0,k,3)])
    add,drop = windows
    D,A=sided_round(o,base,drop,add,3,srng)
    o.affordable([D[0] ^ A[0] ^ base])


def coarse_minimize(o, blocks, ranking, allowance, rng):
    """Optimize a contracted function without assuming a quadratic quotient."""
    k = len(blocks)
    if k < 2 or allowance < k:
        return
    budget = min(o.left,allowance)
    stop = o.used + budget
    start = o.best & (o.full ^ sum(blocks))
    priorities = np.array([ranking[o.subset(B)].mean() for B in blocks])
    sizes = np.array([B.bit_count() for B in blocks],dtype=float)
    order = np.argsort(priorities,kind="stable")
    history = []
    last = None
    for turn in range(min(15, max(1,budget//max(1,k)+1))):
        masks = [start]
        for i in order:
            masks.append(masks[-1] | blocks[i])
        if o.cost(masks) > stop-o.used:
            break
        vals = o.eval(masks)
        y = np.zeros(k)
        y[order] = np.diff(vals)
        history.append(y)
        if turn == 0:
            order = order[::-1]
        else:
            g = weighted_min_norm(history,sizes,.60)
            selected = start | sum(blocks[i] for i in np.flatnonzero(g<0))
            if selected in o.cache or o.used < stop:
                o.eval([selected])
            order = np.argsort(g/sizes**.60,kind="stable")
            if last is not None and np.array_equal(order,last):
                score = (g/sizes**.6)
                span = max(float(np.std(score)),1e-30)
                order = np.argsort(score+span*.14*rng.standard_normal(k))
            last=order.copy()
    if o.used < stop:
        b = o.best
        cand = [b|B for B in blocks] + [b&(o.full^B) for B in blocks]
        o.affordable(cand,stop-o.used)


def row_coarsen(o,rng,seed):
    """Pivot on weighted collisions and find low-cut cohorts by row sweeps."""
    import random
    a,b,w,mid,r=seed
    n=o.n
    strong=o.budget>=9*n
    srng=random.Random(int(rng.integers(1<<30)))
    total=float(w.sum())
    midrays(o,a,b,18)
    residual = np.arange(n)
    cohorts=[]
    affinities=[]
    reserve=int(.72*n if not strong else 1.5*n)
    count=0
    def scalar(s):
        if s not in o.cache:
            o.eval([s])
        return o.cache[s]
    while len(residual) >= max(8,int(.12*n)) and o.left >= len(residual)+reserve+96:
        ids=residual.copy()
        trial=[o.bits[i] for i in ids]
        srng.shuffle(trial)
        pair=defect_pair(trial,scalar,srng,1e-11*max(total,1e-20))
        if pair is None:
            break
        chosen=np.asarray([t.bit_length()-1 for t in pair])
        pref=abs(mid[chosen])/w[chosen]**.52
        pivot=int(chosen[np.argmax(pref)])
        ids=ids[ids!=pivot]
        S=o.bits[pivot]
        fpair=o.eval([S | o.bits[i] for i in ids])
        affinity=np.maximum(0., a[pivot]+a[ids]-fpair)
        root=float(affinity.max()) if len(affinity) else 0.
        if root <= 1e-12*total:
            break
        fp=np.zeros(n)
        fp[ids]=affinity/np.maximum(w[ids],1e-20)**.60
        fp[pivot]=max(1e-20,float(fp.max())*1.1)
        affinities.append(fp)
        options=[]
        for pow in (.12,.64):
            rank=np.argsort(-affinity/w[ids]**pow,kind="stable")
            order=ids[rank]
            upto=min(len(order), max(8,min(int(.43*n),int(.70*len(order)))))
            min_len=max(3,min(int(.06*n),upto//2))
            masks=prefix_masks(o,order[:upto],S)
            marks=list(np.round(np.linspace(min_len,upto,10)).astype(int))
            # Inspect both sides of abrupt changes in the normalized overlap.
            scores=affinity[rank]/w[order]**pow
            ratios=scores[:upto]/np.maximum(scores[1:upto+1],1e-20) if upto<len(scores) else (
                scores[:upto-1]/np.maximum(scores[1:upto],1e-20))
            for j in np.argsort(ratios[min_len-1:])[-3:]+min_len:
                marks.append(int(j))
                marks.append(min(upto,int(j)+1))
            sub=[masks[k] for k in dict.fromkeys(marks)]
            options.extend(sub)
        options=list(dict.fromkeys(options))
        if o.cost([*options,*(o.full ^ s for s in options)]) > o.left:
            break
        obs=o.eval([*options,*(o.full ^ s for s in options)])
        k=len(options)
        mass=np.array([float(w[o.subset(S)].sum())/total for S in options])
        shaped=(1-mass**5-(1-mass)**5)/5
        score=(obs[:k]+obs[k:])/np.maximum(shaped*total,1e-20)
        # A slight preference for substantial cohorts avoids repeatedly
        # spending a row on a very small refinement of the same structure.
        score += .05/np.sqrt(np.maximum(mass,.012))
        j=int(np.argmin(score))
        B=options[j]
        cohorts.append(B)
        residual = np.array([i for i in residual if not B & o.bits[i]],dtype=int)
        count+=1
        if os.environ.get("SFM_TRACE"):
            print(f"cohort {count} size={B.bit_count()} form={score[j]:.5g} "
                  f"remain={len(residual)} q={o.used} best={o.low:.12g}",file=sys.stderr)
    if len(residual):
        rr=residual[np.argsort(r[residual],kind="stable")]
        count=max(1,min(8, (len(rr)+15)//16))
        cohorts += group_candidates(o,rr,count)
    if cohorts:
        k=len(cohorts)
        cost=min(o.left, int(n*(.55 if not strong else 1.1)))
        if k<=7 and (1<<k)<=cost:
            cand=[0]
            for B in cohorts:
                cand.extend([s|B for s in cand])
            o.eval(cand)
        elif k>1:
            coarse_minimize(o,cohorts,r,cost,rng)
    g=mid.copy()
    if o.left>=n+58 and o.best:
        g=centered_sweep(o,a,b,w,proposals=53)
    elif o.left>=110 and affinities:
        center=interior(o)
        sig=np.asarray([-1 if center & bit else 1 for bit in o.bits])
        priority=g*sig/w**.65
        ids,d=neighborhood(o,center,np.argsort(priority),min(o.left//3, max(45,n//3)))
        g[ids]=sig[ids]*d
        allowed=ids[:min(64,len(ids),o.left//3)]
        if len(allowed)>8:
            g=refine_interval(o,center,allowed,g,w,2,.62,symmetric=True)
    if o.left>=48:
        theory_step(o,o.best,g,w,rng,min(75,o.left//3))
    polish(o,g/w**.65,rng)


def top_bottom_interaction(o,rng,seed):
    a,b,w,mid,r=seed
    n=o.n
    K=min(n,48)
    ii=rng.choice(n,K,replace=False)
    jj=np.roll(ii,7)
    base=[o.bits[i]|o.bits[j] for i,j in zip(ii,jj)]
    v=o.eval(base)
    gap=a[ii]+a[jj]-v
    tol=1e-9*max(w.mean(),1e-20)
    keep=np.flatnonzero(gap>tol)
    if len(keep)==0:
        return 0.,0.
    keep=keep[:20]
    t=o.eval([o.full ^ base[i] for i in keep])
    top=-b[ii[keep]]-b[jj[keep]]-t
    ratio=float(np.count_nonzero(top<=tol))/len(keep)
    strength=float(np.median(gap[keep]/np.minimum(w[ii[keep]],w[jj[keep]])))
    return ratio,strength


def atom_search(o,rng,seed):
    """Discover deletion rewards under a coverage hypothesis."""
    a,b,w,mid,r=seed
    n=o.n
    strong=o.budget>=9*n
    c=-b
    total=float(c.sum())
    scale=max(total,1e-20)
    tol=2e-10*scale
    points=[]
    weights=[]
    rewardlog={}
    probe_end=min(o.budget,o.used + int(n*(3.15 if strong else 1.65)))
    if total <= tol:
        orient(o,rng,"orient",seed)
        return

    def raw(T):
        if T not in rewardlog:
            rewardlog[T] = float(c[o.subset(T)].sum())-o.eval([o.full ^ T])[0]
        return rewardlog[T]

    def remaining(T):
        return raw(T)-sum(u for s,u in zip(points,weights) if (s&T)==s)

    count=0
    feature = np.zeros(n)
    while o.used < probe_end and count < 65:
        count+=1
        score = rng.standard_normal(n) + (count%3)*.21*(c/w - np.mean(c/w)) / max(.045,np.std(c/w))
        # Bias alternate searches away from already sampled supports.
        if count%4==1 and feature.max()>0:
            score += feature/feature.max()
        order = np.argsort(score,kind="stable")
        T=o.full
        if remaining(T) <= tol:
            break
        jobs=[(0,n)]
        while jobs and o.used < probe_end:
            l,h=jobs.pop()
            K=T ^ o.mask(order[l:h])
            mass=remaining(K)
            if mass > tol:
                T=K
            elif h-l>1:
                j=(h+l)//2
                jobs.append((j,h))
                jobs.append((l,j))
        if jobs or o.used >= probe_end:
            break
        v=remaining(T)
        if T and v>tol:
            points.append(T)
            weights.append(v)
            feature[o.subset(T)] += v
    if os.environ.get("SFM_TRACE"):
        print(f"atoms={len(points)} sizes={[x.bit_count() for x in points[:20]]} "
              f"learned={sum(weights)/scale:.4g} q={o.used} best={o.low:.12g}",file=sys.stderr)

    if points:
        su=[o.subset(T) for T in points]
        weight=np.asarray(weights)
        rho=total/max(float(weight.sum()),tol)
        for p in np.geomspace(.45,max(4.,2.8*rho),24):
            ids=reward_closure(c,su,weight*p)
            o.affordable([o.full ^ o.mask(ids)])
        if strong:
            for p in np.geomspace(.7,max(3.,2.*rho),15):
                ids=reward_closure(c/w**.33,su,weight*p/max(np.mean(w**.33),1e-20))
                o.affordable([o.full ^ o.mask(ids)])
        ray(o,feature/np.maximum(c,1e-30),16)
        ray(o,feature/w**.66,16)
        o.affordable(points,24)
    midrays(o,a,b,16)
    ray(o,b/w**.48,16)
    g=mid.copy()
    for j in range(2 if not strong else 4):
        if o.left < n+75:
            break
        if j==0:
            s=interior(o)
        elif j%2 and points:
            score=feature/np.maximum(c,1e-20)
            s=o.mask(np.argsort(score)[:int(n*(.42+.10*(j//2)))])
        else:
            s=interior(o)
        d,z=acquire(o,s,a,b)
        g=d
        for score in (g, g/w**.58,g/w, .5*r+.5*d/w):
            ray(o,score,13,extra=(int((score<0).sum()),))
        delta_paths(o,s,g,14)
    if o.left>=55:
        theory_step(o,o.best,g,w,rng,min(o.left//3,int(n*.33)))
    polish(o,g/w**.50,rng)


def run(o):
    n=o.n
    if n<2 or not o.left:
        return
    if o.left<4*n:
        o.affordable([*o.bits, *(o.full^B for B in o.bits)])
        return
    rng=np.random.default_rng(8317+19*n)
    o.use_envelope=not os.environ.get("SFM_NO_ENVELOPE")
    if early_dense(o,rng):
        dense_search(o,rng)
        return

    seed=endpoint_seed(o)
    sym,cubic,sat,var=diagnose(o,rng,seed)
    if sym < 1e-7:
        if cubic < 1e-7:
            orient(o,rng,"orient",seed,kernel=True)
        else:
            row_coarsen(o,rng,seed)
    elif var < .62 and sat > .68:
        dense_search(o,rng,seed)
    elif sym < .62:
        orient(o,rng,"orient",seed)
    else:
        drop,_=top_bottom_interaction(o,rng,seed)
        if drop >= .55:
            if o.budget < 9*n:
                row_coarsen(o,rng,seed)
            else:
                atom_search(o,rng,seed)
        elif cubic > .14 and sym > .95:
            mode="orient" if o.budget < 9*n else "orient-mn"
            orient(o,rng,mode,seed)
        else:
            probe_mix(o,rng,seed,sym)


def main():
    o=Oracle()
    try:
        run(o)
    except QueryBudgetError:
        # The guard fires before sending a request. The incumbent is valid.
        if os.environ.get("SFM_TRACE"):
            print("query guard stopped a candidate batch",file=sys.stderr)
    o.done()


if __name__ == "__main__":
    main()
