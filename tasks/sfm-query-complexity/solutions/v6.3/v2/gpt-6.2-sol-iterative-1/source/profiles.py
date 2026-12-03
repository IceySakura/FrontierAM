"""Oracle-guided coarse thresholds, contextual rankings, and large moves."""
import itertools

import numpy as np


def mask(o, select):
    return sum(b for b, t in zip(o.bits, select) if t)


def unpack(o, s):
    return np.fromiter((bool(s & b) for b in o.bits), bool, o.n)


def changes(o, s, indices=None):
    if indices is None:
        indices = range(o.n)
    vals = o.query([s] + [s ^ o.bits[i] for i in indices])
    return np.array(vals[1:]) - vals[0]


def gradient(o, s):
    return changes(o, s) * np.where(unpack(o, s), -1, 1)


def ranks(o, vectors, allowance, density=14, both=False):
    """Interleave sparse paths; no single direction can exhaust the allowance."""
    if not allowance:
        return []
    paths = []
    n = o.n
    for vec in vectors:
        for mult in ((1, -1) if both else (1,)):
            order = np.argsort(mult * vec, kind="stable")
            cuts = set(np.round(np.linspace(.08*n, .92*n, density)).astype(int))
            cuts.update([int(np.sum(mult * vec < 0))])
            gaps = np.diff((mult * vec)[order])
            # Preserve real breaks even when they do not align with the coarse grid.
            lo, hi = max(1, n // 12), n - max(1, n // 12)
            large = np.argsort(gaps[lo - 1:hi - 1])[-3:] + lo
            cuts.update(large)
            ragged = [0]
            for i in order:
                ragged.append(ragged[-1] | o.bits[i])
            center = [int(np.sum(mult * vec < 0)), n//2, *large[::-1]]
            sample = [ragged[k] for k in center if 0 < k < n]
            sample.extend(ragged[k] for k in sorted(cuts) if 0 < k < n)
            paths.append(list(dict.fromkeys(sample)))
    queries = [s for batch in itertools.zip_longest(*paths)
               for s in batch if s is not None]
    selected = list(dict.fromkeys(s for s in queries if s not in o.cache))[:min(o.left, allowance)]
    o.query(selected)
    return selected


def structured_trials(o, profiles, max_queries, k=6):
    """Explore unions of groups from ordered features with scale breaks."""
    n = o.n
    if max_queries <= 0:
        return
    lists = []
    for values in profiles:
        order = np.argsort(values, kind="stable")
        vals = values[order]
        spacing = np.diff(vals)
        allcuts = list(range(0, n, max(1, n // k)))[1:k]
        chosen = [0, n]
        # Bound the smallest bin; spend more cuts where the scores separate.
        for cut in np.argsort(spacing)[::-1]+1:
            if all(abs(cut - c) >= n/(2.6*k) for c in chosen):
                chosen.append(int(cut))
                if len(chosen) == k+1:
                    break
        if len(chosen) < k+1:
            for cut in allcuts:
                if all(abs(cut - c) >= n/(3.5*k) for c in chosen):
                    chosen.append(int(cut))
                    if len(chosen) == k+1:
                        break
        chosen.sort()
        groups = [sum(o.bits[i] for i in order[l:r]) for l, r in zip(chosen, chosen[1:])]
        # Put individual groups, their complements and two-group unions first.
        ids = list(range(len(groups)))
        tests = groups + [o.full ^ s for s in groups]
        for count in range(2, len(ids) // 2 + 1):
            seq = [sum(groups[j] for j in iset) for iset in itertools.combinations(ids, count)]
            tests.extend(seq)
            tests.extend(o.full ^ s for s in seq)
        lists.append(tests)
    tests = [s for batch in itertools.zip_longest(*lists) for s in batch if s is not None]
    o.query(list(dict.fromkeys(s for s in tests if s not in o.cache))[:min(max_queries, o.left)])


def restricted_trials(o, X, scores, allowance, stride=None):
    """Sparse bidirectional paths about X, followed by the best path neighborhoods."""
    if not allowance or not o.left:
        return
    paths = []
    mem = unpack(o, X)
    for vec in scores:
        order = np.argsort(vec, kind="stable")
        for idx in (order[~mem[order]], order[mem[order]][::-1]):
            if len(idx) < 2:
                continue
            path = [X]
            for i in idx:
                path.append(path[-1] ^ o.bits[i])
            paths.append(path)
    if not paths:
        return
    grids = []
    for p in paths:
        L = len(p) - 1
        ks = sorted(set([1, 2, 4, 7, L - 1, L] +
                        list(range(max(3, L//9) if stride is None else stride,
                                   L, max(3, L//9) if stride is None else stride))))
        grids.append([p[k] for k in ks if 0 < k <= L])
    candidates = [s for row in itertools.zip_longest(*grids) for s in row if s is not None]
    q = min(allowance, o.left)
    starts = list(dict.fromkeys(s for s in candidates if s not in o.cache))[:(2*q)//3]
    o.query(starts)
    paths.sort(key=lambda p: min(o.cache.get(s, float("inf")) for s in p[1:]))
    trials = []
    for p in paths[:min(6, len(paths))]:
        j = min(range(1, len(p)), key=lambda k: o.cache.get(p[k], float("inf")))
        radii = range(1, min(14, len(p)))
        trials.append([p[k] for j2 in radii for k in (j-j2, j+j2) if 0 < k < len(p)])
    seq = [s for row in itertools.zip_longest(*trials) for s in row if s is not None]
    o.query(list(dict.fromkeys(s for s in seq if s not in o.cache))[:min(o.left, q-len(starts))])


def uncross(o, X, count):
    if not count or not o.left:
        return
    n = o.n
    near = sorted(((v, s) for s, v in o.cache.items()
                   if .10*n < s.bit_count() < .90*n), key=lambda p: p[0])
    pool = [X]
    for _, s in near:
        if all((t ^ s).bit_count() >= max(3, n//20) for t in pool):
            pool.append(s)
            if len(pool) >= 14:
                break
    trials = [z for i, s in enumerate(pool) for t in pool[i+1:] for z in (s|t, s&t)]
    o.query(list(dict.fromkeys(s for s in trials if s not in o.cache))[:min(count, o.left)])


def best_interior(o, lo=.19, hi=.81):
    subset, _ = min(((s, v) for s, v in o.cache.items()
                     if lo * o.n <= s.bit_count() <= hi * o.n),
                    key=lambda sv: sv[1], default=(0, 0.))
    return subset


def symmetry_probe(o, rng, center, spread):
    masks = [mask(o, rng.random(o.n) < p) for p in (.24, .46, .54, .73)]
    vals = o.query([s for x in masks for s in (x, o.full ^ x)])
    err = np.array(vals[::2]) - vals[1::2]
    err -= [2 * np.sum(center[unpack(o, s)]) for s in masks]
    return float(np.max(np.abs(err))) <= 2e-8 * np.sum(spread)


def compound(o, base, diff, width, reserve=0, stride=False):
    """Try simultaneous sign moves and short walks near the sign boundary."""
    if not base:
        return
    tol = 5e-12 * max(abs(o.cache[base]), 1.)
    mem = unpack(o, base)
    signed = diff * np.where(mem, -1, 1)
    good = diff < -tol
    adds, removes = mask(o, ~mem & good), mask(o, mem & good)
    trials = [base | adds, base ^ removes, (base | adds) ^ removes,
              mask(o, signed < -tol)]
    if stride:
        norm = signed / width
        for mult in (.125, .25, .5, .75, 1.):
            z = np.quantile(np.abs(norm), mult)
            if z > 0:
                trials.append(mask(o, norm < -z))
                trials.append(mask(o, norm < z))
    o.query(trials, partial=True)


def finish(o, rng, diff, base, width):
    """Refine the incumbent; use partial scans when only a short tail remains."""
    n = o.n
    tol = 1e-11 * max(abs(o.bestval), 1)
    while o.left >= n + 5 and o.best != base and o.best:
        base = o.best
        diff = changes(o, base)
        compound(o, base, diff, width, stride=False)
    if not o.left:
        return
    if not o.best and o.left >= 24:
        x = best_interior(o, .14, .86)
        if x:
            uncross(o, x, min(n//4, o.left//3))
    x = o.best if o.best else best_interior(o)
    if x == 0:
        return
    drop = x ^ base
    order = np.argsort(diff / np.sqrt(width) + 1e-11 * rng.random(n))
    close = list(order[:min(n, max(12, (o.left * 3) // 4))])
    if drop and diff is not None:
        close = list(dict.fromkeys(close + [i for i, b in enumerate(o.bits) if drop & b]))
    for i in close:
        if o.left == 0:
            break
        val = o.query([x ^ o.bits[i]])[0]
        if val < o.cache[x] - tol:
            x ^= o.bits[i]
    if not o.left:
        return
    x = o.best
    # Bundle the least costly changes of each sign; submodularity makes such
    # moves complementary even when the individual move is a loss.
    for mem in (0, 1):
        near = [i for i in order if bool(x & o.bits[i]) == mem]
        for sz in (2, 3, 5, 8, 13, 21):
            for j in range(3):
                idx = near[j:j + sz]
                if len(idx) == sz:
                    o.query([x ^ sum(o.bits[i] for i in idx)], partial=True)
    x = o.best
    near = order[:min(n, max(12, int(2*np.sqrt(o.left+1))))]
    o.query([x ^ o.bits[i] ^ o.bits[j] for t, i in enumerate(near)
             for j in near[t + 1:] if bool(x & o.bits[i]) == bool(x & o.bits[j])],
            partial=True)
