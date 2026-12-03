"""Structured proposals and exact oracle acceptance for critically balanced SFM."""

import os
import sys

import numpy as np

from oracle import Done, Oracle
from chains import minnorm
from sketch import proposals as model_proposals
from reflected import reflect_fit
from contracts import symmetric_partition, ward_partitions
from neighborhood import pair_moves
from primal import primal_candidates


def log(o, label, *extra):
    if os.environ.get("SFM_TRACE"):
        print(o.used, label, o.best.bit_count(), round(o.best_val, 8), *extra, file=sys.stderr)


def masks_on_order(o, order, counts):
    masks = []
    s = 0
    last = 0
    for target in sorted(set(counts)):
        for i in order[last:target]:
            s |= o.bits[i]
        masks.append(s)
        last = target
    return masks


def thresholds(o, score, grid=12, interior=True):
    counts = list(range(max(1, o.n // grid), o.n, max(1, o.n // grid)))
    if interior:
        k = int(np.sum(score < 0))
        counts.extend([max(0, min(o.n, k + h)) for h in (0, -2, 2, -6, 6)])
    return masks_on_order(o, np.argsort(score, kind="stable"), counts)


def interleave(seqs):
    return [seq[j] for j in range(max(map(len, seqs), default=0)) for seq in seqs if j < len(seq)]


def cluster(o, X, max_cost, rng, symmetric=False, quadratic=False, max_groups=12,
            coarse_wolfe=False):
    """Cluster conditional profiles; try unions, and exact optima of coarse quadratic models."""
    if max_cost < 10 or X.shape[1] == 0:
        return
    start = o.used
    from scipy.cluster.hierarchy import cut_tree, linkage
    X = np.asarray(X)
    Z = linkage(X, method="ward")
    levels = [k for k in (5, 8, 11, 15, 22, 32) if k <= max_groups and k <= o.n]
    ids = cut_tree(Z, n_clusters=levels).T
    patterns = []
    for k, lab in zip(levels, ids):
        groups = [0] * k
        for j, a in enumerate(lab):
            groups[int(a)] |= o.bits[j]
        patterns.append(groups)
    for groups in patterns:
        k = len(groups)
        pass_start = o.used
        allowance = max_cost - (pass_start - start)
        if allowance < k:
            break
        orig = o.best
        group_drop = [orig & ~g for g in groups]
        group_take = [orig | g for g in groups]
        keys = interleave([groups, group_drop, group_take])
        if symmetric:
            keys.extend([o.full ^ g for g in groups])
        o.eval(keys, limit=min(allowance, (3 + int(symmetric)) * k))
        if quadratic and k <= 15 and allowance >= k * (k + 1) // 2:
            alls = [groups[i] | groups[j] for i in range(k) for j in range(i)]
            avals = o.eval(groups)
            bvals = o.eval(alls)
            cross = np.zeros((k, k))
            cross[np.tril_indices(k, -1)] = bvals - np.array(
                [avals[i] + avals[j] for i in range(k) for j in range(i)])
            bits = (np.arange(1 << k)[:, None] >> np.arange(k)) & 1
            proxy = bits @ avals + ((bits @ cross) * bits).sum(axis=1)
            for idx in np.argsort(proxy)[:4]:
                o.one(sum(g for g, incl in zip(groups, bits[idx]) if incl))
        elif coarse_wolfe and allowance >= 8 * k:
            initial = np.array([o.cache[g] / max(1, g.bit_count()) for g in groups])
            scale = np.sqrt([g.bit_count() for g in groups])
            v = np.array([int(2 * (orig & g).bit_count() > g.bit_count())
                          for g in groups])
            minnorm(o, rng, min((allowance - (o.used - pass_start)),
                        max(4*k, max_cost // len(patterns))),
                    blocks=groups, starts=initial - 2 * np.max(abs(initial)) * v,
                    sign_weights=scale, rounds=5)
        else:
            new = o.best
            if new != orig and max_cost - (o.used - start) >= 2 * k:
                o.eval(interleave([[new & ~g for g in groups], [new | g for g in groups]]))
    log(o, "cluster")


class Search:
    def __init__(self, o):
        self.o = o
        self.rng = np.random.default_rng(64819 + 37 * o.n)
        self.records = []
        self.n = o.n
        self.mod = self.rng.random(o.n)
        self.scale = 1.0
        self.tol = 1e-10
        self.priority = np.zeros(o.n)

    def sweep(self, s):
        g = self.o.grad(s)
        self.records.append((s, g))
        return g

    def preview(self):
        o = self.o
        n = self.n
        rng = np.random.default_rng(3487 + n)
        old_ix = tuple(rng.choice(n, min(n, max(24, n // 9)), replace=False))
        seed = o.as_mask(rng.random(n) < .47)
        ix = old_ix[:min(len(old_ix), max(12, n//20))]
        l = o.grad(0, ix)
        u = o.grad(o.full, ix)
        g = o.grad(seed, ix)
        h = o.grad(o.full ^ seed, ix)
        width = np.maximum(l-u, 1e-15)
        ratio = (g-u)/width
        sym = np.max(np.abs((g+h-l-u)/width)) < 1e-8
        flat = float(np.mean(np.abs(ratio) < 1e-7))
        if sym and len(old_ix) > len(ix):
            qi = ix[:min(5, len(ix))]
            temp = np.random.default_rng(8191 + n)
            side = o.as_mask(temp.random(n) < .33) & ~seed
            d = np.abs(g[:len(qi)] + o.grad(side, qi) - o.grad(seed | side, qi) - l[:len(qi)])
            if np.any(d > 1e-8 * width[:len(qi)]):
                self.quad_hint = False
                return True, float(ratio.mean()), flat
            ix = old_ix
            l, u = o.grad(0, ix), o.grad(o.full, ix)
            g, h = o.grad(seed, ix), o.grad(o.full ^ seed, ix)
            width = np.maximum(l-u, 1e-15)
            ratio = (g-u)/width
            sym = np.max(np.abs((g+h-l-u)/width)) < 1e-8
        flat = float(np.mean(np.abs(ratio) < 1e-7))
        vals = np.array(list(o.cache.values()), dtype=float)
        ticks = vals * 10000
        self.quantized_hint = np.max(np.abs(ticks - np.rint(ticks))) < 5e-7
        if sym:
            qix = ix[:7]
            other = o.as_mask(rng.random(n) < .31) & ~seed
            model_err = np.abs(g[:len(qix)] + o.grad(other, qix) -
                               o.grad(seed | other, qix) - l[:len(qix)])
            self.quad_hint = bool(np.all(model_err < 1e-8 * width[:len(qix)]))
        log(o, "preview", sym, round(float(ratio.mean()), 4), round(flat, 4))
        return sym, float(ratio.mean()), flat

    def diagnose(self, explore=True):
        o = self.o
        # Endpoint curves are a strong cheap discriminant, not a ranking rule on their own.
        self.top = self.sweep(0)
        self.bottom = self.sweep(o.full)
        self.diff = np.maximum(self.top - self.bottom, 1e-12)
        self.mod = (self.top + self.bottom) / 2
        self.scale = max(1e-12, float(np.percentile(self.diff, 75)))
        self.tol = self.scale * 1e-9
        B = self.rng.random((5, o.n)) < np.array([.23, .36, .52, .63, .74])[:, None]
        m = [o.as_mask(row) for row in B]
        f, fc = o.eval(m), o.eval([o.full ^ s for s in m])
        self.sym = bool(np.all(np.abs(f - fc - 2 * (B @ self.mod)) <
                               self.scale * 2e-7 * o.n))
        log(o, "diagnose", "symmetric" if self.sym else "asymmetric")
        if not explore:
            return
        rho = self.mod / self.diff
        if self.sym:
            cand = [rho, self.mod, self.mod / np.sqrt(self.diff), rho - 0.18 *
                    np.log(self.diff / np.median(self.diff))]
        else:
            cand = [rho, self.bottom, self.bottom / self.diff, self.mod,
                    rho + .12 * np.log(self.diff / np.median(self.diff))]
        lists = [thresholds(o, x, grid=11) for x in cand]
        o.eval(interleave(lists), limit=int(.28 * o.n))
        log(o, "endpoint proposals")

    def seed(self):
        o = self.o
        if self.sym:
            probe = o.best
            if probe.bit_count() < .09 * self.n or probe.bit_count() > .91 * self.n:
                probe = o.as_mask(self.mod < 0)
        else:
            # At moderate density, profiles tell apart gradual and sharply saturating costs.
            bias = np.argsort(np.argsort(self.mod / self.diff)) / self.n
            density = .46
            probe = o.as_mask(self.rng.random(self.n) < (density + .62 * (.5 - bias)))
        return probe

    def profile_proposals(self, s, g, limit):
        o = self.o
        vecs = [g, g / self.diff, .65 * g / self.diff + .35 * self.mod / self.diff]
        if not self.sym:
            # Compare slopes at distinct densities to discount high-reward but unsaturated blocks.
            vecs += [g / self.diff - .35 * self.bottom / self.diff,
                     g - .4 * self.bottom, (g - self.bottom) / self.diff]
        lists = [thresholds(o, x, grid=10) for x in vecs]
        o.eval(interleave(lists), limit=limit)
        return self.informed_moves(s, g, max(5, limit // 4))

    def interaction_features(self):
        # Constant columns do not affect Ward. Relative slopes and marginal widths
        # preserve comparable units across functions of very different scales.
        usable = [np.clip((g - self.bottom) / self.diff, -0.03, 1.03)
                  for s, g in self.records if s not in (0, self.o.full)]
        return np.stack(usable, axis=1) if usable else np.zeros((self.n, 0))

    def informed_moves(self, s, g, limit=16):
        o = self.o
        B = o.as_bool(s)
        remove = B & (g > self.tol)
        add = ~B & (g < -self.tol)
        r_mask, a_mask = o.as_mask(remove), o.as_mask(add)
        cand = [s & ~r_mask, s | a_mask, s ^ (r_mask | a_mask)]
        if np.count_nonzero(add) + np.count_nonzero(remove) > 6:
            direction = np.where(B, -g, g)
            ix = np.argsort(direction)
            cnt = int(np.sum(direction < -self.tol))
            cand.extend(s ^ t for t in masks_on_order(o, ix, [max(1, int(cnt * q))
                                                               for q in (.24, .5, .76)]))
        o.eval(cand, limit=limit)
        return r_mask | a_mask

    def refine(self):
        o = self.o
        # Reuse margins wherever submodularity makes their sign conclusive.
        s = o.best
        attempts = 0
        while o.left > 0:
            attempts += 1
            B = o.as_bool(s)
            okay = np.zeros(self.n, dtype=bool)
            for t, g in self.records:
                if s & t == s:  # below t, addition slopes can only go up
                    okay |= ((g >= -self.tol) & ~B)
                if s & t == t:  # above t, removal slopes can only go down
                    okay |= ((g <= self.tol) & B)
            keys = [s ^ b for b in o.bits]
            free = np.array([k in o.cache for k in keys])
            okay &= ~free
            last = self.records[-1][1] if self.records else self.priority
            last = np.where(np.isfinite(last), last, self.priority)
            proximity = np.where(B, -last, last) / np.sqrt(self.diff)
            # Complete neighborhoods when possible; otherwise spend on promising moves.
            ix = np.flatnonzero(~okay & ~free)
            ix = ix[np.argsort(proximity[ix], kind="stable")]
            if len(ix) > o.left or (attempts > 1 and len(ix) > o.left // 2):
                (stop,) = (max(min(12, o.left), min(len(ix), o.left // 2)),)
                ix = ix[:stop]
            o.eval((keys[i] for i in ix))
            delta = np.array([o.cache.get(k, np.inf) - o.cache[s] for k in keys])
            # Save even partial measurements for later, using NaNs at unknown entries.
            measured = np.isfinite(delta)
            if np.any(measured):
                g = np.where(measured, np.where(B, -delta, delta), np.nan)
                self.records.append((s, g))
                self.informed_moves(s, g)
            if o.best_val < o.cache[s] - self.tol:
                s = o.best
                continue
            if len(ix) > 0 and np.any(~okay & ~measured):
                continue
            log(o, "local plateau", int(np.sum(~okay & ~measured)))
            if o.left > 44 and s not in (0, o.full):
                pair_moves(o, self.rng, s, delta, min(o.left, max(self.n//2, o.left//3)))
                if o.best_val < o.cache[s] - self.tol:
                    s = o.best
                    continue
            self.shake(min(o.left, max(20, self.n // 5)), s, delta)
            if o.best == s or attempts >= 14:
                break
            s = o.best

    def shake(self, allowance, s, delta=None):
        o = self.o
        if allowance <= 0:
            return
        cand = []
        if delta is not None and s not in (0, o.full):
            B = o.as_bool(s)
            for direction in (B, ~B):
                selected = np.flatnonzero(direction)
                order = selected[np.argsort(delta[selected])]
                for norm in (.0, .12, .35):
                    t = order if norm == 0 else order[np.argsort(
                        np.arange(len(order)) + self.rng.normal(0, norm * len(order), len(order)))]
                    cand.extend(s ^ a for a in masks_on_order(o, t, [2, 3, 5, 8, 13, 21, 34]
                                                              if len(t) >= 34 else
                                                              [i for i in (2, 3, 5, 8, 13, 21)
                                                               if i <= len(t)]))
        for k, _ in sorted(o.cache.items(), key=lambda kv: kv[1])[:24]:
            cand += [k & s, k | s]
        for _ in range(allowance):
            p = float(self.rng.choice([.006, .015, .03, .06, .12, .24, .42]))
            cand.append(s ^ o.as_mask(self.rng.random(self.n) < p))
        o.eval(cand, limit=allowance)

    def crossovers(self, allowance):
        o, n = self.o, self.n
        if allowance < 4:
            return
        close = []
        best = o.best
        items = sorted(o.cache.items(), key=lambda item: item[1])
        min_sep = max(3, n // 40)
        for s, v in items:
            if s in (0, o.full) or min(s.bit_count(), n - s.bit_count()) < n // 18:
                continue
            if all((s ^ t).bit_count() >= min_sep for t, _ in close):
                close.append((s, v))
            if len(close) >= 18:
                break
        keys = []
        for i, (s, v) in enumerate(close):
            for t, w in close[:i]:
                a, b = s & t, s | t
                if a not in o.cache:
                    delta = w + v - o.cache.get(b, max(w, v))
                    keys.append((delta, a))
                if b not in o.cache:
                    delta = w + v - o.cache.get(a, max(w, v))
                    keys.append((delta, b))
        keys.sort(key=lambda v: v[0])
        o.eval([s for _, s in keys], limit=allowance)

    def contracted_profiles(self):
        o, n = self.o, self.n
        self.diagnose()
        initial = self.seed()
        g = self.sweep(initial)
        self.profile_proposals(initial, g, min(o.left, n//6))
        v = (g - self.mod)/self.diff
        r = self.mod / self.diff
        if o.left >= n + 12:
            if (o.best ^ initial).bit_count() >= n*.14 and .08*n <= o.best.bit_count() <= .92*n:
                probe = o.best
            else:
                score = v - .14*self.rng.random(n) + .16*r
                probe = o.as_mask(score < np.quantile(score, .48))
            b = self.sweep(probe)
            self.profile_proposals(probe, b, min(o.left, n//9))
        F = self.interaction_features()
        if self.sym:
            L = np.c_[F, .095*np.log(self.diff/np.median(self.diff)), .13*r]
            B0 = o.as_bool(o.best)
            P = ward_partitions(o, L, (5, 6, 10))
            P2 = ward_partitions(o, np.c_[L, .075*B0], (6, 9, 13))
            cap = min(max(14, o.left - int(.69*n)), int((.64 if o.budget <= 8*n else 1.45)*n))
            start = o.used
            for groups in (P[:2] + P2[:2] + P[2:] + P2[2:]):
                left = cap - (o.used - start)
                if left < 14:
                    break
                symmetric_partition(o, groups, self.mod, min(left, max(32, len(groups)**2)))
            if o.budget > 8*n and o.left > 2*n:
                s = o.best
                h = self.sweep(s)
                self.informed_moves(s,h)
                self.polish_interval(o.best, h, min(n, max(0, o.left - n)))
        self.crossovers(min(o.left//4,n//6))
        self.refine()
        if o.left > 0:
            self.shake(o.left, o.best)

    def polish_interval(self, s, g, limit):
        """Apply short Lovasz chains around an incumbent on ambiguous coordinates."""
        o, n = self.o, self.n
        if s in (0, o.full) or limit <= 24:
            return
        arr = o.as_bool(s)
        c = np.minimum(np.abs(g) / np.sqrt(self.diff), 1e9)
        k = max(6, min(n // 3, limit // 5))
        ix = np.argsort(c, kind="stable")[:k]
        blocks = [o.bits[i] for i in ix]
        minnorm(o, self.rng, limit, blocks=blocks, starts=g[ix] / np.sqrt(self.diff[ix]) -
                .15 * self.scale * arr[ix], rounds=7, base=s & ~sum(blocks))

    def chain_route(self, *, reserve, primal=False):
        o, n = self.o, self.n
        cap = o.left - max(8, int(reserve*n))
        trace = [] if primal else None
        _, w, y = minnorm(o, self.rng, cap, trace=trace)
        self.priority = y
        self.diff = np.ones(n)
        self.tol = max(1e-13, abs(o.best_val)*1e-10)
        if len(w) and o.best_val - np.minimum(y, 0).sum() <= self.tol:
            return
        if trace:
            primal_candidates(o, trace, y, min(o.left//4, n//7))
        self.refine()
        if o.left > 18:
            self.crossovers(min(o.left // 3, n//5))
        if o.left:
            self.shake(o.left, o.best)

    def solve(self):
        o = self.o
        n = self.n
        if o.left < 3 * n + 25:
            self.shake(o.left, o.best)
            return
        if o.left >= 4*n:
            sym, mid, flat = self.preview()
            if sym and self.quad_hint:
                self.diff = np.ones(n)
                if reflect_fit(o, self.rng, o.left - int(.37*n), richer=True):
                    self.tol = max(1e-13, abs(o.best_val)*1e-10)
                    self.refine()
                    if o.left > 0:
                        self.shake(o.left, o.best)
                    return
                self.chain_route(reserve=.34)
                return
            if sym and not self.quad_hint:
                if o.budget <= 8*n:
                    self.contracted_profiles()
                else:
                    self.chain_route(reserve=.36)
                return
            if mid > .37:
                self.chain_route(reserve=.34)
                return
            if flat >= .065 or self.quantized_hint:
                self.chain_route(reserve=.29, primal=True)
                return
        self.search_profiles()

    def search_profiles(self):
        o, n = self.o, self.n
        self.diagnose()
        seed = self.seed()
        g = self.sweep(seed)
        ratio = (g - self.bottom) / self.diff
        midpoint = float(ratio.mean())
        has_plateaus = float(np.mean(ratio < 1e-7)) > .025
        cov = np.std((g - self.mod) / self.diff)
        log(o, "profile", seed.bit_count(), float(np.mean((g - self.bottom) / self.diff)),
            float(cov), np.quantile((g - self.bottom) / self.diff, [.05, .25, .50, .75, .95]))
        self.profile_proposals(seed, g, min(n // 4, o.left))
        log(o, "profile proposals")
        if not self.sym and midpoint > .39:
            # The one-flip profile averages away directional gates. Sample actual
            # Lovasz chains for these cases instead of taking more such sweeps.
            reserve = max(10, n // 3)
            start = .98 * self.mod / self.diff + .02 * (g / self.diff)
            minnorm(o, self.rng, o.left - reserve, starts=start)
            log(o, "chains")
            self.refine()
            if o.left > 0:
                self.shake(o.left, o.best)
            return
        if self.sym and o.left >= n + 4:
            # Probe a dissimilar partition to separate blocks with coincident first profiles.
            rho = self.mod / self.diff
            v = (g - self.mod) / self.diff
            if o.best != seed and (o.best ^ seed).bit_count() > .18 * n:
                second = o.best
            else:
                score = v - .16 * self.rng.random(n) + .25 * rho
                second = o.as_mask(score < np.quantile(score, .48))
            h = self.sweep(second)
            log(o, "second profile", second.bit_count())
            self.profile_proposals(second, h, min(n // 7, o.left))
            X = self.interaction_features()
            X = np.c_[X, .10 * np.log(self.diff / np.median(self.diff)),
                      .14 * rho]
            # For quadratic interactions, all degrees/fields satisfy an extra exact
            # identity: the cut is half the sum of within-side boundary marginals.
            s_arr = o.as_bool(seed)
            cut = o.cache[seed] - np.sum(self.mod[s_arr])
            # For i in S, (g-a+d)/2 = sum of weights to V\\S.
            pred = np.sum((g - self.mod)[s_arr] + self.diff[s_arr] / 2) / 2
            quadratic = abs(cut - pred) < self.scale * 5e-8 * n
            log(o, "coarse type", "quadratic" if quadratic else "higher order")
            model_proposals(o, self.mod, self.diff, self.records, quadratic,
                            min(48, max(0, o.left - n)))
            log(o, "model")
            max_cost = min(o.left - max(14, int(.9 * n)), int((1.4 if o.budget > 8*n else .55)*n))
            cluster(o, X, max_cost, self.rng, self.sym, quadratic, 15)
        elif o.left >= n + 5:
            second = o.best
            if has_plateaus:
                score = ratio + .24 * self.mod / self.diff + .07 * self.rng.random(n)
                second = o.as_mask(score < np.quantile(score, .16))
            elif second in (0, o.full) or (second ^ seed).bit_count() < .17 * n:
                ratio = (g - self.bottom) / self.diff
                score = .6 * ratio + .25 * self.mod / self.diff + .1 * self.rng.random(n)
                second = o.as_mask(score < np.quantile(score, .35))
            h = self.sweep(second)
            log(o, "second profile", second.bit_count())
            self.profile_proposals(second, h, min(o.left, n // 5))
            X = self.interaction_features()
            X = np.c_[X, .14 * np.log(self.diff / np.median(self.diff)),
                      .14 * self.mod / self.diff]
            if has_plateaus:
                max_cost = min(o.left - max(14, int(.68*n)), int((1.65 if o.budget > 8*n else .58)*n))
            else:
                max_cost = min(o.left - max(14, int(.85*n)), int((1.0 if o.budget > 8*n else .47)*n))
            cluster(o, X, max_cost, self.rng, max_groups=15, coarse_wolfe=has_plateaus)
        if o.budget > 8*n and o.left > 3*n:
            s = o.best
            if not any(t == s for t, _ in self.records):
                g = self.sweep(s)
                self.profile_proposals(s, g, min(n // 5, o.left))
        self.refine()
        while o.left > 0:
            last_count = o.used
            self.shake(min(o.left, self.n // 2), o.best)
            if o.left < 15:
                self.shake(o.left, o.best)
                break
            if o.used == last_count:
                break
        log(o, "finish")


def main():
    o = Oracle()
    try:
        Search(o).solve()
    except Done:
        pass
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        log(o, "numerical fallback", str(exc))
    o.output()


if __name__ == "__main__":
    main()
