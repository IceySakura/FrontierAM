"""Synthetic reproducibility check for the coarsening and two-sided bounds."""
import json
import random
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from defect import sided_round, window_minor


class LocalOracle:
    def __init__(self, n, values):
        self.bits = [1 << i for i in range(n)]
        self.full = (1 << n) - 1
        self.values = values
        self.cache = {0: values[0], self.full: values[self.full]}
        self.low = min(self.cache.values())
        self.used = 0

    def eval(self, sets):
        for S in sets:
            if S not in self.cache:
                self.cache[S] = self.values[S]
                self.low = min(self.low, self.values[S])
                self.used += 1
        return [self.cache[S] for S in sets]


def data(n=12, k=4):
    order = list(range(n))
    random.Random(801).shuffle(order)
    blocks = [order[i:i+k] for i in range(0,n,k)]
    which = {x: j for j,B in enumerate(blocks) for x in B}
    lin = [-2 if which[i] < 2 else 4 for i in range(n)]
    main = []
    residual = []
    for T in range(1 << n):
        bits = [(T>>i)&1 for i in range(n)]
        x = sum(lin[i] for i in range(n) if bits[i])
        y = .5*(sum(bits)/n-float(all(bits)))
        for j in range(n):
            for i in range(j):
                if bits[i] == bits[j]:
                    continue
                if which[i] == which[j]:
                    x += 4
                else:
                    y += (2+((i+3)*(j+7))%9)/n
        main.append(float(x))
        residual.append(y)
    return blocks, main, residual


def run():
    n, k, trials = 12, 4, 256
    blocks, main, tail = data(n,k)
    V = (1 << n)-1
    w = sum(tail[1<<i] for i in range(n))-tail[V]
    omega = sum(tail[1<<i]+tail[V^(1<<i)]-tail[V] for i in range(n))
    ref_parts = {sum(1<<i for i in C) for C in blocks}
    for scale in (0.,.02,.10,.50,1.00):
        f = [a+scale*b for a,b in zip(main,tail)]
        truth = min(f)
        true_defect, gaps, costs = [], [], []
        exact_part = 0
        for j in range(trials):
            o = LocalOracle(n,f)
            X, val, P, m, D, _ = window_minor(
                o,[o.bits],k,random.Random(j),certificate=True)
            assert m-D <= truth+1e-8 and val-truth <= D+1e-8
            exact_part += set(P)==ref_parts
            true_defect.append(D)
            gaps.append(val-truth)
            costs.append(o.used)
        assert scale or (max(abs(g) for g in gaps) <= 1e-9 and exact_part==trials)
        o = LocalOracle(n,f)
        base = sum(1<<i for i in range(n//2))
        d = [[1<<i for i in C if base & (1<<i)] for C in blocks]
        a = [[1<<i for i in C if not base & (1<<i)] for C in blocks]
        d, a = [B for B in d if B], [B for B in a if B]
        D,A = sided_round(o,base,d,a,k,random.Random(16),certificate=True)
        nxt = min(D[1],A[1])
        upper = (f[base]-truth+D[4]+A[4])/2
        assert nxt-truth <= upper+1e-8
        row = dict(scale=scale, trials=trials, exact_partition=exact_part,
                   mean_calls=round(mean(costs),3), mean_gap=round(mean(gaps),6),
                   mean_defect=round(mean(true_defect),6),
                   theory_bound=round(scale*(w+2*(k-1)*omega),6),
                   sided_gap=round(nxt-truth,6), sided_bound=round(upper,6))
        print(json.dumps(row,sort_keys=True))


if __name__ == "__main__":
    run()
