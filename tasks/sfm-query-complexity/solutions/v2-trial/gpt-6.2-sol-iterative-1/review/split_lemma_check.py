"""Independent check of THEORY.md Sections 2-3 (not the candidate code).

Random members of the uniform-interaction class on m <= 11 elements: complete-graph cut with pair weights in
[d/2, kappa*d/2] plus a context-dependent coverage term on a 3-set (adds at most (kappa-1)d to a drop, as in
Section 1) plus an arbitrary modular term. For each function: exact elementary drops, the calibrated s of Section 2,
all exact minimizers by brute force, and, for random t and r, every set P with h_t(P) <= min h_t + a r^2 is used to
build U(P,t), D(P,t); the inclusion assertions and the width bound C r + 1 of Section 3 are tested.
"""
import itertools
import random

def make(m, kappa, rng):
    d = 1.0
    w = {(i, j): rng.uniform(d / 2, kappa * d / 2) for i in range(m) for j in range(i + 1, m)}
    # keep every drop <= kappa*d: graph drop 2w <= kappa*d - extra, extra only on pairs inside E
    E = rng.sample(range(m), 3)
    cov = rng.uniform(0.0, 0.25 * (kappa - 1) * d)
    for (i, j) in list(w):
        if i in E and j in E:
            w[(i, j)] = min(w[(i, j)], (kappa * d - cov) / 2)
    c = [rng.uniform(-3 * m, 3 * m) for _ in range(m)]
    def f(mask):
        s = 0.0
        for (i, j), wij in w.items():
            if ((mask >> i) & 1) != ((mask >> j) & 1):
                s += wij
        s += sum(c[i] for i in range(m) if (mask >> i) & 1)
        if any((mask >> e) & 1 for e in E):
            s += cov
        return s
    return f, d

def main():
    rng = random.Random(20261203)
    checked_fun = checked_P = 0
    worst_drop = [1e9, -1e9]
    for trial in range(400):
        m = rng.randint(6, 11)
        kappa = rng.choice([1, 2, 3, 5])
        f, d = make(m, kappa, rng)
        N = 1 << m
        vals = [f(x) for x in range(N)]
        # elementary drops
        lo, hi = 1e18, -1e18
        for A in range(N):
            for i in range(m):
                if A >> i & 1: continue
                for j in range(i + 1, m):
                    if A >> j & 1: continue
                    dd = vals[A | 1 << i] + vals[A | 1 << j] - vals[A] - vals[A | 1 << i | 1 << j]
                    lo, hi = min(lo, dd), max(hi, dd)
        assert lo >= d - 1e-9 and hi <= kappa * d + 1e-9, (lo, hi)
        worst_drop = [min(worst_drop[0], lo / d), max(worst_drop[1], hi / d)]
        full = N - 1
        s = (vals[1] - vals[0] - vals[full] + vals[full ^ 1]) / (m - 1)
        assert d - 1e-9 <= s <= kappa * d + 1e-9
        a, H = s / (4 * kappa), kappa * s
        C = 5 * H / a + 3
        fmin = min(vals)
        mins = [x for x in range(N) if vals[x] <= fmin + 1e-9]
        for _ in range(6):
            t = rng.uniform(0, m)
            r = rng.uniform(0.05, 1.5)
            h = [vals[x] + a * (bin(x).count('1') - t) ** 2 for x in range(N)]
            hmin = min(h)
            good = [P for P in range(N) if h[P] <= hmin + a * r * r]
            theta = (5 * H + 2 * a) * r
            for P in good:
                U, D = P, P
                for i in range(m):
                    if not P >> i & 1 and h[P | 1 << i] - h[P] <= theta: U |= 1 << i
                    if P >> i & 1 and h[P & ~(1 << i)] - h[P] <= theta: D &= ~(1 << i)
                for S in mins:
                    k = bin(S).count('1')
                    if k <= t + r: assert S & ~U == 0, ('subset', m, kappa, t, r, P, S)
                    if k >= t - r: assert D & ~S == 0, ('superset', m, kappa, t, r, P, S)
                assert bin(U & ~P).count('1') <= C * r + 1 + 1e-9
                assert bin(P & ~D).count('1') <= C * r + 1 + 1e-9
                checked_P += 1
        checked_fun += 1
    print(f'functions {checked_fun}, approximate minimizers P tested {checked_P}: all assertions hold')
    print(f'observed drop range / d: [{worst_drop[0]:.3f}, {worst_drop[1]:.3f}]')

if __name__ == '__main__':
    main()
