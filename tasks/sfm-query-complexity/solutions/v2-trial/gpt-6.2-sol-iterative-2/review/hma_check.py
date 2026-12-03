"""Independent check of THEORY.md Theorem HMA (not the candidate code).

Random promised instances, brute force over all subsets (n <= 12):
  (a) weighted-cut specialization: k <= floor(log2 n) blocks of size >= 2, within-block weights in [lam, 1.5 lam],
      cross weights <= lam/4, modular terms; the exact rounding-stability condition max_R (h_R(i) - h_R(j)) <=
      lam |B| is verified over every R before an instance is used;
  (b) higher-order blocks as in section 4: p_B(T) = |T|(m-|T|) + eta (|eta| < 1/16, shared by complements), modular
      terms, no cross interactions.
For each instance: submodularity, an independent HMA run (anchor rows, half-max rule, union enumeration) with its
query count n + sum_t (r_t - 1) + 2^k, and its value against the brute-force minimum.
"""
import itertools
import random

def popcount(x):
    return bin(x).count('1')

def check_submodular(f, n):
    for S in range(1 << n):
        for i in range(n):
            if S >> i & 1: continue
            for j in range(i + 1, n):
                if S >> j & 1: continue
                if f[S | 1 << i] + f[S | 1 << j] < f[S] + f[S | 1 << i | 1 << j] - 1e-9:
                    return False
    return True

def hma(f, n):
    q = 0
    K = n.bit_length() - 1
    s = [f[1 << i] for i in range(n)]; q += n
    U = list(range(n)); blocks = []
    for _ in range(K):
        if not U: break
        i = U[0]
        z = {}
        for j in U[1:]:
            z[j] = (s[i] + s[j] - f[(1 << i) | (1 << j)]) / 2; q += 1
        m = max([0.0] + list(z.values()))
        B = [i] + [j for j in U[1:] if z[j] > m / 2]
        blocks.append(B); U = [j for j in U if j not in B]
    assert not U, 'promise violated: leftover vertices'
    best = None
    for r in range(len(blocks) + 1):
        for comb in itertools.combinations(blocks, r):
            S = 0
            for B in comb:
                for e in B: S |= 1 << e
            q += 1
            if best is None or f[S] < f[best]: best = S
    return best, q, blocks

def partition(n, rng):
    K = n.bit_length() - 1
    while True:
        k = rng.randint(1, K)
        cuts = sorted(rng.sample(range(1, n), k - 1))
        sizes = [b - a for a, b in zip([0] + cuts, cuts + [n])]
        if min(sizes) >= 2: break
    perm = list(range(n)); rng.shuffle(perm)
    blocks, at = [], 0
    for sz in sizes:
        blocks.append(perm[at:at + sz]); at += sz
    return blocks

def weighted_cut(n, rng):
    blocks = partition(n, rng)
    which = {e: bi for bi, B in enumerate(blocks) for e in B}
    lam = [rng.uniform(0.5, 2.0) for _ in blocks]
    w = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if which[i] == which[j]:
                x = rng.uniform(lam[which[i]], 1.5 * lam[which[i]])
            else:
                x = rng.uniform(0, 0.25 * min(lam[which[i]], lam[which[j]]))
            w[i][j] = w[j][i] = x
    base = [rng.uniform(-1.0, 1.0) * len(B) * lam[bi] for bi, B in enumerate(blocks)]
    b = [base[which[i]] + rng.uniform(-0.05, 0.05) for i in range(n)]
    for bi, B in enumerate(blocks):
        out = [z for z in range(n) if which[z] != bi]
        for R in range(1 << len(out)):
            h = {i: b[i] + sum((1 - 2 * (R >> t & 1)) * w[i][z] for t, z in enumerate(out)) for i in B}
            if max(h.values()) - min(h.values()) > lam[bi] * len(B):
                return None
    f = [sum(b[i] for i in range(n) if S >> i & 1) +
         sum(w[i][j] for i in range(n) if S >> i & 1 for j in range(n) if not S >> j & 1) for S in range(1 << n)]
    return f, blocks

def higher_order(n, rng):
    if n % 2: n -= 1
    m = n // 2
    blocks = [list(range(m)), list(range(m, n))]
    eta = [{}, {}]
    f = []
    for S in range(1 << n):
        val = 0.0
        for bi, B in enumerate(blocks):
            T = frozenset(e for e in B if S >> e & 1)
            if 0 < len(T) < m:
                key = min(T, frozenset(B) - T, key=lambda X: sorted(X))
                if key not in eta[bi]: eta[bi][key] = rng.uniform(-1 / 16, 1 / 16)
                val += len(T) * (m - len(T)) + eta[bi][key]
        val += sum((-m / 4 if e < m else m / 4) for e in range(n) if S >> e & 1)
        f.append(val)
    return f, blocks, n

def main():
    rng = random.Random(20261203)
    stats = dict(weighted=0, higher=0, skipped=0, not_submodular=0, wrong_min=0, wrong_blocks=0, query_mismatch=0)
    while stats['weighted'] < 150:
        n = rng.randint(4, 11)
        out = weighted_cut(n, rng)
        if out is None:
            stats['skipped'] += 1; continue
        f, blocks = out
        if not check_submodular(f, n): stats['not_submodular'] += 1
        S, q, found = hma(f, n)
        if abs(f[S] - min(f)) > 1e-9: stats['wrong_min'] += 1
        if sorted(map(sorted, found)) != sorted(map(sorted, blocks)): stats['wrong_blocks'] += 1
        r = n; expect = n
        for B in found: expect += r - 1; r -= len(B)
        if q != expect + 2 ** len(found): stats['query_mismatch'] += 1
        stats['weighted'] += 1
    for _ in range(30):
        f, blocks, n = higher_order(rng.choice([8, 10, 12]), rng)
        if not check_submodular(f, n): stats['not_submodular'] += 1
        S, q, found = hma(f, n)
        if abs(f[S] - min(f)) > 1e-9: stats['wrong_min'] += 1
        if sorted(map(sorted, found)) != sorted(map(sorted, blocks)): stats['wrong_blocks'] += 1
        stats['higher'] += 1
    print(stats)

if __name__ == '__main__':
    main()
