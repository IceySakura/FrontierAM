"""Independent exhaustive check of THEORY.md (3) and the three-probe simulation (not the candidate code).

For m = 1..4 pairs, n = 2m and 2m+1 (one free element), every z in {0,1}^m and every hidden order pi: integrality and
range of f, f(empty) = 0 after normalization, submodularity (diminishing marginals over all S, i != j not in S),
the minimizer characterization (zero exactly on sets matching every pair), and the decoder that rebuilds f(S) from
three permuted-LeadingOnes scores and |S| alone.
"""
import itertools

def build(m, n, z, pi):
    B = n + 1; K = 2 * B
    pairs = [(2 * i, 2 * i + 1) for i in range(m)]          # u_{i,0}, u_{i,1}
    def F(S, pos=0):
        if pos == m:
            return 0
        i = pi[pos]
        a, b = pairs[i][z[i]], pairs[i][1 - z[i]]
        D = K ** (m - pos - 1)
        rest = S - {a, b}
        T = len(rest - set(x for j in pi[:pos] for x in pairs[j]))
        ina, inb = a in S, b in S
        if not ina and not inb: return B * D + D * T
        if not ina and inb: return 2 * B * D
        if ina and not inb: return F(rest, pos + 1)
        return B * D - D * T
    return F, B, K, pairs

def leading(z, pi, x):
    k = 0
    for i in pi:
        if x[i] != z[i]: break
        k += 1
    return k

def decode(S, m, n, z, pi, B, K, pairs):
    x0, x1, xd = [], [], []
    for (u0, u1) in pairs:
        h0, h1 = u0 in S, u1 in S
        if h0 != h1:
            bit = 1 if h1 else 0
            x0.append(bit); x1.append(bit); xd.append(bit)
        else:
            x0.append(0); x1.append(1); xd.append(1 if h0 else 0)
    p0, p1, pd = leading(z, pi, x0), leading(z, pi, x1), leading(z, pi, xd)
    p = min(p0, p1)
    if p == m:
        return 0
    D = K ** (m - p - 1)
    if p0 == p1:
        return 2 * B * D
    empty = (pd == p) == (p0 == p)
    T = len(S) - p - (0 if empty else 2)
    return B * D + D * T if empty else B * D - D * T

def main():
    counts = dict(instances=0, submod_viol=0, range_viol=0, min_viol=0, decode_viol=0, nonint=0)
    for m in range(1, 5):
        for n in (2 * m, 2 * m + 1):
            ground = list(range(n))
            subsets = [frozenset(c) for r in range(n + 1) for c in itertools.combinations(ground, r)]
            for z in itertools.product((0, 1), repeat=m):
                for pi in itertools.permutations(range(m)):
                    F, B, K, pairs = build(m, n, z, pi)
                    c0 = F(frozenset())
                    f = {S: F(S) - c0 for S in subsets}
                    counts['instances'] += 1
                    M = K ** m
                    for S in subsets:
                        if not isinstance(f[S], int): counts['nonint'] += 1
                        if abs(f[S]) > M: counts['range_viol'] += 1
                        if decode(S, m, n, z, pi, B, K, pairs) != F(S): counts['decode_viol'] += 1
                    for S in subsets:
                        out = [e for e in ground if e not in S]
                        for i, j in itertools.combinations(out, 2):
                            if f[S | {i}] + f[S | {j}] < f[S] + f[S | {i, j}]: counts['submod_viol'] += 1
                    fmin = min(f.values())
                    for S in subsets:
                        match = all((pairs[i][z[i]] in S) and (pairs[i][1 - z[i]] not in S) for i in range(m))
                        if (f[S] == fmin) != match: counts['min_viol'] += 1
    print(counts)

if __name__ == '__main__':
    main()
