"""Independent exhaustive check of the pair-gate construction and the three-query simulation (THEORY.md §3-4).

For every m in M_LIST, both parities n = 2m and n = 2m+1, every z in {0,1}^m and every order pi of the pairs, the
function F(S) * D^m is built in exact integers from table (3) (gates composed from the last pair to the first, current
pair erased before the continuation) and checked for:
  submodularity (diminishing marginals on all S, i, j), f(empty) = 0, range [-1/2, 1/2],
  exact minimizers = sets choosing (i, z_i) and not (i, 1 - z_i) on every pair (unused element free),
  the three-completion decoder reproducing F(S) exactly for every subset S from LeadingOnes scores only.
"""
from __future__ import annotations

import itertools
import sys
import time
from fractions import Fraction

M_LIST = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4]


def element(i: int, b: int) -> int:
    return 2 * i + b


def build(m: int, n: int, z: tuple[int, ...], order: tuple[int, ...]) -> list[Fraction]:
    W = n + 1
    D = 2 * W
    F = [Fraction(0)] * (1 << n)
    for S in range(1 << n):
        value = Fraction(0)
        scale = Fraction(1)
        rest = S
        for i in order:
            p, d = element(i, z[i]), element(i, 1 - z[i])
            inp, ind = (rest >> p) & 1, (rest >> d) & 1
            rest &= ~((1 << p) | (1 << d))
            t = bin(rest).count('1')
            if inp and not ind:
                scale /= D
                continue
            if not inp and not ind:
                num = W + t
            elif not inp and ind:
                num = 2 * W
            else:
                num = W - t
            value = scale * Fraction(num, D)
            break
        F[S] = value
    return F


def leading(z, order, x) -> int:
    k = 0
    for i in order:
        if x[i] != z[i]:
            break
        k += 1
    return k


def simulate(m: int, n: int, z, order, S: int) -> Fraction:
    W = n + 1
    D = 2 * W
    base, emp, full = [0] * m, [0] * m, [0] * m
    for i in range(m):
        a, b = (S >> element(i, 0)) & 1, (S >> element(i, 1)) & 1
        if a + b == 1:
            bit = 1 if b else 0
            base[i] = emp[i] = full[i] = bit
        elif a + b == 0:
            emp[i] = 1
        else:
            full[i] = 1
    a0, aE, aH = (leading(z, order, x) for x in (base, emp, full))
    k = min(a0, aE, aH)
    if k == m:
        return Fraction(0)
    size = bin(S).count('1')
    if a0 == aE == aH == k:
        num = 2 * W
    elif (a0 == k) != (aE == k):
        num = W + (size - k)
    elif (a0 == k) != (aH == k):
        num = W + 0 - (size - k - 2)
    else:
        raise AssertionError('decoder table does not cover score pattern')
    return Fraction(num, D) / Fraction(D) ** k


def check(m: int, n: int) -> dict:
    stats = {'instances': 0, 'subsets': 1 << n, 'submod_viol': 0, 'range_viol': 0, 'empty_viol': 0,
             'minimizer_viol': 0, 'sim_viol': 0, 'min_value': None}
    for z in itertools.product((0, 1), repeat=m):
        for order in itertools.permutations(range(m)):
            F = build(m, n, z, order)
            f = [v - Fraction(1, 2) for v in F]
            stats['instances'] += 1
            if f[0] != 0:
                stats['empty_viol'] += 1
            if any(v < Fraction(-1, 2) or v > Fraction(1, 2) for v in f):
                stats['range_viol'] += 1
            for S in range(1 << n):
                for i in range(n):
                    if S >> i & 1:
                        continue
                    for j in range(i + 1, n):
                        if S >> j & 1:
                            continue
                        if f[S | 1 << i] + f[S | 1 << j] < f[S | 1 << i | 1 << j] + f[S]:
                            stats['submod_viol'] += 1
            low = min(f)
            stats['min_value'] = low if stats['min_value'] is None else min(stats['min_value'], low)
            for S in range(1 << n):
                good = all((S >> element(i, z[i]) & 1) and not (S >> element(i, 1 - z[i]) & 1) for i in range(m))
                if (f[S] == low) != good:
                    stats['minimizer_viol'] += 1
                if simulate(m, n, z, order, S) != F[S]:
                    stats['sim_viol'] += 1
    stats['min_value'] = str(stats['min_value'])
    return stats


if __name__ == '__main__':
    for m in M_LIST:
        for n in (2 * m, 2 * m + 1):
            t0 = time.time()
            s = check(m, n)
            print(f'm={m} n={n}', s, f'{time.time() - t0:.1f}s', flush=True)
