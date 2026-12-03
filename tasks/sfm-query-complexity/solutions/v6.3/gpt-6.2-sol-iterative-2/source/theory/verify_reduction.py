#!/usr/bin/env python3
"""Exhaustive small-instance check of the pair gadget and the three-query decoder."""
from itertools import permutations, product


def raw_value(n, z, order, s):
    m = len(z)
    b = n + 1
    radix = 2 * b
    for j, i in enumerate(order):
        a = 1 << (i + z[i] * m)
        c = 1 << (i + (1 - z[i]) * m)
        d = radix ** (m - j - 1)
        tail = s & ~(a | c)
        if s & a:
            if s & c:
                return d * (b - tail.bit_count())
        else:
            if s & c:
                return radix * d
            return d * (b + tail.bit_count())
        s = tail
    return 0


def simulated_value(n, m, leading_ones, s):
    def complete(empty, full):
        x = []
        for i in range(m):
            a = bool(s & (1 << i))
            b = bool(s & (1 << (m + i)))
            x.append(full if a and b else empty if not a and not b else int(b))
        return x

    p0 = leading_ones(complete(0, 0))
    p1 = leading_ones(complete(1, 1))
    diamond = leading_ones(complete(0, 1))
    p = min(p0, p1)
    b = n + 1
    radix = 2 * b
    if p == m:
        return 0
    d = radix ** (m - p - 1)
    if p0 == p1:
        return radix * d
    if (p0 == p) == (diamond == p):
        return d * (b + s.bit_count() - p)
    return d * (b - s.bit_count() + p + 2)


def main():
    count = 0
    for n in range(2, 8):
        m = n // 2
        sets = range(1 << n)
        for order in permutations(range(m)):
            for z in product(range(2), repeat=m):
                def leading_ones(x):
                    return next((j for j, i in enumerate(order) if x[i] != z[i]), m)

                values = [raw_value(n, z, order, s) for s in sets]
                for s, v in enumerate(values):
                    assert v == simulated_value(n, m, leading_ones, s)
                    assert 0 <= v <= (2 * n + 2) ** m
                    assert (v == 0) == all(
                        bool(s & (1 << (i + z[i] * m)))
                        and not s & (1 << (i + (1 - z[i]) * m))
                        for i in range(m))
                for a, b in product(sets, repeat=2):
                    assert values[a] + values[b] >= values[a | b] + values[a & b]
                count += 1
    print(f"Checked {count} exact integer instances (n from 2 through 7).")


if __name__ == "__main__":
    main()
