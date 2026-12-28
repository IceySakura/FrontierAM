"""Run public LCIS examples or test a trusted local executable."""
import argparse
import csv
import itertools as it
import math
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def oracle(a, b):
    for k in range(len(a), 0, -1):
        for seq in it.combinations(a, k):
            if all(x < y for x, y in zip(seq, seq[1:])):
                stream = iter(b)
                if all(x in stream for x in seq):
                    return k
    return 0


def cases():
    for n in range(1, 5):
        arrays = list(it.product((-1, 0, 1), repeat=n))
        for a, b in it.product(arrays, repeat=2):
            yield a, b, oracle(a, b)
    rng = random.Random(1729)
    alphabet = [-2**31, -2, 0, 1, 2**31 - 1]
    for n in range(1, 11):
        for _ in range(20):
            a, b = (rng.choices(alphabet, k=n) for _ in range(2))
            yield a, b, oracle(a, b)
    for n in (1, 63, 64, 65, 24000):
        a = list(range(n))
        yield a, a, n
        yield a, a[::-1], 1
        yield [-2**31] * n, [2**31 - 1] * n, 0


def run(program):
    lines, expected, size, total = [], [], 0, 0

    def check_batch():
        data = ('\n'.join([str(len(expected)), *lines]) + '\n').encode('ascii')
        out = subprocess.run([str(program)], input=data, stdout=subprocess.PIPE,
                             check=True, timeout=30).stdout
        if len(out) > 32 * 1024**2:
            raise ValueError('output exceeds 32 MiB')
        for i, (got, want) in enumerate(it.zip_longest(out.split(), expected)):
            if got != want:
                raise ValueError(f'case {total+i+1}: expected {want!r}, got {str(got)[:60]}')

    for a, b, k in cases():
        if len(expected) == 128 or size + len(a) > 60000:
            check_batch()
            total += len(expected)
            lines, expected, size = [], [], 0
        lines.extend([str(len(a)), ' '.join(map(str, a)), ' '.join(map(str, b))])
        expected.append(str(k).encode('ascii'))
        size += len(a)
    check_batch()
    print(program.name, total + len(expected), 'cases passed')


def empirical(x, w, u):
    if not 0 < w < u or not x >= 0:
        raise ValueError('require 0 < W < U and x >= 0')
    if x >= u:
        return 0.
    if x >= w:
        return 50 * math.log(u/x) / math.log(u/w)
    return 100 - 50 * math.log2(1 + x/w)


def scores():
    e = empirical(2, 1, 4)
    for name, g in [('DP', 1), ('hybrid with DP write-up', 0), ('hybrid documented', 1)]:
        print(f'Example: {name}: E={e:.2f}, T=20, G={g}, C={g*math.sqrt(e*20):.2f}')
    with (ROOT / 'results.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            e, v, b, g, c = (float(row[k]) for k in ('E','V','B','G','C'))
            if abs(g * math.sqrt(e*v*b) - c) > .00501:
                raise ValueError(row)
            print(f"Paper: {row['model']:20s} {c:5.2f}", '*' if c > 50 else '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver', type=Path, help='compiled program to check')
    args = parser.parse_args()
    if args.solver:
        run(args.solver.resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            for name, flags in [('dp', []), ('hybrid', ['-DHYBRID'])]:
                exe = Path(tmp) / name
                subprocess.run(['g++', '-std=c++17', '-O2', *flags,
                                str(ROOT / 'solver.cpp'), '-o', str(exe)], check=True)
                run(exe)
    scores()
