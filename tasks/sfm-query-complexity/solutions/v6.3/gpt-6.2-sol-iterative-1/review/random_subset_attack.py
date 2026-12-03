"""THEORY_DRYRUN.md check C: the p = 1/2 random-subset attack on the pair-gate family.

On CGJS22's L(n,2) gadget a uniformly random subset hits the hidden pattern of each part with probability 1/4,
independently across parts. On the pair-gate family a reply only reveals the first failed gate in the hidden order, so
a random subset carries information about gate j only if it passes gates 1..j-1 (probability 4^-(j-1)). This prints
the empirical distribution of the number k of passed gates for uniformly random subsets and, for comparison, the
number of random subsets needed until some query passes all m gates (expected 4^m).
"""
import random
import sys

m = int(sys.argv[1]) if len(sys.argv) > 1 else 40
trials = 200_000
rng = random.Random(20261203)
counts = {}
for _ in range(trials):
    k = 0
    while k < m and rng.random() < 0.25:   # gate passes iff the pair holds exactly the hidden element
        k += 1
    counts[k] = counts.get(k, 0) + 1
mean = sum(k * c for k, c in counts.items()) / trials
print(f'm={m}: mean passed gates for a uniform random subset = {mean:.4f} (exact 1/3 for m -> inf)')
for k in sorted(counts)[:8]:
    print(f'  P(k={k}) = {counts[k] / trials:.5f}   (exact {0.75 * 0.25 ** k:.5f})')
for mm in (3, 4, 5):
    needed = []
    for _ in range(500):
        q = 0
        while True:
            q += 1
            if all(rng.random() < 0.25 for _ in range(mm)):
                break
        needed.append(q)
    print(f'm={mm}: random subsets until one passes every gate: mean {sum(needed) / len(needed):.1f} (exact 4^m = {4 ** mm})')
