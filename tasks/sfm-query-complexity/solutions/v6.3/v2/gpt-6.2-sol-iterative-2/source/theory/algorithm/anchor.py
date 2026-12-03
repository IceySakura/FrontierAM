"""Half-max anchor recovery and union search from THEORY.md."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from oracle import Done, Oracle


def unions(blocks):
    masks = [0]
    for b in blocks:
        masks += [s | b for s in masks]
    return masks


def anchor_sfm(o):
    n = o.n
    k_max = n.bit_length() - 1
    singleton = o.eval(o.bits)
    if any(x != x for x in singleton):
        return
    rem = list(range(n))
    blocks = []
    for _ in range(k_max):
        if not rem or not o.left:
            break
        i = rem[0]
        t = o.bits[i]
        pairs = o.eval([t | o.bits[j] for j in rem[1:]])
        if any(x != x for x in pairs):
            break
        scores = [(singleton[i] + singleton[j] - v) * .5
                  for j, v in zip(rem[1:], pairs)]
        half_max = .5 * max([0.] + scores)
        residual = []
        for j, z in zip(rem[1:], scores):
            if z > half_max:
                t |= o.bits[j]
            else:
                residual.append(j)
        blocks.append(t)
        rem = residual
    if not rem:
        o.eval(unions(blocks))
    elif o.left:
        # Budgeted/out-of-class fallback: use the partial partition plus one remainder.
        o.eval(unions(blocks + [sum(o.bits[j] for j in rem)]))


def main():
    o = Oracle()
    try:
        anchor_sfm(o)
    except Done:
        pass
    o.output()


if __name__ == "__main__":
    main()
