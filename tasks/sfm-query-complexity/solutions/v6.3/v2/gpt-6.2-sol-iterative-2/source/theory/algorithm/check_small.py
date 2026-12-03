#!/usr/bin/env python3
"""Exhaustively check promised weighted cuts through the public wire protocol."""

import base64
import itertools
import json
import random
from pathlib import Path
import subprocess


def energy(mask, bias, capacities):
    n = len(bias)
    return sum(bias[i] for i in range(n) if mask >> i & 1) + sum(
        capacities[i][j] for i in range(n) for j in range(i) if (mask >> i ^ mask >> j) & 1
    )


def one(seed, blocks):
    rng = random.Random(seed)
    n = len(blocks)
    permutation = list(range(n))
    rng.shuffle(permutation)
    group = [blocks[i] for i in permutation]
    W = [[0] * n for _ in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        p = rng.randint(10, 14) if group[i] == group[j] else rng.randint(0, 2)
        W[i][j] = W[j][i] = p
    b = [-18 if j == 0 else 18 if j == 1 else 0 for j in group]
    # Centering avoids any dependence of the entrypoint on queried endpoint values.
    assert sum(b) == 0
    assert all(
        abs(b[i] - b[j]) + sum(abs(W[i][l] - W[j][l])
                                for l in range(n) if group[l] != group[i])
        <= 10 * group.count(group[i])
        for i in range(n) for j in range(n) if group[i] == group[j]
    )
    values = [energy(m, b, W) for m in range(1 << n)]
    check_wire(values, n, len(set(group)))


def cohesive(seed):
    rng = random.Random(seed)
    m = 5
    n = 2*m
    vertex = list(range(n))
    rng.shuffle(vertex)
    blocks = [vertex[:m], vertex[m:]]
    all_bits = (1 << m)-1
    table = []
    for _ in blocks:
        perturb = [rng.randint(-1, 1) for j in range(1 << (m-1))]
        perturb[0] = 0
        table.append([32*s.bit_count()*(m-s.bit_count()) + perturb[min(s, all_bits^s)]
                      for s in range(1 << m)])
    values = []
    for s in range(1 << n):
        x, y = [sum(((s >> i) & 1) << j for j, i in enumerate(block)) for block in blocks]
        values.append(table[0][x] + table[1][y] + 8*m*(y.bit_count()-x.bit_count()))
    assert values[0] == values[-1] == 0
    check_wire(values, n, 2)


def check_wire(values, n, k):
    assert min(values) < 0
    budget = 12 * n
    theoretical_cap = n + k*(n-1) + (1 << k)
    used = 0
    path = Path(__file__).resolve().parent
    with subprocess.Popen(["./run.sh"], cwd=path, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as run:
        assert run.stdin is not None and run.stdout is not None

        def write(msg):
            run.stdin.write(json.dumps(msg) + "\n")
            run.stdin.flush()

        write({"op": "init", "id": "small-test", "n": n,
               "budget": budget, "time_limit_s": 30})
        for line in run.stdout:
            msg = json.loads(line)
            if msg["op"] == "result":
                assert msg["subset"] == sorted(set(msg["subset"]))
                answer = sum(1 << i for i in msg["subset"])
                assert values[answer] == min(values)
                assert run.wait(timeout=3) == 0
                break
            assert msg["op"] == "eval_bits"
            count = msg["count"]
            size = (n + 7) // 8
            raw = base64.b64decode(msg["bits_b64"], validate=True)
            assert len(raw) == size * count
            used += count
            assert 0 < used <= min(budget, theoretical_cap)
            write({"op": "values", "values": [
                values[int.from_bytes(raw[i:i+size], "little")]
                for i in range(0, len(raw), size)
            ]})
        else:
            raise AssertionError("no answer")


if __name__ == "__main__":
    for j in range(12):
        one(j, [0, 0, 0, 1, 1, 1, 2, 2] if j % 2
            else [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3])
        cohesive(j)
    print("24 promised instances: exhaustive optima and query bounds verified")
