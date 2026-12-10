#!/usr/bin/env python3
"""Weak reference (0-point anchor): uniform random coordinate descent.

Speaks the coordinate-oracle protocol: one query returns one partial derivative and nothing else. The
step schedule uses only what init hands over -- H_0, H_1 and the declared initial-gap bound Delta_0 --
halved on a geometric restart, which is the paper's own rule. It never sees f(x) or f*.
"""
from __future__ import annotations

import base64
import json
import sys

import numpy as np


def send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + '\n')
    sys.stdout.flush()


def enc(x: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(x, dtype='<f8').tobytes()).decode('ascii')


class Budget:
    def __init__(self, head: dict):
        self.h0, self.h1 = float(head['H0']), float(head['H1'])
        self.delta = float(head['Delta0'])
        self.per_phase = max(1, int(head['T']) // 12)
        self.used = 0

    def step(self) -> float:
        self.used += 1
        if self.used % self.per_phase == 0:
            self.delta *= 0.5
        return 1.0 / (self.h0 + self.h1 * self.delta)


def ask(x: np.ndarray, i: int) -> float:
    send({'op': 'query', 'i': int(i), 'x_b64': enc(x)})
    reply = json.loads(sys.stdin.readline())
    if reply.get('op') != 'oracle':
        raise SystemExit(0)
    return float(reply['g'])


def main() -> None:
    head = json.loads(sys.stdin.readline())
    d, T = int(head['d']), int(head['T'])
    rng = np.random.default_rng(int(head['seed']))
    budget = Budget(head)
    x = np.zeros(d)
    for _ in range(T):
        i = int(rng.integers(d))
        x[i] -= budget.step() * ask(x, i)
    out = x
    send({'op': 'result', 'x_b64': enc(out)})


if __name__ == '__main__':
    main()
