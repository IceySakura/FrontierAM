#!/usr/bin/env python3
"""The weak reference, and a working example of the protocol: subgradient descent with 1/sqrt(t) steps.

It is deliberately the simplest thing that speaks the protocol correctly. Read it for the message format,
not for the method; the scale puts this at 0 and the proximal bundle at 50.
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


def dec(b64: str, d: int) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64.encode('ascii')), dtype='<f8').copy()


def main() -> None:
    head = json.loads(sys.stdin.readline())
    d, T = int(head['d']), int(head['T'])
    rho, G, Delta = float(head['rho']), float(head['G']), float(head['Delta'])

    x = np.zeros(d)
    step0 = np.sqrt(2.0 * Delta / max(rho, 1e-12)) / max(G, 1e-12)
    for t in range(1, T + 1):
        send({'op': 'query', 'x_b64': enc(x)})
        reply = json.loads(sys.stdin.readline())
        if reply.get('op') != 'oracle':
            break
        g = dec(reply['g_b64'], d)
        x = x - (step0 / np.sqrt(t)) * g
    send({'op': 'result', 'x_b64': enc(x)})


if __name__ == '__main__':
    main()
