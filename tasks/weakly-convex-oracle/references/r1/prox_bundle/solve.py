#!/usr/bin/env python3
"""Strong reference: proximal bundle (Kiwiel, Math. Program. 46 (1990)) on the proximal subproblem.

The cutting-plane model is built from calls already made, so solving it costs no further oracle calls --
which is exactly the advantage an oracle-complexity metric should reward. Note that this does NOT improve
the worst-case order over the subgradient method (see THEORY_PROBLEM.md, F3): it wins a constant, and the
program half is where a constant is worth something.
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


def dec(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64.encode('ascii')), dtype='<f8').copy()


def project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    idx = np.arange(1, len(v) + 1)
    r = idx[u - css / idx > 0][-1]
    return np.maximum(v - css[r - 1] / r, 0.0)


def main() -> None:
    head = json.loads(sys.stdin.readline())
    d, T, rho = int(head['d']), int(head['T']), float(head['rho'])
    x = np.zeros(d)
    centres: list[np.ndarray] = []
    values: list[float] = []
    grads: list[np.ndarray] = []
    for _ in range(T):
        send({'op': 'query', 'x_b64': enc(x)})
        reply = json.loads(sys.stdin.readline())
        if reply.get('op') != 'oracle':
            break
        centres.append(x.copy())
        values.append(float(reply['f']))
        grads.append(dec(reply['g_b64']))
        if len(centres) > 40:
            centres, values, grads = centres[-40:], values[-40:], grads[-40:]
        Gm = np.stack(grads)
        c = np.array([values[j] + grads[j] @ (x - centres[j]) for j in range(len(centres))])
        lam = np.full(len(centres), 1.0 / len(centres))
        step = 1.0 / (np.linalg.norm(Gm) ** 2 / (2.0 * rho) + 1e-12)
        for _ in range(250):
            lam = project_simplex(lam + step * (c - (Gm @ (Gm.T @ lam)) / (2.0 * rho)))
        x = x - (Gm.T @ lam) / (2.0 * rho)
    send({'op': 'result', 'x_b64': enc(x)})


if __name__ == '__main__':
    main()
