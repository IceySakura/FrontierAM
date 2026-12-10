"""Calibrate the accuracy threshold for the query-counting program half.

The program half is being flipped from "how accurate within T queries" to "how many queries to
reach eps", because the field's objective -- the one the frontier papers all state -- is the query
count. That flip needs one number the designer cannot guess: the eps at which the weak reference
runs out of budget and the strong one does not.

This runs the real reference solvers, as subprocesses over the real protocol, at a grid of budgets,
and reports the Moreau gradient of the point each one actually submits. Two references at several
budgets is the whole measurement; everything else about the threshold follows from the table.

    python3 calibrate_queries.py [--budgets 40,80,...] [--instances N]
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wco_core import WeaklyConvexMax, moreau  # noqa: E402

VER = HERE.parent
REFS = VER.parent.parent / 'references'


def _enc(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype='<f8').tobytes()).decode('ascii')


def run_once(solver: Path, spec: dict, budget: int) -> tuple[float, int]:
    """Return (Moreau gradient norm of the submitted point, queries used)."""
    f = WeaklyConvexMax(np.asarray(spec['a']), np.asarray(spec['b']),
                        np.asarray(spec['v']), np.asarray(spec['s']), spec['rho'], spec['gamma'])
    d = spec['d']
    p = subprocess.Popen(['bash', 'run.sh'], cwd=solver, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    init = {'op': 'init', 'id': spec['id'], 'd': d, 'T': budget, 'rho': f.rho,
            'G': float(spec['G']), 'Delta': float(spec['Delta']), 'm': len(f.b),
            'L': float(np.abs(f.s).max()), 'seed': int(spec['seed'])}
    used = 0
    try:
        p.stdin.write(json.dumps(init) + '\n')
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                return float('nan'), used
            msg = json.loads(line)
            if msg['op'] == 'query':
                if used >= budget:
                    return float('nan'), used
                x = np.frombuffer(base64.b64decode(msg['x_b64']), dtype='<f8').copy()
                used += 1
                p.stdin.write(json.dumps({'op': 'oracle', 'f': float(f.value(x)),
                                          'g_b64': _enc(f.subgradient(x))}) + '\n')
                p.stdin.flush()
            elif msg['op'] == 'result':
                x = np.frombuffer(base64.b64decode(msg['x_b64']), dtype='<f8').copy()
                return float(moreau(f, x)['grad_norm']), used
            else:
                return float('nan'), used
    finally:
        p.stdin.close() if not p.stdin.closed else None
        p.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', default='40,80,160,320,640,1280')
    ap.add_argument('--instances', type=int, default=6)
    a = ap.parse_args()
    budgets = [int(b) for b in a.budgets.split(',')]
    specs = json.load(open(VER / 'data/samples/instances.json'))['instances'][:a.instances]
    solvers = {'weak r1/subgradient': REFS / 'r1/subgradient',
               'strong r3/prox_bundle': REFS / 'r3/prox_bundle'}

    print(f'{"solver":<22}' + ''.join(f'{b:>11}' for b in budgets), flush=True)
    print(f'{"":<22}' + ''.join(f'{"T=" + str(b):>11}' for b in budgets), flush=True)
    out = {}
    for name, path in solvers.items():
        row = []
        for b in budgets:
            vals = [run_once(path, s, b)[0] for s in specs]
            good = [v for v in vals if np.isfinite(v)]
            row.append(float(np.exp(np.mean(np.log(good)))) if good else float('nan'))
        out[name] = dict(zip(budgets, row))
        print(f'{name:<22}' + ''.join(f'{v:11.3e}' for v in row), flush=True)
    print('\ngeometric mean of ||grad f_{1/(2rho)}|| over '
          f'{len(specs)} sample instances, at the point each solver actually submits')
    (VER / 'data/calibration_queries.json').write_text(json.dumps(out, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
