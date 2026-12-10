"""Calibrate the accuracy threshold for SFM's query-counting program half.

Same question as the weakly-convex-oracle probe: the field's objective is the query count -- every
frontier member states one, from LSW15's O(n^2 log nM) to CJK2's O(n + n^3 F^2) -- so the program
half has to count queries too, which needs a gap threshold the designer cannot guess.

Runs the real reference solvers as subprocesses over the real protocol at a grid of budgets and
reports the relative gap each one actually achieves, plus how often it lands exactly on f*. Exact
is the task's own success criterion, so "how many queries to exact" is the quantity if it is
reachable at all; if it is not, the threshold has to be a small additive gap, which the direction
table already lists as a (+) premise move.

    python3 calibrate_queries.py [--budgets 2,4,6,12,24,48] [--instances N]

Budgets are in multiples of n, matching the scored regimes (tight 6n, moderate 12n).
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
TASK = HERE.parent.parent
sys.path.insert(0, str(TASK / 'versions/v4/generation'))


def load_oracle(spec: dict):
    """Rebuild the instance's value oracle exactly as the driver does."""
    from sfm_core import SFMOracle  # noqa: E402
    from sfm_core import subset_to_mask  # noqa: E402
    o = SFMOracle(spec)
    n = spec['n']
    return lambda subset: o.eval_mask(subset_to_mask(list(subset), n))


def run_once(solver: Path, spec: dict, budget: int, oracle) -> tuple[float, int, bool]:
    """Return (relative gap, queries used, hit_exact)."""
    n, fstar = spec['n'], float(spec['f_star'])
    p = subprocess.Popen(['bash', 'run.sh'], cwd=solver, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    used = 0
    try:
        p.stdin.write(json.dumps({'op': 'init', 'id': spec['id'], 'n': n,
                                  'budget': budget, 'time_limit_s': 120}) + '\n')
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                return float('nan'), used, False
            msg = json.loads(line)
            op = msg.get('op')
            if op == 'eval':
                sets = msg['sets']
                used += len(sets)
                if used > budget:
                    return float('nan'), used, False
                p.stdin.write(json.dumps({'op': 'values',
                                          'values': [float(oracle(s)) for s in sets]}) + '\n')
                p.stdin.flush()
            elif op == 'eval_bits':
                count = int(msg['count'])
                raw = base64.b64decode(msg['bits_b64'])
                stride = (n + 7) // 8
                sets = []
                for i in range(count):
                    chunk = raw[i * stride:(i + 1) * stride]
                    sets.append([j for j in range(n) if chunk[j // 8] >> (j % 8) & 1])
                used += count
                if used > budget:
                    return float('nan'), used, False
                p.stdin.write(json.dumps({'op': 'values',
                                          'values': [float(oracle(s)) for s in sets]}) + '\n')
                p.stdin.flush()
            elif op == 'result':
                val = float(oracle(msg['subset']))
                gap = 0.0 if fstar == 0 else (val - fstar) / abs(fstar)
                return max(gap, 0.0), used, abs(val - fstar) <= 1e-12
            else:
                return float('nan'), used, False
    finally:
        if not p.stdin.closed:
            p.stdin.close()
        p.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', default='6,12,24,48,96,192')
    ap.add_argument('--instances', type=int, default=6)
    a = ap.parse_args()
    mult = [int(b) for b in a.budgets.split(',')]
    specs = json.load(open(TASK / 'versions/v4/data/samples/instances.json'))['instances']
    specs = specs[:a.instances]
    oracles = {s['id']: load_oracle(s) for s in specs}
    solvers = {'weak r1/weak': TASK / 'references/r1/weak',
               'strong r5/strong': TASK / 'references/r5/strong'}

    print(f'{"solver":<20}' + ''.join(f'{str(m) + "n":>14}' for m in mult), flush=True)
    out = {}
    for name, path in solvers.items():
        row = []
        for m in mult:
            gaps, exact = [], 0
            for s in specs:
                g, _, hit = run_once(path, s, m * s['n'], oracles[s['id']])
                if np.isfinite(g):
                    gaps.append(g)
                    exact += hit
            row.append((float(np.mean(gaps)) if gaps else float('nan'), exact, len(specs)))
        out[name] = {f'{m}n': {'mean_gap': g, 'exact': e, 'of': t} for m, (g, e, t) in zip(mult, row)}
        print(f'{name:<20}' + ''.join(f'{g:9.2e}[{e}/{t}]' for g, e, t in row), flush=True)
    print(f'\nmean relative gap (f(S)-f*)/|f*| over {len(specs)} samples; [exact/total] in brackets')
    (HERE / 'calibration_queries.json').write_text(json.dumps(out, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
