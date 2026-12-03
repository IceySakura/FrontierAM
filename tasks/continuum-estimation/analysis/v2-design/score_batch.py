"""Score run_batch.py estimates against a generated v2 case tree: per program the mean loss |z - t| / max(1, |t|)
(a failed case counts 1, as the formal verifier) on the feedback and private splits, the mean log10 loss (clipped to
[-12, 0]) and the mean loss per mechanism; with --anchors U_NAME W_NAME also the 0-100 score of each split on the
anchors that the two named programs set on that split.

Usage: score_batch.py CASE_TREE RESULTS.json [--anchors zero r2]     (CASE_TREE holds feedback/ and private/)
"""
import argparse
import json
import math

from collections import defaultdict
from pathlib import Path

PREFIX = {'f': 'feedback', 'p': 'private'}


def score(E: float, U: float, W: float) -> float:
    if E >= U:
        return 0.0
    if E >= W:
        return 50.0 * (U - E) / (U - W)
    return 100.0 - 50.0 * E / W


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tree', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--anchors', nargs=2)
    args = parser.parse_args()
    meta = {split: json.loads((args.tree / split / 'meta.json').read_text()) for split in PREFIX.values()}
    results = json.loads(args.results.read_text())
    table = {}
    for name, rows in results.items():
        loss, logs, mech = defaultdict(list), defaultdict(list), defaultdict(list)
        for key, row in rows.items():
            split, case = PREFIX[key[0]], key[2:]
            truth = json.loads((args.tree / split / case / 'truth.json').read_text())['truth']
            z = row['estimate']
            value = 1.0 if z is None or not math.isfinite(z) else min(1.0, abs(z - truth) / max(1.0, abs(truth)))
            loss[split].append(value)
            logs[split].append(max(-12.0, math.log10(max(value, 1e-300))))
            mech[meta[split][case]['mechanism']].append(value)
        table[name] = {'E': {s: sum(v) / len(v) for s, v in loss.items()},
                       'log': {s: sum(v) / len(v) for s, v in logs.items()},
                       'mechanism': {m: sum(v) / len(v) for m, v in sorted(mech.items())},
                       'failed': sum(r['estimate'] is None for r in rows.values())}
    for name, t in table.items():
        line = (f"{name:28s} E feedback {t['E'].get('feedback', float('nan')):.5f} private {t['E'].get('private', float('nan')):.5f}"
                f"  log10 {t['log'].get('feedback', float('nan')):6.2f} {t['log'].get('private', float('nan')):6.2f}  failed {t['failed']}")
        if args.anchors and all(a in table for a in args.anchors):
            u, w = (table[a]['E'] for a in args.anchors)
            line += '  score ' + ' '.join(f"{s[:2]} {score(t['E'][s], u[s], w[s]):5.1f}" for s in ('feedback', 'private'))
        print(line)
    print('per mechanism (all splits):')
    mechs = sorted({m for t in table.values() for m in t['mechanism']})
    print(' ' * 28 + ''.join(f'{m[:10]:>11s}' for m in mechs))
    for name, t in table.items():
        print(f'{name:28s}' + ''.join(f"{t['mechanism'].get(m, float('nan')):11.5f}" for m in mechs))


if __name__ == '__main__':
    main()
