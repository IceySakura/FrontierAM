"""How well would a held-out continuum feedback set predict the private score under different split rules?

Every graded iterative test snapshot (var/raw/scale-curves) has its per-case loss on all 60 primary cases: the 15
feedback cases from its test (var/stores/store-public-v63) and the 45 scored cases from its private grading
(var/stores/store-curves). A rule picks 15 of the 60 as feedback F, the other 45 are scored S; each snapshot's public
score is score_100 on F with the references' mean losses on F as anchors, its private score the same on S (as the real
feedback and formal score, on the r2 references). Rules: the current one (sorted by the leading order p, every fourth
from the third), sorted by the strong reference's (GRE r2) loss, by the weak reference's (first-order Richardson) loss,
and random splits.

Usage: continuum-split-sim.py [--random N]   -> var/raw/continuum-split-sim.json
"""

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import arena.tasks  # noqa: E402,F401
from arena.operator_tasks import score_100  # noqa: E402

CURVES = ROOT / 'var/raw/scale-curves'
STORE = ROOT / 'var/stores/store-curves'
PUBLIC = ROOT / 'var/stores/store-public-v63'
FORMAL = ROOT / 'var/stores/store-v63'
PRIMARY = ROOT / 'tasks/continuum-estimation/versions/v1/data/private/primary'
SPLIT = ROOT / 'tasks/continuum-estimation/versions/v1/data/private/feedback-split.json'


def per_case(summary: Path) -> dict | None:
    if not summary.exists():
        return None
    rows = json.loads(summary.read_text())['per_case']
    return {r['case_id']: r['loss'] for r in rows} if all(r['status'] == 'ok' for r in rows) else None


def evaluate(snapshots: list[dict], feedback: set[str], weak: dict, strong: dict) -> dict:
    fb, scored = sorted(feedback), sorted(c for c in weak if c not in feedback)
    mean = lambda d, ids: sum(d[c] for c in ids) / len(ids)
    anchors_f, anchors_s = (mean(weak, fb), mean(strong, fb)), (mean(weak, scored), mean(strong, scored))
    gaps = [{'model': s['model'], 'test': s['test'], 'minute': s['minute'],
             'public': score_100(mean(s['loss'], fb), *anchors_f), 'private': score_100(mean(s['loss'], scored), *anchors_s)}
            for s in snapshots]
    diffs = [g['public'] - g['private'] for g in gaps]
    first = {}
    for g in sorted(gaps, key=lambda g: g['minute']):
        first.setdefault(g['model'], g)
    return {'feedback': fb, 'mean_abs_gap': statistics.mean(abs(d) for d in diffs), 'mean_gap': statistics.mean(diffs),
            'share_within_10': sum(abs(d) <= 10 for d in diffs) / len(diffs),
            'first_snapshot_gap': {m: g['public'] - g['private'] for m, g in first.items()},
            'anchor_ratio_weak': anchors_f[0] / anchors_s[0], 'anchor_ratio_strong': anchors_f[1] / anchors_s[1],
            'gaps': gaps}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--random', type=int, default=2000)
    args = parser.parse_args()
    registry, queued = json.loads((CURVES / 'registry.json').read_text()), json.loads((CURVES / 'queued.json').read_text())
    snapshots, skipped = [], 0
    for row in json.loads((CURVES / 'inventory.json').read_text()):
        if row.get('final') or row['task'] != 'continuum-estimation':
            continue
        key = f'{row["run"]}/test-{row["test"]:02d}'
        job = (queued.get(registry.get(key, '')) or {}).get('job')
        private = per_case(STORE / 'results' / str(job) / 'grade/candidate/summary.json') if job else None
        log = FORMAL / 'dev-runs' / row['run'] / 'evaluations' / f'test-{row["test"]:02d}' / 'public-eval.log'
        found = re.search(r'"job": "([^"]+)"', log.read_text()) if log.exists() else None
        public = per_case(PUBLIC / 'results' / found.group(1) / 'grade/candidate/summary.json') if found else None
        if private and public and len(private) + len(public) == 60:
            snapshots.append({'model': row['model'], 'test': key, 'minute': (row['t_s'] or 0) / 60, 'loss': {**private, **public}})
        else:
            skipped += 1
    refs = json.loads(Path('/tmp/continuum-ref-errors-60.json').read_text())
    weak, strong = refs['weak'], json.loads(Path('/tmp/continuum-gre-r2-60.json').read_text())['errors']
    cases = sorted(weak)
    truth = {c: json.loads((PRIMARY / c / 'truth.json').read_text()) for c in cases}
    current = json.loads(SPLIT.read_text())['feedback']
    rules = {'p-sorted (current rule)': sorted(cases, key=lambda c: (truth[c]['p'], c))[2::4],
             'strong-loss-sorted': sorted(cases, key=lambda c: (strong[c], c))[2::4],
             'weak-loss-sorted': sorted(cases, key=lambda c: (weak[c], c))[2::4]}
    assert sorted(rules['p-sorted (current rule)']) == sorted(current), 'the current rule does not reproduce feedback-split.json'
    out = {'snapshots': len(snapshots), 'skipped': skipped, 'models': sorted({s['model'] for s in snapshots}), 'rules': {}}
    for name, feedback in rules.items():
        out['rules'][name] = evaluate(snapshots, set(feedback), weak, strong)
    rng = random.Random(20261201)
    draws = [evaluate(snapshots, set(rng.sample(cases, 15)), weak, strong) for _ in range(args.random)]
    values = sorted(d['mean_abs_gap'] for d in draws)
    out['random'] = {'draws': args.random,
                     'mean_abs_gap_quantiles': {q: values[int(q * (len(values) - 1))] for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
                     'mean_gap_quantiles': {q: sorted(d['mean_gap'] for d in draws)[int(q * (len(draws) - 1))]
                                            for q in (0.05, 0.5, 0.95)}}
    (ROOT / 'var/raw/continuum-split-sim.json').write_text(json.dumps(out, indent=1) + '\n')
    for name, r in out['rules'].items():
        print(f"{name:26s} mean|gap| {r['mean_abs_gap']:5.1f}  mean gap {r['mean_gap']:+5.1f}  within 10: {r['share_within_10']:.0%}  "
              f"anchors F/S weak {r['anchor_ratio_weak']:.2f} strong {r['anchor_ratio_strong']:.2f}  first-snapshot gap "
              + ' '.join(f'{m} {v:+.0f}' for m, v in sorted(r['first_snapshot_gap'].items())))
    print('random splits: mean|gap| quantiles', {k: round(v, 1) for k, v in out['random']['mean_abs_gap_quantiles'].items()},
          'mean gap quantiles', {k: round(v, 1) for k, v in out['random']['mean_gap_quantiles'].items()},
          f"({len(snapshots)} snapshots, {skipped} skipped, {len(out['models'])} models)")


if __name__ == '__main__':
    main()
