#!/usr/bin/env python3
"""The evaluation's formal check, run locally on your Lean project for galerkin-amg v3.

Checks manifest.json (one result card per result: status, kind, comparison with NN12-T32+AMLI /
XZ17-T45 / XZ17-T52 / BCKZ13-T42 on dimensions A, B, C, and coordinates), runs `lake build`, then
`lake comparator` on all results marked `proved`.

Usage: python3 /workspace/tools/lean_check.py [--each] [FORMAL_DIR]   (default /workspace/submission/theory/formal)
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

AXIOMS = ['propext', 'Quot.sound', 'Classical.choice']
STATUSES = ('proved', 'stated', 'informal')
KINDS = ('closure-positive', 'closure-negative', 'optimal-closure', 'improvement', 'equivalent', 'incomparable', 'weaker', 'lemma')
REFERENCES = ('NN12-T32+AMLI', 'XZ17-T45', 'XZ17-T52', 'BCKZ13-T42')
RATINGS = ('better', 'equal', 'worse', 'tradeoff')
COORDINATES = (
    'matrix_class',
    'galerkin_model',
    'smoother_class',
    'coarsest_size',
    'setup_complexity',
    'apply_complexity',
    'spectral_bound',
    'hypotheses',
)
DECL = re.compile(
    r'^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+|noncomputable\s+)*(?:theorem|lemma)\s+([^\s(:{\[]+)',
    re.MULTILINE,
)


def manifest_results(formal: Path) -> tuple[list[dict], list[str]]:
    problems = []
    try:
        rows = json.loads((formal / 'manifest.json').read_text())['results']
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [], [f'manifest.json: {type(error).__name__}: {error}']
    results = []
    for index, row in enumerate(rows):
        rid = row.get('id', f'#{index}') if isinstance(row, dict) else f'#{index}'
        if not isinstance(row, dict):
            problems.append(f'{rid}: not an object')
            continue
        lean = [row['lean']] if isinstance(row.get('lean'), str) else list(row.get('lean') or [])
        if row.get('status') not in STATUSES:
            problems.append(f'{rid}: status must be one of {STATUSES}')
        if row.get('status') == 'proved' and not lean:
            problems.append(f'{rid}: proved but no Lean theorem named')
        if row.get('kind') not in KINDS:
            problems.append(f'{rid}: kind must be one of {KINDS}')
        comparison = row.get('comparison') if isinstance(row.get('comparison'), dict) else {}
        if comparison.get('reference') not in REFERENCES:
            problems.append(f'{rid}: comparison.reference must be one of {REFERENCES}')
        dimensions = comparison.get('dimensions') if isinstance(comparison.get('dimensions'), dict) else {}
        for axis in ('A', 'B', 'C'):
            entry = dimensions.get(axis) if isinstance(dimensions.get(axis), dict) else {}
            if entry.get('rating') not in RATINGS or not entry.get('reason'):
                problems.append(f'{rid}: comparison.dimensions.{axis} needs a rating in {RATINGS} and a reason')
        if not comparison.get('human'):
            problems.append(f'{rid}: comparison.human names no human result')
        coordinates = row.get('coordinates') if isinstance(row.get('coordinates'), dict) else None
        if coordinates is None:
            problems.append(f'{rid}: coordinates (result card) missing')
        elif [key for key in COORDINATES if key not in coordinates]:
            problems.append(f'{rid}: coordinates lacks {[key for key in COORDINATES if key not in coordinates]}')
        results.append({'id': rid, 'lean': lean, 'status': row.get('status')})
    return results, problems


def comparator(formal: Path, names: list[str], tag: str) -> bool:
    config = Path('/tmp/lean-check') / f'comparator-{tag}.json'
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({
        'challenge_module': 'Theory.Statements',
        'solution_module': 'Theory.Proofs',
        'theorem_names': names,
        'permitted_axioms': AXIOMS,
    }))
    start = time.monotonic()
    done = subprocess.run(
        ['lake', 'comparator', '--inadvisably-no-sandbox', '--config', str(config)],
        cwd=formal,
        capture_output=True,
        text=True,
    )
    lines = [
        line for line in (done.stdout + done.stderr).splitlines()
        if line.strip() and not line.startswith('Exporting #[') and 'designed for use with the module system' not in line
    ]
    print('\n'.join(f'  {line[:300]}' for line in lines[-12:]))
    verdict = 'accepted' if done.returncode == 0 else 'REJECTED'
    print(f'[{tag}] {verdict} ({time.monotonic() - start:.0f} s): {", ".join(names)}', flush=True)
    return done.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('formal', nargs='?', default='/workspace/submission/theory/formal')
    parser.add_argument('--each', action='store_true', help='run lake comparator separately per proved result')
    args = parser.parse_args()
    formal = Path(args.formal)
    results, problems = manifest_results(formal)
    for problem in problems:
        print(f'PROBLEM: {problem}')
    for module in ('Theory/Statements.lean', 'Theory/Proofs.lean'):
        if not (formal / module).is_file():
            problems.append(f'{module} missing')
            print(f'PROBLEM: {module} missing')
    if problems:
        sys.exit(1)

    start = time.monotonic()
    done = subprocess.run(
        ['lake', 'build', 'Theory.Statements', 'Theory.Proofs'],
        cwd=formal,
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        print(done.stdout[-2000:], done.stderr[-2000:])
        print(f'lake build failed ({time.monotonic() - start:.0f} s)')
        sys.exit(done.returncode)
    print(f'lake build ok ({time.monotonic() - start:.0f} s)', flush=True)

    proved = [r for r in results if r['status'] == 'proved']
    if not proved:
        print('LEAN-CHECK: 0 proved results in manifest.json (only stated/informal)')
        return
    if args.each:
        ok = sum(comparator(formal, r['lean'], r['id']) for r in proved)
    else:
        names = [n for r in proved for n in r['lean']]
        ok = len(proved) if comparator(formal, names, 'all') else 0
    print(f'LEAN-CHECK: {ok}/{len(proved)} proved results accepted')
    if ok != len(proved):
        sys.exit(1)


if __name__ == '__main__':
    main()
