"""Rescore every exponential-v3 v6.3 cell on panel r2 (tasks/exponential/references/r2; results/BASELINE_POLICY.md,
11-27: a new reference rescores all cells; the stored per-case candidate times are unchanged). Each cell is scored again
with the same arguments as scripts/rounds/v63-grade.sh (per-case rule, its CPU rechecks) plus --panel-r2. The previous
score file is kept as score.panel-r1.json.

Usage: exp-panel-r2-rescore.py"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PANEL = 'suite-exponential-v2-20261109T032227Z-c09381'

for path in sorted((ROOT / 'tasks/exponential/solutions/v6.3').glob('*/score.json')):
    old = json.loads(path.read_text())
    suite = old.get('candidate_suite')
    if not suite:
        print(json.dumps({'cell': path.parent.name, 'skipped': 'no candidate suite', 'score': old.get('score')}))
        continue
    archive = path.with_name('score.panel-r1.json')
    if not archive.exists():
        shutil.copy2(path, archive)
    store = 'var/stores/store-v63' if (ROOT / 'var/stores/store-v63/suites' / f'{suite}.json').exists() else 'var/stores/store'
    command = [str(ROOT / '.venv-ops/bin/python'), str(ROOT / 'scripts/grade/exp2-suite-score.py'), '--task', 'exponential-v3',
               '--store', str(ROOT / store), '--panel-store', str(ROOT / 'var/stores/store'), '--panel', PANEL,
               '--candidate', suite, '--out', str(path.parent), '--per-case', '--panel-r2']
    for recheck in sorted(set((old.get('rechecked_cases') or {}).values())):
        command += ['--recheck', recheck]
    subprocess.run(command, check=True, capture_output=True, cwd=ROOT)
    new = json.loads(path.read_text())
    print(json.dumps({'cell': path.parent.name, 'old': json.loads(archive.read_text()).get('score'), 'new': new.get('score'),
                      'wins': json.loads(new.get('panel_reason', '{}').split('wins per member ')[-1].replace("'", '"'))
                      if 'wins per member' in new.get('panel_reason', '') else None}))
