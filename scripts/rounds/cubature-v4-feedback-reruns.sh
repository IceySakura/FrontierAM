#!/usr/bin/env bash
# Replace only the two v4 iterative attempts with incorrect pre-freeze feedback.
# Preserve their original attempts. No automatic board switch, best-of selection or remote publication.
set -euo pipefail
cd "$(dirname "$0")/../.."
export FRONTIERAM_LOCAL_ONLY=1 FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONPATH=$PWD
export V63_ATTEMPT=2 V63_TASKS=blackbox-cubature-v4 V63_GRADE_ONCE=iterative
R=var/stores/store/reruns
P=nexus/.venv/bin/python
exec 7>"$R/cubature-v4-feedback-fix.lock"
flock -n 7 || { echo 'Feedback repair already scheduled' >&2; exit 1; }
# The broker admits development independently of the pilot and reference grade queues.
[[ $# == 0 || ${1:-} == --check ]] || exit 2
"$P" - <<'PY'
from pathlib import Path

from arena.cli import context
from arena.public_v63 import cubature_score, baseline_path
from arena.store import read_json

task = 'blackbox-cubature-v4'
context()
base = read_json(baseline_path(task))
weak, strong = base['weak'], base['strong']
if (len(weak) != 128 or len(strong) != 128 or cubature_score(task, weak, weak, strong) != 0
        or cubature_score(task, strong, weak, strong) != 50):
    raise SystemExit('public anchor check failed')
expected = {'minimax-m4': 'blackbox-cubature-v4-20261210T172346Z-c70264',
            'glm-5.4': 'blackbox-cubature-v4-20261214T120959Z-bdcb33'}
rows = read_json(Path('tasks/blackbox-cubature/meta.json'))['result_groups'][0]['results']
current = {r['model']: r['submission'] for r in rows if r['model'] in expected and r['setting'] == '迭代'}
if current != expected:
    raise SystemExit('affected submissions no longer current; review instead of scheduling')
print('Verified v4 weak/strong feedback and both original attempts')
PY
[[ ${1:-} != --check ]] || exit 0

one() {
    local model=$1 log="$R/v63-$2-iterative-$V63_TASKS-2.log"
    printf '%s iterative %s 2\n' "$model" "$V63_TASKS" | scripts/rounds/v63-lane.sh /dev/stdin 1
    "$P" - "$log" "$model" <<'PY'
import json, sys
from pathlib import Path
from scripts.analyze.cubature_feedback_audit import STORE, PUBLIC, TASK, feedback
from scripts.grade.experiment_panel import read

events = [json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines() if s.startswith('{')]
if not events or events[-1]['event'] != 'develop_finished' or events[-1]['status'] not in ('frozen', 'invalid_submission'):
    raise SystemExit('incomplete or unmeasured attempt; no grading')
start, end = events[0], events[-1]
if start['model'] != sys.argv[2] or start['task'] != TASK or start['run'] != end['run']:
    raise SystemExit('attempt mismatch')
result = read(STORE / 'dev-runs' / start['run'] / 'develop_result.json')
if result['protocol'] != 'v6.3' or result['setting'] != 'iterative':
    raise SystemExit('protocol mismatch')
baseline = read(PUBLIC / f'public-baselines/{TASK}.json')
for test in result.get('evaluations', []):
    if test['kind'] == 'test' and test.get('score') is not None:
        item = feedback(test, start['run'], result['development_seconds'], baseline)
        if item['status'] == 'mismatch':
            raise SystemExit('feedback still incorrect; no grading')
print(sys.argv[2], end['status'], 'feedback checked')
PY
    V63_MODEL="$model" scripts/rounds/v63-grade.sh
}

one minimax-m4 minimax4 &
m4=$!
one glm-5.4 glm &
glm=$!
status=0
wait "$m4" || status=1
wait "$glm" || status=1
exit "$status"
