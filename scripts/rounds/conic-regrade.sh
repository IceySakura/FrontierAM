#!/usr/bin/env bash
# Regrade one v6.3 conic cell from its frozen submission when its private suite came back incomplete: a shard whose
# verifier reported an environment error has no case results, and the cell had no score (qwen4-max iterative 2, 12-01:
# case0514's solve phase gave no answer within the verifier's 63 s). The new suite is scored as in v63-grade.sh; the
# incomplete score is kept as score.incomplete.json. Nothing is written unless the new suite is complete.
# Usage: conic-regrade.sh CELL SUBMISSION LABEL   (CELL: folder under tasks/conic/solutions/v6.3; LABEL: grade-log label)
set -uo pipefail
cd "$(dirname "$0")/../.."
CELL=tasks/conic/solutions/v6.3/$1 SUB=$2 LABEL=$3
STORE=var/stores/store-v63 RT=$PWD/.runtime-conic-v3 LOG=var/stores/store/reruns/v63-grade.log
P_B=0.7892307692307692 P_0=0.25384615384615383   # as v63-grade.sh
say() { echo "{\"time\": \"$(date +%FT%T)\", \"label\": \"$LABEL\", $1}"; }

id=$(FRONTIERAM_RUNTIME=$RT ./bench --store $STORE suite --task conic --submission "$SUB" --shards 7 --isolation shared \
     --cap-s 3600 | python3 -c "import json,sys;print(json.loads(sys.stdin.readlines()[-1])['id'])") || exit 1
say "\"event\": \"regrade_queued\", \"suite\": \"$id\""
FRONTIERAM_RUNTIME=$RT ./bench --store $STORE grade-worker --task conic --workers 7 --drain >> var/stores/store/reruns/v63-worker.log 2>&1
while state=$(python3 - "$STORE" "$id" <<'PY'
import json, os, sys
store, suite = sys.argv[1:]
shards = json.load(open(f'{store}/suites/{suite}.json'))['shards']
def env_error(job):
    try:
        return json.load(open(f'{store}/results/{job}/grade/grading_result.json')).get('exit_status') == 'runtime_error_by_env'
    except (OSError, ValueError):
        return False
state = [next((k for k in ('done', 'pending', 'running', 'held') if os.path.exists(f'{store}/jobs/{k}/{x["job"]}.json')), 'lost')
         for x in shards]
state = ['lost' if k == 'done' and env_error(x['job']) else k for k, x in zip(state, shards)]
print('lost' if 'lost' in state else 'done' if all(k == 'done' for k in state) else 'wait')
PY
); [ "$state" = wait ]; do
    sleep 30
done
[ "$state" = done ] || { say "\"event\": \"regrade_shard_lost\", \"suite\": \"$id\""; exit 1; }
FRONTIERAM_RUNTIME=$RT ./bench --store $STORE suite-report --suite "$id" > /dev/null 2>&1
python3 - "$id" "$CELL" "$P_B" "$P_0" <<'PY' || { say "\"event\": \"regrade_incomplete\", \"suite\": \"$id\""; exit 1; }
import json, os, sys
suite, cell, p_b, p_0 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
report = json.load(open(f'var/stores/store-v63/suites/{suite}.report.json'))
p = report['success_rate']
if p is None or not report['complete']:
    sys.exit(1)
score = 0.0 if p <= p_0 else 50 * (p - p_0) / (p_b - p_0) if p <= p_b else 50 + 50 * (p - p_b) / (1 - p_b)
if not os.path.exists(f'{cell}/score.incomplete.json'):
    os.replace(f'{cell}/score.json', f'{cell}/score.incomplete.json')
json.dump({'suite': suite, 'complete': True, 'successes': report['successes'], 'cases': report['cases_graded'], 'p': p,
           'p_B': p_b, 'p0': p_0, 'rule': 'weak-anchor', 'score': score, 'groups': report['groups']},
          open(f'{cell}/score.json', 'w'), indent=1)
print(json.dumps({'suite': suite, 'successes': report['successes'], 'cases': report['cases_graded'], 'p': p, 'score': score}))
PY
echo "{\"time\": \"$(date +%FT%T)\", \"event\": \"graded\", \"label\": \"$LABEL\", \"submission\": \"$SUB\", \"suite\": \"$id\", \"regrade\": true}" >> "$LOG"
say "\"event\": \"regraded\", \"suite\": \"$id\""
scripts/rounds/publish-now.sh "$LABEL regraded"
