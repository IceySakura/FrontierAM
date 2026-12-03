#!/usr/bin/env bash
# Fill the cases a v6.3 conic suite lost to verifier environment errors and score the cell over all 650 cases. A shard
# whose verifier reported runtime_error_by_env keeps no case results, and the same partition puts the same cases in the
# same shard on every full regrade (qwen4-max iterative 2: the submission drives its cgroup to the 8 GiB limit and the
# supervisor of one case can stall past the verifier's 63 s; the shard holding case0514 failed in two full gradings,
# 12-01 and 12-03). Here only the lost cases are graded, one case per shard, from the same frozen submission; each case
# counts once, from the first suite where it has a result. Nothing is written unless every case has a result.
# Usage: conic-regrade-missing.sh CELL SUBMISSION FIRST_SUITE LABEL   (CELL: folder under tasks/conic/solutions/v6.3)
set -uo pipefail
cd "$(dirname "$0")/../.."
CELL=tasks/conic/solutions/v6.3/$1 SUB=$2 FIRST=$3 LABEL=$4
STORE=var/stores/store-v63 RT=$PWD/.runtime-conic-v3 LOG=var/stores/store/reruns/v63-grade.log
P_B=0.7892307692307692 P_0=0.25384615384615383   # as v63-grade.sh
MISSING=var/raw/conic-regrade/$LABEL-missing.json
say() { echo "{\"time\": \"$(date +%FT%T)\", \"label\": \"$LABEL\", $1}"; }
mkdir -p var/raw/conic-regrade

python3 - "$STORE" "$FIRST" > "$MISSING" <<'PY'
import json, sys
store, suite = sys.argv[1:]
lost = []
for shard in json.load(open(f'{store}/suites/{suite}.json'))['shards']:
    try:
        status = json.load(open(f'{store}/results/{shard["job"]}/grade/grading_result.json')).get('exit_status')
    except OSError:
        status = None
    if status != 'finished':
        lost += json.load(open(f'{store}/results/{shard["job"]}/spec.json'))['case_ids']
print(json.dumps(sorted(lost)))
PY
id=$(FRONTIERAM_RUNTIME=$RT ./bench --store $STORE suite --task conic --submission "$SUB" --shards 650 --cases "$MISSING" \
     --isolation shared --cap-s 3600 | python3 -c "import json,sys;print(json.loads(sys.stdin.readlines()[-1])['id'])") || exit 1
say "\"event\": \"fill_queued\", \"suite\": \"$id\", \"cases\": $(python3 -c "import json;print(len(json.load(open('$MISSING'))))")"
FRONTIERAM_RUNTIME=$RT ./bench --store $STORE grade-worker --task conic --workers 6 --drain >> var/stores/store/reruns/v63-worker.log 2>&1
while [ "$(python3 - "$STORE" "$id" <<'PY'
import json, os, sys
store, suite = sys.argv[1:]
shards = json.load(open(f'{store}/suites/{suite}.json'))['shards']
print('wait' if any(os.path.exists(f'{store}/jobs/{k}/{s["job"]}.json') for s in shards for k in ('pending', 'running', 'held'))
      else 'done')
PY
)" = wait ]; do
    sleep 30
done
python3 - "$STORE" "$FIRST" "$id" "$CELL" "$P_B" "$P_0" <<'PY' || { say "\"event\": \"fill_incomplete\", \"suite\": \"$id\""; exit 1; }
import glob, json, os, sys
store, first, fill, cell, p_b, p_0 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), float(sys.argv[6])
outcome = {}
for suite in (first, fill):
    for shard in json.load(open(f'{store}/suites/{suite}.json'))['shards']:
        result = f'{store}/results/{shard["job"]}'
        try:
            if json.load(open(f'{result}/grade/grading_result.json')).get('exit_status') != 'finished':
                continue
        except OSError:
            continue
        ids = set(json.load(open(f'{result}/spec.json'))['case_ids'])
        for path in glob.glob(f'{result}/grade/verifier/cases/*/repeat-1/record.json'):
            record = json.load(open(path))
            if record['case_id'] in ids:
                outcome.setdefault(record['case_id'], record['outcome'])
if len(outcome) != 650:
    print(json.dumps({'graded': len(outcome), 'missing': 650 - len(outcome)}))
    sys.exit(1)
successes = sum(v == 'accepted' for v in outcome.values())
p = successes / 650
score = 0.0 if p <= p_0 else 50 * (p - p_0) / (p_b - p_0) if p <= p_b else 50 + 50 * (p - p_b) / (1 - p_b)
if not os.path.exists(f'{cell}/score.incomplete.json'):
    os.replace(f'{cell}/score.json', f'{cell}/score.incomplete.json')
json.dump({'suite': first, 'fill_suite': fill, 'complete': True, 'successes': successes, 'cases': 650, 'p': p, 'p_B': p_b,
           'p0': p_0, 'rule': 'weak-anchor', 'score': score,
           'note': 'cases of shards lost to verifier environment errors graded again one case per shard'},
          open(f'{cell}/score.json', 'w'), indent=1)
print(json.dumps({'successes': successes, 'p': p, 'score': score}))
PY
echo "{\"time\": \"$(date +%FT%T)\", \"event\": \"graded\", \"label\": \"$LABEL\", \"submission\": \"$SUB\", \"suite\": \"$FIRST\", \"fill_suite\": \"$id\"}" >> "$LOG"
say "\"event\": \"filled\", \"suite\": \"$id\""
scripts/rounds/publish-now.sh "$LABEL filled"
