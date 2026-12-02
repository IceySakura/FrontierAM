#!/usr/bin/env bash
# GLM-5.4 on the apihy channel after an outage (its balance ran out 2026-12-02 02:27; its upstream had no channel for
# glm-5.4 from 15:57, results/OPEN_ITEMS.md): every 10 minutes ask
# the channel for a request that pre-consumes about $1.4 (about 480k input tokens, max output, one-word answer): refused
# for lack of balance it costs nothing and reports the balance; once answered (about $0.6 of input) and no GLM-5.4
# attempt is still running, keep each iterative attempt 3 that ended unmeasured as
# v63-glm-iterative-<task>-3.<cause>.log (same-number reruns, as for qwen4 conic) and run every iterative cell without an
# attempt-3 log, at most MAX at a time (the queue file's name makes the curves' spare grading leave room). One grade loop
# per task is kept alive (an earlier loop for the task is reused, never doubled); ihvp-v4-finals.sh, still waiting for
# the iterative ihvp attempt, grades that one. Log: var/stores/store/reruns/glm54-apihy.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/glm54-apihy.log
QUEUE=var/stores/store/reruns/glm54-apihy-queue.txt
MAX=${MAX:-5}
TASKS="galaxy-gravity-v4 conic species-tree-v3 exponential-v3 trajectory-covariance-v2 blackbox-cubature-v2
       ihvp-sequence-v4 polarization-demosaicking-v3 continuum-estimation fluorescence-deconvolution"
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

probe() {  # prints the HTTP status, or the remaining balance the gateway reports when it refuses
    nexus/.venv/bin/python - <<'EOF'
import json, urllib.error, urllib.request
from pathlib import Path
key = Path('/root/.frontieram/apihy.key').read_text().strip()
filler = ' '.join(f'w{i % 9973}' for i in range(130000))   # about 480k tokens
body = {'model': 'glm-5.4', 'max_tokens': 131072, 'messages': [{'role': 'user', 'content': filler + '\nReply with the single word OK.'}]}
request = urllib.request.Request('https://zgc.apihy.com/v1/chat/completions', data=json.dumps(body).encode(), method='POST',
                                 headers={'authorization': f'Bearer {key}', 'content-type': 'application/json'})
try:
    with urllib.request.urlopen(request, timeout=600) as response:
        print(response.status)
except urllib.error.HTTPError as error:
    text = error.read().decode(errors='replace')
    print(error.code, text[text.find('remaining') - 12:text.find('remaining') + 9] if 'remaining' in text else '')
except Exception as error:  # noqa: BLE001
    print('error', type(error).__name__)
EOF
}

until [ "$(probe | cut -d' ' -f1)" = 200 ]; do
    say "\"event\": \"channel_refused\", \"probe\": \"$(probe | tr -d '"')\""
    sleep 600
done
say '"event": "channel_answers"'
while pgrep -f "develop --task .* --model glm-5.4" > /dev/null; do sleep 60; done

for task in $TASKS; do
    log=var/stores/store/reruns/v63-glm-iterative-$task-3.log
    [ -e "$log" ] || continue
    status=$(grep '"develop_finished"' "$log" | tail -1 | python3 -c "import json,sys; print(json.loads(sys.stdin.read() or '{}').get('status', ''))")
    [ "$status" = unmeasured ] || continue
    run=$(grep -o '"run": "[^"]*"' "$log" | head -1 | cut -d'"' -f4)
    cause=unmeasured
    grep -qs "Not enough quota" var/stores/store-v63/dev-runs/$run/cli.log && cause=quota
    grep -qs "No available channel" var/stores/store-v63/dev-runs/$run/cli.log && cause=unavailable
    kept="${log%.log}.$cause.log" n=2
    while [ -e "$kept" ]; do kept="${log%.log}.$cause-$n.log" n=$((n + 1)); done
    mv "$log" "$kept"
    [ -d "$log.claim" ] && mv "$log.claim" "$kept.claim"
    say "\"event\": \"kept_unmeasured\", \"task\": \"$task\", \"run\": \"$run\", \"cause\": \"$cause\""
done
for task in $TASKS; do
    [ -e var/stores/store/reruns/v63-glm-iterative-$task-3.log ] || echo "glm-5.4 iterative $task 3"
done > $QUEUE
say "\"event\": \"resumed\", \"cells\": $(wc -l < $QUEUE)"
[ -s $QUEUE ] || exit 0
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
lane=$!
sleep 30
loop_alive() {  # a grade loop of GLM-5.4 attempt 3 whose task list is exactly this task
    local p
    for p in $(pgrep -f "scripts/rounds/v63-grade.sh"); do
        tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "V63_TASKS=$1" \
            && tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "V63_MODEL=glm-5.4" && return 0
    done
    return 1
}
while kill -0 $lane 2> /dev/null; do
    for task in $(cut -d' ' -f3 $QUEUE); do
        [ "$task" = ihvp-sequence-v4 ] && continue
        loop_alive "$task" && continue
        V63_MODEL=glm-5.4 V63_ATTEMPT=3 V63_TASKS=$task scripts/rounds/v63-grade.sh >> var/stores/store/reruns/glm54-apihy-grade.log 2>&1 &
        say "\"event\": \"grade_loop_started\", \"task\": \"$task\""
    done
    sleep 300
done
say '"event": "lane_done"'
wait
say '"event": "chain_done"'
