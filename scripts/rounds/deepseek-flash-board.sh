#!/usr/bin/env bash
# Local, single-only trial of AI Hub provider deepseek, alias deepseek-flash. The response doesn't identify a
# date-pinned release. Do not publish this trial or schedule iterative attempts. Re-running resumes only missing
# work; an upstream 429 that aborted development is archived, not scored as a zero or a new attempt.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ ${SETTINGS:-single} == single ]] || { echo 'Only the single trial is enabled' >&2; exit 2; }
MAX=${MAX:-2}
[[ $MAX =~ ^[12]$ ]] || { echo 'MAX must be 1 or 2' >&2; exit 2; }
export FRONTIERAM_LOCAL_ONLY=1 V63_MODEL=deepseek-flash V63_ATTEMPT=1 V63_GRADE_ONCE=single
export RERUNS=var/stores/store/reruns DEAD_S=${DEAD_S:-600}
exec 8>"$RERUNS/deepseek-flash-board.lock"
flock -n 8 || { echo 'Another DeepSeek trial is active' >&2; exit 1; }
QUEUE=$RERUNS/deepseek-flash-board-queue.txt
TASKS="galaxy-gravity-v4 conic species-tree-v3 exponential-v3 trajectory-covariance-v2 polarization-demosaicking-v3
       ihvp-sequence-v4 blackbox-cubature-v4 continuum-estimation-v2 fluorescence-deconvolution-v2"
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" | tee -a "$RERUNS/deepseek-flash-board.log"; }

# A log's mtime is its last event, not the start of the run. Use the brokered attempt's actual duration.
state() {
    python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
log, task = Path(sys.argv[1]), sys.argv[2]
rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
start, end = rows[0], rows[-1]
if (start.get('model'), start.get('task'), end.get('event'), end.get('run')) != (
        'deepseek-flash', task, 'develop_finished', start['run']):
    sys.exit('Not a finished DeepSeek attempt; leaving it untouched')
run = Path('var/stores/store-v63/dev-runs') / end['run']
result = json.loads((run / 'develop_result.json').read_text())
if result['setting'] != 'single' or result['protocol'] != 'v6.3':
    sys.exit('Wrong protocol/setting')
status = end['status']
if status == 'unmeasured' and end.get('agent_stop') == 'harness_exited':
    with (run / 'cli.log').open(errors='replace') as f:
        if any('last status: 429' in line and line.startswith('{"type":"error"') for line in f):
            status = 'upstream429'
print(status, int(result['development_seconds']), end.get('submission') or '-', end['run'])
PY
}

one() {
    local task=$1 base="$RERUNS/v63-dsflash-single-$1-1" status seconds sub run archive
    if [[ -e $base.log ]]; then
        read -r status seconds sub run < <(state "$base.log" "$task") || return 255
        if [[ $status == upstream429 ]]; then
            archive="$base.ratelimit-${run##*-}.log"
            [[ ! -e $archive && ! -e $archive.claim ]] || return 255
            mv "$base.log" "$archive"
            if [[ -d $base.log.claim ]]; then mv "$base.log.claim" "$archive.claim"; fi
            say "\"event\":\"archived_429\",\"task\":\"$task\",\"seconds\":$seconds"
        fi
    fi
    if [[ ! -e $base.log ]]; then
        say "\"event\":\"requested\",\"task\":\"$task\""
        printf '%s single %s 1\n' "$V63_MODEL" "$task" | scripts/rounds/v63-lane.sh /dev/stdin 1 || :
    fi
    read -r status seconds sub run < <(state "$base.log" "$task") || return 255
    say "\"event\":\"$status\",\"task\":\"$task\",\"seconds\":$seconds"
    if [[ $status != frozen && $status != invalid_submission ]]; then
        # 255 stops xargs before dispatching more jobs. Never kill another in-flight attempt.
        [[ $status == upstream429 && $seconds -ge $DEAD_S ]] || return 255
        return 1
    fi
    if [[ $task == ihvp-sequence-v4 && $status == frozen ]]; then
        export FRONTIERAM_RUNTIME=$PWD/.runtime-recal
        nexus/.venv/bin/python scripts/analyze/ihvp-v4-runs.py final "$sub" dsflash-single &&
            nexus/.venv/bin/python scripts/analyze/ihvp-v4-runs.py scores dsflash-single
    else
        V63_TASKS=$task scripts/rounds/v63-grade.sh
    fi
}
export -f one say state
printf '%s\n' $TASKS > "$QUEUE"
say '"event":"single_trial","cells":10'
xargs -r -P "$MAX" -n 1 bash -euo pipefail -c 'one "$1"' _ < "$QUEUE"
say '"event": "chain_done"'
