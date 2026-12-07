#!/usr/bin/env bash
# The 8 galaxy-gravity v4 iterative reruns after the feedback fix (FEEDBACK_FIX_ATTEMPT in v63-publish.py), held until
# the r5 reference and the resealed statement were in place (2026-11-29). A dedicated lane (its own claim marker) runs
# them at most MAX at a time; each cell is graded against the r5 anchor suite and published.
# Log: var/stores/store/reruns/galaxy-reruns.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/galaxy-reruns.log
QUEUE=var/stores/store/reruns/galaxy-reruns-queue.txt
MAX=${MAX:-4}
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }
python3 - > $QUEUE <<'PY'
import importlib.util
spec = importlib.util.spec_from_file_location('publish', 'scripts/rounds/v63-publish.py')
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)
for model, n in publish.FEEDBACK_FIX_ATTEMPT['galaxy-gravity-v4'].items():
    print(model, 'iterative', 'galaxy-gravity-v4', n)
PY
CLAIM=galaxyr5 scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
while read -r model _ task n; do
    V63_MODEL=$model V63_ATTEMPT=$n V63_TASKS=$task scripts/rounds/v63-grade.sh >> var/stores/store/reruns/galaxy-reruns-grade.log 2>&1 &
done < $QUEUE
say '"event": "reruns_started"'
wait
say '"event": "chain_done"'
