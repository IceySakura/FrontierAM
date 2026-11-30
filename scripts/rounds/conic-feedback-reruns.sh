#!/usr/bin/env bash
# Reruns after the conic feedback fix (user decision 2026-12-01, results/OPEN_ITEMS.md): every conic iterative cell
# whose test feedback showed a number the formal rule would not (attempt numbers in v63-publish.py
# CONIC_FEEDBACK_ATTEMPT), at most MAX attempts at a time; one grading loop per model (v63-grade.sh publishes each
# graded cell).
# Usage: conic-feedback-reruns.sh [MAX]   (log: var/stores/store/reruns/conic-feedback-reruns.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
MAX=${1:-3}
LOG=var/stores/store/reruns/conic-feedback-reruns.log
export FRONTIERAM_RUNTIME=$PWD/.runtime-recal
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

QUEUE=var/stores/store/reruns/conic-feedback-queue.txt
python3 - > $QUEUE <<'PY'
import importlib.util
spec = importlib.util.spec_from_file_location('publish', 'scripts/rounds/v63-publish.py')
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)
for model, n in publish.CONIC_FEEDBACK_ATTEMPT.items():
    print(model, 'iterative', 'conic', n)
PY
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
while read -r model _ task n; do
    V63_MODEL=$model V63_ATTEMPT=$n V63_TASKS=$task scripts/rounds/v63-grade.sh \
        >> var/stores/store/reruns/conic-feedback-grade.log 2>&1 &
done < $QUEUE
say '"event": "reruns_started"'
wait
say '"event": "chain_done"'
