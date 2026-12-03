#!/usr/bin/env bash
# Single attempts of every board model on fluorescence-deconvolution-v2 and blackbox-cubature-v4 (user decision
# 2026-12-03: both references are strengthened, the single attempts start now and are rescored on the new anchors,
# the iterative attempts wait for them). GPT-6.2 Sol's single cells are its second trials (attempt 2), already run.
# At most MAX attempts at a time; one grade loop per model covers both tasks. Log: var/stores/store/reruns/new-versions-singles.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/new-versions-singles.log
QUEUE=var/stores/store/reruns/new-versions-singles-queue.txt
MAX=${MAX:-3}
TASKS="fluorescence-deconvolution-v2 blackbox-cubature-v4"
MODELS="gpt-6-astra gpt-6.1-sol claude-opus-5-5 hy4 qwen4-max qwen3.8-max-0902 minimax-m3.1-flash glm-5.4 glm-5.3 intern-s2"
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

for model in $MODELS; do for task in $TASKS; do echo "$model single $task 1"; done; done > $QUEUE
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
for model in $MODELS; do
    V63_MODEL=$model V63_ATTEMPT=1 V63_TASKS="$TASKS" scripts/rounds/v63-grade.sh >> var/stores/store/reruns/new-versions-grade.log 2>&1 &
done
V63_MODEL=gpt-6.2-sol V63_ATTEMPT=2 V63_TASKS="$TASKS" scripts/rounds/v63-grade.sh >> var/stores/store/reruns/new-versions-grade.log 2>&1 &
say '"event": "attempts_started"'
wait
say '"event": "chain_done"'
