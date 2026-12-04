#!/usr/bin/env bash
# Iterative attempts of every board model on fluorescence-deconvolution-v2, after its strong reference was swapped to
# r4 (learned deep-unfolding deconvolution; private W 0.1343, feedback anchor 0.1307) on 2026-12-04. The singles were
# already run and rescored on r4; these iteratives develop against the r4-sealed workspace and are graded on the r4
# anchors. At most MAX at a time; one grade loop per model. Log: var/stores/store/reruns/fluorescence-v2-iteratives.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/fluorescence-v2-iteratives.log
QUEUE=var/stores/store/reruns/fluorescence-v2-iteratives-queue.txt
MAX=${MAX:-4}
TASK=fluorescence-deconvolution-v2
MODELS="gpt-6.2-sol gpt-6-astra gpt-6.1-sol claude-opus-5-5 hy4 qwen4-max qwen3.8-max-0902 minimax-m3.1-flash glm-5.4 glm-5.3 intern-s2"
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

for model in $MODELS; do echo "$model iterative $TASK 1"; done > $QUEUE
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
for model in $MODELS; do
    V63_MODEL=$model V63_ATTEMPT=1 V63_TASKS="$TASK" scripts/rounds/v63-grade.sh >> var/stores/store/reruns/fluorescence-v2-iteratives-grade.log 2>&1 &
done
say '"event": "attempts_started"'
wait
say '"event": "chain_done"'
