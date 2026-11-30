#!/usr/bin/env bash
# GLM-5.4 on AI Hub, iterative setting (user request 2026-11-30 19:10, after its single runs): Codex over the Responses
# endpoint, as for the single runs (ATR's glm-5.4 entry). The three tasks whose reference is being updated (conic,
# exponential, polarization) run last; their feedback anchors change only after these attempts. Runs the 10 board tasks
# (at most MAX at a time) and grades and publishes each cell.
# Log: var/stores/store/reruns/glm-iterative.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/glm-iterative.log
QUEUE=var/stores/store/reruns/glm-iterative-queue.txt
MAX=${MAX:-5}
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

for task in galaxy-gravity-v4 species-tree-v3 trajectory-covariance-v2 blackbox-cubature-v2 ihvp-sequence-v4 \
            continuum-estimation fluorescence-deconvolution conic exponential-v3 polarization-demosaicking-v3; do
    echo "glm-5.4 iterative $task 1"
done > $QUEUE
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
while read -r model _ task n; do
    # ihvp v4 is graded by its private-final script, never by v63-grade.sh; V4_REPORT=0 leaves V4_RESULTS.md alone
    [ "$task" = ihvp-sequence-v4 ] && continue
    V63_MODEL=$model V63_ATTEMPT=$n V63_TASKS=$task scripts/rounds/v63-grade.sh >> var/stores/store/reruns/glm-iterative-grade.log 2>&1 &
done < $QUEUE
V4_TAGS=glm V4_SETTINGS=iterative V4_REPORT=0 scripts/rounds/ihvp-v4-finals.sh >> var/stores/store/reruns/ihvp-v4-finals.log 2>&1 &
say '"event": "attempts_started"'
wait
say '"event": "chain_done"'
