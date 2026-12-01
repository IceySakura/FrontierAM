#!/usr/bin/env bash
# GLM-5.4 on the user's apihy channel (user request 2026-12-01 21:50: connect the channel to ATR for GLM-5.4 only, then
# get GLM-5.4's complete results). Claude Code over Messages (ATR glm-5.4-apihy: effort max, 1M window, 131072 output),
# as GLM-5.3; the AI Hub attempts 1 and 2 (Codex over Responses) stay unmeasured. Attempt 3 of the 10 board tasks in
# both settings, single cells first and the tasks with the longest grading first, at most MAX at a time (the queue
# file's name makes the spare grading of scripts/analyze/scale-curves.py leave room). One grade loop per task covers
# both settings; ihvp is graded by its private-final script (V4_REPORT=0). Log: var/stores/store/reruns/glm54-apihy.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/glm54-apihy.log
QUEUE=var/stores/store/reruns/glm54-apihy-queue.txt
MAX=${MAX:-3}
N=3
TASKS="galaxy-gravity-v4 conic species-tree-v3 exponential-v3 trajectory-covariance-v2 blackbox-cubature-v2
       ihvp-sequence-v4 polarization-demosaicking-v3 continuum-estimation fluorescence-deconvolution"
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

{
    for task in $TASKS; do echo "glm-5.4 single $task $N"; done
    for task in $TASKS; do echo "glm-5.4 iterative $task $N"; done
} > $QUEUE
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
for task in $TASKS; do
    [ "$task" = ihvp-sequence-v4 ] && continue
    V63_MODEL=glm-5.4 V63_ATTEMPT=$N V63_TASKS=$task scripts/rounds/v63-grade.sh >> var/stores/store/reruns/glm54-apihy-grade.log 2>&1 &
done
V4_ATTEMPT=$N V4_TAGS=glm V4_SETTINGS="single iterative" V4_REPORT=0 scripts/rounds/ihvp-v4-finals.sh \
    >> var/stores/store/reruns/ihvp-v4-finals.log 2>&1 &
say '"event": "attempts_started"'
wait
say '"event": "chain_done"'
