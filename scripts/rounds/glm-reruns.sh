#!/usr/bin/env bash
# GLM-5.4 reruns (2026-12-01): the attempts whose requests met upstream rate limits or gateway errors that the relay did
# not retry before arena/atr_relay.py was fixed (2fc0c15f) run again as attempt 2, same harness (Codex over Responses);
# the affected attempts are kept as *-1.ratelimit. Single cells first, at most MAX at a time; one grade loop per task
# (it covers both settings), ihvp by its private-final script. Log: var/stores/store/reruns/glm-reruns.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/glm-reruns.log
QUEUE=var/stores/store/reruns/glm-reruns-queue.txt
MAX=${MAX:-3}
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

{
    for task in ihvp-sequence-v4 galaxy-gravity-v4 conic continuum-estimation fluorescence-deconvolution polarization-demosaicking-v3; do
        echo "glm-5.4 single $task 2"
    done
    echo "glm-5.4 iterative trajectory-covariance-v2 2"
    echo "glm-5.4 iterative polarization-demosaicking-v3 2"
} > $QUEUE
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
for task in $(cut -d' ' -f3 $QUEUE | sort -u); do
    [ "$task" = ihvp-sequence-v4 ] && continue
    V63_MODEL=glm-5.4 V63_ATTEMPT=2 V63_TASKS=$task scripts/rounds/v63-grade.sh >> var/stores/store/reruns/glm-reruns-grade.log 2>&1 &
done
V4_ATTEMPT=2 V4_TAGS=glm V4_SETTINGS=single V4_REPORT=0 scripts/rounds/ihvp-v4-finals.sh >> var/stores/store/reruns/ihvp-v4-finals.log 2>&1 &
say '"event": "attempts_started"'
wait
say '"event": "chain_done"'
