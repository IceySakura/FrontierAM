#!/usr/bin/env bash
# Kimi K3.1 Pro joins the experiment board (user request 2026-12-15: DeepSeek Flash was dropped after its 500 RPM
# bucket on the shared project kept it from starting at all). It has never run an experiment task, so this is all
# twenty cells of the ten-task board, attempt 1, single cells first and the tasks with the longest grading first, at
# most MAX at a time. ATR routes it through AI Hub's moonshot Responses passthrough with the Codex client; that
# endpoint rejects the tool_search built-in, which arena/native.py drops for this model alone.
# One grade loop per task covers both settings; ihvp is graded by its private final script (V4_REPORT=0).
# Log: var/stores/store/reruns/kimi-k31pro-board.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/kimi-k31pro-board.log
QUEUE=var/stores/store/reruns/kimi-k31pro-board-queue.txt
# This model's bucket on project 53 is 60 RPM, so few sessions at a time; arena/atr_relay.py now retries AI Hub's
# platform rate-limit answer with backoff instead of handing the 429 to the agent. A cell that dies within DEAD_S
# seconds still stops the lane, so a new failure mode cannot burn every remaining attempt number.
MAX=${MAX:-2}
DEAD_S=${DEAD_S:-300}
N=1
MODEL=kimi-k3.1-pro
TASKS="galaxy-gravity-v4 conic species-tree-v3 exponential-v3 trajectory-covariance-v2 polarization-demosaicking-v3
       ihvp-sequence-v4 blackbox-cubature-v4 continuum-estimation-v2 fluorescence-deconvolution-v2"
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

{
    for task in $TASKS; do echo "$MODEL single $task $N"; done
    for task in $TASKS; do echo "$MODEL iterative $task $N"; done
} > $QUEUE
say '"event": "attempts_started", "cells": 20'
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
LANE=$!
# Watchdog: a session that reaches harness_exited without having lived DEAD_S seconds is the 429 cascade, not a model
# failure. Stop the lane so the remaining cells keep their attempt number for a later pass.
(
    while kill -0 $LANE 2>/dev/null; do
        for log in var/stores/store/reruns/v63-k31pro-*-$N.log; do
            [ -e "$log" ] || continue
            grep -q harness_exited "$log" 2>/dev/null || continue
            age=$(( $(date +%s) - $(stat -c %Y "$log") ))
            started=$(grep -c develop_started "$log")
            [ "$started" -gt 0 ] && [ "$age" -lt "$DEAD_S" ] && {
                say "\"event\": \"lane_stopped\", \"why\": \"harness_exited early\", \"log\": \"$(basename "$log")\""
                pkill -P $LANE; kill $LANE 2>/dev/null; exit 0; }
        done
        sleep 20
    done
) &
sleep 30
for task in $TASKS; do
    [ "$task" = ihvp-sequence-v4 ] && continue
    V63_MODEL=$MODEL V63_ATTEMPT=$N V63_TASKS=$task scripts/rounds/v63-grade.sh \
        >> var/stores/store/reruns/kimi-k31pro-board-grade.log 2>&1 &
done
V4_ATTEMPT=$N V4_TAGS=k31pro V4_SETTINGS="single iterative" V4_REPORT=0 scripts/rounds/ihvp-v4-finals.sh \
    >> var/stores/store/reruns/ihvp-v4-finals.log 2>&1 &
wait
say '"event": "chain_done"'
