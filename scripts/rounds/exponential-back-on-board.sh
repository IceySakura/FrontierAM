#!/usr/bin/env bash
# exponential returns to the experiment board (user request 2026-12-15: it had been taken off because it was moving to
# the dual board, and the dual board's ten tasks no longer include it). Its v6.3 v3 group already holds 21 of the 22
# board cells; this runs the three that are missing, after which tasks/exponential/meta.json's "board": false is
# flipped (doing it earlier would drop MiniMax M4 and GLM-5.4 out of the rankings, which need a score on every task):
#   MiniMax M4   single and iterative, attempt 1   (never ran this task)
#   GLM-5.4      iterative, attempt 3              (attempt 1 unmeasured on rate limits, attempt 3 of 12-02 was
#                                                   interrupted after develop_started; its log is kept as
#                                                   *.interrupted.log and the attempt number stays 3)
# GLM-5.4 goes through the user's apihy channel, which arena/native.py routes for that model alone.
# Log: var/stores/store/reruns/exponential-back.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/exponential-back.log
QUEUE=var/stores/store/reruns/exponential-back-queue.txt
MAX=${MAX:-3}
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

{
    echo "minimax-m4 single exponential-v3 1"
    echo "minimax-m4 iterative exponential-v3 1"
    echo "glm-5.4 iterative exponential-v3 3"
} > $QUEUE
say '"event": "attempts_started", "cells": 3'
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
V63_MODEL=minimax-m4 V63_ATTEMPT=1 V63_TASKS=exponential-v3 scripts/rounds/v63-grade.sh \
    >> var/stores/store/reruns/exponential-back-grade.log 2>&1 &
V63_MODEL=glm-5.4 V63_ATTEMPT=3 V63_TASKS=exponential-v3 scripts/rounds/v63-grade.sh \
    >> var/stores/store/reruns/exponential-back-grade.log 2>&1 &
wait
say '"event": "chain_done"'
