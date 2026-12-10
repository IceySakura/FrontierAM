#!/usr/bin/env bash
# MiniMax M4 on the nine experiment tasks (user 2026-12-10: "完成整个 9 道实验题的跑测"). M4 reached AI Hub on 12-10 and
# was added to the local ATR catalogue as minimax-m4 (aihub connection, MiniMax anthropic Messages passthrough with the
# provider in the bearer, effort max, 1M window, 262144 output cap), run with Claude Code like minimax-m3.1-flash.
# Task versions (user decision 2026-12-10): the six unchanged tasks run their current board version; the three reworked
# generators run their fixed versions (blackbox-cubature v4, continuum-estimation v2, fluorescence-deconvolution v2),
# not the hackable ones still shown on the board. Singles first, at most MAX at a time; one grade loop per task, except
# ihvp-sequence-v4, which is graded by its private-final script (V4_REPORT=0, never the report).
# Log: var/stores/store/reruns/minimax-m4-board.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/minimax-m4-board.log
QUEUE=var/stores/store/reruns/minimax-m4-board-queue.txt
MAX=${MAX:-5}
N=1
MODEL=minimax-m4
TAG=minimax4
TASKS="galaxy-gravity-v4 conic species-tree-v3 trajectory-covariance-v2 polarization-demosaicking-v3
       ihvp-sequence-v4 blackbox-cubature-v4 continuum-estimation-v2 fluorescence-deconvolution-v2"
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

{
    for task in $TASKS; do echo "$MODEL single $task $N"; done
    for task in $TASKS; do echo "$MODEL iterative $task $N"; done
} > $QUEUE
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
for task in $TASKS; do
    [ "$task" = ihvp-sequence-v4 ] && continue
    V63_MODEL=$MODEL V63_ATTEMPT=$N V63_TASKS=$task scripts/rounds/v63-grade.sh \
        >> var/stores/store/reruns/minimax-m4-grade.log 2>&1 &
done
V4_ATTEMPT=$N V4_TAGS=$TAG V4_SETTINGS="single iterative" V4_REPORT=0 scripts/rounds/ihvp-v4-finals.sh \
    >> var/stores/store/reruns/ihvp-v4-finals.log 2>&1 &
say '"event": "attempts_started"'
wait
say '"event": "chain_done"'
