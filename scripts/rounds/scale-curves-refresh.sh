#!/usr/bin/env bash
# Keeps the test-time scale curves on the README board, the dashboard and every task page current (user request
# 2026-12-01). Every INTERVAL seconds: register the test snapshots of the board's iterative cells (a rerun that replaces
# a cell brings new ones; the dual tasks' cells for their experiment part only, user 2026-12-02) and queue their
# grading, keep the graders running (spare memory only; polarization waits for
# idle development slots), put a task's held intermediate checkpoints back in the queue once its first and last
# snapshots are graded, then collect the scores and redraw the curves. Local by default: no staging, pushes or
# deferred GitHub syncs. Remote publication requires explicit FRONTIERAM_LOCAL_ONLY=0.
# Usage: scale-curves-refresh.sh [INTERVAL]   (log: var/raw/scale-curves/refresh.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
INTERVAL=${1:-1800}
LOG=var/raw/scale-curves/refresh.log
P=nexus/.venv/bin/python
SC=scripts/analyze/scale-curves.py
RECAL=$PWD/.runtime-recal
CONIC=$PWD/.runtime-conic-v3
# grading order: species and exponential first (user 12-01), galaxy (the costliest) last among the board tasks, then the
# program tasks of the dual tasks' snapshots (experiment part only, user 12-02)
SPARE="species-tree-v3 exponential-v3 continuum-estimation-v2 fluorescence-deconvolution-v2 blackbox-cubature-v4 trajectory-covariance-v2 galaxy-gravity-v4 exponential-v3.1 exponential-dual-v2 hss-approximation-v1"
PAUSE_CONIC=var/raw/scale-curves/pause-conic   # while present, the conic snapshots wait (memory for the tasks above)
export PYTHONPATH=$PWD
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }
pending() { ls var/stores/store-curves/jobs/pending/ 2>/dev/null | xargs -r -I{} grep -l "\"task\": \"$1\"" var/stores/store-curves/jobs/pending/{} | head -1; }

while :; do
    say '"event": "refresh"'
    FRONTIERAM_RUNTIME=$RECAL $P $SC inventory >> $LOG 2>&1
    FRONTIERAM_RUNTIME=$RECAL $P $SC register $SPARE ihvp-sequence-v4 polarization-demosaicking-v3 >> $LOG 2>&1
    FRONTIERAM_RUNTIME=$CONIC $P $SC register conic >> $LOG 2>&1
    FRONTIERAM_RUNTIME=$RECAL $P $SC grade --queue-only $SPARE conic polarization-demosaicking-v3 >> $LOG 2>&1
    FRONTIERAM_RUNTIME=$RECAL $P $SC grade ihvp-sequence-v4 --workers 1 >> $LOG 2>&1
    FRONTIERAM_RUNTIME=$RECAL $P $SC release >> $LOG 2>&1
    if ! pgrep -f "$SC spare species-tree-v3" > /dev/null; then
        FRONTIERAM_RUNTIME=$RECAL setsid nohup $P $SC spare $SPARE --workers 6 >> var/raw/scale-curves/spare.log 2>&1 < /dev/null &
    fi
    if [ ! -e $PAUSE_CONIC ] && [ -n "$(pending conic)" ] && ! pgrep -f "$SC spare conic" > /dev/null; then
        FRONTIERAM_RUNTIME=$CONIC setsid nohup $P $SC spare conic --workers 2 >> var/raw/scale-curves/spare-conic.log 2>&1 < /dev/null &
    fi
    if [ -n "$(pending polarization-demosaicking-v3)" ] && ! pgrep -f "store-curves grade-worker --task polarization" > /dev/null; then
        FRONTIERAM_RUNTIME=$RECAL setsid nohup ./bench --store var/stores/store-curves grade-worker --task polarization-demosaicking-v3 \
            --workers 1 --drain >> var/raw/scale-curves/grade-polarization.log 2>&1 < /dev/null &
    fi
    FRONTIERAM_RUNTIME=$RECAL $P $SC collect >> $LOG 2>&1
    # The build and any explicit publication share a lock so no publish meets half-written assets.
    (
        flock 9
        $P $SC curves >> $LOG 2>&1 && $P $SC export >> $LOG 2>&1 || exit 1
        [[ ${FRONTIERAM_LOCAL_ONLY:-1} == 0 ]] || exit 0
        git add -- dashboard/scale.json dashboard/assets/scale
        git diff --cached --quiet -- dashboard/scale.json dashboard/assets/scale \
            || git commit -q -m "test-time scale: curves refreshed" -- dashboard/scale.json dashboard/assets/scale
    ) 9> var/stores/store/reruns/publish.lock && if [[ ${FRONTIERAM_LOCAL_ONLY:-1} == 0 ]]; then
        scripts/rounds/publish-now.sh "test-time scale curves" >> $LOG 2>&1
    fi
    sleep "$INTERVAL"
done
