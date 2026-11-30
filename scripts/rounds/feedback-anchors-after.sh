#!/usr/bin/env bash
# Replace a task's public feedback anchors (store-public-v63) with its new reference once a running iterative attempt has
# finished developing, so no attempt sees its feedback scale change mid-run. The old anchors are kept as
# TASK.SUFFIX.json. Usage: feedback-anchors-after.sh TASK ATTEMPT_LOG SUFFIX
set -uo pipefail
cd "$(dirname "$0")/../.."
task=$1 log=$2 suffix=$3
until grep -q '"event": "develop_finished"' "$log" 2>/dev/null; do sleep 120; done
dir=var/stores/store-public-v63/public-baselines
[ -e "$dir/$task.$suffix.json" ] || cp "$dir/$task.json" "$dir/$task.$suffix.json"
FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONPATH=$PWD ./bench public-baseline-v63 --task "$task" --replace \
    >> var/stores/store/reruns/feedback-anchors.log 2>&1
echo "{\"time\": \"$(date +%FT%T)\", \"event\": \"feedback_anchors_replaced\", \"task\": \"$task\", \"exit\": $?}" >> var/stores/store/reruns/feedback-anchors.log
