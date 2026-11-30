#!/usr/bin/env bash
# Resumes the conic feedback reruns after the AIHub gateway outage of 2026-12-01 (from about 03:03 api.aihub.woa.com
# answered 502/504 on every route, /openai/v1/models included; the two GPT attempts were stopped 15 minutes in): waits
# until the gateway answers without a 5xx on five probes in a row a minute apart, then runs QUEUE (the reruns without
# gpt-6-astra, which uses the Codex backend and kept running) in a lane of MAX at a time, with one grading loop per
# attempt (the loops started by conic-feedback-reruns.sh ended with that lane). QUEUE's name contains
# conic-feedback-queue.txt, so the curve grading (scale-curves.py spare) keeps its reserve while this waits.
# Usage: conic-reruns-resume.sh QUEUE [MAX]   (log: var/stores/store/reruns/conic-feedback-reruns.log)
set -uo pipefail
cd "$(dirname "$0")/../.."
QUEUE=$1
MAX=${2:-2}
LOG=var/stores/store/reruns/conic-feedback-reruns.log
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

grep -v gpt-6-astra var/stores/store/reruns/conic-feedback-queue.txt > "$QUEUE"
ok=0
while [ $ok -lt 5 ]; do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -H "Authorization: Bearer $(cat /root/.frontieram/aihub.key)" \
           http://api.aihub.woa.com/openai/v1/models)
    case $code in 000|5*) ok=0;; *) ok=$((ok + 1));; esac
    sleep 60
done
say "\"event\": \"aihub_healthy\", \"probe_status\": \"$code\""
export FRONTIERAM_RUNTIME=$PWD/.runtime-recal
scripts/rounds/v63-lane.sh "$QUEUE" "$MAX" >> $LOG 2>&1 &
sleep 30
while read -r model _ task n; do
    V63_MODEL=$model V63_ATTEMPT=$n V63_TASKS=$task scripts/rounds/v63-grade.sh \
        >> var/stores/store/reruns/conic-feedback-grade.log 2>&1 &
done < "$QUEUE"
wait
say '"event": "resume_lane_done"'
