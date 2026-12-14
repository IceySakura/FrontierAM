#!/usr/bin/env bash
# The four iterative cells still missing from the three repaired versions (blackbox-cubature v4, continuum-estimation
# v2, fluorescence-deconvolution v2). All four ended 12-04 as unmeasured / harness_exited on upstream channel errors
# (qwen 5 of 33 responses 502, glm a 403, both then aborted by the harness with a synthetic stop_sequence), so by
# results/OPEN_ITEMS.md they are reruns, never 0. Their 12-04 logs are kept as *.harnessexit.log and the attempt number
# stays 1, as for the glm ratelimit reruns.
# With these four, the three repaired versions cover every board model in both settings, which is the condition
# v63-publish.py CANDIDATE states for them to replace the current board versions ("全部模型重跑完成前单列").
# Log: var/stores/store/reruns/new-versions-missing-iteratives.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/new-versions-missing-iteratives.log
QUEUE=var/stores/store/reruns/new-versions-missing-iteratives-queue.txt
MAX=${MAX:-4}
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

for pair in "glm:blackbox-cubature-v4" "intern:blackbox-cubature-v4" \
            "qwen:fluorescence-deconvolution-v2" "intern:fluorescence-deconvolution-v2"; do
    tag=${pair%%:*}; task=${pair#*:}
    base=var/stores/store/reruns/v63-$tag-iterative-$task-1
    [ -e "$base.log" ] && [ ! -e "$base.harnessexit.log" ] && { mv "$base.log" "$base.harnessexit.log"
        [ -e "$base.log.claim" ] && mv "$base.log.claim" "$base.harnessexit.log.claim"; }
done

cat > $QUEUE <<'EOF'
glm-5.4 iterative blackbox-cubature-v4 1
qwen3.8-max-0902 iterative fluorescence-deconvolution-v2 1
intern-s2 iterative blackbox-cubature-v4 1
intern-s2 iterative fluorescence-deconvolution-v2 1
EOF
say '"event": "queued"'
scripts/rounds/v63-lane.sh $QUEUE "$MAX" >> $LOG 2>&1 &
sleep 30
for spec in "glm-5.4:blackbox-cubature-v4" "qwen3.8-max-0902:fluorescence-deconvolution-v2" \
            "intern-s2:blackbox-cubature-v4" "intern-s2:fluorescence-deconvolution-v2"; do
    V63_MODEL=${spec%%:*} V63_ATTEMPT=1 V63_TASKS=${spec#*:} scripts/rounds/v63-grade.sh \
        >> var/stores/store/reruns/new-versions-missing-grade.log 2>&1 &
done
say '"event": "attempts_started"'
wait
say '"event": "chain_done"'
