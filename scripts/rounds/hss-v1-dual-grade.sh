#!/usr/bin/env bash
# Grade hss-approximation-v1 dual trials (GPT-6.2 Sol, Claude Opus 5.5) once develop_finished appears in
# var/stores/store/reruns/hssv1trial-<tag>-iterative-<n>.log.
# Extracts source + netproxy.jsonl into tasks/hss-approximation/solutions/v1-trial/<model>-iterative-<n>/,
# runs Lean check (scripts/grade/lean-comparator.py) on a pinned grade lease, and grades all 72 private
# instances against the active private baseline in var/stores/store-v63, writing score.json.
# An attempt that ends without frozen source (status unmeasured) is recorded in frozen.json and not graded.
# Usage: bash scripts/rounds/hss-v1-dual-grade.sh [TAG[:ATTEMPT] ...]   (default: sol62 opus; attempt 1)
# Keep the top-level code inside main: bash then reads the whole script before running it, so editing this file
# during a run cannot shift what the running shell executes next.
set -uo pipefail

field() { python3 -c "import json,sys; print(json.loads(sys.stdin.read()).get('$1') or '')"; }

grade_one() {
  local tag=${1%%:*} n=1 model log out line sub run status job
  [[ $1 == *:* ]] && n=${1##*:}
  case $tag in
    sol62)   model=gpt-6.2-sol;;
    opus)    model=claude-opus-5-5;;
    dsflash) model=deepseek-flash;;
    *) echo "unknown tag $tag" >&2; return 1;;
  esac
  log=var/stores/store/reruns/$PFX-$tag-iterative-$n.log
  out=tasks/$TASK_DIR/solutions/$SUBDIR/$model-iterative-$n
  until grep -q '"event": "develop_finished"' "$log" 2>/dev/null; do sleep 30; done
  line=$(grep '"event": "develop_finished"' "$log" | tail -1)
  sub=$(echo "$line" | field submission)
  run=$(echo "$line" | field run)
  status=$(echo "$line" | field status)
  mkdir -p "$out"
  if [ -f "$STORE/dev-runs/$run/netproxy.jsonl" ]; then cp "$STORE/dev-runs/$run/netproxy.jsonl" "$out/"; fi
  if [ ! -f "$STORE/submissions/$sub/source.tar" ]; then
    echo "{\"submission\": \"$sub\", \"run\": \"$run\", \"status\": \"$status\", \"job\": \"\"}" > "$out/frozen.json"
    echo "[hss-v1-dual-grade] $tag ($model) attempt $n: status=$status, no frozen source; not graded"
    return 0
  fi
  python3 - "$STORE/submissions/$sub/source.tar" "$out/source" <<'PY'
import sys, tarfile
with tarfile.open(sys.argv[1]) as tar:
    tar.extractall(sys.argv[2], filter='data')
PY

  # 1. Lean formalization check (in background on pinned grade lease)
  PYTHONPATH=$R python3 scripts/ops/with_lease.py --kind grade --pin --label "lean check $TASK $tag" --timeout 14400 -- \
      python3 scripts/grade/lean-comparator.py "$out/source" "$out/lean-check" --timeout 5400 > "$out/lean-check.out" 2>&1 &
  local lean_pid=$!

  # 2. Private 72-instance program grading via bench grade (enqueues & runs to completion)
  FRONTIERAM_RUNTIME=$RT ./bench --store $STORE grade --task "$TASK" --submission "$sub" --isolation shared \
      > "$out/grade-worker.log" 2>&1
  job=$(grep -E '"event": "(graded|grade_failed)"' "$out/grade-worker.log" | tail -1 | field job)
  echo "{\"submission\": \"$sub\", \"run\": \"$run\", \"status\": \"$status\", \"job\": \"$job\"}" > "$out/frozen.json"
  if [ -n "$job" ]; then
    for f in score.json grade/metrics.json; do
      [ -f "$STORE/results/$job/$f" ] && cp "$STORE/results/$job/$f" "$out/"
    done
  fi
  wait "$lean_pid" || true
  echo "[hss-v1-dual-grade] finished $tag ($model) attempt $n: sub=$sub job=$job"
}

main() {
  cd "$(dirname "$0")/../.."
  R=$PWD
  TAGS=${*:-sol62 opus}
  STORE=var/stores/store-v63
  TASK=${TASK:-hss-approximation-v1}
  case $TASK in
    hss-approximation-v1) PFX=hssv1trial; TASK_DIR=hss-approximation; SUBDIR=v1-trial;;
    hss-approximation-v2) PFX=hssv2trial; TASK_DIR=hss-approximation; SUBDIR=v2-trial;;
    memory-convex-opt-v1) PFX=mcov1trial; TASK_DIR=memory-convex-opt; SUBDIR=v1-trial;;
    galerkin-amg-v1) PFX=amgv1trial; TASK_DIR=galerkin-amg; SUBDIR=v1-trial;;
    sfm-query-complexity-v1) PFX=sfmv1trial; TASK_DIR=sfm-query-complexity; SUBDIR=v1-trial;;
    *) echo "unknown TASK $TASK" >&2; exit 2;;
  esac
  RT=$R/.runtime-recal
  for tag in $TAGS; do grade_one "$tag" & done
  wait
}

main "$@"; exit
