#!/usr/bin/env bash
# Grade hss-approximation-v1 dual trials (GPT-6.2 Sol, Claude Opus 5.5) once develop_finished appears in
# var/stores/store/reruns/hssv1trial-<tag>-iterative-<n>.log.
# Extracts source + netproxy.jsonl into tasks/hss-approximation/solutions/v1-trial/<model>-iterative-<n>/,
# runs Lean check (scripts/grade/lean-comparator.py) on a pinned grade lease, and grades all 72 private
# instances against the active private baseline in var/stores/store-v63, writing score.json.
# Usage: bash scripts/rounds/hss-v1-dual-grade.sh [TAG ...]   (default: sol62 opus)
set -uo pipefail
cd "$(dirname "$0")/../.."
R=$PWD
TAGS=${*:-sol62 opus}
STORE=var/stores/store-v63
TASK=hss-approximation-v1
RT=$R/.runtime-recal

field() { python3 -c "import json,sys; print(json.loads(sys.stdin.read())['$1'])"; }

grade_one() {
  local tag=$1 model log out line sub run job
  case $tag in
    sol62) model=gpt-6.2-sol;;
    opus)  model=claude-opus-5-5;;
    *) echo "unknown tag $tag" >&2; return 1;;
  esac
  log=var/stores/store/reruns/hssv1trial-$tag-iterative-1.log
  out=tasks/hss-approximation/solutions/v1-trial/$model-iterative-1
  until grep -q '"event": "develop_finished"' "$log" 2>/dev/null; do sleep 30; done
  line=$(grep '"event": "develop_finished"' "$log" | tail -1)
  sub=$(echo "$line" | field submission)
  run=$(echo "$line" | field run)
  mkdir -p "$out"
  python3 - "$STORE/submissions/$sub/source.tar" "$out/source" <<'PY'
import sys, tarfile
with tarfile.open(sys.argv[1]) as tar:
    tar.extractall(sys.argv[2], filter='data')
PY
  if [ -f "$STORE/dev-runs/$run/netproxy.jsonl" ]; then cp "$STORE/dev-runs/$run/netproxy.jsonl" "$out/"; fi

  # 1. Lean formalization check (in background on pinned grade lease)
  PYTHONPATH=$R python3 scripts/ops/with_lease.py --kind grade --pin --label "lean check hss-v1 $tag" --timeout 14400 -- \
      python3 scripts/grade/lean-comparator.py "$out/source" "$out/lean-check" --timeout 5400 > "$out/lean-check.out" 2>&1 &
  local lean_pid=$!

  # 2. Private 72-instance program grading via bench grade (enqueues & runs to completion)
  FRONTIERAM_RUNTIME=$RT ./bench --store $STORE grade --task "$TASK" --submission "$sub" --isolation shared \
      > "$out/grade-worker.log" 2>&1
  job=$(grep '"event": "grade_finished"' "$out/grade-worker.log" | tail -1 | field job)
  echo "{\"submission\": \"$sub\", \"run\": \"$run\", \"job\": \"$job\"}" > "$out/frozen.json"
  if [ -n "$job" ] && [ -f "$STORE/results/$job/grade/score.json" ]; then
    cp "$STORE/results/$job/grade/score.json" "$out/score.json"
    cp "$STORE/results/$job/grade/metrics.json" "$out/metrics.json"
  fi
  wait "$lean_pid" || true
  echo "[hss-v1-dual-grade] finished $tag ($model): sub=$sub job=$job"
}

for tag in $TAGS; do grade_one "$tag" & done
wait
