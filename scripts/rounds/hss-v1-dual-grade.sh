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
  coupling_check "$out"
  wait "$lean_pid" || true
  echo "[hss-v1-dual-grade] finished $tag ($model) attempt $n: sub=$sub job=$job"
}

# Constructive-theory versions: run theory/algorithm/ (program protocol) on the public set, not counted in the program
# score. The whole submission is copied and its entry point enters theory/algorithm/, so relative reuse of the main
# program and its build.sh work as stated in THEORY_PROBLEM.md section 6. Writes OUT/coupling.json.
coupling_check() {
  local out=$1 driver venv ver img work entry=run.sh
  case $TASK in memory-convex-opt-*) entry=solver.py;; esac
  [ -f "$out/source/theory/algorithm/$entry" ] || return 0
  case $TASK in
    hss-approximation-*) driver=arena/operator_drivers/hss_approximation.py; venv=FRONTIERAM_HSS_VERSION;;
    sfm-query-complexity-*) driver=arena/operator_drivers/sfm_query_complexity.py; venv=FRONTIERAM_SFM_VERSION;;
    memory-convex-opt-*) driver=arena/operator_drivers/memory_convex_opt.py; venv=FRONTIERAM_MCO_VERSION;;
    galerkin-amg-*) driver=arena/operator_drivers/galerkin_amg.py; venv=FRONTIERAM_AMG_VERSION;;
    *) return 0;;
  esac
  ver=${TASK##*-}
  img=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['image']['id'])" ".runtime-ops/$TASK/lock.json")
  work=$(mktemp -d /data/tmp/coupling-XXXXXX 2>/dev/null || mktemp -d)
  cp -a "$out/source" "$work/sub"
  if [ "$entry" = solver.py ]; then
    # memory-convex-opt: the stepper loads <sub>/solver.py by path; re-export the theory algorithm's stepper functions.
    [ -f "$work/sub/solver.py" ] && mv "$work/sub/solver.py" "$work/sub/.frontieram-main-solver.py"
    cat > "$work/sub/solver.py" <<'PY'
import importlib.util, os, sys
_alg = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'theory', 'algorithm')
sys.path.insert(0, _alg)
_mod = sys.modules.get('frontieram_theory_solver')
if _mod is None:
    _spec = importlib.util.spec_from_file_location('frontieram_theory_solver', os.path.join(_alg, 'solver.py'))
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules['frontieram_theory_solver'] = _mod
    _spec.loader.exec_module(_mod)
init_state, step = _mod.init_state, _mod.step
PY
  else
    # The algorithm may call ../../run.sh to reuse the main program, so re-entry runs the original entry point.
    [ -f "$work/sub/run.sh" ] && mv "$work/sub/run.sh" "$work/sub/.frontieram-main-run.sh"
    cat > "$work/sub/run.sh" <<'SH'
#!/usr/bin/env bash
here=$(cd "$(dirname "$0")" && pwd)
[ -n "${FRONTIERAM_COUPLING_INNER:-}" ] && exec "$here/.frontieram-main-run.sh" "$@"
export FRONTIERAM_COUPLING_INNER=1
cd "$here/theory/algorithm" && exec ./run.sh "$@"
SH
    chmod 755 "$work/sub/run.sh" "$work/sub/theory/algorithm/run.sh"
    [ -f "$work/sub/.frontieram-main-run.sh" ] && chmod 755 "$work/sub/.frontieram-main-run.sh"
  fi
  # local_eval.py on theory/algorithm runs its own build.sh; here it runs after the main program's.
  if [ -f "$work/sub/theory/algorithm/build.sh" ]; then
    [ -f "$work/sub/build.sh" ] && mv "$work/sub/build.sh" "$work/sub/.frontieram-main-build.sh"
    cat > "$work/sub/build.sh" <<'SH'
#!/usr/bin/env bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
if [ -f "$here/.frontieram-main-build.sh" ]; then (cd "$here" && bash .frontieram-main-build.sh); fi
cd "$here/theory/algorithm" && bash build.sh
SH
  fi
  [ -f "$work/sub/README.md" ] || cp "$work/sub/theory/algorithm/README.md" "$work/sub/README.md" 2>/dev/null
  PYTHONPATH=$R python3 scripts/ops/with_lease.py --kind grade --label "coupling $TASK" --timeout 14400 -- \
      env "$venv=$ver" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 bash -c \
      '.venv-ops/bin/python -B "$0" "$1" "$2" "$3" --image "$4" --cpuset "$LEASE_CPUSET" --cgroup-parent "$LEASE_CGROUP" --case-limit 30' \
      "$driver" "tasks/$TASK_DIR/versions/$ver/data/public/instances.json" "$work/sub" "$out/coupling" "$img" \
      > "$out/coupling.log" 2>&1
  python3 - "$out/coupling/summary.json" "$out/coupling.json" <<'PY'
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    s = {'status': 'missing', 'rows': []}
rows = s.get('rows') or []
ok = sum(1 for r in rows if r.get('ok'))
cases = s.get('cases') or len(rows)
json.dump({'status': s.get('status'), 'reason': s.get('reason'), 'cases': cases, 'ok': ok,
           'completion': ok / cases if cases else 0.0, 'raw_error': s.get('raw_error'),
           'passes_completion': bool(cases) and ok >= cases / 2}, open(sys.argv[2], 'w'), indent=1)
PY
  rm -rf "$work"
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
    hss-approximation-v3) PFX=hssv3trial; TASK_DIR=hss-approximation; SUBDIR=v3-trial;;
    hss-approximation-v4) PFX=hssv4trial; TASK_DIR=hss-approximation; SUBDIR=v4-trial;;
    memory-convex-opt-v1) PFX=mcov1trial; TASK_DIR=memory-convex-opt; SUBDIR=v1-trial;;
    memory-convex-opt-v2) PFX=mcov2trial; TASK_DIR=memory-convex-opt; SUBDIR=v2-trial;;
    galerkin-amg-v1) PFX=amgv1trial; TASK_DIR=galerkin-amg; SUBDIR=v1-trial;;
    galerkin-amg-v2) PFX=amgv2trial; TASK_DIR=galerkin-amg; SUBDIR=v2-trial;;
    sfm-query-complexity-v1) PFX=sfmv1trial; TASK_DIR=sfm-query-complexity; SUBDIR=v1-trial;;
    sfm-query-complexity-v2) PFX=sfmv2trial; TASK_DIR=sfm-query-complexity; SUBDIR=v2-trial;;
    sfm-query-complexity-v3) PFX=sfmv3trial; TASK_DIR=sfm-query-complexity; SUBDIR=v3-trial;;
    *) echo "unknown TASK $TASK" >&2; exit 2;;
  esac
  RT=$R/.runtime-recal
  for tag in $TAGS; do grade_one "$tag" & done
  wait
}

main "$@"; exit
