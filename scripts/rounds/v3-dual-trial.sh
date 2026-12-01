#!/usr/bin/env bash
# blackbox-cubature v3 theory + experiment trial (tasks/blackbox-cubature/analysis/DUAL_PLAN.md, M4): one iterative
# attempt with a 6-hour limit in the v6.3 harness. --development-seconds marks the submission as a validation run, so
# it never enters the leaderboard. Grading is separate: a private suite against the locally measured reference suite
# (scripts/grade/cubature-suite-score.py --task blackbox-cubature-v3).
# Usage: [TASK=blackbox-cubature-v3.1] v3-dual-trial.sh [MODEL] [N]
# log: var/stores/store/reruns/v3trial-<tag>-iterative-<n>.log (v3), v31trial-... (v3.1), v32trial-... (v3.2), v33trial-...
set -uo pipefail
cd "$(dirname "$0")/../.."
MODEL=${1:-gpt-6.2-sol}
N=${2:-1}
case $MODEL in gpt-6.2-sol) TAG=sol62;; gpt-6.1-sol) TAG=sol;; claude-opus-5-5) TAG=opus;; deepseek-flash) TAG=dsflash;;
  qwen3.8-max-0902) TAG=qwen;;
  qwen3.8-max-0902) TAG=qwen;;
  *) echo "unknown model $MODEL" >&2; exit 2;; esac
TASK=${TASK:-blackbox-cubature-v3}
case $TASK in blackbox-cubature-v3) PFX=v3trial;; blackbox-cubature-v3.1) PFX=v31trial;; blackbox-cubature-v3.2) PFX=v32trial;;
  blackbox-cubature-v3.3) PFX=v33trial;; blackbox-cubature-v3.4) PFX=v34trial;; blackbox-cubature-v3.5) PFX=v35trial;;
  blackbox-cubature-v3.6) PFX=v36trial;; blackbox-cubature-v3.7) PFX=v37trial;; blackbox-cubature-v3.8) PFX=v38trial;; blackbox-cubature-v3.9) PFX=v39trial;;
  exponential-v3.1) PFX=exp31trial;; exponential-dual-v2) PFX=expdual2trial;; hss-approximation-v1) PFX=hssv1trial;;
  *) echo "unknown task $TASK" >&2; exit 2;; esac
LOG=var/stores/store/reruns/$PFX-$TAG-iterative-$N.log
[ -e "$LOG" ] && { echo "$LOG exists" >&2; exit 1; }
FRONTIERAM_RUNTIME=$PWD/.runtime-recal ./bench --store var/stores/store-v63 develop --task "$TASK" \
    --model "$MODEL" --protocol v6.3 --setting iterative --development-seconds 21600 --no-grade \
    --key-file /root/.frontieram/aihub.key > "$LOG" 2>&1 < /dev/null
