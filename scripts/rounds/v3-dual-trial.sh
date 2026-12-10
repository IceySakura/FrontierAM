#!/usr/bin/env bash
# Dual (experiment + theory) iterative run in the v6.3 harness: defaults to the standard v6.3 4-hour iterative limit
# (aligned with pure-experiment iterative, user decision 2026-12-02; pass DEV_SECONDS=21600 to override, which marks
# the submission as a validation run).
# Usage: [TASK=hss-approximation-v1] [DEV_SECONDS=] v3-dual-trial.sh [MODEL] [N]
# log: var/stores/store/reruns/<pfx>-<tag>-iterative-<n>.log
# Keep the body inside main: bash then reads the whole script before running it, so editing this file during a run
# cannot shift what the running shell executes next.
set -uo pipefail

main() {
  cd "$(dirname "$0")/../.."
  MODEL=${1:-gpt-6.2-sol}
  N=${2:-1}
  case $MODEL in gpt-6.2-sol) TAG=sol62;; gpt-6.1-sol) TAG=sol;; claude-opus-5-5) TAG=opus;; deepseek-flash) TAG=dsflash;;
    qwen3.8-max-0902) TAG=qwen;;
    *) echo "unknown model $MODEL" >&2; exit 2;; esac
  TASK=${TASK:-blackbox-cubature-v3}
  case $TASK in blackbox-cubature-v3) PFX=v3trial;; blackbox-cubature-v3.1) PFX=v31trial;; blackbox-cubature-v3.2) PFX=v32trial;;
    blackbox-cubature-v3.3) PFX=v33trial;; blackbox-cubature-v3.4) PFX=v34trial;; blackbox-cubature-v3.5) PFX=v35trial;;
    blackbox-cubature-v3.6) PFX=v36trial;; blackbox-cubature-v3.7) PFX=v37trial;; blackbox-cubature-v3.8) PFX=v38trial;; blackbox-cubature-v3.9) PFX=v39trial;;
    exponential-v3.1) PFX=exp31trial;; exponential-dual-v2) PFX=expdual2trial;;
    hss-approximation-v1) PFX=hssv1trial;; hss-approximation-v2) PFX=hssv2trial;; hss-approximation-v3) PFX=hssv3trial;; hss-approximation-v4) PFX=hssv4trial;; hss-approximation-v5) PFX=hssv5trial;; hss-approximation-v6) PFX=hssv6trial;;
    memory-convex-opt-v1) PFX=mcov1trial;; memory-convex-opt-v2) PFX=mcov2trial;; memory-convex-opt-v3) PFX=mcov3trial;; memory-convex-opt-v4) PFX=mcov4trial;; galerkin-amg-v1) PFX=amgv1trial;; galerkin-amg-v2) PFX=amgv2trial;; galerkin-amg-v3) PFX=amgv3trial;; galerkin-amg-v4) PFX=amgv4trial;; sfm-query-complexity-v1) PFX=sfmv1trial;; sfm-query-complexity-v2) PFX=sfmv2trial;; sfm-query-complexity-v3) PFX=sfmv3trial;; sfm-query-complexity-v4) PFX=sfmv4trial;; sfm-query-complexity-v5) PFX=sfmv5trial;;
    sfm-query-complexity-v6) PFX=sfmv6trial;;
    *) echo "unknown task $TASK" >&2; exit 2;; esac
  LOG=var/stores/store/reruns/$PFX-$TAG-iterative-$N.log
  [ -e "$LOG" ] && { echo "$LOG exists" >&2; exit 1; }
  KEY_FILE=${FRONTIERAM_AIHUB_KEY_FILE:-/root/.frontieram/aihub.key}
  EXTRA=()
  [ -n "${DEV_SECONDS:-}" ] && EXTRA+=(--development-seconds "$DEV_SECONDS")
  FRONTIERAM_RUNTIME=$PWD/.runtime-recal ./bench --store var/stores/store-v63 develop --task "$TASK" \
      --model "$MODEL" --protocol v6.3 --setting iterative "${EXTRA[@]}" --no-grade \
      --key-file "$KEY_FILE" > "$LOG" 2>&1 < /dev/null
}

main "$@"; exit
