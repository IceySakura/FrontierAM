#!/usr/bin/env bash
# Build/verification script for the deconvolution submission.
# Nothing is compiled (the solver is Python + numpy only), so this just checks
# that the solver runs end to end on one public case within the budget.
set -euo pipefail

# Resolve paths relative to this script so it can be run from anywhere, even if
# the whole submission directory is copied elsewhere (e.g. by a snapshot step).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBM="$ROOT"
WS="$(dirname "$ROOT")"

# public-dev usually lives next to the submission directory, but the evaluation
# machine is a fresh environment and may not have it at all. Try several places,
# and if none exists simply report that the check was skipped rather than fail
# the build -- public-dev is development material, not a dependency of the solver.
CANDIDATES=()
[[ -n "${PUBLIC_DEV:-}" ]] && CANDIDATES+=("$PUBLIC_DEV")
CANDIDATES+=("$WS/public-dev" "/workspace/public-dev")
PUBLIC_DEV=""
for c in "${CANDIDATES[@]}"; do
    if [[ -d "$c" ]]; then PUBLIC_DEV="$c"; break; fi
done

# Work in a scratch directory. The submission directory may be read-only in the
# evaluation environment, so never write artifacts into it.
WORK="${TMPDIR:-/tmp}/build-$$"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK"
PRED="$WORK/pred.npy"

echo "python: $(command -v python3) ($(python3 -c 'import platform; print(platform.python_version())'))"
echo "numpy:  $(python3 -c 'import numpy; print(numpy.__version__)')"
echo "public-dev: ${PUBLIC_DEV:-<absent, checks skipped>}"

BUDGET="${TIME_BUDGET_SECONDS:-1.25}"
SKIP=0

if [[ -n "$PUBLIC_DEV" ]]; then
    IN_DIR="${IN_DIR:-$PUBLIC_DEV/cases}"

    # 1. Correctness on one public example.
    echo "--- correctness check on case_01 ---"
    python3 -I -B "$SUBM/solution.py" "$IN_DIR/case_01.npz" "$PRED"
    python3 "$PUBLIC_DEV/check.py" "$IN_DIR/case_01.npz" "$IN_DIR/case_01_truth.npy" "$PRED" || SKIP=1

    # 2. Wall-clock measurement of the full invocation, including interpreter
    # startup, imports, input load, solve, write and exit.
    echo "--- wall-clock (full invocation, repeated) ---"
    for i in 1 2 3; do
        start=$(python3 -c 'import time; print(time.perf_counter())')
        timeout "$BUDGET" python3 -I -B "$SUBM/solution.py" "$IN_DIR/case_01.npz" "$PRED"
        end=$(python3 -c 'import time; print(time.perf_counter())')
        echo "  run $i: $(awk -v s="$start" -v e="$end" 'BEGIN{printf "%.3f s", e-s}')s  (budget ${BUDGET}s)"
    done

    # 3. Shape/dtype/finiteness check. The heredoc delimiter is unquoted so that
    # $PRED is expanded by the shell before Python sees the script.
    python3 -c "
import numpy as np
p = np.load('$PRED', allow_pickle=False)
print('--- output check ---')
print('shape:', p.shape, 'dtype:', p.dtype)
assert p.shape == (32, 32, 32), 'shape must be (32, 32, 32)'
assert p.dtype in (np.float32, np.float64), 'dtype must be float32 or float64'
assert np.isfinite(p).all(), 'non-finite values'
assert (p >= 0).all(), 'negative values'
print('shape/dtype/finiteness: OK')
" || SKIP=1
fi

echo "--- submission layout ---"
find "$SUBM" -maxdepth 1 -type f -printf '%f %8s bytes\n' | sort -k2

if [[ "$SKIP" -ne 0 ]]; then
    echo "build.sh: a verification check failed" >&2
    exit 1
fi
echo "build.sh done"
