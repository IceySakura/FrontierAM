#!/bin/sh
#
# Driver for the continuum-estimation program.
#
# Usage:
#   sh run.sh [INPUT.json] [OUTPUT.json]   # defaults documented in README.md
#
# /workspace/runtime/bin is first on PATH so the graded environment uses the
# interpreter the task specifies. No CPU count is hard-coded: the container is
# already pinned by the grader, and the program uses a single thread.

set -eu

export PATH="/workspace/runtime/bin:${PATH}"

INPUT="${1:-/workspace/inputs/input.json}"
OUTPUT="${2:-/workspace/result/output.json}"

exec python3 /workspace/submission/estimate.py "$INPUT" "$OUTPUT"
