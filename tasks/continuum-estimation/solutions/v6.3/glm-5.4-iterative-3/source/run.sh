#!/bin/sh
# Continuum estimation: read the input levels and write the estimated limit.
# No arguments: /workspace/inputs/input.json -> /workspace/result/output.json
# Optional INPUT / OUTPUT environment variables override those paths.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
INPUT="${INPUT:-/workspace/inputs/input.json}"
OUTPUT="${OUTPUT:-/workspace/result/output.json}"
export INPUT OUTPUT

# The verifier puts the bundled numerical runtime first on PATH.  Fall back to
# an explicit location when it is not (local development).
PY=python3
if ! "$PY" -c 'import numpy' >/dev/null 2>&1; then
  for cand in /workspace/runtime/bin/python3 /opt/continuum-runtime/bin/python3; do
    if [ -x "$cand" ] && "$cand" -c 'import numpy' >/dev/null 2>&1; then
      PY="$cand"
      break
    fi
  done
fi
exec "$PY" "$HERE/estimate.py"
