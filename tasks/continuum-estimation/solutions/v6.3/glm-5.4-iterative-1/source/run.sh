#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PY=python3
if ! $PY -c 'import numpy' >/dev/null 2>&1; then
  PY=/workspace/runtime/bin/python3
fi
exec $PY "$HERE/solver.py" "$@"
