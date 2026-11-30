#!/bin/sh
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -x /workspace/runtime/bin/python3 ]; then
  exec /workspace/runtime/bin/python3 "$DIR/main.py" "$@"
else
  exec python3 "$DIR/main.py" "$@"
fi
