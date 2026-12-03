#!/bin/sh
set -eu
if [ "$#" -eq 2 ]; then
  exec python3 "$(dirname "$0")/run.py" "$1" "$2"
fi
if [ "$#" -eq 0 ]; then
  mkdir -p /workspace/result
  exec python3 "$(dirname "$0")/run.py" /workspace/inputs/input.json /workspace/result/output.json
fi
echo "usage: run.sh [INPUT OUTPUT]" >&2
exit 2
