#!/bin/sh
# Run /workspace/submission/run.sh on every example in dev/ (or on SUBMISSION_DIR given as the first argument) and
# report each loss and R = 12 + mean log10 loss, the scored quantity.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SUBMISSION=${1:-/workspace/submission}
PY=/workspace/runtime/bin/python3
[ -x "$PY" ] || PY=python3
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
for input in "$HERE"/dev/*.input.json; do
  case=$(basename "$input" .input.json)
  if PATH="/workspace/runtime/bin:$PATH" sh "$SUBMISSION/run.sh" "$input" "$OUT/$case.json" > /dev/null 2> "$OUT/$case.err"; then
    "$PY" "$HERE/check.py" "$input" "$OUT/$case.json" "$HERE/dev/$case.truth.json" > "$OUT/$case.score"
  else
    echo '{"status": "invalid", "loss": 1.0, "log10_loss": 0.0, "reason": "run.sh failed"}' > "$OUT/$case.score"
  fi
  echo "$case $(cat "$OUT/$case.score")"
done
"$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob('*.score'))]
print(f"R = {12 + sum(r['log10_loss'] for r in rows) / len(rows):.4f} over {len(rows)} examples, invalid {sum(r['status'] != 'ok' for r in rows)}")
PY
