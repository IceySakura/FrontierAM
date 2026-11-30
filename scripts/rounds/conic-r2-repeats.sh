#!/usr/bin/env bash
# conic r2 (references/r2/SELECTION.md): after the 12-config grid, the winner (most solved, then fewer timeouts, then the
# current reference) and the current reference are each measured twice more; the verdict on "solved in all three
# runs" is taken from the three runs. Log: var/stores/store/reruns/conic-r2-sweep.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/conic-r2-sweep.log
until grep -q "grid done" $LOG 2>/dev/null; do sleep 300; done
WIN=$(python3 - <<'PY'
import json, glob
rows = [json.load(open(p)) for p in glob.glob('var/stores/store-public-conic/r2-tuning/*-rep1.json')]
current = 'tol1e-9-auto-it200'
rows.sort(key=lambda r: (-r['total']['passed'], r['total']['timeout'], r['label'] != current))
print(rows[0]['label'])
PY
)
echo "{\"time\": \"$(date +%FT%T)\", \"event\": \"grid_winner\", \"label\": \"$WIN\"}" >> $LOG
[ "$WIN" = tol1e-9-auto-it200 ] && { echo '{"event": "no_improvement"}' >> $LOG; exit 0; }
for label in "$WIN" tol1e-9-auto-it200; do
    PYTHONPATH=$PWD nexus/.venv/bin/python scripts/analyze/conic-r2-sweep.py repeat "$label" >> $LOG 2>&1 &
done
wait
echo "{\"time\": \"$(date +%FT%T)\", \"event\": \"repeats_done\"}" >> $LOG
