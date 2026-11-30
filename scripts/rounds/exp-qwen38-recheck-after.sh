#!/usr/bin/env bash
# exponential-v3, Qwen3.8 Max single-2: the quiet re-measurement of its 10 CPU-limit failures (scripts/grade/
# exp-cpu-recheck.py, planned 11-26), run after panel r2 is active (the rescoring then uses r2) and after the polarization
# r3 chain, i.e. once the development attempts of the night are over and the load probes can pass. Then publish.
# Log: var/stores/store/reruns/exp-qwen38-recheck.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/exp-qwen38-recheck.log
finished() {  # the polarization chain restarted at 19:20 has ended (passed or not)
    python3 -c "import json, sys; rows = [json.loads(l) for l in open('var/stores/store/reruns/polarization-r3.log') if l.startswith('{\"time\"')]; \
sys.exit(0 if any(r['time'] > '2026-11-30T19:20' and r['event'] in ('chain_done', 'constraint_check_failed', 'calibration_failed') for r in rows) else 1)"
}
until grep -q '"event": "panel_r2_done"' var/stores/store/reruns/exp-panel-r2.log 2>/dev/null && finished; do sleep 600; done
.venv-ops/bin/python scripts/grade/exp-cpu-recheck.py --store var/stores/store-v63 \
    --candidate suite-exponential-v3-20261115T191404Z-7daa8d --out tasks/exponential/solutions/v6.3/qwen3.8-max-0902-single-2 \
    --tries 3 >> $LOG 2>&1
scripts/rounds/publish-now.sh "exponential qwen3.8 single-2 CPU recheck" >> $LOG 2>&1
echo "{\"time\": \"$(date +%FT%T)\", \"event\": \"recheck_done\"}" >> $LOG
