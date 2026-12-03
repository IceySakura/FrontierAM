#!/usr/bin/env bash
# GLM-5.4 attempt 4 on the apihy channel (user decision 2026-12-03: rerun the cells attempt 3 lost to upstream queueing).
# In attempt 3 the apihy upstream queued requests (median time to first byte 13-86 s against 3-7 s otherwise) and single
# conic, single species-tree-v3, iterative conic and iterative galaxy-gravity-v4 hit the time limit after losing 22-62 %
# of their development time to it (results/OPEN_ITEMS.md). Same route as attempt 3 (scripts/rounds/glm54-apihy.sh):
# arena/native.py runs GLM-5.4 with Claude Code on ATR glm-5.4-apihy with the apihy key. Iterative cells first, all four
# at once; the queue file keeps the name scripts/analyze/scale-curves.py's spare grading leaves room for. After the
# lane, every attempt's queueing beyond a 5 s normal wait is logged (union of waits, share of the development window).
# Log: var/stores/store/reruns/glm54-apihy-4.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/glm54-apihy-4.log
QUEUE=var/stores/store/reruns/glm54-apihy-4/glm54-apihy-queue.txt
N=4
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }

mkdir -p "$(dirname $QUEUE)"
printf 'glm-5.4 %s %s %s\n' iterative conic $N iterative galaxy-gravity-v4 $N single conic $N single species-tree-v3 $N > $QUEUE
scripts/rounds/v63-lane.sh $QUEUE 4 >> $LOG 2>&1 &
lane=$!
sleep 30
for task in conic species-tree-v3 galaxy-gravity-v4; do
    V63_MODEL=glm-5.4 V63_ATTEMPT=$N V63_TASKS=$task scripts/rounds/v63-grade.sh >> var/stores/store/reruns/glm54-apihy-4-grade.log 2>&1 &
done
say '"event": "attempts_started"'
wait $lane
python3 - $N <<'PY' >> $LOG
import glob, json, sys
n = sys.argv[1]
for setting, task in (('iterative', 'conic'), ('iterative', 'galaxy-gravity-v4'), ('single', 'conic'), ('single', 'species-tree-v3')):
    lines = []
    for l in open(f'var/stores/store/reruns/v63-glm-{setting}-{task}-{n}.log', errors='replace'):
        try:
            lines.append(json.loads(l))
        except ValueError:
            pass
    lines = [e for e in lines if isinstance(e, dict)]
    run = next((e['run'] for e in lines if e.get('event') == 'develop_started'), None)
    stop = next((e.get('agent_stop') for e in lines if e.get('event') == 'develop_finished'), None)
    if run is None:
        print(json.dumps({'event': 'queue_check', 'cell': f'{setting}-{task}-{n}', 'run': None}))
        continue
    waits = []
    for f in glob.glob(f'var/stores/store-v63/dev-runs/{run}/atr/*/events.jsonl'):
        for l in open(f):
            e = json.loads(l)
            if e.get('kind') == 'response' and (e.get('ttfb_ms') or 0) > 5000:
                start = e['ts'] - e['duration_ms'] / 1000
                waits.append((start + 5, start + e['ttfb_ms'] / 1000))
    total, end = 0.0, None
    for a, b in sorted(waits):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    window = 3600 if setting == 'single' else 14400
    print(json.dumps({'event': 'queue_check', 'cell': f'{setting}-{task}-{n}', 'run': run, 'agent_stop': stop,
                      'excess_wait_min': round(total / 60, 1), 'share': round(total / window, 3),
                      'flag': stop == 'development_deadline' and total >= 0.1 * window}))
PY
say '"event": "lane_done"'
wait
say '"event": "chain_done"'
