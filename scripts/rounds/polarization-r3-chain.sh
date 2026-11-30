#!/usr/bin/env bash
# polarization-demosaicking r3 (references/r3): once no development lease is held, the public constraint check (21 scenes
# x 3, wall <= 0.8 s), then the private calibration against bilinear (dev_idle), rescoring and the feedback anchors.
# Stops, and leaves the r2 reference active, on any failed check. Log: var/stores/store/reruns/polarization-r3.log
set -uo pipefail
cd "$(dirname "$0")/../.."
export FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONPATH=$PWD
LOG=var/stores/store/reruns/polarization-r3.log
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }
IMG=$(python3 -c "import json; print(json.load(open('.runtime-ops/polarization-demosaicking-v3/lock.json'))['image']['id'])")
cp tasks/polarization-demosaicking/references/r3/source/solution.py /tmp/pol-r3/solution.py
say '"event": "waiting_for_dev_idle"'
nexus/.venv/bin/python scripts/ops/with_lease.py --kind grade --memory-gib 3 --isolation dev_idle --timeout 172800 \
    --label "polarization r3 constraint check" -- bash -c "docker run --rm --network none --cpuset-cpus \"\$LEASE_CPUSET\" \
    -v /tmp/pol-r3:/work --entrypoint python3 $IMG /work/descent.py check '{}'" >> $LOG 2>&1
python3 - <<'PY' || { say '"event": "constraint_check_failed"'; exit 1; }
import json, sys
rows = [json.loads(l) for l in open('/tmp/pol-r3/results.jsonl') if '"tag": "check"' in l and '"PL_' not in l]
bad = [r for r in rows if not r['ok'] or not r.get('finite') or r['wall_s'] > 0.8]
print(json.dumps({'event': 'constraint_check', 'runs': len(rows), 'bad': len(bad), 'max_wall': max(r['wall_s'] for r in rows)}))
sys.exit(0 if len(rows) == 63 and not bad else 1)
PY
say '"event": "constraint_check_passed"'
OLD=$(cat var/stores/store-v63/baselines/polarization-demosaicking-v3/ACTIVE)
python3 - <<'PY'
import json
p = 'tasks/polarization-demosaicking/versions/v3/task.json'
t = json.load(open(p)); t['references']['strong'] = 'repo:tasks/polarization-demosaicking/references/r3/source'
open(p, 'w').write(json.dumps(t, indent=2, ensure_ascii=False) + '\n')
PY
nexus/.venv/bin/python scripts/grade/baseline-dev-idle.py --store var/stores/store-v63 polarization-demosaicking-v3 >> $LOG 2>&1
NEW=$(cat var/stores/store-v63/baselines/polarization-demosaicking-v3/ACTIVE)
python3 - "$NEW" <<'PY' || { say '"event": "calibration_failed"'; echo "$OLD" > var/stores/store-v63/baselines/polarization-demosaicking-v3/ACTIVE; git checkout tasks/polarization-demosaicking/versions/v3/task.json; exit 1; }
import json, sys
b = json.load(open(f'var/stores/store-v63/baselines/polarization-demosaicking-v3/{sys.argv[1]}/baseline.json'))
s, w = b['metrics']['parts']['strong'], b['metrics']['parts']['weak']
ok = b['qualified'] and s['status'] == 'ok' and s['cases_passed'] == s['expected_cases'] == 116 and s['max_wall_s'] <= 0.8
print(json.dumps({'event': 'calibration', 'baseline': sys.argv[1], 'weak': w['raw_error'], 'strong': s['raw_error'],
                  'strong_max_wall': s['max_wall_s'], 'passed': s['cases_passed'], 'ok': ok}))
sys.exit(0 if ok else 1)
PY
say "\"event\": \"calibration_passed\", \"baseline\": \"$NEW\""
read W S < <(python3 -c "import json; b = json.load(open('var/stores/store-v63/baselines/polarization-demosaicking-v3/$NEW/baseline.json')); print(b['metrics']['parts']['weak']['raw_error'], b['metrics']['parts']['strong']['raw_error'])")
nexus/.venv/bin/python scripts/rounds/polarization-r3-rescore.py "$W" "$S" >> $LOG 2>&1 && say '"event": "rescored"'
cp var/stores/store-public-v63/public-baselines/polarization-demosaicking-v3.json var/stores/store-public-v63/public-baselines/polarization-demosaicking-v3.leic-author-20261130.json
./bench public-baseline-v63 --task polarization-demosaicking-v3 --replace >> $LOG 2>&1 && say '"event": "feedback_anchors_done"'
say '"event": "chain_done"'
