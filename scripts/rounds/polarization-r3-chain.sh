#!/usr/bin/env bash
# polarization-demosaicking r3 (references/r3): the public constraint check (21 scenes x 3, wall <= 0.8 s) and the
# private calibration against bilinear, both with no other grading or development running (quiet; rule revision of
# 11-30: the dev_idle check ran beside a saturated grade pool), then rescoring and the feedback anchors.
# Stops, and leaves the r2 reference active, on any failed check. Log: var/stores/store/reruns/polarization-r3.log
set -uo pipefail
cd "$(dirname "$0")/../.."
export FRONTIERAM_RUNTIME=$PWD/.runtime-recal PYTHONPATH=$PWD
LOG=var/stores/store/reruns/polarization-r3.log
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }
IMG=$(python3 -c "import json; print(json.load(open('.runtime-ops/polarization-demosaicking-v3/lock.json'))['image']['id'])")
cp tasks/polarization-demosaicking/references/r3/source/solution.py /tmp/pol-r3/solution.py
[ -s tasks/polarization-demosaicking/references/r3/data/check-dev-idle-20261130.jsonl ] || python3 - <<'PY'
import json
rows = open('/tmp/pol-r3/results.jsonl').read().splitlines()
first = [l for l in rows if '"tag": "check"' in l]
open('tasks/polarization-demosaicking/references/r3/data/check-dev-idle-20261130.jsonl', 'w').write(''.join(l + '\n' for l in first))
open('/tmp/pol-r3/results.jsonl', 'w').write(''.join(l + '\n' for l in rows if l not in first))
PY
# a waiting quiet lease holds back every new grading, so first wait (holding nothing back) until no development lease
# is held, then ask for quiet: only the gradings already running are waited for
say '"event": "waiting_for_dev_idle"'
nexus/.venv/bin/python scripts/ops/with_lease.py --kind grade --memory-gib 1 --isolation dev_idle --timeout 172800 \
    --label "polarization r3 waits for idle development" -- true >> $LOG 2>&1
say '"event": "waiting_for_quiet"'
nexus/.venv/bin/python scripts/ops/with_lease.py --kind grade --memory-gib 3 --isolation quiet --timeout 172800 \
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
nexus/.venv/bin/python scripts/grade/baseline-dev-idle.py --store var/stores/store-v63 --isolation quiet polarization-demosaicking-v3 >> $LOG 2>&1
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
python3 - "$NEW" "$OLD" <<'PY'
import json, sys
from pathlib import Path
new, old = sys.argv[1], sys.argv[2]
base = Path('var/stores/store-v63/baselines/polarization-demosaicking-v3')
b, o = (json.loads((base / x / 'baseline.json').read_text())['metrics']['parts'] for x in (new, old))
m = Path('tasks/polarization-demosaicking/meta.json')
meta = json.loads(m.read_text())
meta['baseline_md'] = (
    '| 参照 | 方法 | 整批 RMSE（116 景） | 记分 | 每景最大墙钟 |\n| --- | --- | --- | --- | --- |\n'
    f"| 弱参照 | 逐方向双线性插值 | {b['weak']['raw_error']:.5f} | 0 | {b['weak']['max_wall_s']:.3f} 秒 |\n"
    f"| 强参照 r3 | LEIC（Liu 等 2024）的 numpy 实现，镜像延拓；在 16 个反馈景上调参：分类器温度 0.5、权重比 1 | {b['strong']['raw_error']:.5f} | 50 | {b['strong']['max_wall_s']:.3f} 秒 |\n\n"
    f"本机评测核在 116 个计分景上实测（2026-11-30，评测与开发全部空闲）。旧参照（出题人移植、作者参数）\\(H_5 = {o['strong']['raw_error']:.5f}\\)，"
    '旧分数留档为各格的 `score.leic-author.json`；选择规则与记录见 `tasks/polarization-demosaicking/references/r3/`。')
j = meta['judge_md']
key = '双线性的误差为 \\(B\\)、强参照为 \\(H_5\\)'
assert key in j
meta['judge_md'] = j.replace(key, '双线性的误差为 \\(B\\)、强参照（r3，2026-11-30 起）为 \\(H_5\\)')
m.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')
cal = Path('tasks/polarization-demosaicking/references/r3/CALIBRATION.md')
cal.write_text(cal.read_text().replace('（链路完成后补记。）',
    f"基线 `{new}`（quiet 隔离）：\\(B = {b['weak']['raw_error']:.5f}\\)，\\(H_5 = {b['strong']['raw_error']:.5f}\\)"
    f"（旧参照 {o['strong']['raw_error']:.5f}），116 景全部有效，强参照每景最长 {b['strong']['max_wall_s']:.3f} 秒。"
    '约束检查（21 景 × 3 次，quiet）见 `data/selection.jsonl` 中标记为 check 的记录；第一次（dev_idle）检查见 `data/check-dev-idle-20261130.jsonl`。'))
PY
cp /tmp/pol-r3/results.jsonl tasks/polarization-demosaicking/references/r3/data/selection.jsonl
( flock 9; git add tasks/polarization-demosaicking/versions/v3/task.json tasks/polarization-demosaicking/meta.json \
      tasks/polarization-demosaicking/references/r3 && git commit -q -m "polarization-demosaicking r3 active: quiet constraint check and private calibration passed ($NEW); all cells rescored, feedback anchors replaced" && \
      git push -q origin protocol-2h ) 9> var/stores/store/reruns/publish.lock >> $LOG 2>&1
scripts/rounds/publish-now.sh "polarization r3" >> $LOG 2>&1
say '"event": "chain_done"'
