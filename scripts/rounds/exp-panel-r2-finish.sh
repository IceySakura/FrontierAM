#!/usr/bin/env bash
# exponential panel r2: once the five re-tuned or new members are measured on the private cases
# (scripts/grade/exp-panel-r2-private.py), check that every measurement is complete, write the panel record that
# exp2-suite-score.py uses from then on, rescore every v6.3 cell, update the task's meta and the reference README, commit
# and publish. Stops on an incomplete measurement. Log: var/stores/store/reruns/exp-panel-r2.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=var/stores/store/reruns/exp-panel-r2.log
say() { echo "{\"time\": \"$(date +%FT%T)\", $1}" >> $LOG; }
until python3 -c "import json, sys; r = json.load(open('var/stores/store/reruns/exp-panel-r2.json')); \
sys.exit(0 if len(r) == 5 and all(v.get('done') for v in r.values()) else 1)" 2>/dev/null; do sleep 300; done
PYTHONPATH=$PWD .venv-ops/bin/python - <<'PY' >> $LOG 2>&1 || { say '"event": "panel_r2_incomplete"'; exit 1; }
import json, sys
from pathlib import Path
import arena.tasks  # noqa: F401
from arena.public_eval import exp2_parts
from arena.store import Store
store = Store(Path('var/stores/store-v63'))
runs = json.loads(Path('var/stores/store/reruns/exp-panel-r2.json').read_text())
# exputils-r2 (2026-11-30 19:49-20:52): 38 docker teardown timeouts (the 973 MB member under load) and one shard whose
# evaluator exited 1 -- an infrastructure failure, so the r1 measurement of exputils stays in the panel
EXCLUDED = {'exputils-r2': 'private measurement failed for infrastructure reasons (38 docker teardown timeouts, one '
                           'shard evaluator exit 1); the r1 measurement of exputils is kept'}
members, stats = {}, {}
for member, run in runs.items():
    parts, missing = exp2_parts(store, json.loads(Path(f"var/stores/store-v63/suites/{run['suite']}.json").read_text()))
    part = parts.get('candidate') or {}
    valid = sum(1 for a in part.get('aggregates', {}).values() if a.get('all_repeats_valid'))
    stats[member] = {'suite': run['suite'], 'submission': run['submission'], 'status': part.get('status'),
                     'cases': len(part.get('aggregates', {})), 'valid_cases': valid, 'missing_shards': missing}
    if member in EXCLUDED:
        stats[member]['excluded'] = EXCLUDED[member]
        continue
    if missing or part.get('status') != 'ok' or len(part.get('aggregates', {})) != 74:
        print(json.dumps({'event': 'member_incomplete', 'member': member, **stats[member]}))
        sys.exit(1)
    members[member] = run['suite']
record = {'drop': [m[:-3] for m in members if m.endswith('-r2')], 'store': 'var/stores/store-v63', 'members': members,
          'measured': stats, 'note': 'kiops, expmv, scipy and exputils keep their r1 measurement (suite-exponential-v2-20261109T032227Z-c09381)'}
Path('tasks/exponential/references/r2/private-measurement.json').write_text(json.dumps(record, indent=1) + '\n')
print(json.dumps({'event': 'panel_r2_record', **{m: s['valid_cases'] for m, s in stats.items()}}))
PY
say '"event": "panel_r2_recorded"'
python3 scripts/rounds/exp-panel-r2-rescore.py > var/stores/store/reruns/exp-panel-r2-rescore.jsonl 2>&1 || { say '"event": "rescore_failed"'; exit 1; }
say '"event": "rescored"'
python3 - <<'PY' >> $LOG 2>&1
import json
from pathlib import Path
cell = json.loads(Path('tasks/exponential/solutions/v6.3/gpt-6.2-sol-iterative-1/score.json').read_text())
wins = cell['panel_reason'].split('wins per member ')[-1]
m = Path('tasks/exponential/meta.json')
meta = json.loads(m.read_text())
meta['baseline_md'] = (
    '参照组 r2（2026-11-30 起）8 个成员：\n\n| 成员 | 来源 | 相对 r1 |\n| --- | --- | --- |\n'
    '| `lanczos-phi` | 自适应对称 Lanczos（Saad 1992；Hochbruck & Lubich 1997），Wang & Ye 2017 后验误差控制；独立 agent 按文献从零编写（C） | 新成员 |\n'
    '| `chebyshev-r2` | Tal-Ezer & Kosloff；Bergamaschi & Vianello；两项级数分别定阶数、安全系数 12 | 重调 |\n'
    '| `expokit-r2` | Sidje 1998，作者 Fortran；OpenBLAS，Krylov 维数按刚性与精度档取值 | 重调 |\n'
    '| `slepc-r2` | SLEPc 3.26.1 MFN；容差倍数 10 | 重调 |\n'
    '| ExponentialUtilities.jl | SciML 库；重调版 `exputils-r2` 的私有实测因基础设施故障（满载时容器清理超时）未完成，沿用 r1 的测量 | 不变（测量） |\n'
    '| KIOPS、expmv、SciPy `expm_multiply` | 作者代码与 SciPy 库 | 不变 |\n\n'
    '重调与新成员由不在榜上的模型（Gemini 4 Neon）作独立 agent，在隔离目录里只用公开题面、参照组人类源码与 72 个公开例完成，'
    '每个成员的选择规则写于调参之前，合格标准与 r1 相同（10 倍精度余量）；隔离与规则核查见 `tasks/exponential/references/r2/README.md`。'
    '改动与新增的 4 个成员在私有 74 例上按正式评分各测 3 次，KIOPS、expmv、SciPy、ExponentialUtilities.jl 沿用 r1 的实测。'
    f'每例取三次都合格的成员中最快者作为参考时间；逐例最快的成员：{wins}。r1 的旧分数留档为各格的 `score.panel-r1.json`。')
m.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')
readme = Path('tasks/exponential/references/r2/README.md')
text = readme.read_text()
old = text[text.index('## 私有集标定'):]
readme.write_text(text.replace(old, '## 私有集标定\n\n重调与新增的成员在私有 74 例上按正式候选评分各测 3 次（`private-measurement.json`；'
    '`scripts/grade/exp-panel-r2-private.py`）。`exputils-r2` 的测量因基础设施故障作废（74 例中 38 例容器清理超时、一个分片评测器异常退出），'
    'ExponentialUtilities.jl 与 KIOPS、expmv、SciPy 一样沿用 r1 的 11-09 实测。每例参考时间取 8 个成员中 3 次都合格的最快者；'
    f'逐例最快：{wins}。30 个 v6.3 格按已存的逐例用时重算（`scripts/rounds/exp-panel-r2-rescore.py`，记录 '
    '`var/stores/store/reruns/exp-panel-r2-rescore.jsonl`），旧分数留档 `score.panel-r1.json`。此后 `exp2-suite-score.py` 对 '
    'exponential-v3 默认使用 r2；迭代测试的公开反馈仍按 r1 参照组（与此前所有尝试一致）。\n'))
print(json.dumps({'event': 'meta_updated', 'wins': wins}))
PY
( flock 9; git add tasks/exponential/meta.json tasks/exponential/references/r2 && git commit -q -m "exponential panel r2 active: five members measured on the private cases, every v6.3 cell rescored (archives score.panel-r1.json)" && \
  git push -q origin protocol-2h ) 9> var/stores/store/reruns/publish.lock >> $LOG 2>&1
scripts/rounds/publish-now.sh "exponential panel r2" >> $LOG 2>&1
say '"event": "panel_r2_done"'
