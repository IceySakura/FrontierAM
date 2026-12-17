"""Stage exponential-v3 r3 rescoring from existing per-case timings; activate only after the whole panel is ready.

Run the measurement first: scripts/grade/exp-panel-r2-private.py --r3
Then use this script with `stage` on a pinned broker lease, followed by `activate` under the publication lock.
The legacy dual tasks use their recorded r2 panel.
"""
import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.store import read_json, write_json

FORMAL = ROOT / 'var/stores/store-v63'
CURVES = ROOT / 'var/stores/store-curves'
R3 = ROOT / 'tasks/exponential/references/r3'
WORK = ROOT / 'var/raw/exp-panel-r3'
R2 = R3.parent / 'r2/private-measurement.json'
PANEL = 'suite-exponential-v2-20261109T032227Z-c09381'
RECORD = ROOT / 'var/stores/store/reruns/exp-panel-r3.json'


def measurement():
    return add_member(R2, RECORD, 'rational')


def add_member(previous, receipt, member):
    row = read_json(receipt)[member]
    suite = read_json(FORMAL / 'suites' / f"{row['suite']}.json")
    if (not row.get('done') or row.get('missing') or suite['task'] != 'exponential-v3'
            or suite['submission'] != row['submission']):
        raise ValueError(f'{member} measurement incomplete or not the selected member')
    cases = {}
    for shard in suite['shards']:
        job = shard['job']
        part = read_json(FORMAL / 'results' / job / 'grade/metrics.json')['parts']['candidate']
        if part['status'] != 'ok' or len(part['aggregates']) != shard['cases']:
            raise RuntimeError(f'{job}: unmeasured panel member')
        cases.update(part['aggregates'])
    if len(cases) != 74 or any(r['repeat_count'] != 3 for r in cases.values()):
        raise RuntimeError(f'{member} measurement must include all 74 cases, three runs each')
    definition = read_json(previous)
    definition['members'][member] = suite['id']
    definition['measured'][member] = dict(suite=suite['id'], submission=suite['submission'], status='ok',
                                          cases=len(cases), valid_cases=sum(x['valid'] for x in cases.values()),
                                          missing_shards=[])
    return definition


def describe_panel(result):
    path = ROOT / 'tasks/exponential/meta.json'
    meta = read_json(path)
    wins = Counter(result['winners'][key] for key, row in result['case_results'].items() if row['role'] == 'scored')
    valid = result['member_valid_cases']['rational']
    meta['summary'] = meta['summary'].split('；正式参照组')[0] + '；正式参照组 r3 在 9 个成员中逐例取最快的合格者。'
    meta['baseline_md'] = (
        '参照组 r3（2026-12-16 起）保留 r2 的八个成员，增加按公开数据调定的单极点有理 Krylov。'
        '逐例在三次都合格的方法中取用时中位数最小者，覆盖 66 个计分会话和 8 个控制例。\n\n'
        '- **r3 新增**：`rational`，移位求逆 Lanczos（Moret & Novati 2004；van den Eshof & Hochbruck 2006），'
        f'用 CHOLMOD 复用分解，符号填充过高时用 PCG。72 例公开精度复核全过，正式 {valid}/74 合格。\n'
        '- **r2 新增或重调**：自适应对称 `lanczos-phi`，两项分别定阶的 `chebyshev-r2`、'
        '链接 OpenBLAS 的 `expokit-r2` 和 `slepc-r2`。\n'
        '- **沿用 r1 测量**：ExponentialUtilities.jl、KIOPS、expmv、SciPy `expm_multiply`。\n\n'
        '按文献独立实现或采用作者代码，选择只使用公开数据。正式计分会话的逐例最快者：'
        + '、'.join(f'`{name}` {n} 次' for name, n in wins.most_common())
        + '。选择规则、计时口径和新旧参照对比详见 `tasks/exponential/references/r3/README.md`。')
    meta['notes_md'] = ('2026-12-16：正式成绩和实验 TTS 按 r3 九成员参照重算。此前的公开测试按 r1 七成员参照计时，'
                        '保留原回执。新反馈使用 r3 的同机公开计时；历史双考题保持原版本。')
    meta['locations']['references'] = 'references/r3/（正式与新反馈）；references/r2/、references/r1/（旧版）'
    for item in meta.get('insights', []):
        if item.get('category') == '参照偏弱（刚性网格族）':
            item.update(claim='12-16 标定中，有理 Krylov 使 66 个计分会话中 11 个的参考时间下降，其中 6 个来自同一几何图。'
                              '网格扩散的 12 例只有 3 例变快，该族新旧最快用时比的几何平均为 0.966。',
                        confidence='实测（同机、非同期）', evidence='`tasks/exponential/references/r3/README.md`')
    write_json(path, meta)


def public_members():
    labels = {'lanczos-phi': 'lanczos-phi-final2', 'chebyshev-r2': 'chebyshev-r2',
              'expokit-r2': 'expokit-r2', 'slepc-r2': 'slepc-r2', 'rational': 'rational-r3'}
    suites = {}
    for member, label in labels.items():
        folder = R3 if member == 'rational' else R2.parent
        suites[member] = read_json(folder / 'tuning/evals' / f'{label}.json')['suite']
    return {'members': suites, 'drop': read_json(R2)['drop']}


def paths():
    for score in sorted((ROOT / 'tasks/exponential/solutions/v6.3').glob('*/score.json')):
        if 'candidate_suite' in read_json(score):
            yield score, FORMAL
    for score in sorted((ROOT / 'var/raw/scale-curves/suite-scores').glob('suite-exponential-v3-*.json')):
        if 'candidate_suite' in read_json(score):
            yield score, CURVES


def rescore(path, store, suite, *, work=WORK, member='rational', previous='r2'):
    old = read_json(path)
    output = work / 'scores' / path.relative_to(ROOT)
    if not output.exists():
        # Reuse the exact candidate suite and its approved CPU rechecks. Do not rerun the candidate.
        scratch = work / 'scratch'
        command = [sys.executable, str(ROOT / 'scripts/grade/exp2-suite-score.py'), '--task', 'exponential-v3',
                   '--store', str(store), '--panel-store', str(ROOT / 'var/stores/store'), '--panel', PANEL,
                   '--candidate', old['candidate_suite'], '--out', str(scratch), '--per-case', f'--panel-{previous}',
                   '--extra-panel', f'{FORMAL}:{suite}:{member}']
        for repeat in sorted(set(old.get('rechecked_cases', {}).values())):
            command.extend(['--recheck', repeat])
        subprocess.run(command, cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
        new = read_json(scratch / 'score.json')
    else:
        new = read_json(output)
    if new['candidate_suite'] != old['candidate_suite'] or not any(suite in s for s in new['panel_extra']):
        raise ValueError(f'{path}: new measurements require a new staging directory')
    if (not new['panel_ok'] or new['controls_valid'] != old['controls_valid'] or
            new['valid_scored_cases'] != old['valid_scored_cases'] or new['score'] > old['score'] + 1e-8 or
            new['case_results'].keys() != old['case_results'].keys()):
        raise ValueError(f'{path}: candidate validation changed or panel slower than {previous}')
    for name, case in old['case_results'].items():
        after = new['case_results'][name]
        if after['time_seconds'] != case['time_seconds'] or after['valid'] != case['valid']:
            raise ValueError(f'{path}: candidate time or validity changed')
    if not output.exists():
        write_json(output, new)
    return new


def stage():
    definition = measurement()
    suite = definition['members']['rational']
    totals, wins = Counter(), None
    for path, store in paths():
        new = rescore(path, store, suite)
        totals['snapshots' if store == CURVES else 'finals'] += 1
        wins = wins or Counter(new.get('winners', {}).values())
    if not wins or sum(wins.values()) != 74:
        raise ValueError('no complete virtual best measurement')
    write_json(WORK / 'private-measurement.json', definition)
    write_json(WORK / 'public-members.json', public_members())
    print(json.dumps({'member': definition['measured']['rational'], 'wins': wins, **totals}))


def activate():
    definition = read_json(WORK / 'private-measurement.json')
    if definition != measurement() or read_json(WORK / 'public-members.json') != public_members():
        raise ValueError('the panel changed since staging')
    staged = []
    for path, _ in paths():
        output = WORK / 'scores' / path.relative_to(ROOT)
        if read_json(path)['candidate_suite'] != read_json(output)['candidate_suite']:
            raise ValueError('a submission changed during staging')
        staged.append((path, output))
    for path, output in staged:
        archived = (path.with_name('score.panel-r2.json') if path.name == 'score.json'
                    else WORK / 'superseded-r2' / path.name)
        if not archived.exists():
            archived.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, archived)
        write_json(path, read_json(output))
    write_json(R3 / 'public-members.json', read_json(WORK / 'public-members.json'))
    write_json(R3 / 'private-measurement.json', definition)
    subprocess.run([sys.executable, 'scripts/rounds/v63-publish.py', 'exponential-v3'], cwd=ROOT,
                   stdout=subprocess.DEVNULL, check=True)
    describe_panel(read_json(staged[0][1]))
    print(json.dumps({'activated': 'r3', 'rescored': len(staged)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['stage', 'activate'])
    {'stage': stage, 'activate': activate}[parser.parse_args().action]()
