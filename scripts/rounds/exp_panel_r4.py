"""Calibrate the fused Clenshaw member and stage all v3 results before changing the active panel.

Called by board_revision.py exponential. Historical dual scores use their original panel.
"""
import shutil
import statistics
from collections import Counter

from arena.store import Store, read_json, write_json
from arena.tasks import TASKS
from arena.exponential_v2 import per_case_score
from arena.public_eval import exp2_parts
from scripts.rounds.exp_panel_r3 import CURVES, FORMAL, PANEL, R3, ROOT, add_member, paths, rescore

TASK = 'exponential-v3'
MEMBER = 'fused-cheb'
R4 = R3.parent / 'r4'
WORK = ROOT / 'var/raw/exp-panel-r4'
RECORD = ROOT / 'var/stores/store/reruns/exp-panel-r4.json'
PUBLIC = ROOT / 'var/stores/store-public-exp2'
PUBLIC_ENTRY = R3 / 'public-members.json'  # existing experiment-only lookup in arena.public_v63
ORIGINAL = R3 / 'public-members.r3.json'


def parts(store, suite):
    record = read_json(store / 'suites' / f'{suite}.json')
    members, missing = exp2_parts(Store(store), record)
    if missing:
        raise ValueError(f'{suite}: incomplete calibration')
    return members


def definitions():
    public = read_json(ORIGINAL if ORIGINAL.exists() else PUBLIC_ENTRY)
    receipt = read_json(WORK / 'feedback' / f'{MEMBER}.json')
    measured = parts(PUBLIC, receipt['suite'])['candidate']
    if (receipt['label'] != MEMBER or measured['status'] != 'ok' or receipt['missing_shards']
            or set(receipt['rows']) != set(measured['aggregates']) or len(receipt['rows']) != 43
            or any(not row['all_repeats_valid'] or row['repeat_count'] != 1
                   for row in measured['aggregates'].values())):
        raise ValueError('registered public measurement incomplete')
    public['members'][MEMBER] = receipt['suite']
    private = add_member(R3 / 'private-measurement.json', RECORD, MEMBER)
    if (set(public['members']) != set(private['members']) or public['drop'] != private['drop']
            or set(public['members'].values()) & set(private['members'].values())):
        raise ValueError('feedback and formal panels must use the same methods on separate measurements')
    return public, private


def comparison(definition):
    panel = parts(ROOT / 'var/stores/store', PANEL)
    for name in definition['drop']:
        panel.pop(name)
    for name, suite in definition['members'].items():
        panel[name] = parts(FORMAL, suite)['candidate']
    task = TASKS[TASK]
    prior = {k: v for k, v in panel.items() if k != MEMBER}
    before, _, gaps = task.virtual_best({'parts': prior})
    after, winners, missing = task.virtual_best({'parts': panel})
    cases = task.cases()
    if gaps or missing or len(after) != 74 or len(panel) != 10:
        raise ValueError('incomplete virtual best')
    ratios, cpu, wins = {}, Counter(), Counter()
    for case in cases:
        key = case['id']
        ratio = after[key]['time_seconds'] / before[key]['time_seconds']
        if not 0 < ratio <= 1:
            raise ValueError('the expanded panel was slower on a case')
        limit = 15 if case['scenario'] == 'one_shot' else 150
        cpu[case['scenario']] = max(cpu[case['scenario']], after[key]['max_cpu_seconds'] / limit)
        if case['role'] == 'scored':
            ratios[key] = dict(valid=True, relative_time=ratio)
            wins[winners[key]] += 1
    if len(ratios) != 66:
        raise ValueError('unexpected scored sessions')
    values = [v['relative_time'] for v in ratios.values()]
    return dict(member=definition['measured'][MEMBER], wins=wins, cases=len(values),
                faster=sum(r < 1 for r in values), faster_over_10pct=sum(r < .9 for r in values),
                max_cpu_fraction=dict(cpu), qualified=max(cpu.values()) <= .8 and min(values) < 1,
                geometric_mean=statistics.geometric_mean(values), reference=50, maximum=100,
                mapping='r_i=t_r4/t_r3; 100/(1+r_i) nested by mother, family, scenario and precision',
                score=per_case_score(cases, ratios))


def stage():
    public, private = definitions()
    report = comparison(private)
    write_json(WORK / 'comparison.json', report)
    print(report, flush=True)
    if not report['qualified']:
        return False
    counts = Counter()
    for path, store in paths():
        new = rescore(path, store, private['members'][MEMBER], work=WORK, member=MEMBER, previous='r3')
        if (len(new['member_valid_cases']) != 10 or len(new['case_results']) != 74
                or Counter(new['winners'][k] for k, r in new['case_results'].items()
                           if r['role'] == 'scored') != report['wins']):
            raise ValueError(f'{path}: missing or inconsistent panel measurement')
        counts['tts' if store == CURVES else 'finals'] += 1
    if counts['finals'] < 36 or counts['tts'] < 41:
        raise ValueError('incomplete archive of finals or TTS')
    write_json(WORK / 'stage.json', dict(public=public, private=private, counts=counts, report=report))
    print(dict(counts), flush=True)
    return True


def activate():
    stage_data = read_json(WORK / 'stage.json')
    public, private = definitions()
    report = comparison(private)
    if (not report['qualified'] or report != stage_data['report']
            or public != stage_data['public'] or private != stage_data['private']):
        raise ValueError('reference measurements changed after staging')
    items, counts = [], Counter()
    for path, store in paths():
        output = WORK / 'scores' / path.relative_to(ROOT)
        if not output.is_file():
            raise ValueError('unstaged result')
        value = rescore(path, store, private['members'][MEMBER], work=WORK, member=MEMBER, previous='r3')
        counts['tts' if store == CURVES else 'finals'] += 1
        items.append((path, value))
    if counts != stage_data['counts']:
        raise ValueError('measurement inventory changed')
    for path, result in items:
        old = path.with_name('score.panel-r3.json') if path.name == 'score.json' else WORK / 'superseded-r3' / path.name
        if not old.exists():
            old.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, old)
        write_json(path, result)
    if not ORIGINAL.exists():
        shutil.copy2(PUBLIC_ENTRY, ORIGINAL)
    write_json(R4 / 'public-members.json', public)
    write_json(PUBLIC_ENTRY, dict(public, active='r4', historical='public-members.r3.json'))
    write_json(R4 / 'private-measurement.json', private)
    describe(report)


def describe(report):
    path = ROOT / 'tasks/exponential/meta.json'
    meta = read_json(path)
    meta['summary'] = meta['summary'].split('；正式参照组')[0] + '；正式参照组 r4 在 10 个成员中逐例取最快的合格者。'
    wins = '、'.join(f'`{k}` {n} 次' for k, n in Counter(report['wins']).most_common())
    meta['baseline_md'] = (
        '参照组 r4 在 r3 的九个方法上新增 `fused-cheb`。按 Clenshaw（1955）和 '
        'Tal-Ezer–Kosloff（1984），对指数与 φ₁ 的两个右端同时做一次向量系数递推。'
        '按公开数据选择谱界、截断和稀疏矩阵布局。原组保留有理 Krylov、自适应 Lanczos、'
        '分开求和的 Chebyshev、Expokit、SLEPc、ExponentialUtilities.jl、KIOPS、expmv 和 SciPy。\n\n'
        '三次都合格的方法按中位用时逐例取最快。覆盖 66 个计分会话和 8 个控制例，'
        f'计分会话最快者：{wins}。详见 `tasks/exponential/references/r4/REPORT.md`。')
    meta['notes_md'] = ('实验终稿和 TTS 按 r4 十成员组重算。早期开发的反馈仍为当时实际所见，'
                        '新反馈采用同机独立的 43 例公开计时。历史双考不变。')
    meta['locations']['references'] = 'references/r4/（现役），references/r1/、references/r2/、references/r3/（历史）'
    write_json(path, meta)
