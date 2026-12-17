"""Check the complete 116-scene archive before replacing LEIC with the r4 human reference."""
import math
import shutil
from collections import Counter

from arena.store import Store, read_json as read, utc, write_json
from scripts.grade.reference_check import FORMAL, OUT, POLAR, PUBLIC, ROOT, TASKS, baseline_path, score_100, valid_part
from scripts.paper.round_status import SCALE, TRIAL, observe

FAMILY = ROOT / 'tasks/polarization-demosaicking'
WORK = OUT / f'{POLAR}-r4'
CURVES = ROOT / 'var/stores/store-curves'
SOURCE = 'repo:tasks/polarization-demosaicking/references/r4/source'


def verify(candidate, ids, u, w, old_score):
    """A missing scene is not a failed scene. Only a recorded submission failure gets zero."""
    if candidate['status'] == 'submission_failure' and old_score == 0:
        return None
    scenes = candidate['scene_rmse']
    if (candidate['status'] != 'ok' or candidate['mode'] != 'formal'
            or set(scenes) != ids or set(candidate['scene_statuses']) != ids
            or not all(v == 'ok' for v in candidate['scene_statuses'].values())
            or candidate['cases_passed'] != len(ids) or candidate['expected_cases'] != len(ids)):
        raise ValueError('invalid coverage of the graded scenes')
    e = candidate['raw_error']
    if (not math.isclose(e, math.fsum(scenes.values()) / len(ids), abs_tol=1e-10)
            or not math.isclose(score_100(e, u, w), old_score, abs_tol=1e-8)):
        raise ValueError('polarization RMSE or original score differs from scene records')
    return e


def inputs():
    ids = set(read(TASKS[POLAR].split)['scored'])
    if len(ids) != 116:
        raise ValueError('wrong polarization split')
    for path in sorted((FAMILY / 'solutions/v6.3/v3').glob('*/score.json')):
        result = read(path)
        yield path, result, result['candidate'], ids
    scores = read(SCALE / 'scores.json')
    queued = read(SCALE / 'queued.json')
    expected = {f"{r['run']}/test-{r['test']:02d}" for r in read(SCALE / 'inventory.json')
                if r['task'] == POLAR and not r.get('final') and r['archive_present']}
    if not expected <= scores.keys():
        raise ValueError('an on-board polarization snapshot is pending')
    for key, row in scores.items():
        if not key.startswith(f'dev-{POLAR}-'):
            continue
        sub = row['submission']
        job = queued[sub]['job']
        if read(CURVES / 'jobs/done' / f'{job}.json')['submission'] != sub:
            raise ValueError('wrong polarization snapshot')
        candidate = read(CURVES / 'results' / job / 'grade/metrics.json')['parts']['candidate']
        yield key, row, candidate, ids


def prepare(u, old_w, new_w):
    finals, snapshots, counts = {}, {}, Counter()
    for key, result, candidate, ids in inputs():
        raw = verify(candidate, ids, u, old_w, result['score'])
        score = score_100(raw, u, new_w) if raw is not None else 0.
        if score > result['score'] + 1e-8:
            raise ValueError('score increased against a stronger reference')
        if isinstance(key, str):
            if result.get('raw_error') != raw:
                raise ValueError(f'{key}: TTS raw value changed')
            snapshots[key] = dict(original=result, score=score)
            counts['tts'] += 1
        else:
            finals[key] = dict(result, score=score, anchors=dict(weak=u, strong=new_w, reference='r4'))
            counts['finals'] += 1
        counts['invalid'] += int(raw is None)
    if counts['finals'] < 32 or counts['tts'] < 160:
        raise ValueError('incomplete polarization archive')
    return finals, snapshots, dict(counts)


def qualified(split, store, n):
    result = read(WORK / f'{split}.json')
    if (result['task'] != POLAR or result['reference_version'] != 'r4'
            or result['cases'] != n or not result['margin_pass'] or max(result['max_s'].values()) > .8
            or not result['improved'] or not 0 < result['E'] < result['W'] < result['U']):
        raise ValueError(f'no qualified polarization measurement on {split}')
    base = read(store.baseline_root(POLAR) / result['baseline'] / 'baseline.json')
    if not base['qualified'] or base['job'] != result['job']:
        raise ValueError('wrong polarization calibration')
    for role in ('weak', 'strong'):
        part = base['metrics']['parts'][role]
        if not valid_part(TASKS[POLAR], split, part, n) or part['raw_error'] != result[role + '_raw']:
            raise ValueError(f'incomplete {role} measurement on {split}')
    return result


def upgrade(apply):
    formal, public = Store(FORMAL), Store(PUBLIC[POLAR]['store'])
    private = qualified('scored', formal, 116)
    feedback = qualified('feedback', public, 16)
    if formal.active_baseline(POLAR)['id'] == private['baseline']:
        if not apply:
            check_snapshots()
        return
    if (formal.active_baseline(POLAR)['id'] != private['previous']
            or public.active_baseline(POLAR)['id'] != feedback['previous']
            or read(baseline_path(POLAR))['job'] != feedback['previous_job']):
        raise ValueError('the original pair changed')
    if observe('single_trial', POLAR, TRIAL, 'single', 1)[0]['state'] not in ('graded', 'invalid_submission'):
        raise ValueError('finish the original Flash trial before switching')
    u, w = private['U'], private['E']
    finals, snapshots, counts = prepare(u, private['W'], w)
    print(dict(task=POLAR, U=u, W=w, **counts), flush=True)
    if not apply:
        return
    spec_path = FAMILY / 'versions/v3/task.json'
    spec, meta = read(spec_path), read(FAMILY / 'meta.json')
    if spec['references']['strong'] != SOURCE.replace('/r4/', '/r3/'):
        raise ValueError('expected r3 as the current polarization reference')
    write_json(WORK / 'snapshots.json', snapshots)
    write_json(WORK / 'previous-feedback.json', read(baseline_path(POLAR)))
    for path, result in finals.items():
        archive = path.with_name('score.r3-anchor.json')
        if not archive.exists():
            shutil.copy2(path, archive)
        write_json(path, result)
    for store, measurement in ((formal, private), (public, feedback)):
        store.activate_baseline(POLAR, measurement['baseline'])
    info = {k: feedback[k] for k in ('task', 'job', 'slot', 'reference_version', 'weak', 'strong',
                                      'weak_raw', 'strong_raw')}
    write_json(baseline_path(POLAR), dict(info, created_utc=utc(), provisional=False))
    spec['references']['strong'] = SOURCE
    spec['status_reason'] = 'Formal v6.3: 16 held-out feedback and 116 scored scenes; reanchored to r4 without changing RMSE.'
    write_json(spec_path, spec)
    meta['baseline_md'] = (
        f'本机 116 景，逐方向双线性插值 \\(U={u:.6f}\\)，0 分；'
        f'方向差分与残差插值 r4 \\(W={w:.6f}\\)，50 分。'
        f'两者最长单景分别为 {private["max_s"]["weak"]:.3f}、{private["max_s"]["strong"]:.3f} 秒。'
        f'原 LEIC r3 的 \\(W={private["W"]:.6f}\\)。终稿和 TTS 均从原 116 景逐景误差重算，'
        '历史回执保留。选型见 `references/r4/SCREENING.md`。')
    meta['judge_md'] = meta['judge_md'].replace('r3，2026-11-30 起', 'r4')
    meta['locations']['references'] = 'references/r4/source/（现役），references/r1/、references/r2/、references/r3/（历史）'
    write_json(FAMILY / 'meta.json', meta)


def check_snapshots():
    # scale-curves.collect derives the current scores from the immutable snapshot RMSEs.
    active = read(SCALE / 'scores.json')
    for key, expected in read(WORK / 'snapshots.json').items():
        row = active[key]
        if (row['submission'] != expected['original']['submission']
                or not math.isclose(row['score'], expected['score'], abs_tol=1e-8)):
            raise ValueError(f'{key}: inconsistent r4 snapshot')
