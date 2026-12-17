"""Audit or stage a v2 anchor change for all finals and all privately graded TTS snapshots.

Run under a pinned lease. `audit` is read-only. `stage` checks both partitions without
changing the active reference. `apply` requires the successful stage and a board refresh.
"""
import argparse
import json
import math
import os
import runpy
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.grade.reference_check import FORMAL, OBM, OLD_TRAJ, OUT, PUBLIC, TRAJ, baseline_path, score_100, verify_obm
from arena.store import Store, read_json, utc, write_json

FAMILY = ROOT / 'tasks/trajectory-covariance'
TTS = ROOT / 'var/raw/scale-curves/suite-scores'
WORK = OUT / f'{TRAJ}-r3-obm'
EVENTS = ROOT / 'var/stores/store/reruns/v63-grade.log'
MERGE = runpy.run_path(str(ROOT / 'scripts/grade/trajectory-suite-score.py'))['merged']


def value(candidate, u, w):
    if candidate['status'] == 'submission_failure':
        return 0.
    cells = candidate['cells']
    if (candidate['status'] != 'ok' or candidate['cases'] != 2400 or len(cells) != 30
            or any(n != 80 or not math.isfinite(total) for total, n in cells.values())):
        raise ValueError('incomplete measurement: do not score a subset of the 30 cells')
    raw = math.fsum(loss / n for loss, n in cells.values()) / 30
    if not math.isclose(raw, candidate['raw_error'], rel_tol=1e-12):
        raise ValueError('raw error differs from the recorded per-cell means')
    return score_100(candidate['raw_error'], u, w)


def prepare(suite):
    anchors = MERGE(FORMAL, suite)
    u, w = (anchors[k]['raw_error'] for k in ('weak', 'strong'))
    if not 0 < w < u or value(anchors['weak'], u, w) != 0 or value(anchors['strong'], u, w) != 50:
        raise ValueError('invalid reference pair')
    changes = {}
    counts = Counter()
    for kind, paths in [('final', (FAMILY / 'solutions/v6.3').glob('*/score.json')),
                        ('tts', TTS.glob(f'suite-{TRAJ}-*.json'))]:
        for path in sorted(paths):
            old = read_json(path)
            if old['reference_suite'] not in (OLD_TRAJ, suite) or not old.get('anchors_ok'):
                raise ValueError(f'{path}: unrecognized reference')
            if kind == 'tts' and path.stem != old['candidate_suite']:
                raise ValueError(f'{path}: wrong snapshot')
            candidate = old['candidate']
            before = value(candidate, old['weak']['raw_error'], old['strong']['raw_error'])
            if not math.isclose(old['score'], before, abs_tol=1e-10):
                raise ValueError(f'{path}: inconsistent original score')
            score = value(candidate, u, w)
            if score > before + 1e-8:
                raise ValueError(f'{path}: score increased against a stronger reference')
            changes[path] = dict(old, reference_suite=suite, weak=anchors['weak'], strong=anchors['strong'], score=score)
            counts[kind] += 1
            counts['invalid'] += int(candidate['status'] == 'submission_failure')
    if counts['final'] < 27 or counts['tts'] < 41:
        raise ValueError(f'expected at least the full pre-switch archive: {counts}')
    return changes, dict(reference_suite=suite, U=u, W=w, **counts)


def qualification():
    feedback, scored = (read_json(WORK / f'{name}.json') for name in ('feedback', 'scored'))
    for rec, n, split in ((feedback, 150, 'feedback'), (scored, 2400, 'scored')):
        if (rec['task'] != TRAJ or rec['reference_version'] != 'r3' or rec['cases'] != n
                or not rec['margin_pass'] or max(rec['max_s'].values()) > 4
                or not rec['improved'] or not 0 < rec['E'] < rec['W'] < rec['U']):
            raise ValueError('reference does not qualify on both partitions')
        if rec.get('weak_source') != OBM or rec['paired_max_error'] != verify_obm(rec, split)['paired_max_error']:
            raise ValueError('missing OBM equivalence measurement')
    if scored['previous'] != OLD_TRAJ:
        raise ValueError('not a comparison with the incumbent')
    return feedback, scored


def apply(changes, feedback, scored):
    old_public = read_json(baseline_path(TRAJ))
    store = Store(PUBLIC[TRAJ]['store'])
    if (old_public['job'] not in (feedback['previous_job'], feedback['job'])
            or store.active_baseline(TRAJ)['id'] not in (feedback['previous'], feedback['baseline'])):
        raise ValueError('feedback calibration changed during staging')
    spec_path = FAMILY / 'versions/v2/task.json'
    spec = read_json(spec_path)
    meta = read_json(FAMILY / 'meta.json')
    if spec['references']['strong'] not in ('repo:tasks/trajectory-covariance/references/r2/var',
                                            'repo:tasks/trajectory-covariance/references/r3/poisson'):
        raise ValueError('unexpected task version')
    old = {str(p.relative_to(ROOT)): read_json(p) for p in changes}
    if not (WORK / 'before.json').exists():
        write_json(WORK / 'before.json', dict(scores=old, public=old_public))
    for path, replacement in changes.items():
        if old[str(path.relative_to(ROOT))]['reference_suite'] == scored['suite']:
            continue
        if path.parent != TTS and not path.with_name('score.r2-anchor.json').exists():
            shutil.copy2(path, path.with_name('score.r2-anchor.json'))
        write_json(path, replacement)
    public = {key: feedback[key] for key in ('task', 'job', 'slot', 'reference_version', 'weak', 'strong',
                                             'weak_raw', 'strong_raw')}
    if old_public['job'] != feedback['job']:
        store.activate_baseline(TRAJ, feedback['baseline'])
        write_json(baseline_path(TRAJ), dict(public, created_utc=utc(), provisional=False))
    scale = runpy.run_path(str(ROOT / 'scripts/analyze/scale-curves.py'))
    if scale['anchor_suite'](TRAJ) != scored['suite']:
        with EVENTS.open('a') as stream:
            stream.write(json.dumps(dict(time=datetime.now().isoformat(timespec='seconds'), event='anchor',
                                         label=TRAJ, suite=scored['suite'])) + '\n')
    scale['prepare_store'](TRAJ)
    spec['references']['weak'] = OBM
    spec['references']['strong'] = 'repo:tasks/trajectory-covariance/references/r3/poisson'
    write_json(spec_path, spec)
    meta['baseline_md'] = (
        f"本机 2,400 例：弱参照 OBM 的 \\(U={scored['U']:.6f}\\)，得 0 分；"
        f"强参照 r3 的 \\(W={scored['E']:.6f}\\)，得 50 分。\n\n"
        "OBM 的 NumPy 实现与原 R 版本已在 150 个反馈和 2,400 个正式输入上逐例核对白化误差。"
        "r3 用配对矩的 Poisson 方程投影和收缩估计长期协方差。仅在 150 个反馈输入上按母链做五折选型。"
        "正式计分和时间点用原始白化误差重算，历史开发回执不变。见 `references/r3/RESULTS.md`。")
    meta['locations']['references'] = 'references/r3/obm/（弱参照）；references/r3/poisson/（强参照）；references/r1/、references/r2/（历史）'
    write_json(FAMILY / 'meta.json', meta)


def run(command):
    if command == 'audit':
        active = runpy.run_path(str(ROOT / 'scripts/analyze/scale-curves.py'))['anchor_suite'](TRAJ)
        if active != OLD_TRAJ and active != qualification()[1]['suite']:
            raise ValueError('unknown trajectory anchor')
        changes, report = prepare(active)
        if any(read_json(path)['reference_suite'] != active for path in changes):
            raise ValueError('mixed trajectory references in finals and TTS')
    else:
        public, scored = qualification()
        changes, report = prepare(scored['suite'])
        if any(not math.isclose(report[k], scored[t], abs_tol=1e-11) for k, t in (('U', 'U'), ('W', 'E'))):
            raise ValueError('new suite differs from its calibration')
        if command == 'stage':
            write_json(WORK / 'stage.json', report)
        elif command == 'apply':
            if read_json(WORK / 'stage.json') != report:
                raise ValueError('stage no longer matches the measurement')
            apply(changes, public, scored)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'stage', 'apply'))
    args = parser.parse_args()
    if not os.environ.get('LEASE_CPUSET'):
        parser.error('run in a single pinned lease, holding publish.lock for apply')
    run(args.command)
