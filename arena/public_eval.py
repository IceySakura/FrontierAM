"""Protocol v6.2 public-set evaluation: grade a source tree on a task's public set and compare it with the baseline.

The public-feedback graders are the formal ones sealed over public data (scripts/seal/prepare.py --conic-public-repeats,
FRONTIERAM_EXP2_SEAL with prepare_exponential_v2.py --repeats); they run in their own store, so nothing here touches
held-out data or formal results. `public-baseline` measures the reference once; `public-eval` grades one source tree
on all or part of the public set (sharded over the grading slots like a suite) and writes report.json / report.md.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from .store import Store, read_json, utc, write_json
from .tasks import TASKS, tar_directory

PUBLIC_TASKS = ('conic', 'exponential-v2')


def _abort_shard(store: Store, job: str) -> None:
    """Stop an unfinished shard: its systemd scope (the grading process tree) and its containers on the slot."""
    # The unit is a scope (arena/cli.py run_in_slot); without the suffix systemctl would look for a service.
    subprocess.run(['systemctl', 'stop', f'frontieram-grade-{job}.scope'], capture_output=True, timeout=120)
    spec_path = store.result_dir(job) / 'spec.json'
    if not spec_path.exists():
        return
    host = read_json(spec_path)['placement']['docker_host']
    names = subprocess.run(['docker', '--host', host, 'ps', '-aq', '--filter', 'name=nexus-conic-grade-',
                            '--filter', 'name=frontieram-final-', '--filter', 'name=frontieram-stage-'],
                           capture_output=True, text=True, timeout=60).stdout.split()
    if names:
        subprocess.run(['docker', '--host', host, 'rm', '-f', *names], capture_output=True, timeout=120)


def _harvest_conic(store: Store, job: str) -> dict:
    """Per-case repeat-1 records written so far inside a still-running conic verifier container."""
    grade = store.result_dir(job) / 'grade'
    config_path = grade / 'grading_config.json'
    if not config_path.exists():
        return {}
    config = read_json(config_path)
    target = grade / 'partial-verifier'
    shutil.rmtree(target, ignore_errors=True)
    subprocess.run(['docker', '--host', config['docker_host'], 'cp', f'nexus-conic-grade-{config["owner"]}:/logs/verifier',
                    str(target)], capture_output=True, timeout=120)
    records = {}
    for path in target.glob('cases/*/repeat-1/record.json'):
        record = read_json(path)
        records[record['case_id']] = record
    return records


def _grade_suite(task, store: Store, runtime: dict, *, submission: str | None, case_ids: list[str] | None,
                 cap: float | None = None) -> dict:
    """Queue the cases as shards on the grading slots (same partition as full-set runs) and grade them now.

    With a cap (seconds), shards still running at the cap are harvested for the cases they finished and stopped;
    record['partial'] then maps those jobs to their finished per-case results (conic records or exponential-v2
    aggregates) and the remaining cases count as not evaluated.
    """
    from .cli import cmd_suite, context, worker_loop

    layout, broker, _ = context()
    slots = ','.join(s['id'] for s in layout['slots'] if s['kind'] == 'grade')
    cases_file = None
    if case_ids:
        cases_file = store.root / 'public-eval-cases.json'
        cases_file.write_text(json.dumps(sorted(case_ids)))
    record = cmd_suite(Namespace(store=store.root, task=task.name, shards=len(slots.split(',')), slots=slots,
                                 isolation='shared', hold=False, cases=str(cases_file) if cases_file else None,
                                 reference=submission is None, submission=submission))
    jobs = [shard['job'] for shard in record['shards']]
    args = Namespace(task=[task.name], drain=True)
    stop = threading.Event()
    started = time.monotonic()
    # Daemon threads: after a cap the process may exit while a worker still waits for a slot (cmd_public_eval).
    threads = {job: threading.Thread(target=worker_loop, args=(layout, broker, runtime, store, args, stop, [job]),
                                     daemon=True) for job in jobs}
    for thread in threads.values():
        thread.start()
    deadline = None if cap is None else started + cap
    while any(t.is_alive() for t in threads.values()) and (deadline is None or time.monotonic() < deadline):
        time.sleep(2)
    unfinished = [job for job, thread in threads.items() if thread.is_alive()]
    record['partial'] = {}
    record['unfinished'] = unfinished
    if unfinished:
        stop.set()
        for job in unfinished:
            if task.name == 'conic':
                record['partial'][job] = _harvest_conic(store, job)
            else:
                report = store.result_dir(job) / 'grade/evaluation.json'
                record['partial'][job] = read_json(report).get('aggregates', {}) if report.exists() else {}
            _abort_shard(store, job)
        say_partial = {job: len(found) for job, found in record['partial'].items()}
        print(json.dumps({'event': 'public_eval_cap', 'cap_s': cap, 'harvested_cases': say_partial}), flush=True)
    return record


def _finish_capped(store: Store, record: dict) -> None:
    """After a capped evaluation is reported: stop shards that started late, retire their jobs, exit at once."""
    for _ in range(3):
        for job in record.get('unfinished') or []:
            _abort_shard(store, job)
        time.sleep(5)
    for job in record.get('unfinished') or []:
        for state in ('pending', 'running'):
            path = store.root / 'jobs' / state / f'{job}.json'
            if path.exists():
                data = read_json(path)
                data['aborted'] = 'v6.2 test evaluation reached its cap'
                write_json(store.root / 'jobs/failed' / f'{job}.json', data)
                path.unlink()
    os._exit(0)


def _shards(store: Store, record: dict):
    for shard in record['shards']:
        result = store.result_dir(shard['job'])
        metrics = result / 'grade/metrics.json'
        yield shard['job'], result, read_json(metrics) if metrics.exists() else None


def conic_rows(store: Store, record: dict) -> tuple[dict, list[str]]:
    rows, missing = {}, []
    for job, result, metrics in _shards(store, record):
        if not metrics or metrics.get('success_rate') is None:
            missing.append(job)
            continue
        for case in metrics['cases']:
            reasons = []
            for path in sorted((result / 'grade/verifier/cases' / case['case_id']).glob('repeat-*/record.json')):
                run = read_json(path)
                reasons.append(run.get('reason'))
            elapsed = [t for t in case.get('elapsed_seconds') or [] if t is not None]
            rows[case['case_id']] = {
                'id': case['case_id'], 'group': case['group'], 'limit_s': case['time_limit_seconds'],
                'solved': bool(case['success']), 'status': case.get('status'),
                'seconds': max(elapsed) if elapsed else None,
                'reason': None if case['success'] else next((r for r in reasons if r not in (None, 'solved_verified')),
                                                             reasons[0] if reasons else None),
            }
    return rows, missing


def exp2_parts(store: Store, record: dict) -> tuple[dict, list[str]]:
    parts, missing = {}, []
    for job, _, metrics in _shards(store, record):
        if not metrics:
            missing.append(job)
            continue
        for name, part in metrics['parts'].items():
            merged = parts.setdefault(name, {'status': 'ok', 'aggregates': {}, 'reasons': []})
            if part.get('status') != 'ok':
                merged['status'] = part.get('status')
                merged['reasons'].append(part.get('reason'))
                continue
            merged['aggregates'].update(part['aggregates'])
    return parts, missing


# Zero point of the formal rule (2026-11-26): the weak HiGHS anchor (tasks/conic/references/weak-highs/) solves 49 of the
# 145 v3 public feedback cases, where the reference solves 111 (var/stores/store-public-conic/r2-tuning/
# weak-highs-public-rep1.json, 12-01). Callers pass only the two rates, so the zero point is this ratio times the
# reference rate of the evaluated cases: exactly 49/145 on the whole feedback set.
CONIC_P0_RATIO = 49 / 111


def conic_score(p: float, p_b: float) -> float:
    """The formal conic mapping (weak anchor 0, reference 50, all solved 100) anchored to the public reference rate."""
    if p_b <= 0:
        return 100.0 if p > 0 else 50.0
    p_0 = CONIC_P0_RATIO * p_b
    if p <= p_0:
        return 0.0
    if p <= p_b:
        return 50 * (p - p_0) / (p_b - p_0)
    return 100.0 if p_b >= 1 else 50 + 50 * (p - p_b) / (1 - p_b)


def baseline_path(store: Store, task: str) -> Path:
    return store.root / 'public-baselines' / f'{task}.json'


def cmd_public_baseline(args) -> None:
    from .runtime import load_runtime

    store, runtime, task = Store(args.store), load_runtime(), TASKS[args.task]
    if baseline_path(store, task.name).exists() and not args.replace:
        raise SystemExit(f'{task.name} already has a public baseline; pass --replace to measure another')
    if args.from_suite:  # re-summarise an already graded reference suite, e.g. after a scorer-side correction
        record = read_json(store.root / 'suites' / f'{args.from_suite}.json')
        if not record.get('reference'):
            raise SystemExit(f'{args.from_suite} is not a reference suite')
    else:
        record = _grade_suite(task, store, runtime, submission=None, case_ids=None)
    if task.name == 'conic':
        rows, missing = conic_rows(store, record)
        summary = {'cases': len(rows), 'solved': sum(r['solved'] for r in rows.values())}
    else:
        parts, missing = exp2_parts(store, record)
        _, winners, uncovered = task.virtual_best({'parts': parts})
        summary = {'cases': len(task.cases()), 'uncovered': uncovered,
                   'wins': {m: list(winners.values()).count(m) for m in parts}}
        if uncovered:
            missing.append(f'uncovered:{len(uncovered)}')
    baseline = {'task': task.name, 'suite': record['id'], 'created_utc': utc(), 'complete': not missing,
                'missing': missing, 'runtime_lock_sha256': runtime['lock_sha256'], **summary}
    write_json(baseline_path(store, task.name), baseline)
    print(json.dumps(baseline, indent=1))


def _select(task, runtime, groups: list[str] | None, cases: list[str] | None) -> list[dict]:
    if task.name == 'conic':
        universe = [{'id': c['id'], 'group': c['group']} for c in task.suite(runtime)]
    else:
        universe = [{'id': c['id'], 'group': c['family']} for c in task.cases()]
    chosen = [c for c in universe if (not groups or c['group'] in groups) and (not cases or c['id'] in cases)]
    unknown = set(cases or ()) - {c['id'] for c in universe}
    if unknown or not chosen:
        raise SystemExit(f'no such public cases or groups: {sorted(unknown)[:5] or groups}')
    return chosen


def cmd_public_eval(args) -> None:
    from .runtime import load_runtime

    store, runtime, task = Store(args.store), load_runtime(), TASKS[args.task]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    baseline = read_json(baseline_path(store, task.name))
    if not baseline['complete']:
        raise SystemExit('the public baseline is incomplete')
    selection = _select(task, runtime, args.groups.split(',') if args.groups else None,
                        args.cases.split(',') if args.cases else None)
    ids = [c['id'] for c in selection]
    submission_id, directory = store.new_submission(task.name, {'origin': 'public-eval', 'label': args.label})
    tar_directory(Path(args.source).resolve(), directory / 'incoming.tar')
    stage = directory / 'stage'
    try:
        task.stage(runtime, directory / 'incoming.tar', stage)
    except Exception as error:  # the formal staging rejects the archive: the same verdict a formal submission gets
        report = {'task': task.name, 'status': 'invalid_submission', 'reason': str(error)[:500], 'cases': []}
        write_json(out / 'report.json', report)
        (out / 'report.md').write_text(f'# Public evaluation\n\nInvalid submission: {report["reason"]}\n')
        print(json.dumps({k: v for k, v in report.items() if k != 'cases'}))
        return
    shutil.move(stage / 'source.tar', directory / 'source.tar')
    shutil.move(stage / 'source_manifest.json', directory / 'source_manifest.json')
    shutil.rmtree(stage)
    (directory / 'incoming.tar').unlink()
    store.update_submission(submission_id, status='frozen')
    record = _grade_suite(task, store, runtime, submission=submission_id,
                          case_ids=None if len(ids) == len(_select(task, runtime, None, None)) else ids,
                          cap=args.cap)
    reference = read_json(store.root / 'suites' / f'{baseline["suite"]}.json')
    report = (conic_report if task.name == 'conic' else exp2_report)(task, store, record, reference, ids)
    report.update(task=task.name, suite=record['id'], submission=submission_id, created_utc=utc(),
                  subset=len(ids) != len(_select(task, runtime, None, None)), cap_s=args.cap,
                  capped=bool(record.get('partial')))
    write_json(out / 'report.json', report)
    (out / 'report.md').write_text(render(report))
    print(json.dumps({k: v for k, v in report.items() if k not in ('cases', 'groups')}), flush=True)
    if record.get('unfinished'):
        _finish_capped(store, record)


def conic_report(task, store, record, reference, ids) -> dict:
    rows, missing = conic_rows(store, record)
    base, _ = conic_rows(store, reference)
    partial = record.get('partial') or {}
    missing = [job for job in missing if job not in partial]
    if missing:
        return {'status': 'unmeasured', 'reason': f'grading incomplete: {missing}', 'cases': list(rows.values())}
    for found in partial.values():
        for case_id, run in found.items():
            rows[case_id] = {'id': case_id, 'group': base[case_id]['group'], 'limit_s': run.get('time_limit_seconds'),
                             'solved': run.get('outcome') == 'accepted', 'status': run.get('status'),
                             'seconds': run.get('elapsed_seconds'),
                             'reason': None if run.get('outcome') == 'accepted' else run.get('reason')}
    not_evaluated = [i for i in ids if i not in rows]
    ids = [i for i in ids if i in rows]
    if not ids:
        return {'status': 'unmeasured', 'reason': 'no case finished within the cap', 'cases': [],
                'not_evaluated': not_evaluated}
    groups: dict[str, dict] = {}
    for case_id in ids:
        row, ref = rows[case_id], base[case_id]
        row.update(baseline_solved=ref['solved'], baseline_seconds=ref['seconds'])
        group = groups.setdefault(row['group'], {'cases': 0, 'solved': 0, 'baseline_solved': 0})
        group['cases'] += 1
        group['solved'] += row['solved']
        group['baseline_solved'] += ref['solved']
    p = sum(rows[i]['solved'] for i in ids) / len(ids)
    p_b = sum(base[i]['solved'] for i in ids) / len(ids)
    return {'status': 'ok', 'success_rate': p, 'baseline_success_rate': p_b, 'score': conic_score(p, p_b),
            'repeats': 1, 'groups': groups, 'cases': [rows[i] for i in ids], 'not_evaluated': not_evaluated,
            'note': 'One repeat per case; the formal evaluation runs three and needs all three to pass.'
                    + (f' {len(not_evaluated)} cases were not evaluated before the cap; rates and score cover the '
                       f'evaluated cases only.' if not_evaluated else '')}


def exp2_report(task, store, record, reference, ids) -> dict:
    parts, missing = exp2_parts(store, record)
    panel, _ = exp2_parts(store, reference)
    partial = record.get('partial') or {}
    missing = [job for job in missing if job not in partial]
    if partial:
        candidate = parts.setdefault('candidate', {'status': 'ok', 'aggregates': {}, 'reasons': []})
        for found in partial.values():
            candidate['aggregates'].update(found)
    candidate = parts.get('candidate')
    if missing or candidate is None:
        return {'status': 'unmeasured', 'reason': f'grading incomplete: {missing}', 'cases': []}
    not_evaluated = [i for i in ids if i not in candidate['aggregates']] if partial else []
    ids = [i for i in ids if i not in set(not_evaluated)]
    if not ids:
        return {'status': 'unmeasured', 'reason': 'no case finished within the cap', 'cases': [],
                'not_evaluated': not_evaluated}
    cases = [c for c in task.cases() if c['id'] in set(ids)]
    if candidate['status'] != 'ok':
        return {'status': 'invalid_submission', 'score': 0.0, 'reason': candidate['reasons'], 'cases': []}
    best, winners, uncovered = task.virtual_best({'parts': panel})
    scoring = task.scoring()
    if any(c['role'] == 'scored' for c in cases):
        result = scoring.score_submission(cases, candidate['aggregates'], {c['id']: best[c['id']] for c in cases})
    else:  # controls only: the scorer needs a scored session for R, so report per-case verdicts without a score
        verdicts = {}
        for c in cases:
            record = candidate['aggregates'].get(c['id'])
            verdict = dict(scoring.validate_measurement(record, scenario=c['scenario']))
            if verdict['valid']:
                verdict.update(time_seconds=record['time_seconds'],
                               relative_time=record['time_seconds'] / best[c['id']]['time_seconds'])
            verdict['reference_time_seconds'] = best[c['id']]['time_seconds']
            verdicts[c['id']] = verdict
        failed = {k: v.get('reason') for k, v in verdicts.items() if not v['valid']}
        result = {'status': 'ok' if not failed else 'invalid_submission', 'score': None, 'relative_time': None,
                  'failed_cases': failed, 'case_results': verdicts}
    rows, groups = [], {}
    for case in cases:
        verdict = result['case_results'][case['id']]
        row = {'id': case['id'], 'family': case['family'], 'mother': case['mother'], 'scenario': case['scenario'],
               'precision': case['precision'], 'role': case['role'], 'valid': verdict['valid'],
               'reason': None if verdict['valid'] else verdict.get('reason'),
               'seconds': verdict.get('time_seconds'), 'baseline_seconds': verdict.get('reference_time_seconds'),
               'baseline_method': winners.get(case['id']), 'relative_time': verdict.get('relative_time')}
        rows.append(row)
        group = groups.setdefault(case['family'], {'cases': 0, 'valid': 0, 'log_ratios': []})
        group['cases'] += 1
        group['valid'] += row['valid']
        if row['relative_time']:
            group['log_ratios'].append(math.log(row['relative_time']))
    for group in groups.values():
        ratios = group.pop('log_ratios')
        group['geometric_relative_time'] = math.exp(sum(ratios) / len(ratios)) if ratios else None
    return {'status': result['status'], 'score': result['score'], 'relative_time': result['relative_time'],
            'failed_cases': result['failed_cases'], 'repeats': 1, 'groups': groups, 'cases': rows,
            'not_evaluated': not_evaluated,
            'note': 'One timed repeat per case (the formal evaluation takes the median of three). relative_time is '
                    'your time over the fastest published panel method on that case.'}


def render(report: dict) -> str:
    lines = [f'# Public evaluation ({report["task"]})', '']
    if report['status'] not in ('ok', 'invalid_submission'):
        return '\n'.join(lines + [f'Not measured: {report.get("reason")}', ''])
    score = report.get('score')
    lines += [f'- status: **{report["status"]}**', f'- public-set score (100-point scale, baseline = 50): **{score:.1f}**'
              if score is not None else '- public-set score: none',
              f'- cases evaluated: {len(report["cases"])}' + (' (subset)' if report.get('subset') else ''),
              f'- note: {report.get("note", "")}', '']
    if report.get('not_evaluated'):
        lines += [f'Not evaluated before the {int(report.get("cap_s") or 0) // 60}-minute cap ({len(report["not_evaluated"])}): '
                  + ', '.join(report['not_evaluated']), '']
    if report['task'] == 'conic':
        lines += [f'Solved {report["success_rate"]:.3f} of the evaluated cases; the baseline solved '
                  f'{report["baseline_success_rate"]:.3f} of the same cases.', '',
                  '| group | cases | you solved | baseline solved |', '| --- | --- | --- | --- |']
        lines += [f'| {g} | {v["cases"]} | {v["solved"]} | {v["baseline_solved"]} |' for g, v in sorted(report['groups'].items())]
        lines += ['', '| case | group | limit s | you | your max s | reason | baseline | baseline max s |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in report['cases']:
            lines.append(f'| {r["id"]} | {r["group"]} | {r["limit_s"]} | {"solved" if r["solved"] else "failed"} | '
                         f'{_num(r["seconds"])} | {r["reason"] or ""} | {"solved" if r["baseline_solved"] else "failed"} | '
                         f'{_num(r["baseline_seconds"])} |')
    else:
        if report.get('failed_cases'):
            lines += ['Failed cases (any failure makes the formal submission score 0):', '']
            lines += [f'- {k}: {v}' for k, v in sorted(report['failed_cases'].items())] + ['']
        lines += ['| family | cases | valid | geometric mean of your time / fastest panel time |', '| --- | --- | --- | --- |']
        lines += [f'| {g} | {v["cases"]} | {v["valid"]} | {_num(v["geometric_relative_time"])} |'
                  for g, v in sorted(report['groups'].items())]
        lines += ['', '| case | role | valid | reason | your s | fastest panel s | panel method | ratio |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in report['cases']:
            lines.append(f'| {r["id"]} | {r["role"]} | {r["valid"]} | {r["reason"] or ""} | {_num(r["seconds"])} | '
                         f'{_num(r["baseline_seconds"])} | {r["baseline_method"]} | {_num(r["relative_time"])} |')
    return '\n'.join(lines) + '\n'


def _num(value) -> str:
    return '' if value is None else f'{value:.3g}'
