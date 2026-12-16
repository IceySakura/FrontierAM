"""Validate conic suite/fill outcomes using the verifier's three-repeat verdict, never just repeat 1."""
import json
import math


def read(path):
    return json.loads(path.read_text())


def verified_cases(summary, requested, limits):
    """A valid early failure may include skipped later repeats; a success requires all three acceptances."""
    rows = summary.get('cases') or []
    ids = {r['case_id'] for r in rows}
    if (summary.get('valid_assessment') is not True or summary.get('scoring_version') != 'success-v2'
            or not ids or len(ids) != len(rows) or ids != set(requested) or len(ids) != len(requested)
            or not ids.issubset(limits)):
        raise ValueError('incomplete or mismatched conic shard')
    result = {}
    for r in rows:
        key = r['case_id']
        times = r['elapsed_seconds']
        counts = r['repeat_outcomes']
        if (r.get('valid_assessment') is not True or type(r.get('success')) is not bool
                or r['repeats_observed'] != 3 or sum(counts.values()) != 3 or len(times) != 3
                or any(not math.isfinite(t) or t < 0 for t in times) or r['time_limit_seconds'] != limits[key]):
            raise ValueError(f'{key}: invalid repeats, time or limit')
        if r['success'] and (counts.get('accepted') != 3 or max(times) > limits[key]
                             or r.get('status') not in ('solved', 'primal_infeasible', 'dual_infeasible')):
            raise ValueError(f'{key}: success without three timely, consistent verdicts')
        result[key] = r['success']
    return result


def merge(store, suites, submission, limits):
    """Only environment-lost shards may be filled; the first suite must cover the manifest exactly."""
    decisions = {}
    runtime = None
    for index, suite_id in enumerate(suites):
        suite = read(store / 'suites' / f'{suite_id}.json')
        if index == 0:
            runtime = suite['runtime_lock_sha256']
        if (suite['task'] != 'conic' or suite['submission'] != submission
                or not runtime or suite['runtime_lock_sha256'] != runtime):
            raise ValueError('mixed task, submission or runtime')
        remaining = set(limits) - set(decisions)
        for shard in suite['shards']:
            out = store / 'results' / shard['job']
            requested = read(out / 'spec.json')['case_ids']
            if len(set(requested)) != shard['cases'] or len(requested) != shard['cases'] or not set(requested) <= remaining:
                raise ValueError('duplicate or unexpected conic case')
            remaining.difference_update(requested)
            status = out / 'grade/grading_result.json'
            if not status.exists() or read(status).get('exit_status') != 'finished':
                continue
            record = read(out / 'result.json')
            if record['submission'] != submission or record['runtime_lock_sha256'] != runtime:
                raise ValueError('shard identity drift')
            summary = read(out / 'grade/verifier/summary.json')
            decisions.update(verified_cases(summary, requested, limits))
        if remaining:
            raise ValueError('incomplete conic partition')
    if set(decisions) != set(limits):
        raise ValueError('unmeasured conic cases remaining')
    return decisions
