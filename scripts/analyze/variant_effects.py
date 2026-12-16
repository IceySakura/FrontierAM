"""Compare the preregistered data pilots to the matching frozen programs. Never publish a pilot as a board result.

Usage: .venv-ops/bin/python scripts/analyze/variant_effects.py FAMILY [FAMILY ...]
Writes aggregate, non-case-level results to the local campaign folder. Missing measurements abort the comparison.
"""
import argparse
import itertools
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.grade.conic_repeats import verified_cases
from scripts.grade.experiment_panel import MODELS, SETTINGS, old_score, panel, read
from scripts.seal.experiment_challenges import STUDIES, arm_options, directory
from scripts.seal.experiment_variants import PLANS, home

FORMAL = ROOT / 'var/stores/store-v63'
BOOTSTRAPS = 4096
LINEAR = 'E>=U: 0; W<=E<U: 50*(U-E)/(U-W); E<W: 100-50*E/W'
PAIRED = 'G>=0: 50+25*G; G<0: max(0,50*(G-G0)/(-G0))'
SUCCESS = 'p<=p0: 0; p0<p<=pB: 50*(p-p0)/(pB-p0); p>pB: 50+50*(p-pB)/(1-pB)'


def linear(e, u, w):
    if not (math.isfinite(e) and 0 <= e and u > w > 0):
        raise ValueError('invalid metric or anchors')
    return 0. if e >= u else 50 * (u - e) / (u - w) if e >= w else 100 - 50 * e / w


def gain_scores(losses, ref):
    """The four dimensions are equally populated in both versions."""
    if set(losses) != set(ref):
        raise ValueError('unpaired case IDs')
    return {key: min(2., max(-2., ref[key] - value)) for key, value in losses.items()}


def conic_score(p, p0, pb):
    if not (0 <= p <= 1 and 0 <= p0 < pb < 1):
        raise ValueError('invalid conic rates')
    return 0. if p <= p0 else 50 * (p - p0) / (pb - p0) if p <= pb else 50 + 50 * (p - pb) / (1 - pb)


def invalid():
    return {'status': 'invalid_submission', 'raw': 'invalid submission', 'mapping': 'invalid submission: 0', 'score': 0.}


def spread(scores):
    low, high = np.quantile(scores, [.25, .75], method='linear')
    return {'iqr': float(high - low), 'sd': statistics.pstdev(scores),
            'zeros': scores.count(0.), 'n': len(scores)}


def paired_draws(matrix, strata, draw_size=None):
    """Paired, stratified resampling; no independence assumption between two algorithms on the same input."""
    if not matrix or any(set(values) != set(strata) for values in matrix.values()):
        raise ValueError('missing or unaligned observations')
    rng = np.random.default_rng(20261216)
    names = sorted(matrix)
    samples = np.zeros((BOOTSTRAPS, len(names)))
    draw_size = len(strata) if draw_size is None else draw_size
    for group in sorted(set(strata.values())):
        keys = sorted(k for k in strata if strata[k] == group)
        values = np.array([[matrix[name][key] for name in names] for key in keys])
        if not np.isfinite(values).all():
            raise ValueError('non-finite observation')
        n = len(keys)
        count, remainder = divmod(n * draw_size, len(strata))
        if remainder or count <= 0:
            raise ValueError('requested draw size would change stratum proportions')
        draws = rng.multinomial(count, np.full(n, 1 / n), size=BOOTSTRAPS)
        samples += draws @ values / draw_size
    return samples


def separated(matrix, strata, draw_size=None):
    samples = paired_draws(matrix, strata, draw_size)
    count = 0
    for i, j in itertools.combinations(range(len(matrix)), 2):
        lo, hi = np.quantile(samples[:, i] - samples[:, j], [.025, .975])
        count += int(lo > 0 or hi < 0)
    return {'pairs': math.comb(len(matrix), 2), 'nonzero_95pct': count}


def continuum_validation(root):
    """Compare the two frozen extrapolators on exactly the same pilot in the task image."""
    strata = read(root / 'pilot-labels.json')
    records = [read(root / p) for p in ('replay/weak.json', 'replay/strong.json', 'controls/tuned-validation/pilot.json')]
    if len(strata) != 144 or any(r['status'] != 'ok' or r['cases'] != 144 or set(r['losses']) != set(strata)
                                 for r in records):
        raise ValueError('three complete matched measurements required')
    weak, base, tuned = (r['losses'] for r in records)
    u, w, e = (statistics.fmean(x.values()) for x in (weak, base, tuned))
    delta = {k: tuned[k] - base[k] for k in strata}
    samples = paired_draws({'delta': delta}, strata)[:, 0]
    return dict(cases=len(delta), U=u, W=w, E=e, mapping=LINEAR, score=linear(e, u, w), reference=50, maximum=100,
                change=e-w, error_ratio=10**(e-w), paired_95=np.quantile(samples, [.025, .975]).tolist(),
                improved=sum(v < 0 for v in delta.values()), tied=sum(v == 0 for v in delta.values()),
                max_times=[r['max_wall_s'] for r in records], reserve_pass=all(r['max_wall_s'] <= 48 for r in records))


def cubature_validation(root):
    labels = read(root / 'pilot-labels.json')
    weak, strong = (read(root / f'replay/{arm}.json')['losses'] for arm in ('weak', 'strong'))
    if set(weak) != set(labels) or set(strong) != set(labels) or len(labels) != 128:
        raise ValueError('incomplete v7 controls')
    result = {}
    for dimension in ('all', '2', '3', '5', '8'):
        keys = [k for k, label in labels.items() if dimension == 'all' or label.split('/')[0] == dimension]
        result[dimension] = dict(n=len(keys), wins=sum(strong[k] < weak[k] for k in keys),
                                 below_point_two=sum(weak[k] - strong[k] < .2 for k in keys),
                                 hits=[sum(loss[k] <= -4 for k in keys) for loss in (weak, strong)],
                                 mean_log10=[statistics.fmean(loss[k] for k in keys) for loss in (weak, strong)])
    return dict(by_dimension=result, order=['weak', 'strong'], threshold=1e-4)


def controls(family, retuned=False, *, challenge=False):
    task = f'{family}-{PLANS[family][0]}'
    folder = FORMAL / 'baselines' / task
    active = (folder / 'ACTIVE').read_text().strip()
    root = directory(family, challenge)
    size = STUDIES[family][1][2] if challenge else PLANS[family][2][2]
    # A data-only comparison must retain its original reference after a board rescore.
    selected = active
    calibration = home(family) / 'controls/parent-r4/scored.json'
    if family == 'continuum-estimation' and calibration.exists():
        selected = read(calibration)['baseline' if retuned or challenge else 'previous']
    if challenge and family == 'blackbox-cubature':
        selected = read(home(family) / 'comparison.json')['controls']['base']
    base = read(folder / selected / 'baseline.json')
    if not base['qualified'] or base['task'] != task:
        raise ValueError('missing on-host control measurements')
    parts = base['metrics']['parts']
    control = {}
    for key in ('weak', 'strong'):
        path = root / 'replay' / f'{key}.json'
        if retuned and key == 'strong':
            variant = {'continuum-estimation': 'r4', 'fluorescence-deconvolution': 'r4-fast'}[family]
            path = home(family) / 'controls' / variant / 'pilot.json'
        result = read(path)
        if result['status'] != 'ok' or result['cases'] != size or len(result['losses']) != size:
            raise ValueError('incomplete pilot control')
        control[key] = result
    expected = set(read(root / 'pilot-labels.json'))
    if any(set(c['losses']) != expected for c in control.values()):
        raise ValueError('pilot controls differ from the planned observations')
    if family == 'blackbox-cubature':
        before = {k: cube_errors(parts[k]) for k in control}
        after = {k: control[k]['losses'] for k in control}
        old, new = [statistics.fmean(gain_scores(pair['weak'], pair['strong']).values()) for pair in (before, after)]
        if not old < 0 or not new < 0:
            raise ValueError('unordered cubature anchors')
        refs = (before['strong'], after['strong'])
        anchors = ({'G0': old, 'G50': 0}, {'G0': new, 'G50': 0})
    else:
        refs = (None, None)
        anchors = ({'U': parts['weak']['raw_error'], 'W': parts['strong']['raw_error']},
                   {'U': statistics.fmean(control['weak']['losses'].values()),
                    'W': statistics.fmean(control['strong']['losses'].values())})
    limit = read(ROOT / 'tasks' / family / 'versions' / PLANS[family][0] / 'task.json')['case_limit_s']
    timing = {name: arm['max_wall_s'] for name, arm in control.items()}
    return anchors, refs, {'base': selected, 'active': active, 'pilot_max_seconds': timing, 'margin_limit': 0.8 * limit,
                           'margin_pass': all(t <= 0.8 * limit for t in timing.values())}


def cube_errors(part):
    rows = part['rows']
    if len(rows) != 256 or any(not r['ok'] for r in rows) or set(Counter(r['dimension'] for r in rows).values()) != {64}:
        raise ValueError('missing dimension or cubature case')
    return {r['id']: min(0., max(-15., r['log10_rel_error'])) for r in rows}


def before_losses(family, record):
    if not record or record['candidate']['status'] != 'ok':
        if record and record['candidate']['status'] != 'submission_failure':
            raise ValueError('old program is unmeasured')
        return None, None
    path = FORMAL / 'results' / record['id'] / 'grade/candidate'
    if family == 'continuum-estimation':
        rows = read(path / 'summary.json')['per_case']
        return ({r['case_id']: 12 + math.log10(r['loss']) for r in rows}, {r['case_id']: 'iid' for r in rows})
    if family == 'fluorescence-deconvolution':
        rows = read(path / 'records.json')
        return ({r['case_id']: min(1., r['nmse']) for r in rows}, {r['case_id']: r['stratum'] for r in rows})
    return cube_errors(record['candidate']), {r['id']: r['dimension'] for r in record['candidate']['rows']}


def measure(losses, ref, anchors):
    if losses is None:
        return invalid(), None
    if ref is not None:
        observations = gain_scores(losses, ref)
        g, g0 = statistics.fmean(observations.values()), anchors['G0']
        s = 50 + 25 * g if g >= 0 else max(0., 50 * (g - g0) / (-g0))
        return {'status': 'ok', 'raw': {'G': g}, **anchors, 'mapping': PAIRED, 'score': s}, observations
    e = statistics.fmean(losses.values())
    return {'status': 'ok', 'raw': {'E': e}, **anchors, 'mapping': LINEAR,
            'score': linear(e, anchors['U'], anchors['W'])}, losses


def continuous(family, records, retuned=False, iterations_only=False, *, challenge=False):
    root = directory(family, challenge)
    anchors, refs, controls_info = controls(family, retuned, challenge=challenge)
    strata = read(root / 'pilot-labels.json')
    cells, paired = {}, {}
    original = None
    for key, _, row in records:
        before, groups = before_losses(family, old_score(family, row))
        if groups:
            if original and original != groups:
                raise ValueError('different case assignment across original runs')
            original = groups
        pilot = read(root / 'replay' / f'{key}.json')
        if (pilot['status'] not in ('ok', 'submission_failure', 'invalid_submission')
                or pilot.get('submission', row['submission']) != row['submission']):
            raise ValueError(f'{key}: unmeasured or mismatched source')
        after = pilot['losses'] if pilot['status'] == 'ok' else None
        if after is not None and set(after) != set(strata):
            raise ValueError(f'{key}: incomplete pilot')
        a, old_values = measure(before, refs[0], anchors[0])
        b, new_values = measure(after, refs[1], anchors[1])
        if controls_info['base'] == controls_info['active'] and abs(a['score'] - row['score']) > 0.00051:
            raise ValueError(f'{key}: original score cannot be reproduced')
        cells[key] = {'attempt': row['attempt'], 'submission': row['submission'], 'base': a, 'pilot': b}
        if old_values and new_values:
            paired[key] = (old_values, new_values)
    matched = challenge or family == 'blackbox-cubature'
    return summarize(cells, paired, (original, strata), controls_info, iterations_only=iterations_only,
                     matched_size=min(len(original), len(strata)) if matched else None)


def summarize(cells, paired, strata, controls_info, *, iterations_only=False, matched_size=None):
    result = {'controls': controls_info, 'settings': {}, 'cells': cells}
    for setting in (('iterative',) if iterations_only else SETTINGS):
        keys = [f'{m}-{setting}' for m in MODELS]
        valid = [k for k in keys if k in paired]
        leaders = sorted(valid, key=lambda k: -cells[k]['base']['score'])[:3]
        stats = {}
        for i, arm in enumerate(('base', 'pilot')):
            metrics = spread([cells[k][arm]['score'] for k in valid])
            metrics['invalid'] = sum(cells[k][arm]['status'] != 'ok' for k in keys)
            if strata is not None:
                metrics.update(separated({k: paired[k][i] for k in valid}, strata[i]))
                metrics['base_top3'] = separated({k: paired[k][i] for k in leaders}, strata[i])
                if matched_size is not None:
                    # Separate sensitivity analysis; the preregistered full-pool diagnostic above is unchanged.
                    if matched_size == len(strata[i]):
                        metrics['matched_draw'] = {k: metrics[k] for k in ('pairs', 'nonzero_95pct', 'base_top3')}
                        metrics['matched_draw']['size'] = matched_size
                    else:
                        same = separated({k: paired[k][i] for k in valid}, strata[i], matched_size)
                        top = separated({k: paired[k][i] for k in leaders}, strata[i], matched_size)
                        metrics['matched_draw'] = dict(size=matched_size, **same, base_top3=top)
            stats[arm] = metrics
        result['settings'][setting] = stats
    return result


def conic(records):
    directory = home('conic')
    measured = read(directory / 'replay/index.json')
    labels = read(directory / 'pilot-labels.json')
    ids = set(labels)
    manifest = read(ROOT / '.runtime-conic-v3/tasks/conic/original/tests/private/data/manifest.json')['instances']
    limits = {r['id']: r['time_limit_seconds'] for r in manifest}
    weak = read(FORMAL / 'suites/suite-conic-20261126T100025Z-507120.report.json')
    if (not weak['complete'] or len(limits) != 650 or len(manifest) != 650 or len(labels) != 120
            or len(weak['cases']) != 650 or set(limits) != {c['case_id'] for c in weak['cases']}):
        raise ValueError('invalid existing conic calibration')
    # In the frozen v3 time-budget policy exactly the unsolved cases have the fallback limit.
    n0, nb = weak['successes'], sum(r['time_limit_seconds'] != 18. for r in manifest)
    stage = directory / 'replay'
    pilot = read(stage / 'task/tests/private/data/manifest.json')['instances']
    pilot_limits = {r['id']: r['time_limit_seconds'] for r in pilot}
    if set(pilot_limits) != ids or len(pilot) != len(ids):
        raise ValueError('incomplete conic pilot')

    def count(label):
        arm = measured[label]
        rows = arm['cases']
        if arm['status'] != 'ok' or len(rows) != len(ids) or {r['case_id'] for r in rows} != ids:
            raise ValueError(f'{label}: incomplete conic pilot')
        out = stage / 'store/results' / arm['job']
        verified = verified_cases(read(out / 'grade/verifier/summary.json'), ids, pilot_limits)
        if verified != {r['case_id']: r['success'] for r in rows}:
            raise ValueError(f'{label}: three-repeat verdict mismatch')
        return sum(verified.values())

    weak_extra, strong_extra = count('weak'), count('strong')
    totals = (len(manifest), len(manifest) + len(ids))
    hits = ((n0, nb), (n0 + weak_extra, nb + strong_extra))
    cells, paired = {}, {}
    for key, archive, row in records:
        old = old_score('conic', row)
        if archive is None:
            if measured[key]['status'] != 'invalid_submission':
                raise ValueError('invalid submission changed status')
            cells[key] = {'attempt': row['attempt'], 'base': invalid(), 'pilot': invalid()}
            continue
        if (not old['complete'] or old['cases'] != totals[0]
                or not math.isclose(old['p0'], n0 / totals[0]) or not math.isclose(old['p_B'], nb / totals[0])):
            raise ValueError(f'{key}: incomplete conic score or anchor mismatch')
        addon = count(key)
        cell = {'attempt': row['attempt'], 'submission': row['submission'],
                'addon_successes': addon, 'net_over_highs': addon - weak_extra}
        for index, arm in enumerate(('base', 'pilot')):
            n = totals[index]
            solved = old['successes'] + index * addon
            p, p0, pb = solved / n, hits[index][0] / n, hits[index][1] / n
            cell[arm] = {'status': 'ok', 'raw': {'p': p, 'successes': solved, 'cases': n},
                         'p0': p0, 'pB': pb, 'mapping': SUCCESS, 'score': conic_score(p, p0, pb)}
        if abs(cell['base']['score'] - row['score']) > 0.00051:
            raise ValueError(f'{key}: original conic score cannot be reproduced')
        cells[key], paired[key] = cell, True
    return summarize(cells, paired, None, {'base': hits[0], 'addon': [weak_extra, strong_extra], 'counts': totals})


def compare(family, retuned=False, iterations_only=False, *, challenge=False):
    if retuned and family not in ('continuum-estimation', 'fluorescence-deconvolution'):
        raise ValueError(f'no alternate anchor for {family}')
    if challenge and (retuned or family not in STUDIES):
        raise ValueError('no matching second-round comparison')
    root = directory(family, challenge)
    snapshot = directory(family, challenge or 'initial') / 'frozen-panel.json' if family in STUDIES else None
    # The v4 feedback repair replaces two live rows, never the programs used in either pilot.
    records = list(panel(family, snapshot=snapshot if challenge or (snapshot and snapshot.exists()) else None))
    if iterations_only:
        if not challenge and family != 'blackbox-cubature':
            raise ValueError('matched iterative interim report is specific to cubature')
        records = [record for record in records if record[0].endswith('-iterative')]
    result = conic(records) if family == 'conic' else continuous(family, records, retuned, iterations_only,
                                                               challenge=challenge)
    versions = [PLANS[family][0], STUDIES[family][0] if challenge else PLANS[family][1]]
    result.update(family=family, versions=versions, role='frozen replay diagnostic only',
                  retuned=retuned, reference_score=50, maximum_score=100)
    dest = root / ('comparison-retuned.json' if retuned else 'comparison.json')
    if challenge or family == 'blackbox-cubature':
        result.update(draws=BOOTSTRAPS, rng_seed=20261216)
    if challenge:
        result['arm'] = challenge
    if challenge == 'coupled':
        check = continuum_validation if family == 'continuum-estimation' else cubature_validation
        result['reference_validation'] = check(root)
    if iterations_only:
        dest = root / 'comparison-iterative.json'
        result['scope'] = 'iterative only before feedback repairs'
    dest.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'cells'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('families', nargs='+', choices=sorted(PLANS))
    parser.add_argument('--retuned', action='store_true', help='Separate follow-up with the frozen engineering candidates')
    parser.add_argument('--iterations-only', action='store_true', help='Cubature pilot before the single runs end')
    arm_options(parser)
    args = parser.parse_args()
    for family in args.families:
        compare(family, args.retuned, args.iterations_only, challenge=args.challenge)
