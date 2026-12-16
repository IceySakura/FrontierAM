"""Feedback, sample and offline replay must agree with the paired v4 driver."""
import importlib.util
import json
from pathlib import Path

import pytest

import arena.tasks  # register the task drivers before importing public_v63
from arena.operator_drivers.blackbox_cubature import gain, score_100
from arena.public_v63 import _cubature, mapped

ROOT = Path(__file__).resolve().parents[2]
TASK = 'blackbox-cubature-v4'


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(errors):
    return [{'id': str(i), 'family': 'mixture', 'dimension': 2 if i < 2 else 3, 'ok': e is not None,
             **({'log10_rel_error': e} if e is not None else {'error': 'wall limit 30 s'})}
            for i, e in enumerate(errors)]


def feedback(tmp_path, rows):
    (tmp_path / 'summary.json').write_text(json.dumps({'rows': rows}))
    return _cubature(tmp_path)


@pytest.mark.parametrize('error,expected', [(-2., 0.), (-2.5, 25.), (-3., 50.), (-4., 75.), (-6., 100.)])
def test_valid_scores_are_not_all_50(tmp_path, error, expected):
    weak, strong, candidate = [sample([e] * 3) for e in (-2., -3., error)]
    assert mapped(TASK, *(feedback(tmp_path, rows) for rows in (candidate, weak, strong))) == expected


def test_paired_averages_and_offline_rescore_match_sample_tool(tmp_path, monkeypatch):
    weak, strong, candidate = sample([-1., -2., -1.]), sample([-2., -4., -3.]), sample([-3., -3., -4.])
    expected = score_100(gain(candidate, strong), gain(weak, strong))
    assert expected == 62.5  # d=2 mean gain 0, d=3 gain 1, equal dimension weights.
    assert mapped(TASK, *(feedback(tmp_path, rows) for rows in (candidate, weak[::-1], strong))) == expected
    module = load(ROOT / 'scripts/grade/rescore-new-anchors.py')
    def part(rows):
        return {'status': 'ok', 'cases': len(rows), 'rows': rows}

    result = module.rescore(TASK, {'candidate': part(candidate)}, {'weak': part(weak), 'strong': part(strong)})
    assert result['score'] == expected and result['raw_error'] == .5 and result['anchors']['weak'] == -1.75
    tools = ROOT / 'tasks/blackbox-cubature/versions/v4/workspace/tools'
    monkeypatch.syspath_prepend(str(tools))
    local = load(tools / 'local_eval.py')
    insts = {r['id']: dict(dimension=r['dimension'], e_reference=r['log10_rel_error']) for r in strong}
    assert local.mean_gain(candidate, insts, 'log10_rel_error') == result['raw_error']


def test_failure_rule_is_versioned(tmp_path):
    weak, strong, candidate = [feedback(tmp_path, r) for r in (
        sample([-1., -1., -1.]), sample([-3., -3., -3.]), sample([None, -4., -4.]))]
    assert mapped(TASK, candidate, weak, strong) == 0
    assert mapped('blackbox-cubature-v5', candidate, weak, strong) == 56.25


def test_unmeasured_is_not_a_failed_case(tmp_path):
    weak, strong, candidate = [feedback(tmp_path, sample([e] * 3)) for e in (-2., -3., -4.)]
    assert mapped(TASK, candidate, weak[:-1], strong) is None
    assert mapped(TASK, candidate, weak, strong[:-1]) is None
    assert mapped(TASK, candidate, weak, [strong[0], strong[1], strong[1]]) is None
    assert mapped(TASK, candidate, strong, strong) is None
    assert mapped(TASK, candidate, weak, [dict(r, status='timeout') for r in strong]) is None
    assert mapped(TASK, [dict(r, status='unmeasured') for r in candidate], weak, strong) is None
    assert mapped(TASK, [dict(r, log10_rel_error=None) for r in candidate], weak, strong) is None
    assert mapped(TASK, candidate[:1], weak[:1], strong[:1]) == 75.


def test_anchor_rescore_refuses_missing_success_flags():
    module = load(ROOT / 'scripts/grade/rescore-new-anchors.py')
    part = {'status': 'ok', 'cases': 1, 'rows': sample([-2.])}
    strong = {'status': 'ok', 'cases': 1, 'rows': sample([-3.])}
    malformed = {'status': 'ok', 'cases': 1, 'rows': [{'id': '0', 'family': 'mixture', 'dimension': 2,
                                                       'log10_rel_error': -4.}]}
    with pytest.raises(ValueError):
        module.rescore(TASK, {'candidate': malformed}, {'weak': part, 'strong': strong})
    with pytest.raises(ValueError):
        module.rescore(TASK, {'candidate': part}, {'weak': part, 'strong': part})
