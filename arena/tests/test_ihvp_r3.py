"""Small deterministic linear systems; no board, calibration or model artifacts."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'tasks/ihvp-sequence/references/r3/source'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


solvers = load('r3_solvers', SOURCE / 'solvers.py')
sweep = load('r3_sweep', ROOT / 'scripts/analyze/ihvp-r3-sweep.py')


def test_frozen_options_override_evaluator_defaults(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'solvers', solvers)
    shutil.copyfile(SOURCE / 'solver.py', tmp_path / 'solver.py')
    assert len({sweep.name(c) for c in sweep.CONFIGS}) == 26
    for config in sweep.CONFIGS:
        (tmp_path / 'config.json').write_text(json.dumps({**config, 'mean_hvps': 75}))
        wrapper = load('r3_wrapper', tmp_path / 'solver.py')
        solver = wrapper.make_solver(128, 1, {'rank': 16, 'maxiter_factor': 50})
        assert all(getattr(solver, k) == v for k, v in config.items())
        assert solver.mean_hvps == 75


def test_harmonic_ritz_of_nonorthogonal_and_dependent_directions():
    rng = np.random.default_rng(1234)
    diagonal = np.arange(1.0, 11.0)
    v = rng.standard_normal((10, 10))
    v = np.column_stack((v, v[:, 0]))
    u, c = solvers._harmonic(v, diagonal[:, None] * v, 3)
    np.testing.assert_allclose(c, diagonal[:, None] * u, atol=1e-10)
    np.testing.assert_allclose(c.T @ c, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(c @ c.T, np.diag([1] * 3 + [0] * 7), atol=1e-9)


def test_block_cost_and_limit():
    widths = []

    def apply(x):
        widths.append(x.shape[1])
        return 2 * x

    counter = solvers._Counter(apply, 80, float('inf'))
    x = np.ones((12, 80))
    np.testing.assert_array_equal(counter(x), 2 * x)
    assert widths == [64, 16] and counter.used == 80
    with pytest.raises(solvers.BudgetExceeded):
        counter(x[:, 0])


@pytest.mark.parametrize('method', solvers.Solver.METHODS)
def test_changing_systems_solve_and_charge_columns(method):
    rng = np.random.default_rng(12)
    d, steps, budget = 36, 4, 80
    s = solvers.Solver(d, 2, dict(method=method, rank=10, restart=8, memory=6, mean_hvps=budget))
    spent = 0
    for step in range(steps):
        a = rng.standard_normal((d, d)) / np.sqrt(d)
        a = a.T @ a + np.eye(d)
        rhs = rng.normal(size=d)
        calls = []

        def mv(x):
            calls.append(x.shape[1] if x.ndim == 2 else 1)
            return a @ x

        x, diag = s.solve(mv, rhs, dict(mu=1, L=10, step=step, steps=steps, phase_changed=step in (0, 2)))
        np.testing.assert_allclose(x, np.linalg.solve(a, rhs), atol=1e-7, rtol=1e-7)
        assert diag['allowance'] == (steps * budget - spent) // (steps - step)
        assert sum(calls) == diag['hvps'] <= diag['allowance']
        assert not diag['guard_hit']
        if step == 1:
            assert diag['effective_rank'] > 0
        spent += sum(calls)
    assert spent == s.spent <= steps * budget


@pytest.mark.parametrize('update', ('step', 'phase'))
def test_phase_only_extraction_still_rebuilds_images(update):
    rng = np.random.default_rng(4)
    s = solvers.Solver(64, 2, dict(method='dcg', rank=5, update=update, mean_hvps=18))
    for step in range(5):
        changed = step in (0, 3)
        a = np.diag(rng.uniform(1, 30, size=64))
        b = rng.standard_normal(64)
        previous = s.recycler.u
        x, diag = s.solve(lambda v: a @ v, b, dict(mu=1, L=30, step=step, steps=5, phase_changed=changed))
        assert diag['refreshed'] == (changed or update == 'step')
        if not changed:
            assert diag['effective_rank'] == 5
            np.testing.assert_allclose(previous.T @ (a @ x - b), 0, atol=1e-9)


def test_selection_rejects_shortcuts_and_breaks_ties_by_actual_work():
    config = dict(method='dcg', rank=10, update='phase', mean_hvps=25)
    rows = [dict(step=t, hvp_vectors=25, diagnostics=dict(**config, guard_hit=False, allowance=25,
                 phase_changed=t == 0, refreshed=t == 0, effective_rank=10, hvps=25)) for t in range(50)]
    assert sweep.check_steps(rows, config) == (1250, 10)
    with pytest.raises(ValueError):
        sweep.check_steps(rows, {**config, 'rank': 16})
    rows[1]['diagnostics']['refreshed'] = True
    with pytest.raises(ValueError):
        sweep.check_steps(rows, config)
    rows[1]['diagnostics']['refreshed'] = False
    rows[5]['hvp_vectors'] = 26
    with pytest.raises(ValueError):
        sweep.check_steps(rows, config)
    a = dict(E=0.2, guard_hit=False, max_wall=20, max_rss=255, config=config, hvps=1200)
    b = {**a, 'E': 0.2000004, 'hvps': 1199}
    assert sweep.choose([a, b]) is b
    assert sweep.feasible(a)
    for violation in ({'guard_hit': True}, {'max_rss': 257}, {'max_wall': 20.1}, {'E': None}):
        assert not sweep.feasible({**a, **violation})
