"""Candidate data invariants on synthetic draws. Run with the single-threaded operator Python."""
import importlib.util
import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from scripts.analyze.variant_effects import conic_score, gain_scores, linear, measure, separated
from scripts.grade.conic_addon import budgets
from scripts.grade.conic_repeats import verified_cases
from scripts.seal.experiment_variants import PLANS, source

HAS_INTERNAL_DATA = all(source(f).exists() for f in PLANS)
HAS_SCIPY = importlib.util.find_spec('scipy') is not None


def generator(family):
    spec = importlib.util.spec_from_file_location('candidate', source(family))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CandidateTest(unittest.TestCase):
    @unittest.skipUnless(HAS_SCIPY and HAS_INTERNAL_DATA and Path('.runtime-conic-v3/READY').exists(),
                         'requires operator Python and the internal sealed conic checker')
    def test_balance_and_round_trip(self):
        for family, (_, _, counts) in PLANS.items():
            g = generator(family)
            self.assertTrue(all(n % len(g.STRATA) == 0 for n in counts))
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                labels = g.generate(dest, np.random.default_rng(74), 1)
                self.assertCountEqual(labels.values(), g.STRATA)
                if family == 'conic':
                    for row in json.loads((dest / 'manifest.json').read_text())['instances']:
                        with np.load(dest / row['path'], allow_pickle=False) as data:
                            self.assertEqual(json.loads(str(data['metadata_json']))['metadata'], {})
                elif family == 'fluorescence-deconvolution':
                    for row in json.loads((dest / 'manifest.json').read_text())['cases']:
                        self.assertEqual(row['category'], 'all')
                        with np.load(dest / row['observed'], allow_pickle=False) as data:
                            self.assertEqual(set(data), {'observed', 'psf'})
                            self.assertAlmostEqual(float(data['psf'].sum()), 1., places=5)
                        self.assertGreater(np.max(np.load(dest / row['truth'], allow_pickle=False)), 0.)
                elif family == 'continuum-estimation':
                    for path in dest.iterdir():
                        truth = json.loads((path / 'truth.json').read_text())
                        data = json.loads((path / 'input.json').read_text())
                        self.assertEqual(set(truth), {'truth'})
                        self.assertEqual(set(data), {'x', 'y'})
                        self.assertEqual(len(set(data['x'])), len(data['y']))
                        self.assertGreater(min(data['x']), 0)
                        self.assertNotIn(truth['truth'], data['y'])
                else:
                    for case in json.loads((dest / 'cases.json').read_text())['cases']:
                        self.assertEqual(case['budget'], 2048)
                        self.assertNotIn('_integral', case)
                        self.assertTrue(0.4999 < abs(g.oracle.exact(case)) < 2.0001)

    @unittest.skipUnless(HAS_INTERNAL_DATA, 'operator-only oracle')
    def test_curved_moments_against_periodic_quadrature(self):
        # After integrating the threshold coordinate, the highest Fourier mode on any axis is 3*3 = 9.
        # The 16-point grid therefore evaluates the remaining moments exactly without the moment formula.
        g = generator('blackbox-cubature')
        rng = np.random.default_rng(287)
        for d in (2, 3, 5, 8):
            for p in range(3):
                c = {**g.curved(rng, d), 'p': p}
                axes = np.indices((16,) * len(c['terms'])) / 16
                height = c['center'] + sum(t['amp'] * np.sin(2 * math.pi * t['frequency'] * z + t['phase'])
                                           for t, z in zip(c['terms'], axes))
                self.assertGreater(height.min(), 0)
                self.assertLess(height.max(), 1)
                self.assertAlmostEqual(g.oracle.curved_integral(c), np.mean((1 - height)**(p + 1)) / (p + 1), places=13)
                points = rng.uniform(size=(5, d))
                case = {'components': [{**c, 'w': 0.4}], 'c0': 0.3}
                np.testing.assert_allclose(g.oracle.values(case, points),
                                           [g.oracle.value_and_exact(case, x)[0] for x in points])
        c['terms'][0]['axis'] = c['j']
        with self.assertRaises(ValueError):
            g.oracle.curved_integral(c)

    def test_conic_reference_repeats(self):
        rows = [{'case_id': 'a', 'success': True, 'elapsed_seconds': [1., 2., 1.]},
                {'case_id': 'b', 'success': True, 'elapsed_seconds': '[0.1,0.2,0.3]'},
                {'case_id': 'c', 'success': False, 'elapsed_seconds': [0.1, 18., 18.]}]
        self.assertEqual(budgets(rows), {'a': 2.4, 'b': 1., 'c': 18.})
        with self.assertRaises(ValueError):
            budgets(rows + rows)
        with self.assertRaises(ValueError):
            budgets([dict(rows[0], elapsed_seconds=[1., 2.])])

    def test_a_first_acceptance_does_not_override_a_later_timeout(self):
        case = dict(case_id='x', valid_assessment=True, repeats_observed=3, success=False, status=None,
                    repeat_outcomes={'accepted': 1, 'algorithm_failure': 2}, elapsed_seconds=[.1, 1.1, 1.],
                    time_limit_seconds=1.)
        summary = dict(valid_assessment=True, scoring_version='success-v2', cases=[case])
        self.assertEqual(verified_cases(summary, ['x'], {'x': 1.}), {'x': False})
        for changed in (dict(success=True, status='solved'), dict(repeats_observed=1), dict(valid_assessment=False),
                        dict(success=True, status='solved', repeat_outcomes={'accepted': 3})):
            with self.assertRaises(ValueError):
                verified_cases(dict(summary, cases=[dict(case, **changed)]), ['x'], {'x': 1.})
        with self.assertRaises(ValueError):
            verified_cases(summary, ['x', 'y'], {'x': 1., 'y': 1.})

    def test_score_endpoints_and_pairing(self):
        self.assertEqual([conic_score(p, .2, .8) for p in (0, .2, .8, 1.)], [0, 0, 50, 100])
        self.assertEqual([linear(e, 10., 6.) for e in (10., 6., 0.)], [0, 50, 100])
        self.assertEqual([measure({'a': x}, {'a': -3.}, {'G0': -1.})[0]['score']
                          for x in (-2., -3., -4., -6.)], [0, 50, 75, 100])
        with self.assertRaises(ValueError):
            gain_scores({'a': 0.}, {'b': 0.})
        values = {'a': 1., 'b': 3.}
        self.assertEqual(separated({'m': values, 'n': values}, {'a': 1, 'b': 1})['nonzero_95pct'], 0)
        self.assertEqual(separated({'m': values, 'n': {'a': 2., 'b': 4.}}, {'a': 1, 'b': 1})['nonzero_95pct'], 1)

    def test_equal_draw_diagnostic_preserves_both_settings_and_original_counts(self):
        from scripts.analyze import variant_effects as effects

        full = {str(i): i // 2 for i in range(4)}
        short = {'a': 0, 'b': 1}
        cells, paired = {}, {}
        for setting in effects.SETTINGS:
            for i, model in enumerate(effects.MODELS):
                key = f'{model}-{setting}'
                cells[key] = {arm: dict(score=i, status='ok') for arm in ('base', 'pilot')}
                paired[key] = (dict.fromkeys(full, float(i)), dict.fromkeys(short, float(i)))
        report = effects.summarize(cells, paired, (full, short), {}, matched_size=2)
        self.assertEqual(set(report['settings']), {'single', 'iterative'})
        for arms in report['settings'].values():
            for row in arms.values():
                self.assertEqual(row['nonzero_95pct'], row['pairs'])
                self.assertEqual(row['matched_draw']['size'], 2)
                self.assertEqual(row['matched_draw']['nonzero_95pct'], row['pairs'])
                self.assertEqual(row['matched_draw']['base_top3']['nonzero_95pct'], 3)
        with self.assertRaises(ValueError):
            separated({'x': dict.fromkeys(full, 0.)}, full, draw_size=3)

    @unittest.skipUnless(HAS_SCIPY and HAS_INTERNAL_DATA, 'requires operator Python and internal generators')
    def test_bad_quadrature_draw_is_rejected(self):
        g = generator('continuum-estimation')
        original = g.base.quadrature
        calls = []

        def unstable(rng, n):
            calls.append(n)
            if len(calls) == 1:
                warnings.warn('roundoff', g.base.integrate.IntegrationWarning)
            if len(calls) == 2:
                return np.arange(1., n + 1), 1. + 1e-14 * np.arange(1., n + 1), 1., {}
            return original(rng, n)

        g.base.quadrature = unstable
        g.draw(np.random.default_rng(51), 'quadrature/5/graded')
        self.assertGreaterEqual(len(calls), 3)
