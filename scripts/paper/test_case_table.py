"""Offline checks for attribution of scored units to frozen attempts."""
import unittest
from unittest.mock import patch

from scripts.paper import case_table as cases, reproduce, summary_stats


class CaseTableTest(unittest.TestCase):
    def test_hierarchical_means_and_zero_replacement(self):
        rows = [cases.unit('a', 1., (1,)), cases.unit('b', 4., (1,)), cases.unit('c', 8., (2,))]
        self.assertAlmostEqual(cases.weighted(rows, True), 4.)
        self.assertEqual(cases.weighted(rows, False), 5.25)
        self.assertEqual([r['weight'] for r in rows], [.25, .25, .5])
        with self.assertRaises(ValueError):
            cases.weighted(rows + rows[:1], False)
        result = reproduce.tts({'seconds': 14400, 'score': 48}, [
            {'requested_at_seconds': 3500, 'actual_score': '45'},
            {'requested_at_seconds': 5400, 'actual_score': ''},
            {'requested_at_seconds': 9100, 'actual_score': '0'}])
        self.assertEqual([result[f'at_{t}'] for t in (60, 120, 180, 240)], [45, 45, 0, 48])

    def test_selected_delta_replaces_only_its_own_shard(self):
        def record(job, suite, value, state='done'):
            return dict(type='job', store='store-v63', task='conic', split='private', state=state,
                        job_id=job, suite=suite, parts={'candidate': {'cases': [value]}})

        files = {'base': [record('a', 's', 0), record('b', 's', 2), record('x', 's', 8, 'superseded')],
                 'delta': [record('a', 's', 1), record('c', 'fill', 3), record('y', 'unused', 10)]}
        refs = {('run', ''): dict(store='store-v63', task='conic', suite='s', scoring={'fill_suite': 'fill'})}
        with patch.object(cases, 'indexed', lambda f, include: filter(include, files[f])):
            self.assertCountEqual(cases.gather(files, refs)['run', ''], [1, 2, 3])

    def test_private_polarization_only_uses_scoring_scenes(self):
        key = ('run', '1')
        refs = {key: dict(store='store-curves', task='polarization-demosaicking-v3', job_id='a')}
        part = dict(metrics={'scene_rmse': {'dataset/scene': 0.2}},
                    cases=[{'scene': 'feedback', 'mean_rmse': 2.}, {'scene': 'scene', 'mean_rmse': 0.2}])
        record = dict(**refs[key], type='job', state='done', split='private', parts={'candidate': part})
        with patch.object(cases, 'indexed', lambda f, include: filter(include, [record])):
            selected = cases.gather(['base'], refs)[key]
        self.assertEqual(selected, [dict(scene='dataset/scene', mean_rmse=.2)])

    def test_adopt_regrade_after_recording_it_in_an_earlier_cut(self):
        key = ('run', '8')
        ref = dict(store='store-curves', task='ihvp-sequence-v4', direct_id='ihvp-v4/choice-retry-20261216-private')
        earlier = dict(**ref, method='choice-retry-20261216', type='direct', split='private',
                       parts={'candidate': {'cases': [{'energy_loss': .2}]}})
        with patch.object(cases, 'indexed', lambda f, include: filter(include, [earlier] if f == 'base' else [])):
            self.assertEqual(cases.gather(['base', 'delta'], {key: ref})[key], [{'energy_loss': .2}])

    def test_descriptive_stats_keep_legal_zeros_and_drop_missing_costs(self):
        common = dict(seconds='120', tests='1', coverage='observed', feedback_caveat='False')
        rows = [dict(common, score='0', status='submission_failure', observed_cost_usd=''),
                dict(common, score='0', status='ok', observed_cost_usd='0'),
                dict(common, score='50', score_unrounded='50.0001', status='ok', observed_cost_usd='1')]
        summary = summary_stats.describe(rows)
        self.assertEqual((summary['invalid'], summary['valid_at_floor'], summary['above_reference']), (1, 1, 1))
        self.assertEqual((summary['priced'], summary['observed_usd']), (2, 1.))
        self.assertAlmostEqual(summary['mean_score'], 50 / 3)
        self.assertEqual(summary_stats.rank({'a': 1, 'b': 2, 'c': 2}, 'c'), 1)
        cents = [dict(common, status='ok', score='0', observed_cost_usd='0.1')] * 10
        self.assertEqual(summary_stats.describe(cents)['observed_usd'], 1.)

    def test_case_ratio_with_failed_case_and_control(self):
        ratios = [{'case': i, 'valid': 'True', 'relative_time': 1., 'weight': 1/66} for i in range(66)]
        ratios[0].update(valid='False', relative_time='')
        score = reproduce.measured_score
        self.assertAlmostEqual(score('exponential-v3', 'ok', None, None, 1, ratios, 'test'), 50 * 65/66)
        self.assertEqual(score('exponential-v3', 'invalid_submission', None, None, 1, [], 'test'), 0.)
        with self.assertRaises(ValueError):
            score('exponential-v3', 'ok', None, None, 1, ratios[:-1], 'test')
        with self.assertRaises(ValueError):
            score('exponential-v3', 'unmeasured', None, None, 1, ratios, 'test')

    def test_cubature_uses_paired_reference_and_failure_cap(self):
        task = 'blackbox-cubature-v6'
        def item(name, ok, value):
            return dict(id=name, family='mixed', dimension=3, ok=ok, log10_rel_error=value)

        inputs = [item('a', True, -8), item('b', False, None)]
        strong = {task: {'b': item('b', True, -1.5), 'a': item('a', True, -3.)}}
        rows = list(cases.units({'task': task, 'kind': 'experiment'}, {}, inputs, strong, {}))
        self.assertEqual([r['value'] for r in rows], [2., -1.5])
        self.assertEqual(cases.weighted(rows, False), .25)
