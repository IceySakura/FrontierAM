"""Exercise recovery and the measured-only TTS export without starting any jobs."""
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from arena.store import write_json
from scripts.analyze import experiment_cohort as cohort
from scripts.analyze import experiment_comparison as comparison
from scripts.grade.experiment_panel import existing_suite
from scripts.grade.reference_check import check_trajectory_losses
from scripts.rounds import exp_panel_r4, experiment_tail, polar_r4
from scripts.rounds import experiment_grading as grading


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_reuse_only_the_original_suite(self):
        args = SimpleNamespace(store=self.root, task=cohort.CONIC, submission='original', shards=7)
        record = dict(task=args.task, submission=args.submission, reference=False, shards=[{}] * 7)
        path = self.root / 'suites' / f'suite-{args.task}-a.json'
        write_json(path.with_suffix('.report.json'), record)
        write_json(path.with_name(f'suite-{args.task}-b.json'), dict(record, submission='other'))
        self.assertIsNone(existing_suite(args))
        write_json(path, record)
        self.assertEqual(existing_suite(args), record)
        write_json(path.with_name(f'suite-{args.task}-c.json'), dict(record, score=99))
        with self.assertRaises(ValueError):
            existing_suite(args)

    def test_in_progress_development_or_finished_final_is_not_repeated(self):
        with patch.object(grading, 'finish') as finish, patch.object(grading, 'observe') as observe:
            for state in ('planned', 'requested', 'started', 'unmeasured', 'graded'):
                observe.return_value = dict(state=state), []
                actual = grading.process(cohort.CUBE, 'hy4', 'single', 'final', None, 1)
                self.assertEqual(actual, state == 'graded')
            finish.assert_not_called()

    def test_released_lanes_use_only_new_tail_assignments(self):
        source = {('x', 'iterative'): 'frozen'}
        target = {(m, 'iterative'): 'planned' for m in 'abcde'}
        target['a', 'single'] = 'started'
        self.assertIsNone(experiment_tail.next_cell(source, target))
        target['a', 'single'] = 'graded'
        target['e', 'iterative'] = 'requested'
        self.assertIsNone(experiment_tail.next_cell({('x', 'iterative'): 'started'}, target))
        self.assertEqual(experiment_tail.next_cell(source, target), ('d', 'iterative'))
        target['d', 'iterative'] = 'unmeasured'
        self.assertIsNone(experiment_tail.next_cell(source, target))
        target['d', 'iterative'] = 'graded'
        target['a', 'iterative'] = 'started'
        self.assertIsNone(experiment_tail.next_cell(source, target))

    def test_comparison_keeps_valid_zero_distinct_from_invalid(self):
        with self.assertRaises(ValueError):
            comparison.series_comparison(cohort.CONIC, 'round', [], {})
        cells = {f'{model}-{setting}': {'base': dict(score=20.), 'new': dict(score=30.)}
                 for model in comparison.MODELS for setting in comparison.SETTINGS}
        cells['hy4-single']['base'] = None
        cells['hy4-single']['new']['score'] = 0.
        cells['glm-5.4-single']['new'] = None
        result = comparison.summarize(cells, {})['single']
        self.assertEqual(result['base']['paired']['n'], 9)
        self.assertEqual(result['new']['paired']['n'], 9)
        self.assertEqual(result['new']['invalid'], 1)
        self.assertEqual(result['new']['valid_at_floor'], 1)
        self.assertEqual(result['new']['paired']['zeros'], 0)

    def test_obm_cannot_trade_errors_between_cases(self):
        old = {'a': 1., 'b': 2.}
        self.assertAlmostEqual(check_trajectory_losses(old, dict(old, a=1.+1e-12), 2), 1e-12)
        for new in ({'a': 2., 'b': 1.}, {'a': 1.}, dict(old, c=0.), dict(old, a=float('nan'))):
            with self.assertRaises(ValueError):
                check_trajectory_losses(old, new, 2)

    def test_polarization_requires_all_scored_scenes(self):
        candidate = dict(status='ok', mode='formal', raw_error=1.5, scene_rmse={'a': 1., 'b': 2.},
                         scene_statuses={'a': 'ok', 'b': 'ok'}, cases_passed=2, expected_cases=2)
        self.assertEqual(polar_r4.verify(candidate, {'a', 'b'}, 2., 1., 25.), 1.5)
        with self.assertRaises(ValueError):
            polar_r4.verify(candidate, {'a', 'feedback'}, 2., 1., 25.)
        with self.assertRaises(ValueError):
            polar_r4.verify(dict(candidate, status='unmeasured'), {'a', 'b'}, 2., 1., 0.)
        self.assertIsNone(polar_r4.verify(dict(status='submission_failure'), {'a', 'b'}, 2., 1., 0.))

    def test_exponential_control_wins_alone_do_not_qualify(self):
        cases = [dict(id=i, role='scored' if i < 66 else 'control', scenario='one_shot',
                      family='mesh', mother='a', precision='p4') for i in range(74)]
        old = {i: dict(time_seconds=1., max_cpu_seconds=1.) for i in range(74)}
        new = dict(old)
        winners = {i: 'old' for i in range(74)}
        member = exp_panel_r4.MEMBER
        old_names = {f'old{i}': {} for i in range(9)}
        definition = dict(drop=[], members={member: 'new'}, measured={member: {}})
        task = SimpleNamespace(cases=lambda: cases,
                               virtual_best=lambda p: (new if member in p['parts'] else old, winners, []))
        with patch.dict(exp_panel_r4.TASKS, {exp_panel_r4.TASK: task}), \
                patch.object(exp_panel_r4, 'parts', side_effect=lambda _, k: {'candidate': {}} if k == 'new' else dict(old_names)):
            for i in (72, 4):
                new[i] = dict(time_seconds=.5, max_cpu_seconds=.5)
                winners[i] = member
                result = exp_panel_r4.comparison(definition)
                self.assertEqual(result['qualified'], i == 4)
                self.assertEqual(result['faster'], int(i == 4))
            new[4]['max_cpu_seconds'] = 12.1
            self.assertFalse(exp_panel_r4.comparison(definition)['qualified'])

    def test_conic_uses_paired_subset_not_final_anchors(self):
        ref = {'strong': {str(i): i < 400 for i in range(770)}, 'weak': {str(i): i < 100 for i in range(770)}}
        cases = [dict(case_id=str(i), success=i < 180) for i in range(260)]
        write_json(self.root / 'conic-v4-subset.json', [r['case_id'] for r in cases])
        path = self.root / 'suites/s.report.json'
        data = dict(complete=True, submission='candidate', cases=cases)
        write_json(path, data)
        record = dict(suite='s', submission='candidate')
        with patch.object(cohort, 'SCALE', self.root):
            r = cohort.recompute(cohort.CONIC, ref, record, self.root, True)
            self.assertAlmostEqual(r['score'], 25)
            self.assertEqual((r['U'], r['W']), (100/260, 1.))
            with self.assertRaises(ValueError):
                cohort.recompute(cohort.CONIC, ref, record, self.root, False)
            cases[-1]['case_id'] = '300'
            write_json(path, data)
            with self.assertRaises(ValueError):
                cohort.recompute(cohort.CONIC, ref, record, self.root, True)

    def test_missing_checkpoint_blocks_timeline_but_real_zero_overwrites(self):
        task, run = cohort.CONIC, 'development'
        cell = dict(task=task, model='hy4', state='invalid_submission', reference_version='current',
                    run=run, submission='invalid', attempt=1, setting='iterative', seconds=14400.)
        tests = [dict(n=i, kind='test', requested_at_seconds=t, status='ok')
                 for i, t in enumerate((60, 800, 3700), 1)]
        for t in tests:
            path = self.root / 'dev-runs' / run / 'evaluations' / f"test-{t['n']:02d}/source.tar"
            path.parent.mkdir(parents=True)
            path.touch()
        write_json(self.root / 'dev-runs' / run / 'develop_result.json',
                   dict(evaluations=tests, development_seconds=14400.))
        scale = runpy.run_path(str(cohort.CURVE_SCRIPT))
        with patch.dict(scale['snapshot_rows'].__globals__, FORMAL=self.root, ROOT=self.root), \
                patch.object(cohort, 'snapshot_record') as snapshot, \
                patch.object(cohort, 'recompute', return_value=dict(metric=.7, score=40.)):
            valid = dict(score=40., raw_error=.7, status='ok')
            snapshot.side_effect = [valid, None]
            args = (cell, tests, scale, {}, {}, {'round': {}}, None)
            counts, _, curves = cohort.session(*args)
            self.assertEqual((counts['tests'], counts['required'], counts['measured']), (3, 2, 1))
            self.assertEqual(curves, [])
            snapshot.side_effect = [valid, dict(status='invalid_submission', score=0.)]
            counts, _, curves = cohort.session(*args)
            self.assertEqual(counts['timelines'], 1)
            self.assertEqual((curves[0]['at_60'], curves[0]['at_120'], curves[0]['at_240']), (40., 0., 0.))

    def test_graded_cubature_reruns_clipping_not_an_average_shift(self):
        # r2 and r3 gains cannot be translated after clipping each case.
        def rows(a, b):
            return [dict(dimension=d, id=f'{d}-{i}', log10_rel_error=x, ok=True)
                    for d in (2, 3, 5, 8) for i, x in enumerate([a, b] * 32)]
        record = dict(candidate=dict(status='ok', data='private', cases=256, failures=0, rows=rows(-8., -2.)))
        a = cohort.recompute(cohort.CUBE, dict(U=-1., W=0, rows=rows(-4., -4.)), record, self.root, False)
        b = cohort.recompute(cohort.CUBE, dict(U=-1., W=0, rows=rows(-6., -4.)), record, self.root, False)
        self.assertEqual((a['score'], b['score']), (50., 50.))


if __name__ == '__main__':
    unittest.main()
