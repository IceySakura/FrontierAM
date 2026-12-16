import json
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from arena.conic_v4 import feedback_scorer, score
from scripts.grade.conic_v4 import rate_record
from scripts.grade.experiment_panel import MODELS
from scripts.grade.ihvp_private import score_private
from scripts.rounds import exp_panel_r3
from scripts.rounds.experiment_batch import PUBLISH, TAGS, TASKS, panel


class ExperimentRoundTest(unittest.TestCase):
    def test_only_requested_models_and_settings(self):
        for task in TASKS:
            batch = panel(task)
            self.assertEqual([mode for _, mode in batch], ['single'] * 11 + ['iterative'] * 11)
            self.assertCountEqual(batch, [(m, s) for m in MODELS for s in ('single', 'iterative')])
            self.assertTrue(all(TAGS[m] for m, _ in batch))
            self.assertIn(task, PUBLISH['CANDIDATE'])
            self.assertNotIn('intern-s2', MODELS)
            self.assertNotIn('deepseek-flash', MODELS)

    def test_conic_partial_and_whole_use_their_own_anchors(self):
        self.assertEqual([score(p, .2, .8) for p in (0., .2, .8, 1.)], [0., 0., 50., 100.])
        self.assertIsNone(score(.7, .4, .4))
        weak = dict(a=True, b=False, c=False, d=False)
        strong = dict(a=True, b=True, c=True, d=False)
        mine = dict(a=True, b=True, c=False, d=False)

        def rows(values):
            return [dict(id=k, accuracy=int(v)) for k, v in values.items()]

        public = feedback_scorer({'weak': rows(weak), 'rows': rows(strong)})
        self.assertEqual(public(rows(mine), None), 25.)
        self.assertAlmostEqual(public(rows({'b': True, 'c': False, 'd': False}), None), 25.)
        self.assertEqual(public(rows({'b': True, 'd': False}), None), 50.)
        self.assertIsNone(public(rows({'x': True}), None))
        private = rate_record([dict(case_id=k, success=v) for k, v in mine.items()],
                              {'weak': weak, 'strong': strong})
        self.assertEqual(private['score'], 25.)
        self.assertEqual(private['successes'], 2)
        self.assertEqual(private['p0'], .25)
        self.assertEqual(private['p_B'], .75)

    def test_ihvp_partial_pool_never_scores_as_complete(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def pool(name, loss, status='ok', n=30):
                path = root / name / 'summary.json'
                path.parent.mkdir(exist_ok=True)
                rows = [dict(case=str(i), status='ok', energy_loss=loss) for i in range(n)]
                path.write_text(json.dumps(dict(status=status, records=rows)))
                return path

            pool('cg-private', .25)
            pool('lbfgs-private', .125)
            self.assertEqual(score_private(pool('test', .125), root)['score'], 50.)
            self.assertEqual(score_private(pool('test', None, 'submission_failure'), root)['score'], 0.)
            for status, n in [('infrastructure_failure', 12), ('infrastructure_failure', 16),
                              ('infrastructure_failure', 30), ('ok', 29)]:
                r = score_private(pool('test', .125, status, n), root)
                self.assertEqual(r['status'], 'unmeasured')
                self.assertIsNone(r['score'])

    def test_exponential_r3_requires_three_measurements_but_not_three_passes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write = exp_panel_r3.write_json
            write(root / 'r2.json', {'members': {}, 'measured': {}})
            write(root / 'record.json', {'rational': dict(done=True, suite='ref', submission='solver')})
            write(root / 'suites/ref.json', dict(id='ref', submission='solver', task='exponential-v3',
                                                shards=[dict(job='test', cases=74)]))
            results = {str(i): dict(repeat_count=3, valid=i != 0) for i in range(74)}
            report = root / 'results/test/grade/metrics.json'
            part = {'parts': {'candidate': dict(status='ok', aggregates=results)}}
            write(report, part)
            with patch.multiple(exp_panel_r3, FORMAL=root, RECORD=root/'record.json', R2=root/'r2.json'):
                self.assertEqual(exp_panel_r3.measurement()['measured']['rational']['valid_cases'], 73)
                results['0']['repeat_count'] = 2
                write(report, part)
                with self.assertRaises(RuntimeError):
                    exp_panel_r3.measurement()

    def test_exponential_incomplete_shard_is_not_a_submission_failure(self):
        merge = runpy.run_path(str(exp_panel_r3.ROOT / 'scripts/grade/exp2-suite-score.py'))['merged_parts']
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for job, status in [('a', 'submission_failure'), ('b', 'infrastructure_failure')]:
                exp_panel_r3.write_json(root / f'results/{job}/grade/metrics.json',
                                        {'parts': {'candidate': {'status': status}}})
            for order in ('ab', 'ba'):
                exp_panel_r3.write_json(root / 'suites/s.json', {'shards': [{'job': j} for j in order]})
                self.assertEqual(merge(root, 's', root)['candidate']['status'], 'infrastructure_failure')

    def test_exponential_feedback_uses_only_public_members_and_leaves_dual_unchanged(self):
        import arena.tasks  # noqa: F401
        from arena import public_v63 as public
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write = exp_panel_r3.write_json
            write(root / 'baseline.json', {'suite': 'old'})
            write(root / 'suites/old.json', {'id': 'old'})
            write(root / 'suites/feedback.json', {'id': 'feedback'})
            r3 = root / 'tasks/exponential/references/r3'
            write(r3 / 'private-measurement.json', {'members': {'rational': 'private'}})
            write(r3 / 'public-members.json', {'members': {'rational': 'feedback'}, 'drop': ['old']})
            store = SimpleNamespace(root=root)

            def parts(_, record):
                return ({'old': 3} if record['id'] == 'old' else {'candidate': 1}), []

            def task(name):
                return SimpleNamespace(name=name, cases=lambda: [],
                                       virtual_best=lambda panel: (panel['parts'], {}, []))

            with patch.multiple(public, ROOT=root, baseline_path=lambda _: root / 'baseline.json', exp2_parts=parts):
                self.assertEqual(public._reference(task('exponential-v3'), store)['best'], {'rational': 1})
                self.assertEqual(public._reference(task('exponential-v3.1'), store)['best'], {'old': 3})
