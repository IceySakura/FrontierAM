import unittest

from arena.conic_v4 import feedback_scorer, score
from scripts.grade.conic_v4 import rate_record
from scripts.grade.experiment_panel import MODELS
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
