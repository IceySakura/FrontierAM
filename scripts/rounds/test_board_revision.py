"""Run without invoking models, applying an anchor or publishing the dashboard."""
import unittest
from unittest.mock import patch

from scripts.paper.checkpoint import progress
from scripts.rounds import board_revision as board
from scripts.rounds.trajectory_r3 import value


class RevisionTests(unittest.TestCase):
    def test_missing_test_does_not_publish_either_replacement(self):
        with patch.object(board, 'repairs', return_value={'ready': False}), \
                patch.dict(board.PUBLISH, {'main': self.fail}):
            with self.assertRaises(SystemExit):
                board.revise(board.CUBE, True)

    def test_incomplete_or_unmeasured_is_not_zero(self):
        candidate = dict(status='ok', raw_error=.125, cases=2400, cells={str(k): [10., 80] for k in range(30)})
        self.assertEqual(value(candidate, .5, .25), 75.)
        self.assertEqual(value(dict(status='submission_failure'), .5, .25), 0.)
        for partial in (dict(cases=2399), dict(status='unmeasured'), dict(raw_error=.1)):
            with self.assertRaises(ValueError):
                value({**candidate, **partial}, .5, .25)
        candidate['cells']['0'][1] = 79
        with self.assertRaises(ValueError):
            value(candidate, .5, .25)

    def test_backup_milestones_count_panel_cells(self):
        row = dict(kind='new_version', model='a', setting='single', task='x', state='graded')
        self.assertEqual(progress([
            row, row, dict(row, kind='single_trial', model='z'), dict(row, kind='feedback_repair', model='x'),
            dict(row, model='b', state='unmeasured'), dict(row, setting='iterative', state='frozen'),
            dict(row, task='y', state='invalid_submission'), dict(row, task='z', state='started'),
        ]), (4, 2))


if __name__ == '__main__':
    unittest.main()
