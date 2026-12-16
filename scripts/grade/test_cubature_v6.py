"""The four private blocks are scheduling units, not four separate score distributions."""
import tempfile
import unittest
from pathlib import Path

from scripts.grade.cubature_v6 import TASK, merge, write_json
from scripts.paper.export_tables import measurements


class CubatureMerge(unittest.TestCase):
    def setUp(self):
        strong, weak, self.shards = [], [], []
        for d, shift in zip((2, 3, 5, 8), (4., -1., .5, -.5)):
            rows = []
            for i in range(64):
                row = dict(id=f'case-{d}-{i}', family='mixture', dimension=d, ok=True, queries=2048, elapsed_sec=1.)
                strong.append(dict(row, log10_rel_error=-4.))
                weak.append(dict(row, log10_rel_error=-3.))
                rows.append(dict(row, log10_rel_error=-4.-shift))
            self.shards.append(([r['id'] for r in rows],
                                dict(data='private', status='ok', cases=64, rows=rows, failures=0)))
        self.base = dict(qualified=True, task=TASK,
                         metrics={'parts': {'weak': {'rows': weak}, 'strong': {'rows': strong}}})

    def test_complete_union_and_paper_export(self):
        record = merge(self.shards[::-1], self.base)
        # Clip the gain of four to two, then average (+2,-1,+.5,-.5); only then map.
        self.assertEqual(record['score'], 56.25)
        with tempfile.TemporaryDirectory() as tmp:
            write_json(Path(tmp) / 'solutions/v6.3/example/score.json', dict(record, candidate_suite='test'))
            out = measurements(Path(tmp), TASK, {'folder': 'example'}, 'single')
            self.assertEqual((out['cases'], out['metric'], out['U'], out['W']), (256, .25, -1., 0.))

    def test_incomplete_is_not_zero(self):
        with self.assertRaises(ValueError):
            merge(self.shards[:-1], self.base)
        with self.assertRaises(ValueError):
            merge([*self.shards[:-1], self.shards[0]], self.base)
        self.shards[0][1].update(status='infrastructure_failure')
        with self.assertRaises(ValueError):
            merge(self.shards, self.base)

    def test_explicit_failure_voids_whole_submission(self):
        part = self.shards[2][1]
        part['rows'][0].update(ok=False, error='timeout')
        part.update(failures=1, status='submission_failure')
        record = merge(self.shards, self.base)
        self.assertEqual((record['status'], record['score']), ('submission_failure', 0.))


if __name__ == '__main__':
    unittest.main()
