import os
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

from arena.operator_drivers import sfm_query_complexity_v6 as driver
from arena.tasks import TASKS
from arena.public_v63 import mapped, raw_error


class TinyOracle:
    instance_sha256 = 'sealed'

    def __init__(self, _spec):
        pass

    def eval_mask(self, mask):
        return -1.0 if mask.tolist() == [True, False] else 0.0

    def eval_batch(self, masks):
        return np.array([self.eval_mask(mask) for mask in masks])


class QueryProtocolTest(unittest.TestCase):
    instance = {'id': 'case', 'n': 2, 'budget': 12, 'f_star': -1.0, 'family': 'test',
                'regime': 'tight', 'instance_sha256': 'sealed'}

    def grade(self, body):
        popen = subprocess.Popen

        def candidate(_cmd, **pipes):
            return popen([sys.executable, '-u', '-c', f'''
import json
init = json.loads(input())
assert init['op'] == 'init' and init['t_max'] == 128 and 'budget' not in init
def send(op, **payload):
    print(json.dumps(dict(op=op, **payload)))
{body}
'''], **pipes)

        with patch.object(driver.core, 'SFMOracle', TinyOracle), patch.object(driver, 'reset'), \
                patch.object(driver.subprocess, 'Popen', side_effect=candidate):
            return driver.run_instance(['docker'], 'sandbox', self.instance, 2)

    def test_counts_subsets_in_both_protocols_and_not_done(self):
        row = self.grade('''
send('eval', sets=[[], [0]])
assert json.loads(input())['values'] == [0, -1]
send('eval_bits', count=1, bits_b64='AQ==')
assert json.loads(input())['values'] == [-1]
send('done', subset=[0])
''')
        self.assertTrue(row['ok'], row)
        self.assertEqual(row['queried'], 3)
        self.assertEqual(row['error'], 3 / 128)

    def test_stops_at_first_done_and_penalizes_a_wrong_subset(self):
        row = self.grade("send('done', subset=[])\nsend('done', subset=[0])")
        self.assertFalse(row['ok'])
        self.assertEqual(row['queried'], 0)
        self.assertEqual(row['queries_used'], 128)
        self.assertEqual(row['f_hat'], 0.0)
        self.assertEqual(row['error'], 1.0)

    def test_keeps_exact_zero_query_success(self):
        row = self.grade("send('done', subset=[0])")
        self.assertTrue(row['ok'], row)
        self.assertEqual(row['error'], 0.0)

    def test_accepts_exactly_the_cap(self):
        row = self.grade("send('eval', sets=[[]] * 128)\ninput()\nsend('done', subset=[0])")
        self.assertTrue(row['ok'], row)
        self.assertEqual(row['error'], 1.0)

    def test_caps_overrun_invalid_output_and_crash(self):
        for body in ("send('eval', sets=[[]] * 129)", "send('done', subset=[0, 0])",
                     "raise SystemExit(2)", "send('done', subset=[0])\nraise SystemExit(2)",
                     "send('result', subset=[0])"):
            with self.subTest(body=body):
                row = self.grade(body)
                self.assertFalse(row['ok'], row)
                self.assertEqual(row['error'], 1.0)

    def test_sha_mismatch_is_infrastructure_failure(self):
        with patch.object(driver.core, 'SFMOracle', TinyOracle):
            with self.assertRaises(driver.OracleFault):
                driver.run_instance(['docker'], 'sandbox', {**self.instance, 'instance_sha256': 'wrong'}, 2)

    def test_large_reply_cannot_block_past_deadline(self):
        read_fd, write_fd = os.pipe()
        try:
            os.set_blocking(write_fd, False)
            with self.assertRaises(TimeoutError):
                driver.send_message(write_fd, {'values': [0.0] * 100_000}, time.monotonic() + 0.1, 0.1)
        finally:
            os.close(write_fd)
            os.close(read_fd)


class FeedbackTest(unittest.TestCase):
    def test_even_majority_failure_is_averaged(self):
        task = 'sfm-query-complexity-v6'
        weak = [{'id': str(i), 'category': 'a', 'regime': 'tight', 'status': 'wrong', 'accuracy': 1.0}
                for i in range(3)]
        strong = [{**r, 'status': 'passed', 'accuracy': 0.25} for r in weak]
        candidate = [*weak[:2], {**weak[2], 'status': 'passed', 'accuracy': 0.0}]
        self.assertEqual(raw_error(task, weak), 1.0)
        self.assertEqual(raw_error(task, candidate), 2 / 3)
        self.assertAlmostEqual(mapped(task, candidate, weak, strong), 50 * (1 - 2 / 3) / (1 - 0.25))
        self.assertEqual(mapped(task, strong, weak, strong), 50.0)

    def test_private_scoring_also_caps_relative_wall_timeout_per_case(self):
        task = TASKS['sfm-query-complexity-v6']
        strong = [{'id': str(i), 'family': 'test', 'regime': 'tight', 'ok': True,
                   't_max': 128, 'error': 0.25, 'wall_s': 1.0} for i in range(3)]
        weak = [{**r, 'ok': False, 'error': 1.0} for r in strong]
        candidate = [{**strong[0], 'wall_s': 6.0}, weak[1], {**strong[2], 'error': 0.0}]
        result = task.score(None, {'parts': {'candidate': {'status': 'ok', 'rows': candidate}}},
                            {'metrics': {'parts': {'weak': {'rows': weak}, 'strong': {'rows': strong}}}})
        self.assertEqual(result['raw_error'], 2 / 3)
        self.assertEqual(result['failures'], 2)
