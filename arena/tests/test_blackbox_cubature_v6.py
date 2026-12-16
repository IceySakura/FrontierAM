"""Data routing, v4 score and the query-only v6 package. No feedback or scored function is evaluated."""
import io
import json
import math
import os
import socket
import subprocess
import sys
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from arena.tasks import TASKS  # load the task plugins in registry order
from arena.operator_drivers.blackbox_cubature import load_oracle
from arena.operator_drivers.blackbox_cubature_v6 import BlackboxCubatureV6, FILES, VERSION
from scripts.seal.prepare_cubature_v6 import LISTING, SEALED, public_tar

NAME = 'blackbox-cubature-v6'


def part(errors):
    rows = [dict(id=str(i), family='mixture', dimension=d, ok=True, log10_rel_error=e)
            for i, (d, e) in enumerate(zip((2, 2, 8), errors))]
    return dict(status='ok', cases=3, failures=0, data='private', rows=rows)


class CubatureV6Test(unittest.TestCase):
    def setUp(self):
        self.task = BlackboxCubatureV6(TASKS[NAME].spec)

    def test_data_only_experiment(self):
        self.assertEqual(self.task.name, NAME)
        self.assertEqual(self.task.spec['feedback']['task'], NAME)
        self.assertEqual(self.task.spec['references'], TASKS['blackbox-cubature-v4'].spec['references'])
        self.assertEqual(self.task.oracle(), VERSION / 'data/private/grader/oracle.py')
        self.assertFalse(self.task.FAILURES_CAPPED)
        with patch.dict(os.environ, FRONTIERAM_CUBATURE_DATA='public'):
            self.assertEqual(self.task.data_set(), 'public')
            self.assertEqual(self.task.case_paths[self.task.data_set()].parent.name, 'feedback')
            del os.environ['FRONTIERAM_CUBATURE_DATA']
            self.assertEqual(self.task.data_set(), 'private')
            self.assertEqual(self.task.case_paths[self.task.data_set()].parent.name, 'scored')
        self.assertEqual(FILES['samples'].parent.name, 'samples')

    def test_paired_gain_and_failure_cliff(self):
        baseline = dict(metrics=dict(parts=dict(weak=part([-2] * 3), strong=part([-3] * 3))))

        def score(candidate):
            return self.task.score({}, dict(parts=dict(candidate=candidate)), baseline)['score']

        for err, expected in ((-2, 0), (-2.5, 25), (-3, 50), (-6, 100)):
            self.assertEqual(score(part([err] * 3)), expected)
        self.assertEqual(score(part([-6, -3, -3])), 62.5)  # gains [2, 0] and [0], not a flat mean
        failure = part([-6] * 3)
        failure.update(status='submission_failure', failures=1, reason='bad query')
        failure['rows'][0].update(ok=False, error='bad query')
        self.assertEqual(score(failure), 0)
        self.assertIsNone(score(dict(status='infrastructure_failure', reason='no grader')))

    def test_public_tar(self):
        with tarfile.open(fileobj=io.BytesIO(public_tar())) as archive:
            self.assertCountEqual(archive.getnames(), [
                'problem.md', 'samples/samples.json', 'tools/local_eval.py', 'tools/oracle_client.py',
                'examples/mc_submission/run.sh', 'examples/mc_submission/mc.py', 'examples/mc_submission/README.md',
            ])
            self.assertTrue(archive.getmember('examples/mc_submission/run.sh').mode & 0o111)
            rows = json.load(archive.extractfile('samples/samples.json'))['instances']
        self.assertEqual(Counter(i['dimension'] for i in rows), {d: 8 for d in (2, 3, 5, 8)})
        self.assertEqual(len({i['id'] for i in rows}), 32)
        for item in rows:
            self.assertEqual(set(item), {'id', 'dimension', 'reference_value', 'e_reference', 'e_mc'})
            self.assertTrue(math.isfinite(item['reference_value']) and item['reference_value'] != 0)
            self.assertTrue(all(-15 <= item[key] <= 0 for key in ('e_reference', 'e_mc')))

    @unittest.skipUnless((SEALED / 'lock.json').exists() and FILES['samples'].exists(), 'requires sealed operator pools')
    @patch.dict(os.environ, FRONTIERAM_CUBATURE_VERSION='v4', FRONTIERAM_CUBATURE_DATA='public')
    def test_host_service_matches_only_samples(self):
        samples = json.loads(FILES['samples'].read_text())['cases']
        listed = json.loads(LISTING.read_text())['instances']
        oracle = load_oracle(FILES['oracle'])
        self.assertEqual((SEALED / 'public.tar').read_bytes(), public_tar())
        self.assertEqual(self.task.lock()['cases'], {'samples': 32, 'public': 128, 'private': 256})
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        mounts, stop = self.task.dev_service(Path(tmp))
        self.addCleanup(stop)
        self.assertEqual(os.environ['FRONTIERAM_CUBATURE_VERSION'], 'v4')
        self.assertTrue(mounts[1].endswith(',dst=/run/cubature-samples,readonly'))
        directory = Path(mounts[1].split('src=')[1].split(',')[0])
        client = self.enterContext(socket.socket(socket.AF_UNIX))
        client.connect(str(directory / 'oracle.sock'))
        stream = self.enterContext(client.makefile('rwb'))

        def ask(**request):
            stream.write((json.dumps(request) + '\n').encode())
            stream.flush()
            return json.loads(stream.readline())

        self.assertEqual(ask(list=True)['instances'], [
            dict(id=i['id'], dimension=i['dimension'], used=0, cap=2**18) for i in listed])
        for c, item in zip(samples, listed):
            point = [0.5] * c['dimension']
            value, exact = oracle(c, point)
            self.assertEqual(item['id'], c['case_id'])
            self.assertEqual(item['reference_value'], exact)
            self.assertEqual(ask(instance=item['id'], points=[point]), {'values': [value]})
        self.assertIn('error', ask(instance='feedback/instance-000', points=[point]))
        self.assertIn('error', ask(instance=item['id'], points=[[2.] * len(point)]))
        self.assertIn('error', ask(instance=item['id'], points=[point] * 4097))
        self.assertTrue(all(i['used'] == 1 for i in ask(list=True)['instances']))

        workspace = VERSION / 'workspace'
        first = listed[0]
        output = subprocess.check_output(
            [sys.executable, '-IB', workspace / 'tools/local_eval.py', '--only', first['id'],
             '--submission', workspace / 'examples/mc_submission'],
            env={'PATH': f'{Path(sys.executable).parent}:/usr/bin:/bin', 'CUBATURE_SAMPLES': str(LISTING),
                 'CUBATURE_ORACLE_SOCKET': str(directory / 'oracle.sock'), 'OPENBLAS_NUM_THREADS': '1',
                 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'},
            timeout=40, text=True)
        self.assertIn(f"e={first['e_mc']:7.2f}", output)
        self.assertEqual(ask(list=True)['instances'][0]['used'], 1 + 2048)


if __name__ == '__main__':
    unittest.main()
