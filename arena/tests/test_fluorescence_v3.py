"""CPU-only tests. No Docker, reference runs or private reconstructions."""
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import arena.tasks  # noqa: F401  (operator plugins register in order)
from arena.operator_drivers.fluorescence_v3 import COUNTS, VERSION, FluorescenceDeconvolutionV3
from scripts.ops import databack
from scripts.seal import prepare_fluorescence_v3 as seal


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def task():
    return FluorescenceDeconvolutionV3(json.loads((VERSION / 'task.json').read_text()))


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'requires operator SciPy')
class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = seal.generator()

    def test_strata_and_forward_arrays(self):
        self.assertEqual(len(set(self.g.STRATA)), 32)
        self.assertEqual(COUNTS, {'samples': 32, 'feedback': 96, 'scored': 192})
        rng = np.random.default_rng(51)
        for label in ('gaussian/0/ordinary', 'tilted/1/fine', 'widefield/2/ordinary', 'confocal/3/fine'):
            observed, psf, clean = self.g.draw(rng, label)
            for array, width in ((observed, 32), (psf, 9), (clean, 32)):
                self.assertEqual(array.shape, (width,)*3)
                self.assertEqual(array.dtype, np.float32)
                self.assertTrue(np.isfinite(array).all() and array.min() >= 0)
            self.assertAlmostEqual(float(psf.sum()), 1., places=5)
            self.assertTrue(0.7 <= clean.max() <= 1.)

    def test_linear_convolution_crop_read_floor_and_clipping(self):
        clean, psf = np.zeros((32,)*3), np.zeros((9,)*3)
        clean[0, 0, 0] = 1.
        psf[4, 4, 3:6] = [0.25, 0.25, 0.5]
        noise = np.zeros_like(clean)
        noise[-1, -1, -1] = -1.
        rng = Mock()
        rng.uniform.side_effect = lambda low, _high, _size: low
        rng.poisson.side_effect = lambda mean: mean
        rng.normal.return_value = noise
        observed = self.g.observe(rng, clean, psf, 0)
        self.assertAlmostEqual(rng.normal.call_args.args[1], 0.6 / 12.)
        expected = np.zeros_like(clean)
        expected[0, 0, :2] = [0.25, 0.5]
        np.testing.assert_allclose(observed, expected, atol=1e-7)

    @unittest.skipUnless((seal.SEALED / 'lock.json').is_file(), 'requires local final seal')
    def test_balanced_independent_pools_and_samples_only_release(self):
        seal.check_cases(self.g.STRATA)
        with tarfile.open(seal.SEALED / 'public.tar') as tar:
            manifest = json.load(tar.extractfile('public-dev/manifest.json'))
            self.assertEqual(len(manifest['cases']), 32)
            self.assertFalse(manifest['seeds_included'] or manifest['generator_included'])
            allowed = {'problem.md', 'public-dev/manifest.json'}
            for row in manifest['cases']:
                self.assertEqual(row['category'], 'all')
                self.assertEqual(set(row), {'case', 'category', 'observed', 'truth', 'shape', 'psf_shape',
                                            'observed_sha256', 'truth_sha256'})
                allowed.update('public-dev/' + row[k] for k in ('observed', 'truth'))
            self.assertCountEqual(tar.getnames(), allowed)


class DriverTests(unittest.TestCase):
    def test_backup_detaches_old_reference_links_and_preserves_executable_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw'
            source = raw / 'fluorescence-v3-fast/source/build.sh'
            source.parent.mkdir(parents=True)
            source.write_bytes(b'#!/bin/sh\nexit 0\n')
            source.chmod(0o755)
            backup = Path(tmp) / 'saved-build.sh'
            os.link(source, backup)
            with patch.object(databack, 'RAW', raw):
                databack.place(source, backup)
                self.assertEqual(source.stat().st_nlink, 1)
                self.assertEqual(backup.read_bytes(), source.read_bytes())
                self.assertEqual(backup.stat().st_mode, source.stat().st_mode)
                backup.write_bytes(b'old backup')
                databack.place(source, backup)
                self.assertEqual(source.stat().st_nlink, 1)
                self.assertEqual(backup.read_bytes(), b'#!/bin/sh\nexit 0\n')

    def test_only_the_v3_feedback_switch_selects_feedback(self):
        t = task()
        with patch.dict(os.environ, {'FRONTIERAM_FLUOR_V2_DATA': 'feedback'}, clear=True):
            self.assertEqual(t.data_set(), 'scored')
            os.environ['FRONTIERAM_FLUOR_V3_DATA'] = 'feedback'
            self.assertEqual(t.data_set(), 'feedback')

    def test_missing_private_data_is_never_public_or_scored_zero(self):
        t = task()
        with tempfile.TemporaryDirectory() as tmp:
            t.case_paths = {'scored': Path(tmp) / 'scored'}
            out = Path(tmp) / 'output'
            part = t._run_split('scored', Path(tmp), out, None)
            self.assertEqual(json.loads((out / 'summary.json').read_text())['scope'], 'private')
            score = t.score({}, {'parts': {'candidate': part}}, None)
            self.assertEqual((score['status'], score['score']), ('unmeasured', None))

    @unittest.skipUnless((seal.V1 / 'lock.json').is_file(), 'requires local author runtime')
    def test_missing_submission_in_isolated_grader_is_private_and_scores_zero(self):
        # Empty source fails the real build preflight before Docker or case data are accessed.
        runtime = seal.V1 / json.loads((seal.V1 / 'lock.json').read_text())['roots']['operator'] / 'runtime'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, source, out = root / 'scored', root / 'empty', root / 'output'
            dataset.mkdir()
            source.mkdir()
            (dataset / 'manifest.json').write_text(json.dumps({'cases': [{}]*192}))
            subprocess.run([sys.executable, '-IB', VERSION / 'grader/grade_batch.py',
                            runtime, dataset, source, out], check=True)
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual((summary['scope'], summary['case_count'], summary['status']),
                             ('private', 192, 'submission_failure'))
            self.assertEqual(task().score({}, {'parts': {'candidate': summary}}, None)['score'], 0.)
            self.assertEqual(json.loads((out / 'records.json').read_text()), [])

    @unittest.skipUnless((seal.V1 / 'lock.json').is_file(), 'requires local author runtime')
    def test_original_case_loop_with_capping_and_whole_batch_failures(self):
        # Replace only Docker build/run; use the actual input validator, nMSE and aggregator.
        runtime = seal.V1 / json.loads((seal.V1 / 'lock.json').read_text())['roots']['operator'] / 'runtime'
        with patch.object(sys, 'path', [str(runtime), *sys.path]), patch.dict(sys.modules):
            grade = load(runtime / 'grade.py')
            batch = load(VERSION / 'grader/grade_batch.py')

        def build(_, directory):
            directory.mkdir()
            return {'status': 'ok'}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp, truth = root / 'in.npz', root / 'truth.npy'
            x = np.ones((4,)*3, dtype=np.float32)
            np.savez(inp, observed=x, psf=np.ones((1,)*3, dtype=np.float32))
            np.save(truth, x)
            cases = [{'case': name, 'category': 'all', 'observed': inp.name, 'truth': truth.name,
                      'observed_sha256': grade.digest(inp), 'truth_sha256': grade.digest(truth)} for name in ('a', 'b')]
            (root / 'manifest.json').write_text(json.dumps({'cases': cases}))
            grade.build_submission = build
            for split, scope, status in (('feedback', 'public', 'ok'), ('scored', 'private', 'ok'),
                                         ('scored', 'private', 'submission_failure'),
                                         ('scored', 'private', 'infrastructure_failure')):
                def run(_, __, directory, *, timeout_s, extra_env):
                    self.assertEqual((timeout_s, extra_env), (1.25, {'TIME_BUDGET_SECONDS': '1.25', 'SEED': '1'}))
                    if directory.name == 'b' and status != 'ok':
                        return {'status': status, 'reason': 'timeout'}
                    directory.mkdir(parents=True)
                    np.save(directory / 'pred.npy', x * (3 if directory.name == 'a' else 1))
                    return {'status': 'ok'}

                grade.run_case = run
                out = root / f'{split}-{status}'
                batch.public_grade(batch.BatchRuntime(grade, split), root, root, out)
                summary = json.loads((out / 'summary.json').read_text())
                self.assertEqual((summary['scope'], summary['status']), (scope, status))
                if status == 'ok':
                    self.assertEqual((summary['mean_nmse'], summary['mean_nmse_uncapped']), (0.5, 2.0))
                else:
                    self.assertIsNone(summary['mean_nmse'])
                    result = task().score({}, {'parts': {'candidate': summary}}, None)
                    self.assertEqual(result['score'], 0.0 if status == 'submission_failure' else None)
