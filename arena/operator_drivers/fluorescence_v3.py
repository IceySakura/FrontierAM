"""Fluorescence v3: v2 resources and scoring, independent final pools.

Both held-out splits use fluorescence.public_grade's per-case execution.
The v1 formal schedule only admits 96 particular IDs in 16 strata.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from ..operator_tasks import GRADER_PYTHON, ROOT
from .fluorescence_v2 import FluorescenceDeconvolutionV2

VERSION = ROOT / 'tasks/fluorescence-deconvolution/versions/v3'
BATCH = ROOT / 'var/raw/experiment-variants/fluorescence-deconvolution-v3-final'
COUNTS = {'samples': 32, 'feedback': 96, 'scored': 192}
DATA = {split: BATCH / split for split in COUNTS}
SCOPE = {'samples': 'samples', 'feedback': 'public', 'scored': 'private'}


class FluorescenceDeconvolutionV3(FluorescenceDeconvolutionV2):
    case_paths = DATA

    def data_set(self) -> str:
        return 'feedback' if os.environ.get('FRONTIERAM_FLUOR_V3_DATA') == 'feedback' else 'scored'

    def run_grader(self, source, out, placement):
        return self._run_split(self.data_set(), source, out, placement)

    def _run_split(self, split: str, source: Path, out: Path, placement) -> dict:
        """The samples path is only for operator smoke tests, never an evaluation selection."""
        out.parent.mkdir(parents=True, exist_ok=True)
        scope = SCOPE[split]
        try:
            dataset = self.case_paths[split]
            manifest = (dataset / 'manifest.json').read_bytes()
            # The manifest binds each input and truth digest; public_grade verifies
            # those bytes when it reads each case, so no second tree scan is needed.
            if (dataset.resolve().name != split
                    or hashlib.sha256(manifest).hexdigest() != self.lock()['manifest_sha256'][split]
                    or len(json.loads(manifest)['cases']) != COUNTS[split]):
                raise ValueError(f'{self.name}: wrong sealed {split} batch')
            self.warm_image(placement, out.parent / f'{out.name}-warmup.json')
            env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
            command = [GRADER_PYTHON, '-IB', VERSION / 'grader/grade_batch.py', self.root() / 'runtime',
                       dataset, source, out]
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=self.grade_timeout)
            (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
            if done.returncode:
                raise RuntimeError(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else 'grader failed')
            summary = json.loads((out / 'summary.json').read_text())
            rows = json.loads((out / 'records.json').read_text())
            status = summary['status']
            failed = [r for r in rows if r['status'] != 'ok']
            if (summary['scope'] != scope or summary['data'] != split or summary['case_count'] != COUNTS[split]
                    or (status == 'ok' and (len(rows) != COUNTS[split] or failed))):
                raise ValueError('inconsistent batch result')
            reason = (f'{len(failed)} cases failed; first {failed[0]["case_id"]}: {failed[0].get("reason")}'
                      if failed else summary['build'].get('reason'))
            return {'status': status, 'raw_error': summary['mean_nmse'] if status == 'ok' else None,
                    'reason': reason, 'package_score': None, 'cases': summary['case_count'],
                    'failures': summary['failure_cases'], 'scope': scope, 'data': split,
                    'mean_nmse_uncapped': summary.get('mean_nmse_uncapped'),
                    'max_wall_s': max((r.get('wall_s') or 0 for r in rows), default=None),
                    'stratum_means': summary.get('stratum_means')}
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            failure = {'status': 'infrastructure_failure', 'raw_error': None, 'scope': scope,
                       'data': split, 'reason': f'{type(exc).__name__}: {exc}'}
            out.mkdir(parents=True, exist_ok=True)
            (out / 'summary.json').write_text(json.dumps(failure) + '\n')
            return failure
