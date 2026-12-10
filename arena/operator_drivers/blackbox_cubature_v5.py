"""blackbox-cubature v5 (tasks/blackbox-cubature/versions/v5/): the v4 program half under the two-axis dual-task
standard (results/DUAL_TASK_THEORY_STANDARD_20261209.md). Same instances, oracle and paired-gain score as v4; the one
scoring change is that a failed, timed-out or protocol-violating case now takes the per-case error cap (relative error
>= 1, e = 0) instead of voiding the whole submission. The theory half is workspace/THEORY_PROBLEM.md and is judged
separately; this driver only produces the program score.
"""
from __future__ import annotations

import hashlib
import json
import os

from pathlib import Path

from ..operator_tasks import ROOT
from .blackbox_cubature_v4 import BlackboxCubatureV4

VERSION = ROOT / 'tasks/blackbox-cubature/versions/v5'
FILES = {'oracle': VERSION / 'data/private/grader/oracle.py', 'private': VERSION / 'data/private/cases.json',
         'public': VERSION / 'data/public/cases.json', 'samples': VERSION / 'data/private/samples.json'}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BlackboxCubatureV5(BlackboxCubatureV4):
    VERSION = VERSION
    FAILURES_CAPPED = True

    def oracle(self) -> Path:
        return FILES['oracle']

    def cases(self) -> list[dict]:
        return json.loads(FILES[self.data_set()].read_text())['cases']

    def run_grader(self, source, out, placement, case_ids=None):
        sealed = self.lock()['data_sha256']
        for key in ('oracle', self.data_set()):
            if _sha(FILES[key]) != sealed[key]:
                return {'status': 'infrastructure_failure', 'raw_error': None,
                        'reason': f'{self.name}: {FILES[key]} differs from the sealed file'}
        return super(BlackboxCubatureV4, self).run_grader(source, out, placement, case_ids)

    def dev_service(self, output: Path):
        os.environ['FRONTIERAM_CUBATURE_VERSION'] = 'v5'  # the sample service reads this version's samples.json
        return super().dev_service(output)
