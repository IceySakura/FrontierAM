"""blackbox-cubature v4 (repository-native, tasks/blackbox-cubature/versions/v4/): random mixtures of spline and cosine
ridges, separable spline products and peaks (data/private/generation/generate.py), graded by the v2 interactive driver
(arena/operator_drivers/blackbox_cubature.py) with the v4 oracle (data/private/grader/oracle.py) and the v2 score
(paired gain over the strong reference, plain Monte Carlo as 0). Cases: data/private/cases.json (256 scored) or, with
FRONTIERAM_CUBATURE_DATA=public, data/public/cases.json (128 held-out feedback); the oracle and both case files are
checked against the sealed hashes. During development the 24 samples are answered by a host-side service
(arena/operator_drivers/cubature_v4_samples.py) on a Unix socket mounted at /run/cubature-samples, so their functions
never enter the workspace.
"""
from __future__ import annotations

import hashlib
import json
import subprocess

from pathlib import Path

from ..operator_tasks import GRADER_PYTHON, ROOT, BlackboxCubatureV2

VERSION = ROOT / 'tasks/blackbox-cubature/versions/v4'
FILES = {'oracle': VERSION / 'data/private/grader/oracle.py', 'private': VERSION / 'data/private/cases.json',
         'public': VERSION / 'data/public/cases.json', 'samples': VERSION / 'data/private/samples.json'}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BlackboxCubatureV4(BlackboxCubatureV2):
    VERSION = VERSION
    case_paths = FILES

    def oracle(self) -> Path:
        return self.case_paths['oracle']

    def cases(self) -> list[dict]:
        return json.loads(self.case_paths[self.data_set()].read_text())['cases']

    def run_grader(self, source, out, placement, case_ids=None):
        sealed = self.lock()['data_sha256']
        for key in ('oracle', self.data_set()):
            if _sha(self.case_paths[key]) != sealed[key]:
                return {'status': 'infrastructure_failure', 'raw_error': None,
                        'reason': f'{self.name}: {self.case_paths[key]} differs from the sealed file'}
        return super().run_grader(source, out, placement, case_ids)

    def dev_service(self, output: Path):
        """The samples' oracle on a Unix socket mounted at /run/cubature-samples (workspace tools/oracle_client.py)."""
        directory = Path('/run/frontieram/cubature-samples') / output.name
        directory.mkdir(parents=True)
        directory.chmod(0o755)
        process = subprocess.Popen([str(GRADER_PYTHON), '-B', str(ROOT / 'arena/operator_drivers/cubature_v4_samples.py'),
                                    str(directory)], cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=(output / 'sample-service.log').open('wb'), text=True)
        if process.stdout.readline().strip() != 'ready':
            process.kill()
            raise RuntimeError(f'cubature v4 sample service did not start ({output / "sample-service.log"})')

        def stop():
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        return ['--mount', f'type=bind,src={directory},dst=/run/cubature-samples'], stop
