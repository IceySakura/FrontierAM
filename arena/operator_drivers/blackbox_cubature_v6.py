"""Single-program cubature experiment: the v4 protocol, references and scoring on the independent v6 pools."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from .blackbox_cubature_v4 import GRADER_PYTHON, BlackboxCubatureV4, _sha
from .cubature_v6_samples import ORACLE, POOLS, ROOT, SAMPLES, VERSION

FILES = {
    'oracle': ORACLE,
    'base_oracle': VERSION.parent / 'v4/data/private/grader/oracle.py',  # imported by the sealed v6 oracle
    'samples': SAMPLES,
    'public': POOLS / 'feedback/cases.json',
    'private': POOLS / 'scored/cases.json',
}


class BlackboxCubatureV6(BlackboxCubatureV4):
    VERSION = VERSION
    case_paths = FILES
    FAILURES_CAPPED = False

    def run_grader(self, source, out, placement, case_ids=None):
        # v4 checks the primary oracle and selected pool. v6 also calls the v4 component integrals.
        if _sha(FILES['base_oracle']) != self.lock()['data_sha256']['base_oracle']:
            return {'status': 'infrastructure_failure', 'raw_error': None,
                    'reason': f'{self.name}: base oracle differs from the sealed file'}
        return super().run_grader(source, out, placement, case_ids)

    def dev_service(self, output: Path):
        """Mount only the per-attempt socket, never a data directory or a version taken from the environment."""
        sealed = self.lock()['data_sha256']
        for key in ('samples', 'oracle', 'base_oracle'):
            if _sha(FILES[key]) != sealed[key]:
                raise RuntimeError(f'{self.name}: {key} differs from the sealed file')
        root = Path('/run/frontieram/cubature-v6')
        root.mkdir(parents=True, exist_ok=True)
        sockets = tempfile.TemporaryDirectory(dir=root)
        directory = Path(sockets.name)
        directory.chmod(0o755)
        log = output / 'sample-service.log'
        with log.open('wb') as err:
            process = subprocess.Popen(
                [str(GRADER_PYTHON), '-I', '-B', str(Path(__file__).with_name('cubature_v6_samples.py')), str(directory)],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=err, text=True,
                env={'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'},
            )

        def stop():
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()
            sockets.cleanup()

        if process.stdout.readline().strip() != 'ready':
            stop()
            raise RuntimeError(f'cubature v6 sample service did not start ({log})')
        return ['--mount', f'type=bind,src={directory},dst=/run/cubature-samples,readonly'], stop
