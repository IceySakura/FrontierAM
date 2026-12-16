"""continuum-estimation v2 (repository-native, tasks/continuum-estimation/versions/v2/): limits of deterministic
numerical calculations drawn from six mechanisms with random structure (data/private/generation/generate.py).

One container per grading from the task image, started as polarization_v4.py starts its grader: the slot's CPU and
cgroup, no network, no new privileges, 2 GiB of memory and 2 GiB of swap as in v1. The grader (versions/v2/grader/
grade.py) and the case directory are copied to /tests, readable by root only; the submission to /src. grade.py runs
each case as UID 1000 on a fresh copy of the source and writes per_case.csv and summary.json, which are copied back.
FRONTIERAM_CONTINUUM_V2_DATA=feedback grades the 128 held-out feedback cases (the public feedback), anything else the
256 scored cases. Raw error: R = 12 + mean log10 relative error, lower is better.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import tempfile

from pathlib import Path

from ..operator_tasks import GIB, ROOT, OperatorTask

VERSION = ROOT / 'tasks/continuum-estimation/versions/v2'
DATA = {'scored': VERSION / 'data/private/scored', 'feedback': VERSION / 'data/public'}


def tree_sha(path: Path) -> str:
    """SHA-256 over the sorted relative paths and contents of every file below path."""
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob('*') if p.is_file()):
        digest.update(str(file.relative_to(path)).encode() + b'\0' + hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


class ContinuumEstimationV2(OperatorTask):
    grade_memory = 3 * GIB
    grade_timeout = 6 * 3600
    case_paths = DATA  # A separate pilot instance can bind its own hash-locked dataset.

    def data_set(self) -> str:
        return 'feedback' if os.environ.get('FRONTIERAM_CONTINUUM_V2_DATA') == 'feedback' else 'scored'

    def _checked(self) -> tuple[dict, Path]:
        lock = self.lock()
        grader = VERSION / 'grader/grade.py'
        if hashlib.sha256(grader.read_bytes()).hexdigest() != lock['grader_sha256']['grade.py']:
            raise RuntimeError(f'{self.name}: grader/grade.py differs from the sealed grader')
        cases = self.case_paths[self.data_set()]
        if tree_sha(cases) != lock['data_sha256'][self.data_set()]:
            raise RuntimeError(f'{self.name}: {cases} differs from the sealed cases')
        return lock, cases

    def run_grader(self, source: Path, out: Path, placement) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        try:
            lock, cases = self._checked()
        except RuntimeError as error:
            return {'status': 'infrastructure_failure', 'raw_error': None, 'reason': str(error)}
        docker = ['docker', '-H', placement.docker_host]
        name = f'frontieram-continuum-v2-{secrets.token_hex(6)}'
        bundle = Path(tempfile.mkdtemp(prefix='continuum-v2-'))
        console = []

        def run(*command: str, timeout: float = 600) -> subprocess.CompletedProcess:
            done = subprocess.run([*docker, *command], capture_output=True, text=True, timeout=timeout)
            console.append(f'$ docker {" ".join(command[:3])} ... -> {done.returncode}\n{done.stdout[-2000:]}{done.stderr[-2000:]}')
            return done

        graded = None
        try:
            shutil.copy2(VERSION / 'grader/grade.py', bundle / 'grade.py')
            shutil.copytree(cases, bundle / 'cases')
            created = run('create', '--name', name, '--network', 'none', '--cpus', '1', '--cpuset-cpus', placement.cpuset,
                          '--cgroup-parent', placement.cgroup_parent, '--memory', '2g', '--memory-swap', '4g',
                          '--pids-limit', '256', '--user', 'root', '--cap-drop', 'NET_RAW',
                          '--security-opt', 'no-new-privileges:true', '--log-driver', 'none', lock['image']['id'],
                          'sleep', 'infinity')
            if created.returncode:
                return {'status': 'infrastructure_failure', 'raw_error': None,
                        'reason': f'docker create: {created.stderr.strip()[-300:]}'}
            run('start', name)
            run('exec', name, 'mkdir', '-p', '/tests', '/src', '/logs/verifier')
            run('cp', f'{bundle}/.', f'{name}:/tests/')
            run('cp', f'{source}/.', f'{name}:/src/')
            run('exec', name, 'sh', '-c', 'chown -R root:root /tests /src && chmod -R go-rwx /tests && chmod -R a+rX /src')
            scope = 'public-feedback' if self.data_set() == 'feedback' else 'private'
            graded = run('exec', name, '/opt/continuum-runtime/bin/python3', '/tests/grade.py', '/tests/cases', '/src',
                         '/logs/verifier', '--case-limit', str(int(self.spec.get('case_limit_s', 60))), '--scope', scope,
                         timeout=self.grade_timeout)
            run('cp', f'{name}:/logs/verifier/.', str(out))
        except subprocess.TimeoutExpired:
            return {'status': 'infrastructure_failure', 'raw_error': None, 'reason': f'grading exceeded {self.grade_timeout} s'}
        finally:
            subprocess.run([*docker, 'rm', '-f', name], capture_output=True, text=True)
            shutil.rmtree(bundle, ignore_errors=True)
            (out.parent / f'{out.name}-grader.log').write_text('\n'.join(console))
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        status = summary.get('status')
        tail = (graded.stderr.strip().splitlines() or ['no summary'])[-1][:300] if graded is not None else 'no summary'
        return {'status': status if status in ('ok', 'submission_failure') else 'infrastructure_failure',
                'raw_error': summary.get('raw_error'), 'reason': summary.get('reason') or (None if status else tail),
                'package_score': None, 'cases': summary.get('cases'), 'failures': summary.get('failures'),
                'max_wall_s': summary.get('max_wall_s'), 'mean_loss': summary.get('mean_loss'), 'data': self.data_set()}
