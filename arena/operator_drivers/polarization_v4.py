"""polarization-demosaicking model-based versions (repository-native): scenes drawn from a known model, graded against
per-scene lower bounds. v4 (tasks/polarization-demosaicking/versions/v4/): periodic Voronoi regions; v5 (versions/v5/):
materials on curved random partitions; v6 (versions/v6/): denser partitions with sub-pixel material shares and
polarization twins. The version directory is the task name's last dash-separated part.

One container per grading from the task image, started as arena/operator_drivers/continuum.py starts its verifier: the
slot's CPU and cgroup, no network, no new privileges. The grader bundle (versions/<v>/grader/*.py with the public
generator) and the scene list (seeds, bounds, truth hashes) are copied to /tests, readable by root only; the submission
to /workspace/submission. grade.py regenerates each scene, runs the submission as UID 1000 on the mosaic alone and writes
per_scene.csv, summary.json and verdict.json, which are copied back. FRONTIERAM_POLAR_V4_DATA=feedback (every version)
grades the 30 held-out feedback scenes (the public feedback), anything else the 150 scored scenes.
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

VERSIONS = ROOT / 'tasks/polarization-demosaicking/versions'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PolarizationDemosaickingModel(OperatorTask):
    grade_memory = 5 * GIB
    grade_timeout = 4 * 3600

    @property
    def version(self) -> Path:
        return VERSIONS / self.name.rsplit('-', 1)[1]

    def data_set(self) -> str:
        return 'feedback' if os.environ.get('FRONTIERAM_POLAR_V4_DATA') == 'feedback' else 'scored'

    def _checked(self) -> tuple[dict, Path]:
        """The lock and the scene list of this grading, both as sealed."""
        lock = self.lock()
        for name, digest in lock['grader_sha256'].items():
            if _sha(self.version / 'grader' / name) != digest:
                raise RuntimeError(f'{self.name}: grader/{name} differs from the sealed grader')
        scenes = ROOT / lock['data'][self.data_set()]
        if _sha(scenes) != lock['data_sha256'][self.data_set()]:
            raise RuntimeError(f'{self.name}: {scenes} differs from the sealed scene list')
        return lock, scenes

    def run_grader(self, source: Path, out: Path, placement) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        try:
            lock, scenes = self._checked()
        except RuntimeError as error:
            return {'status': 'infrastructure_failure', 'raw_error': None, 'reason': str(error)}
        docker = ['docker', '-H', placement.docker_host]
        name = f'frontieram-polar-{self.version.name}-{secrets.token_hex(6)}'
        bundle = Path(tempfile.mkdtemp(prefix=f'polar-{self.version.name}-'))
        console = []

        def run(*command: str, timeout: float = 600) -> subprocess.CompletedProcess:
            done = subprocess.run([*docker, *command], capture_output=True, text=True, timeout=timeout)
            console.append(f'$ docker {" ".join(command[:3])} ... -> {done.returncode}\n{done.stdout[-2000:]}{done.stderr[-2000:]}')
            return done

        try:
            for path in (self.version / 'grader').glob('*.py'):
                shutil.copy2(path, bundle / path.name)
            shutil.copy2(self.version / 'workspace/generator.py', bundle / 'generator.py')
            shutil.copy2(scenes, bundle / 'scenes.json')
            created = run('create', '--name', name, '--network', 'none', '--cpus', '1', '--cpuset-cpus', placement.cpuset,
                          '--cgroup-parent', placement.cgroup_parent, '--memory', '5g', '--memory-swap', '5g',
                          '--pids-limit', '256', '--user', 'root', '--cap-drop', 'NET_RAW',
                          '--security-opt', 'no-new-privileges:true', '--log-driver', 'none', lock['image']['id'],
                          'sleep', 'infinity')
            if created.returncode:
                return {'status': 'infrastructure_failure', 'raw_error': None, 'reason': f'docker create: {created.stderr.strip()[-300:]}'}
            run('start', name)
            run('exec', name, 'mkdir', '-p', '/tests', '/workspace/submission', '/logs/verifier')
            run('cp', f'{bundle}/.', f'{name}:/tests/')
            run('cp', f'{source}/.', f'{name}:/workspace/submission/')
            run('exec', name, 'sh', '-c', 'chown -R root:root /tests && chmod -R go-rwx /tests && chmod -R a+rX /workspace/submission')
            scope = 'public-feedback' if self.data_set() == 'feedback' else 'private'
            graded = run('exec', name, 'python3', '/tests/grade.py', '/tests/scenes.json', '/workspace/submission',
                         '/logs/verifier', '--cpu-limit', str(int(self.spec.get('case_limit_s', 60))), '--scope', scope,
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
        return {'status': status if status in ('ok', 'submission_failure') else 'infrastructure_failure',
                'raw_error': summary.get('raw_error'),
                'reason': summary.get('reason') or (None if status else (graded.stderr.strip().splitlines() or ['no summary'])[-1][:300]),
                'package_score': None, 'scenes': summary.get('scenes'), 'failures': summary.get('failures'),
                'max_cpu_s': summary.get('max_cpu_s'), 'data': self.data_set(),
                'mean_ln_ratio_unclamped': summary.get('mean_ln_ratio_unclamped')}
