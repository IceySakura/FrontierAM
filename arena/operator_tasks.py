"""Operator-delivered tasks (tasks/operator/<name>/task.json, sealed by scripts/seal/prepare_operator_tasks.py).

Each package brings its own host grader and per-case workers. They run here unchanged apart from the declared
portability edits, inside a grading slot: a docker shim first on the grader's PATH maps the package's ARM64
platform, CPU index and image IDs onto the slot's CPU, cgroup slice and sealed amd64 image, and DOCKER_HOST names the
slot's daemon. A baseline grades the package's weak and strong references in one job; their raw errors measured on
this machine are the 0- and 50-point anchors of the 100-point score (the package's own scale is 0/5/10).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time

from pathlib import Path
from types import SimpleNamespace

from .tasks import GIB, Placement, Task, tar_directory, write

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / '.runtime-ops'
SPECS = ROOT / 'tasks'  # tasks/<family>/versions/<version>/task.json
PAIR = 'FRONTIERAM_REFERENCE_PAIR.json'
# Host-side graders use the packages' pinned host NumPy (2.3.5), separate from the orchestration environment.
GRADER_PYTHON = ROOT / '.venv-ops/bin/python'


def score_100(raw: float, weak: float, strong: float) -> float:
    """The packages' 0/5/10 piecewise-linear mapping, times 10: weak reference 0, strong reference 50, exact 100."""
    if raw >= weak:
        return 0.0
    if raw >= strong:
        return 50.0 * (weak - raw) / (weak - strong)
    return 100.0 - 50.0 * raw / strong


class OperatorTask(Task):
    grade_isolation = 'shared'
    paired = False
    grade_timeout = 6 * 3600
    tmp_exec = False          # True: the shim makes the grader's /tmp tmpfs executable (arena/docker_shim.py)

    def __init__(self, spec: dict):
        self.spec = spec
        self.name = spec['name']
        self.instruction = spec['instruction']
        self.submission_note = spec['submission_note']
        self.status = spec['status']

    # Sealed material -------------------------------------------------------------------------------------------
    @property
    def sealed(self) -> Path:
        return OPS / self.name

    def lock(self) -> dict:
        return json.loads((self.sealed / 'lock.json').read_text())

    def root(self, package: str = 'operator') -> Path:
        return self.sealed / self.lock()['roots'][package]

    def assets(self, runtime: dict):
        from .tasks import TASKS

        lock = self.lock()
        public = self.sealed / 'public.tar'
        if _sha(public) != lock['public_tar_sha256']:
            raise RuntimeError(f'{self.name}: sealed public package changed')
        return SimpleNamespace(controller=TASKS['exponential'].assets(runtime).controller, public_tar=public, lock=lock)

    def dev_config(self, *args, **kwargs):
        raise ValueError(f'{self.name} is an operator task; develop it with --protocol v6 or v6.1')

    # References ------------------------------------------------------------------------------------------------
    def reference_dir(self, which: str) -> Path:
        path = self.spec['references'][which]
        # 'repo:<path>' names a reference kept in this repository (tasks/<family>/references/r<k>/).
        return ROOT / path[len('repo:'):] if path.startswith('repo:') else self.root() / path

    def reference_archive(self, runtime: dict, output: Path) -> Path:
        output.mkdir(parents=True, exist_ok=True)
        pair = output / 'pair'
        for which in ('weak', 'strong'):
            shutil.copytree(self.reference_dir(which), pair / which)
            # Graders require a README.md beside solution.py; maintenance references may ship without one.
            if not (pair / which / 'README.md').exists():
                (pair / which / 'README.md').write_text(f'{which} reference of {self.name}, graded for the local anchors.\n')
        (pair / PAIR).write_text(json.dumps({'task': self.name, 'references': self.spec['references']}) + '\n')
        return tar_directory(pair, output / 'incoming.tar')

    # Grading ---------------------------------------------------------------------------------------------------
    def shim_environment(self, placement: Placement, log: Path) -> dict:
        lock = self.lock()
        if not lock['image']['id']:
            raise RuntimeError(f'{self.name}: amd64 image not built; run prepare_operator_tasks.py --build-images')
        shim_dir = log.parent / 'shim'
        shim_dir.mkdir(exist_ok=True)
        wrapper = shim_dir / 'docker'
        wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} -IS {ROOT / "arena/docker_shim.py"} "$@"\n')
        wrapper.chmod(0o755)
        config = {'platform': 'linux/amd64', 'cpuset': placement.cpuset, 'cgroup_parent': placement.cgroup_parent,
                  'images': {old: lock['image']['id'] for old in lock['image']['replaces']}, 'log': str(log),
                  'tmp_exec': self.tmp_exec}
        return {**os.environ, 'PATH': f'{shim_dir}:{os.environ.get("PATH", "/usr/bin:/bin")}',
                'DOCKER_HOST': placement.docker_host, 'FRONTIERAM_REAL_DOCKER': shutil.which('docker'),
                'FRONTIERAM_DOCKER_SHIM': json.dumps(config), 'PYTHONDONTWRITEBYTECODE': '1'}

    def run_grader(self, source: Path, out: Path, placement: Placement) -> dict:
        raise NotImplementedError

    async def grade(self, runtime, placement, output):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement) for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate', 'parts': {'candidate': self.run_grader(source, output / 'candidate', placement)}}

    def metrics(self, output, raw):
        return {'raw': raw, 'kind': raw.get('kind'), 'parts': raw.get('parts', {})}

    def baseline_ok(self, metrics):
        parts = metrics['parts']
        weak, strong = parts.get('weak', {}), parts.get('strong', {})
        ok = (weak.get('status') == strong.get('status') == 'ok' and _finite(weak.get('raw_error'))
              and _finite(strong.get('raw_error')) and weak['raw_error'] > strong['raw_error'] > 0)
        reason = ('both references valid; local anchors weak %.6g > strong %.6g' % (weak['raw_error'], strong['raw_error'])
                  if ok else f'reference pair not valid: weak={weak.get("status")} strong={strong.get("status")}')
        return ok, reason

    def score(self, runtime, metrics, baseline):
        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason'), 'raw_error': part.get('raw_error')}
        result = {'status': 'ok', 'raw_error': part['raw_error'], 'package_score': part.get('package_score')}
        if baseline is not None:
            weak = baseline['metrics']['parts']['weak']['raw_error']
            strong = baseline['metrics']['parts']['strong']['raw_error']
            result.update(score=score_100(part['raw_error'], weak, strong), anchors={'weak': weak, 'strong': strong})
        else:
            result['score'] = None
        return result


class GalaxyGravity(OperatorTask):
    grade_memory = 4 * GIB

    def run_grader(self, source, out, placement):
        root = self.root()
        official = json.loads((root / 'private/scoring-config.json').read_text())
        cases = [dict(c, input=str(root / c['input']), truth=str(root / c['truth'])) for c in official['cases']]
        mode, repeats = 'calibration', official['repeats']
        # FRONTIERAM_GALAXY_DATA=public grades the public snapshots, every call even after a failure (v6.3 feedback).
        if os.environ.get('FRONTIERAM_GALAXY_DATA') == 'public':
            public = self.root('public') / 'public-dev'
            cases = [dict(c, input=str(public / c['input']), truth=str(public / c['truth']))
                     for c in json.loads((public / 'manifest.json').read_text())['cases']]
            mode, repeats = 'diagnostic', 1
        config = {'image': self.lock()['image']['id'], 'cpu': int(placement.cpuset), 'cpu_limit_s': official['cpu_limit_s'],
                  'repeats': repeats, 'mode': mode, 'cases': cases}
        out.parent.mkdir(parents=True, exist_ok=True)
        config_path = out.parent / f'{out.name}-config.json'
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        grader = root / 'tasks/galaxy-gravity/harbor/tests/grade.py'
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        done = subprocess.run([str(GRADER_PYTHON), '-IB', str(grader), '--submission', str(source), '--output', str(out),
                               '--config', str(config_path)], env=env, capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        status = summary.get('status', 'infrastructure_failure')
        raw = summary.get('raw_error')
        records = summary.get('records', [])
        return {'status': status, 'raw_error': float(raw) if raw is not None else None, 'reason': summary.get('reason'),
                'package_score': None, 'calls': len(records),
                'max_cpu_s': max((r.get('cpu_s') or 0 for r in records), default=None),
                'cpu_limit_s': official['cpu_limit_s']}


class GalaxyGravityV2(GalaxyGravity):
    """galaxy-gravity at 131,072 particles (scripts/seal/prepare_galaxy_v2.py); same grader, references and budget."""


class GalaxyGravityV3(GalaxyGravityV2):
    """Protocol v6.3 version (scripts/seal/prepare_v63.py): the task author's references (r1, two Treecode2 settings) with
    a log-scale mapping, since accuracies span many orders of magnitude (results/BASELINE_POLICY.md)."""

    def score(self, runtime, metrics, baseline):
        result = super().score(runtime, metrics, baseline)
        if result.get('status') == 'ok' and baseline is not None:
            from .public_v63 import galaxy_score
            result['score'] = galaxy_score(result['raw_error'], result['anchors']['weak'], result['anchors']['strong'])
        return result


class GalaxyGravityV4(GalaxyGravityV3):
    """v3 with the author's B.4 data (scripts/seal/prepare_galaxy_v4.py): 80 snapshots at four scales, each with its own
    CPU limit, graded in shards with the B.4 grader's diagnostic mode (any case subset, per-case limits, three calls
    each); scripts/grade/galaxy-v4-suite-score.py averages the four snapshots of each scale x family cell and the 20
    cells with equal weight, then applies the v3 log mapping.

    FRONTIERAM_GALAXY_DATA=public grades the feedback pool. FRONTIERAM_GALAXY_V4_TIMING=<seconds> replaces every case
    limit by that value (limit calibration, scripts/analyze/galaxy-v4-calibrate.py). The grader's /tmp allows
    execution as the development container's does (tmp_exec; user decision 2026-11-26)."""
    grade_timeout = 8 * 3600
    tmp_exec = True

    def cases(self) -> list[dict]:
        if os.environ.get('FRONTIERAM_GALAXY_DATA') == 'public':
            base = self.root('public') / 'public-dev'
            cases = json.loads((base / 'manifest.json').read_text())['cases']
        else:
            base = self.root()
            cases = json.loads((base / 'private/scoring-config.json').read_text())['cases']
        timing = os.environ.get('FRONTIERAM_GALAXY_V4_TIMING')
        out = []
        for c in cases:
            limit = float(timing) if timing else c.get('cpu_limit_s')
            if limit is None:
                raise RuntimeError(f'{self.name}: {c["case"]} has no calibrated CPU limit (run galaxy-v4-calibrate.py)')
            out.append({k: c[k] for k in ('case', 'family', 'n', 'input_sha256', 'truth_sha256')} |
                       {'input': str(base / c['input']), 'truth': str(base / c['truth']), 'cpu_limit_s': limit})
        return out

    def suite(self, runtime=None) -> list[dict]:
        return [{'id': c['case'], 'group': f'{c["n"]}/{c["family"]}', 'time_limit_seconds': c['cpu_limit_s'],
                 'cost': 3 * (c['cpu_limit_s'] + 2)} for c in self.cases()]

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids) for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    max_submission_bytes = 256 * 2**20    # stated in SCORING_DISCLOSURE (user decision 2026-11-26)

    def run_grader(self, source, out, placement, case_ids=None):
        root = self.root()
        cases = self.cases()
        if case_ids:
            wanted = set(case_ids)
            cases = [c for c in cases if c['case'] in wanted]
        size = sum(p.stat().st_size for p in Path(source).rglob('*') if p.is_file() and not p.is_symlink())
        if size > self.max_submission_bytes and not (Path(source) / PAIR).exists():
            return {'status': 'submission_failure', 'reason': f'submission holds {size} bytes, above the 256 MiB limit',
                    'raw_error': None, 'package_score': None, 'calls': 0, 'cases': [], 'max_cpu_s': None}
        # feedback runs each snapshot once so that a test with the 4,194,304-particle snapshot stays within its 15-minute
        # cap (2026-11-27); formal grading and limit calibration keep three calls
        once = os.environ.get('FRONTIERAM_GALAXY_DATA') == 'public' and not os.environ.get('FRONTIERAM_GALAXY_V4_TIMING')
        config = {'image': self.lock()['image']['id'], 'cpu': int(placement.cpuset), 'repeats': 1 if once else 3,
                  'mode': 'diagnostic', 'cases': cases}
        out.parent.mkdir(parents=True, exist_ok=True)
        config_path = out.parent / f'{out.name}-config.json'
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        grader = root / 'tasks/galaxy-gravity/harbor/tests/grade.py'
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        done = subprocess.run([str(GRADER_PYTHON), '-IB', str(grader), '--submission', str(source), '--output', str(out),
                               '--config', str(config_path)], env=env, capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        by_case = (summary.get('strata') or {}).get('by_case', {})
        return {'status': summary.get('status', 'infrastructure_failure'), 'reason': summary.get('reason'),
                'raw_error': None, 'package_score': None, 'calls': len(summary.get('records', [])),
                'cases': [{'case': k, 'n': v['n'], 'family': v['family'], 'complete': v['complete'],
                           'raw_error': v['raw_error'], 'cpu_s': v['cpu_s'], 'peak_bytes': v['peak_bytes'],
                           'statuses': v['statuses'], 'cpu_limit_s': next(c['cpu_limit_s'] for c in cases if c['case'] == k)}
                          for k, v in by_case.items()],
                'max_cpu_s': max((r.get('cpu_s') or 0 for r in summary.get('records', [])), default=None)}


class PolarizationDemosaicking(OperatorTask):
    grade_memory = 10 * GIB
    # Each scene has a 1.000-second wall limit including interpreter start-up, about 0.6 s of which a typical
    # submission uses; with development sessions running on the L3-sharing dev cores, scenes spiked to 0.9-1.0 s
    # (tasks/polarization-demosaicking/analysis/polarization-first-scene.json); those spikes came from evicted image files
    # (warm_image below), and real development adds about 1.5% (docs/platform/CONCURRENCY.md 7, 2026-11-12).
    grade_isolation = 'shared'

    # FRONTIERAM_POLAR_DATA=wen grades the public-feedback scenes instead (protocol v6.2; results/OPEN_ITEMS.md).
    feedback = OPS / 'polarization-demosaicking-feedback'

    def warm_image(self, placement, record: Path) -> None:
        """Read the task image's layer files on the slot's daemon into the page cache before any timed scene.

        A cold cache adds 0.2-0.5 s to the first scene's interpreter start-up and imports (1.000 s limit), while warm
        runs show no first-scene penalty (tasks/polarization-demosaicking/analysis/polarization-first-scene.json). Untimed, and the submission is not run.
        """
        start, files, size = time.monotonic(), 0, 0
        inspect = subprocess.run(['docker', '-H', placement.docker_host, 'image', 'inspect', self.lock()['image']['id'],
                                  '--format', '{{index .GraphDriver.Data "LowerDir"}}:{{index .GraphDriver.Data "UpperDir"}}'],
                                 capture_output=True, text=True, check=True)
        for layer in filter(None, inspect.stdout.strip().split(':')):
            for base, _, names in os.walk(layer):
                for name in names:
                    path = os.path.join(base, name)
                    if os.path.islink(path) or not os.path.isfile(path):
                        continue
                    with open(path, 'rb', buffering=0) as stream:
                        while chunk := stream.read(1 << 20):
                            size += len(chunk)
                    files += 1
        record.write_text(json.dumps({'files': files, 'bytes': size, 'seconds': time.monotonic() - start}) + '\n')

    def run_grader(self, source, out, placement):
        root = self.root()
        out.parent.mkdir(parents=True, exist_ok=True)
        self.warm_image(placement, out.parent / f'{out.name}-warmup.json')
        if os.environ.get('FRONTIERAM_POLAR_DATA') == 'wen':
            return self.run_feedback(source, out, placement)
        grader = root / 'harbor/polarization-demosaicking/grade_submission.py'
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        done = subprocess.run([str(GRADER_PYTHON), '-B', str(grader), '--submission', str(source), '--output', str(out),
                               '--mode', 'formal'], cwd=grader.parent, env=env, capture_output=True, text=True,
                              timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        status = summary.get('status', 'infrastructure_failure')
        if status not in ('ok', 'infrastructure_failure'):
            status = 'submission_failure'
        rows = summary.get('scene_rows', [])
        return {'status': status, 'raw_error': summary.get('mean_rmse'), 'reason': summary.get('reason'),
                'package_score': summary.get('formal_score'), 'cases_passed': summary.get('cases_passed'),
                'expected_cases': summary.get('expected_cases'),
                'max_wall_s': max((r.get('wall_s') or 0 for r in rows), default=None),
                'scene_statuses': {r['scene']: r['status'] for r in rows}}


    def run_feedback(self, source, out, placement):
        driver = ROOT / 'arena/operator_drivers/polarization_feedback.py'
        out.parent.mkdir(parents=True, exist_ok=True)
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        done = subprocess.run([str(GRADER_PYTHON), '-B', str(driver), str(self.root() / 'harbor/polarization-demosaicking'),
                               str(source), str(out), str(self.feedback)], env=env, capture_output=True, text=True,
                              timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        rows = summary.get('scene_rows', [])
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': summary.get('mean_rmse'),
                'reason': summary.get('reason'), 'cases_passed': summary.get('cases_passed'),
                'expected_cases': summary.get('expected_cases'), 'max_wall_s': max((r.get('wall_s') or 0 for r in rows), default=None),
                'scene_rmse': {r['scene']: r.get('mean_rmse') for r in rows}, 'scene_statuses': {r['scene']: r['status'] for r in rows}}


class PolarizationDemosaickingV3(PolarizationDemosaicking):
    """The author's vNext 1.3.0-dev package: 132 formal scenes (Qiu32 + Wen100), graded by grade_vnext.py. Same
    per-scene contract as v2 (1 CPU, 8 GiB, 1.000 s wall); the local reference pair gives the 0- and 50-point anchors.
    Since 2026-11-26 (user decision, results/OPEN_ITEMS.md) 16 formal scenes (versions/v3/data/private/
    feedback-split.json) are the held-out public feedback (FRONTIERAM_POLAR_DATA=wen) and the private score uses the
    other 116; FRONTIERAM_POLAR_DATA=wen5 grades the five shipped Wen5 scenes, the feedback set before that."""
    split = ROOT / 'tasks/polarization-demosaicking/versions/v3/data/private/feedback-split.json'

    def stage_feedback(self, out: Path) -> Path:
        """A data root whose wen5/ holds the feedback scenes (hard links) as dataset__scene, for grade_vnext --mode dev."""
        data, root = self.root() / 'data', out.parent / f'{out.name}-feedback-data'
        shutil.rmtree(root, ignore_errors=True)
        names = []
        for scene_id in json.loads(self.split.read_text())['feedback']:
            dataset, scene = scene_id.split('/', 1)
            target = root / 'wen5' / f'{dataset}__{scene}'
            target.mkdir(parents=True)
            for item in (data / {'qiu': 'qiu32', 'wen': 'wen100'}[dataset] / scene).iterdir():
                try:
                    os.link(item, target / item.name)
                except OSError:
                    shutil.copy2(item, target / item.name)
            names.append(target.name)
        (root / 'wen5' / 'scenes.txt').write_text('\n'.join(names) + '\n')
        return root

    def run_grader(self, source, out, placement):
        import csv
        out.parent.mkdir(parents=True, exist_ok=True)
        self.warm_image(placement, out.parent / f'{out.name}-warmup.json')
        data = os.environ.get('FRONTIERAM_POLAR_DATA')
        mode = 'dev' if data in ('wen', 'wen5') else 'formal'
        grader = self.root() / 'harbor/polarization-demosaicking/grade_vnext.py'
        command = [str(GRADER_PYTHON), '-B', str(grader), str(source), str(out), '--mode', mode]
        if data == 'wen':
            command += ['--data-root', str(self.stage_feedback(out))]
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        done = subprocess.run(command, cwd=grader.parent, env=env, capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        scored = summary.get('score') or {}
        rows = list(csv.DictReader((out / 'per_scene.csv').open())) if (out / 'per_scene.csv').exists() else []
        status = scored.get('status', 'infrastructure_failure')
        if status not in ('ok', 'infrastructure_failure'):
            status = 'submission_failure'
        raw = scored.get('E') if mode == 'formal' else scored.get('mean_rmse')
        reason = scored.get('reason') or (summary.get('build') or {}).get('reason')
        expected, package_score = summary.get('scene_count'), scored.get('score')
        scene_id = lambda r: r['scene'].replace('__', '/', 1) if '__' in r['scene'] else f'{r["dataset"]}/{r["scene"]}'
        if mode == 'formal' and self.split.exists():   # the private score: the scored scenes only
            keep = set(json.loads(self.split.read_text())['scored'])
            rows, expected, package_score = [r for r in rows if scene_id(r) in keep], len(keep), None
            if status != 'infrastructure_failure' and (summary.get('build') or {}).get('status') == 'ok':
                bad = [r for r in rows if r.get('status') != 'ok']
                status = 'submission_failure' if bad or len(rows) != len(keep) else 'ok'
                raw = math.fsum(float(r['mean_rmse']) for r in rows) / len(rows) if status == 'ok' else None
                reason = f'{scene_id(bad[0])}: {bad[0].get("reason") or bad[0].get("status")}' if bad else None
        walls = [float(r['wall_s']) for r in rows if r.get('wall_s')]
        return {'status': status, 'raw_error': raw, 'reason': reason,
                'package_score': package_score, 'cases_passed': sum(r.get('status') == 'ok' for r in rows),
                'expected_cases': expected, 'max_wall_s': max(walls, default=None), 'mode': mode,
                'scene_statuses': {scene_id(r): r['status'] for r in rows},
                'scene_rmse': {scene_id(r): float(r['mean_rmse']) for r in rows if r.get('mean_rmse')}}


class FluorescenceDeconvolution(PolarizationDemosaicking):
    """The author's ci_3d_fluorescence_deconvolution 1.1.0 (same author and runner design as polarization vNext),
    graded by arena/operator_drivers/fluorescence.py: 96 private cases, 0.500 s per case including start-up; public
    feedback (FRONTIERAM_FLUOR_DATA=public): the 12 public examples. The image is reconstructed for amd64 and warmed
    before the timed cases; the references rerun here are the 0- and 50-point anchors (package 0/5/10, x10)."""

    def run_grader(self, source, out, placement):
        out.parent.mkdir(parents=True, exist_ok=True)
        self.warm_image(placement, out.parent / f'{out.name}-warmup.json')
        public = os.environ.get('FRONTIERAM_FLUOR_DATA') == 'public'
        command = [str(GRADER_PYTHON), '-B', str(ROOT / 'arena/operator_drivers/fluorescence.py'), str(self.root() / 'runtime'),
                   str(self.root() / 'private-data'), str(source), str(out)]
        if public:
            command += ['--public', str(self.root('public') / 'public-dev')]
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        rows = json.loads((out / 'records.json').read_text()) if (out / 'records.json').exists() else []
        failed = [r for r in rows if r.get('status') != 'ok']
        reason = summary.get('reason') or (f'{len(failed)} cases failed; first {failed[0]["case_id"]}: {failed[0].get("reason")}'
                                           if failed else (summary.get('build') or {}).get('reason'))
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': summary.get('mean_nmse'),
                'reason': reason, 'package_score': None, 'cases': summary.get('case_count'),
                'failures': summary.get('failure_cases'), 'scope': summary.get('scope'),
                'max_wall_s': max((r.get('wall_s') or 0 for r in rows), default=None),
                'stratum_means': summary.get('stratum_means')}


class SpeciesTree(OperatorTask):
    grade_memory = 6 * GIB

    def reference_dir(self, which: str) -> Path:
        method = self.spec['references'][which].split(':', 1)[1]
        target = self.sealed / 'references' / method
        if not target.exists():
            subprocess.run([sys.executable, '-B', str(self.root() / 'operator/references/materialize.py'), method,
                            str(target)], check=True, capture_output=True, timeout=120)
        return target

    def run_grader(self, source, out, placement):
        driver = ROOT / 'arena/operator_drivers/species_tree_batch.py'
        out.parent.mkdir(parents=True, exist_ok=True)
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        private = self.root() / 'private-data'
        command = [str(GRADER_PYTHON), '-B', str(driver), str(self.root() / 'operator'), str(source), str(out)]
        done = subprocess.run(command + ([str(private)] if private.is_dir() else []),
                              env=env, capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        status = summary.get('status')
        # Per-case algorithm failures count as 98 missed splits and still give a valid batch error.
        mapped = {'ok': 'ok', 'algorithm_failures': 'ok', 'submission_failure': 'submission_failure'}.get(status, 'infrastructure_failure')
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None)
        return {'status': mapped, 'raw_error': summary.get('mean_nrf'), 'reason': reason, 'package_score': None,
                'missed_splits': summary.get('missed_splits'), 'failed_cases': summary.get('failed_cases'),
                'scope': {'formal': '50 formal hidden cases', 'public': 'public development cases (pipeline check)'}
                .get(summary.get('scope'), summary.get('scope'))}


class SpeciesTreeV2(SpeciesTree):
    """species-tree rebuilt at 250 taxa (scripts/seal/prepare_species_v2.py), graded in shards like the conic suite."""
    # FRONTIERAM_SPECIES_V2_DATA=public grades the shipped public cases instead (protocol v6.2 public feedback).
    grade_timeout = 8 * 3600

    def reference_dir(self, which: str) -> Path:
        return SpeciesTree.reference_dir(self, which)

    def data(self) -> Path:
        public = os.environ.get('FRONTIERAM_SPECIES_V2_DATA') == 'public'
        return self.root('public') / 'public-dev' if public else self.sealed / 'private'

    def suite(self, runtime=None) -> list[dict]:
        data = self.data()
        limit = self.lock().get('case_limit_s', 120)
        if data.name == 'public-dev' and not (data / 'manifest.json').exists():
            return [{'id': d.name, 'group': 'all', 'time_limit_seconds': limit}
                    for d in sorted((data / 'cases').iterdir())]
        return [{'id': c['case'], 'group': 'all', 'time_limit_seconds': limit}
                for c in json.loads((data / 'manifest.json').read_text())['cases']]

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids)
                     for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def run_grader(self, source, out, placement, case_ids=None):
        driver = ROOT / 'arena/operator_drivers/species_tree_v2_batch.py'
        out.parent.mkdir(parents=True, exist_ok=True)
        env = self.shim_environment(placement, out.parent / f'{out.name}-docker.jsonl')
        data = self.data()
        if data.name == 'public-dev' and not (data / 'manifest.json').exists():
            raise RuntimeError('public-feedback grading needs the public manifest (prepare_species_v2.py)')
        command = [str(GRADER_PYTHON), '-B', str(driver), str(self.root() / 'operator'), str(source), str(out), str(data)]
        if case_ids:
            ids = out.parent / f'{out.name}-cases.json'
            ids.write_text(json.dumps(list(case_ids)) + '\n')
            command += ['--cases', str(ids)]
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        mapped = {'ok': 'ok', 'algorithm_failures': 'ok', 'submission_failure': 'submission_failure'}.get(
            summary.get('status'), 'infrastructure_failure')
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None)
        return {'status': mapped, 'raw_error': summary.get('mean_nrf'), 'reason': reason, 'package_score': None,
                'missed_splits': summary.get('missed_splits'), 'denominator': summary.get('denominator'),
                'failed_cases': summary.get('failed_cases'), 'cases': summary.get('expected_cases'),
                'scope': summary.get('scope')}


class TrajectoryCovariance(OperatorTask):
    grade_memory = 4 * GIB
    grade_timeout = 12 * 3600
    # Parent chains per setting in the default case set (all five prefixes each): 100 of 1,000 gives 3,000 of 30,000.
    subset_parents = 100

    # Protocol v6.2 public feedback (results/OPEN_ITEMS.md): FRONTIERAM_TRAJ_POOL=feedback selects the last 10 parents
    # per setting (all five prefixes, 300 inputs). They are never part of the formal subset, so feedback reveals
    # nothing about graded inputs; agents see per-case errors only, never the trajectories.
    feedback_parents = 10

    def case_ids(self) -> list[str]:
        """Fixed stratified subset: per setting, the first parents in ID order, with every prefix of each."""
        manifest = self.root() / 'results/mcmc-long-run-covariance/formal-v1/private/manifest.json'
        cases = json.loads(manifest.read_text())['cases']
        feedback = os.environ.get('FRONTIERAM_TRAJ_POOL') == 'feedback'
        lock = self.lock()
        subset, pool = lock.get('subset_parents', self.subset_parents), lock.get('feedback_parents', self.feedback_parents)
        chosen = set()
        for model in sorted({c['model'] for c in cases}):
            parents = sorted({c['parent'] for c in cases if c['model'] == model})
            if len(parents) < subset + pool:
                raise RuntimeError('trajectory: too few parents to keep the feedback pool disjoint from the formal subset')
            chosen.update(parents[-pool:] if feedback else parents[:subset])
        return [c['id'] for c in cases if c['parent'] in chosen]

    def suite(self, runtime=None) -> list[dict]:
        """The formal subset as shardable cases (v6.3 versions grade it on several slots; scripts/grade/trajectory-suite-score.py)."""
        manifest = self.root() / 'results/mcmc-long-run-covariance/formal-v1/private/manifest.json'
        models = {c['id']: c['model'] for c in json.loads(manifest.read_text())['cases']}
        limit = self.lock().get('case_limit_s', 30)
        return [{'id': i, 'group': models[i], 'time_limit_seconds': limit} for i in self.case_ids()]

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids) for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def run_grader(self, source, out, placement, case_ids=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        cases = out.parent / f'{out.name}-cases.json'
        cases.write_text(json.dumps(list(case_ids) if case_ids else self.case_ids()) + '\n')
        driver = ROOT / 'arena/operator_drivers/trajectory_batch.py'
        env = {**os.environ, 'DOCKER_HOST': placement.docker_host}
        done = subprocess.run([str(GRADER_PYTHON), '-B', str(driver), str(self.root()), str(source), str(out),
                               '--cases', str(cases), '--image', self.lock()['image']['id'], '--cpuset', placement.cpuset,
                               '--cgroup-parent', placement.cgroup_parent,
                               '--case-limit', str(self.lock().get('case_limit_s', 30))],
                              env=env, capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        status = summary.get('status', 'infrastructure_failure')
        return {'status': status, 'raw_error': summary.get('raw_error'), 'reason': summary.get('reason'),
                'package_score': None, 'cases': summary.get('cases'), 'failures': summary.get('failures'),
                'cell_sums': summary.get('cell_sums'),
                'max_wall_s': summary.get('max_wall_s'), 'max_cpu_s': summary.get('max_cpu_s'),
                'scope': f'{len(json.loads(cases.read_text()))} of 30,000 formal inputs (fixed stratified subset)'}


class BlackboxCubature(OperatorTask):
    """Interactive cubature oracle (arena/operator_drivers/blackbox_cubature.py). Private: the author's splits B and C
    (144 cases); public feedback (FRONTIERAM_CUBATURE_DATA=public): suite H1 of split A (24 cases). Both are balanced
    over family x dimension; the 30 s case limit keeps public within 15 minutes on one slot (results/OPEN_ITEMS.md)."""
    grade_memory = 4 * GIB
    grade_timeout = 3 * 3600
    FAILURES_CAPPED = False  # v5 on: a failed case takes the per-case error cap, it does not void the submission
    SPLITS = {'private': {'B': ('cross_splits/split_B/cases', ('H1', 'H2', 'H3')),
                          'C': ('cross_splits/split_C_20261114/cases', ('H1', 'H2', 'H3'))},
              'public': {'A': ('task/private_hidden/cases', ('H1',))}}

    guard = frozenset({'polynomial_ridge'})

    def data_set(self) -> str:
        return 'public' if os.environ.get('FRONTIERAM_CUBATURE_DATA') == 'public' else 'private'

    def oracle(self) -> Path:
        return self.root() / 'task/private_hidden/grade_hidden.py'

    def cases(self) -> list[dict]:
        cases = []
        for split, (folder, suites) in self.SPLITS[self.data_set()].items():
            for suite in suites:
                for case in json.loads((self.root() / folder / f'{suite}.json').read_text())['cases']:
                    cases.append({**case, 'split': split, 'suite': suite})
        return cases

    def suite(self, runtime=None) -> list[dict]:
        limit = self.spec.get('case_limit_s', 30)
        return [{'id': f'{c["split"]}/{c["case_id"]}', 'group': c['family'], 'time_limit_seconds': limit}
                for c in self.cases()]

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids) for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def run_grader(self, source, out, placement, case_ids=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        cases = self.cases()
        if case_ids:
            wanted = set(case_ids)
            cases = [c for c in cases if f'{c["split"]}/{c["case_id"]}' in wanted]
            if len(cases) != len(wanted):
                raise ValueError('case_ids name cases outside the data set')
        listing = out.parent / f'{out.name}-cases.json'
        listing.write_text(json.dumps(cases) + '\n')
        driver = ROOT / 'arena/operator_drivers/blackbox_cubature.py'
        done = subprocess.run([str(GRADER_PYTHON), '-B', str(driver), str(self.oracle()),
                               str(listing), str(source), str(out), '--image', self.lock()['image']['id'],
                               '--cpuset', placement.cpuset, '--cgroup-parent', placement.cgroup_parent,
                               '--case-limit', str(self.spec.get('case_limit_s', 30)),
                               *(['--failures-capped'] if self.FAILURES_CAPPED else [])],
                              env={**os.environ, 'DOCKER_HOST': placement.docker_host},
                              capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None)
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': None, 'reason': reason,
                'package_score': None, 'cases': summary.get('cases'), 'failures': summary.get('failures'),
                'max_wall_s': summary.get('max_wall_s'), 'rows': summary.get('rows', []), 'data': self.data_set()}

    def baseline_ok(self, metrics):
        from .operator_drivers.blackbox_cubature import gain

        parts = metrics['parts']
        weak, strong = parts.get('weak', {}), parts.get('strong', {})
        if not weak.get('status') == strong.get('status') == 'ok':
            return False, f'reference pair not valid: weak={weak.get("status")} strong={strong.get("status")}'
        g0 = gain(weak['rows'], strong['rows'], self.guard)['gain']
        return g0 < 0, f'Monte Carlo gain over HumanPortfolio-v1 G0 = {g0:.4f} (must be negative)'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.blackbox_cubature import gain, score_100 as cubature_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        strong = anchors['strong']['rows']
        candidate = gain(part['rows'], strong, self.guard)
        mc = gain([row for row in anchors['weak']['rows'] if row['id'] in ids], strong, self.guard)
        return {'status': 'ok', 'raw_error': candidate['gain'], 'score': cubature_score(candidate, mc),
                'families': candidate['families'], 'anchors': {'weak': mc['gain'], 'strong': 0.0}}


class BlackboxCubatureV2(BlackboxCubature):
    """v2: polynomial_ridge replaced by kinked_ridge_sum (no guard family); cases and oracle are kept in this repository
    (tasks/blackbox-cubature/versions/v2/{data,grader,generation}). Public: 2 cases of split A per (family, dimension)."""
    guard = frozenset()
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v2'

    def oracle(self) -> Path:
        return self.VERSION / 'grader/oracle.py'

    def cases(self) -> list[dict]:
        return json.loads((self.VERSION / 'data' / self.data_set() / 'cases.json').read_text())['cases']


class BlackboxCubatureV3(BlackboxCubature):
    """v3: Gaussian measure, hard synthetic and option tracks, theory + experiment (analysis/DUAL_PLAN.md). Driver
    arena/operator_drivers/blackbox_cubature_v3.py; instances in versions/v3/data/{public,private}/instances.json
    (internal repository only; FRONTIERAM_CUBATURE_DATA=public selects the feedback set). During development the
    samples are answered by a host-side service (arena/operator_drivers/cubature_samples.py), so their functions never
    enter the workspace."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3'

    @property
    def data_dir(self) -> Path:
        """versions/<version>/data, or the instance sets of an earlier version named by task.json data_dir."""
        return ROOT / 'tasks/blackbox-cubature' / self.spec['data_dir'] if 'data_dir' in self.spec else self.VERSION / 'data'

    def cases(self) -> list[dict]:
        return json.loads((self.data_dir / self.data_set() / 'instances.json').read_text())['instances']

    def suite(self, runtime=None) -> list[dict]:
        limit = self.spec.get('case_limit_s', 30)
        return [{'id': c['id'], 'group': c['family'], 'time_limit_seconds': limit} for c in self.cases()]

    def run_grader(self, source, out, placement, case_ids=None, reveal_family=False):
        out.parent.mkdir(parents=True, exist_ok=True)
        instances = self.cases()
        if case_ids:
            wanted = set(case_ids)
            instances = [c for c in instances if c['id'] in wanted]
            if len(instances) != len(wanted):
                raise ValueError('case_ids name instances outside the data set')
        listing = out.parent / f'{out.name}-cases.json'
        listing.write_text(json.dumps(instances) + '\n')
        listing.chmod(0o600)
        driver = ROOT / 'arena/operator_drivers/blackbox_cubature_v3.py'
        done = subprocess.run([str(GRADER_PYTHON), '-B', str(driver), str(listing), str(source), str(out),
                               '--image', self.lock()['image']['id'], '--cpuset', placement.cpuset,
                               '--cgroup-parent', placement.cgroup_parent,
                               '--case-limit', str(self.spec.get('case_limit_s', 30)),
                               *(['--reveal-family'] if reveal_family else [])],
                              env={**os.environ, 'DOCKER_HOST': placement.docker_host},
                              capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None)
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': None, 'reason': reason,
                'package_score': None, 'cases': summary.get('cases'), 'failures': summary.get('failures'),
                'max_wall_s': summary.get('max_wall_s'), 'bounds': summary.get('bounds'),
                'rows': summary.get('rows', []), 'data': self.data_set()}

    def baseline_ok(self, metrics):
        from .operator_drivers.blackbox_cubature_v3 import gain

        parts = metrics['parts']
        weak, strong = parts.get('weak', {}), parts.get('strong', {})
        if not weak.get('status') == strong.get('status') == 'ok':
            return False, f'reference pair not valid: weak={weak.get("status")} strong={strong.get("status")}'
        g0 = gain(weak['rows'], strong['rows'])['gain']
        return g0 < 0, f'Monte Carlo gain over GPCA-RQMC G0 = {g0:.4f} (must be negative)'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.blackbox_cubature_v3 import gain, score_100

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        strong = anchors['strong']['rows']
        candidate = gain(part['rows'], strong)
        mc = gain([row for row in anchors['weak']['rows'] if row['id'] in ids], strong)
        return {'status': 'ok', 'raw_error': candidate['gain'], 'score': score_100(candidate, mc),
                'tracks': candidate['tracks'], 'families': candidate['families'], 'bounds': part.get('bounds'),
                'anchors': {'weak': mc['gain'], 'strong': 0.0}}

    def dev_service(self, output: Path):
        """The samples' oracle on a Unix socket mounted at /run/cubature-samples (workspace tools/oracle_client.py)."""
        directory = Path('/run/frontieram/cubature-samples') / output.name
        directory.mkdir(parents=True)
        directory.chmod(0o755)
        cap = [str(self.spec['sample_cap'])] if self.spec.get('sample_cap') else []
        process = subprocess.Popen([str(GRADER_PYTHON), '-B', str(ROOT / 'arena/operator_drivers/cubature_samples.py'),
                                    str(directory), str(self.data_dir / 'samples/instances.json'), *cap],
                                   cwd=ROOT, stdout=subprocess.PIPE, stderr=(output / 'sample-service.log').open('wb'),
                                   text=True)
        if process.stdout.readline().strip() != 'ready':
            process.kill()
            raise RuntimeError(f'cubature sample service did not start ({output / "sample-service.log"})')

        def stop():
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        return ['--mount', f'type=bind,src={directory},dst=/run/cubature-samples'], stop


class BlackboxCubatureV31(BlackboxCubatureV3):
    """v3.1: instances that cannot be identified within the budget (anisotropic synthetic forms, local-volatility
    options) and a capped sample oracle (task.json sample_cap); data in versions/v3.1/data, the v3 driver and code."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.1'


# Lean for theory tasks: the theory pilot's offline Lean v4.35 with prebuilt Mathlib and CSLib, mounted read-only.
LEAN_TOOLCHAIN = Path('/data/workspace/frontieram-theory-pilot/.elan/toolchains/leanprover--lean4---v4.35.0')
LEAN_PACKAGES = Path('/data/workspace/frontieram-theory-pilot/lean/.lake/packages')
PROXY_PORT = 3128


def lean_mounts(version: Path) -> list[str]:
    """Lean: toolchain at /opt/lean (lean and lake on PATH through /usr/local/bin, wrappers in <version>/lean), the
    prebuilt packages at /opt/lean-packages, and a system git configuration that trusts their root-owned checkouts
    (lake runs git)."""
    lean = version / 'lean'
    return ['--mount', f'type=bind,src={LEAN_TOOLCHAIN},dst=/opt/lean,readonly',
            '--mount', f'type=bind,src={LEAN_PACKAGES},dst=/opt/lean-packages,readonly',
            '--mount', f'type=bind,src={lean / "gitconfig"},dst=/etc/gitconfig,readonly',
            '--mount', f'type=bind,src={lean / "lean"},dst=/usr/local/bin/lean,readonly',
            '--mount', f'type=bind,src={lean / "lake"},dst=/usr/local/bin/lake,readonly']


def proxy_service(output: Path):
    """arena/netproxy.py on a Unix socket mounted at /run/netproxy, and the container's proxy variables; the container
    keeps --network none and reaches the socket through PublicInternetDev.dev_exec."""
    directory = Path('/run/frontieram/netproxy') / output.name
    directory.mkdir(parents=True)
    directory.chmod(0o755)
    process = subprocess.Popen([str(GRADER_PYTHON), '-B', '-m', 'arena.netproxy', str(directory / 'proxy.sock'),
                                str(output / 'netproxy.jsonl')], cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=(output / 'netproxy.log').open('wb'), text=True)
    if process.stdout.readline().strip() != 'ready':
        process.kill()
        raise RuntimeError(f'network proxy did not start ({output / "netproxy.log"})')

    def stop():
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    proxy = f'http://127.0.0.1:{PROXY_PORT}'
    variables = [f'{name}={proxy}' for name in ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy')]
    variables += ['NO_PROXY=127.0.0.1,localhost,::1', 'no_proxy=127.0.0.1,localhost,::1']
    return ['--mount', f'type=bind,src={directory},dst=/run/netproxy',
            *(arg for variable in variables for arg in ('--env', variable))], stop


class PublicInternetDev:
    """Public internet during development (user decision 2026-11-26) through arena/netproxy.py; GitHub and its
    mirrors, package indexes, hosted language models and internal networks are refused and every request is logged
    (netproxy.jsonl in the run). Provider-side web tools stay off, since they would bypass the proxy."""
    dev_network = ('public internet through arena/netproxy.py (refused: GitHub and mirrors, package indexes, hosted '
                   'language models, internal networks); provider-side web tools disabled')
    dev_builtin_tools = {'codex': ('apply_patch', 'create_goal', 'exec_command', 'get_goal', 'request_user_input',
                                   'tool_search', 'update_goal', 'update_plan', 'view_image', 'write_stdin')}
    dev_harness_options = {'claude': {'disallowed_tools': ['WebSearch', 'WebFetch']}}
    network_note = (' The development container reaches the public internet through a logged proxy (HTTPS_PROXY is '
                    'set) for literature and reference material; GitHub and its mirrors, package indexes, hosted '
                    'language-model services and internal networks are blocked, and the submission is graded offline '
                    'with the installed packages only. ')

    def dev_exec(self) -> list[list[str]]:
        return [['socat', f'TCP-LISTEN:{PROXY_PORT},bind=127.0.0.1,fork,reuseaddr',
                 'UNIX-CONNECT:/run/netproxy/proxy.sock']]


class BlackboxCubatureV32(BlackboxCubatureV31):
    """v3.2: the v3.1 instances and program score; theory results count only when formalized in Lean and accepted by
    `lake comparator` (scripts/grade/lean-comparator.py), each placed against strong human results
    (analysis/THEORY_REVIEW.md). The workspace gets Lean (lean_mounts) and an 8 GiB development container (8.5 GiB
    lease) for Lean beside the program."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.2'
    dev_memory = 8 * GIB + GIB // 2
    dev_container_memory = 8 * GIB

    def dev_service(self, output: Path):
        """The samples' oracle, plus Lean."""
        mounts, stop = super().dev_service(output)
        return [*mounts, *lean_mounts(self.VERSION)], stop


class BlackboxCubatureV33(BlackboxCubatureV32):
    """v3.3: v3.2 with a statement that says ending early earns nothing and that one significant verified theory result
    is worth more than several elementary ones (only the strongest counts); environment, data and scores as v3.2."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.3'


class BlackboxCubatureV34(PublicInternetDev, BlackboxCubatureV33):
    """v3.4: v3.3 with the public internet during development (PublicInternetDev), bridged into the container (which
    keeps --network none). Grading is offline as before."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.4'

    def dev_service(self, output: Path):
        mounts, stop_samples = super().dev_service(output)
        try:
            proxy, stop_proxy = proxy_service(output)
        except Exception:
            stop_samples()
            raise

        def stop():
            stop_samples()
            stop_proxy()
        return [*mounts, *proxy], stop


class BlackboxCubatureV35(BlackboxCubatureV34):
    """v3.5: v3.4 (public internet during development) with human SOTA targets in the statement, each anchored in a
    verified theorem or author-stated gap, and a request for a strict improvement on at least one."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.5'


class BlackboxCubatureV36(BlackboxCubatureV35):
    """v3.6: v3.5 with a third, curved-interface track (versions/v3/generation/curved.py, after the original author's
    review of 2026-11-27) and the theory rules of theory-v2 (public anchors and value preferences, a reachable target,
    proofs of optimality, the comparison protocol and result cards). The score is the three-track G; the two-track G on
    the unchanged v3.1 instances is reported beside it for comparison with v3.1 to v3.5."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.6'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.blackbox_cubature_v3 import gain, score_100

        result = super().score(runtime, metrics, baseline)
        if result.get('status') != 'ok' or result.get('score') is None:
            return result
        anchors = baseline['metrics']['parts']
        rows = [row for row in metrics['parts']['candidate']['rows'] if row['track'] != 'curved']
        ids = {row['id'] for row in rows}
        strong = [row for row in anchors['strong']['rows'] if row['id'] in ids]
        candidate = gain(rows, strong)
        mc = gain([row for row in anchors['weak']['rows'] if row['id'] in ids], strong)
        result['two_track'] = {'raw_error': candidate['gain'], 'score': score_100(candidate, mc),
                               'anchors': {'weak': mc['gain'], 'strong': 0.0}}
        return result


class BlackboxCubatureV37(BlackboxCubatureV36):
    """v3.7: v3.6 (same instances, references and program score) with a harder theory part: target E is replaced by
    target F (the kink borderline r_j = sum_{k != j} r_k - 1 of Griewank-Kuo-Leovey-Sloan 2018 Theorem 3) and the
    partial-order-better tier is split into I, II and III (analysis/THEORY_REVIEW.md section 2.2)."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.7'


class BlackboxCubatureV38(BlackboxCubatureV37):
    """v3.8: one human reference per family, the same method for the program score and the theory (user decision
    2026-11-30; analysis/FAMILY_BASELINES.md). references/r3/family runs the method chosen for the instance's family,
    which only that run learns from its init message (--reveal-family). The program score is v3.6's three-track G
    against it (plain Monte Carlo 0 points, the family references 50); GPCA-RQMC, the reference of v3.1 to v3.7, is
    graded beside them and the G against it is reported. Theory: the per-family rubric of
    analysis/THEORY_RUBRIC_V38.md, reported separately."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.8'
    REFERENCES = ('weak', 'strong', 'gpca')

    def reference_archive(self, runtime: dict, output: Path) -> Path:
        output.mkdir(parents=True, exist_ok=True)
        pair = output / 'pair'
        for which in self.REFERENCES:
            shutil.copytree(self.reference_dir(which), pair / which)
            if not (pair / which / 'README.md').exists():
                (pair / which / 'README.md').write_text(f'{which} reference of {self.name}, graded for the local anchors.\n')
        (pair / PAIR).write_text(json.dumps({'task': self.name, 'references': self.spec['references']}) + '\n')
        return tar_directory(pair, output / 'incoming.tar')

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids,
                                            reveal_family=which == 'strong') for which in self.REFERENCES}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def baseline_ok(self, metrics):
        ok, reason = super().baseline_ok(metrics)
        gpca = metrics['parts'].get('gpca', {})
        if ok and gpca.get('status') != 'ok':
            return False, f'GPCA-RQMC reference not valid: {gpca.get("status")}'
        return ok, reason.replace('over GPCA-RQMC', 'over the family references')

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.blackbox_cubature_v3 import gain, score_100

        result = super().score(runtime, metrics, baseline)
        if result.get('status') != 'ok' or result.get('score') is None:
            return result
        anchors = baseline['metrics']['parts']
        rows = metrics['parts']['candidate']['rows']
        ids = {row['id'] for row in rows}
        gpca = [row for row in anchors['gpca']['rows'] if row['id'] in ids]
        candidate = gain(rows, gpca)
        mc = gain([row for row in anchors['weak']['rows'] if row['id'] in ids], gpca)
        result['vs_gpca'] = {'raw_error': candidate['gain'], 'score': score_100(candidate, mc),
                             'families': candidate['families'], 'anchors': {'weak': mc['gain'], 'strong': 0.0}}
        return result


class BlackboxCubatureV39(BlackboxCubatureV38):
    """v3.9: v3.8 (same instances, references and program score) with the theory restricted to the families whose gap
    is open under their classes (user decision 2026-12-01, route 1; analysis/OPENNESS_CHECK.md): H3t, C1t, C5, lv_call,
    lv_digital. Improving the reference guarantee or a new optimality certificate scores; results of the reference's
    type and order, standard-technique rates and label-only improvements are trivial."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/v3.9'


class TheoryOnlyTask(PublicInternetDev, OperatorTask):
    """Theory only (user decision 2026-11-27): one single-setting session with Lean and the public internet, no
    program. Scored only by the Lean check (scripts/grade/lean-comparator.py) and the theory review
    (tasks/blackbox-cubature/analysis/THEORY_REVIEW.md); submissions are never queued for program grading."""
    VERSION: Path
    dev_memory = 8 * GIB + GIB // 2
    dev_container_memory = 8 * GIB
    setting_single_v63 = ('One attempt with a limit of {minutes} minutes of wall-clock time, including model requests '
                          'and tool time. When you finish your turn, or when the limit is reached, /workspace/submission '
                          'is frozen; its theory is then checked with Lean and reviewed once. There is no feedback '
                          'during development.')
    timing_note = ''

    def dev_service(self, output: Path):
        proxy, stop = proxy_service(output)
        return [*lean_mounts(self.VERSION), *proxy], stop

    def run_grader(self, source: Path, out: Path, placement: Placement) -> dict:
        raise RuntimeError(f'{self.name} is theory only: check it with scripts/grade/lean-comparator.py')


class BlackboxCubatureTheoryV1(TheoryOnlyTask):
    """The blackbox-cubature v3.5 class, appendix and human SOTA targets without the program part."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/theory-v1'


class BlackboxCubatureTheoryV2(TheoryOnlyTask):
    """theory-v1 with the anchors and value preferences public, a reachable target (Griewank-Kuo-Leovey-Sloan 2018
    Theorem 3), proofs of optimality as top-tier results, a stated comparison protocol and result cards (user decision
    2026-11-27, after the DeMuon research task)."""
    VERSION = ROOT / 'tasks/blackbox-cubature/versions/theory-v2'


class DecentralizedSumOfNonconvexTheoryV1(TheoryOnlyTask):
    """OptBound ULB-profile-63 (decentralized finite-sum, component-smooth sum-of-nonconvex, strongly convex composite):
    matching oracle-complexity bounds against a fixed Lean model of the problem (Theory/Model.lean, which the Lean
    check restores from the template before building)."""
    VERSION = ROOT / 'tasks/decentralized-sum-of-nonconvex/versions/theory-v1'


class DecentralizedSumOfNonconvexTheoryV2(DecentralizedSumOfNonconvexTheoryV1):
    """theory-v1 with public anchors (adding arXiv:2609.00045), proofs of optimality as top-tier results, a stated comparison
    protocol, result cards, and the score max(frontier tier, row score) over six rows (user decision 2026-11-27)."""
    VERSION = ROOT / 'tasks/decentralized-sum-of-nonconvex/versions/theory-v2'


class ContinuumEstimation(OperatorTask):
    """The author's continuum-estimation 1.0.1 verifier, ported to x86-64 (arena/operator_drivers/continuum.py).
    Since 2026-11-26 (user decision) the 60 primary cases are split (versions/v1/data/private/feedback-split.json):
    private = the 45 scored cases; public feedback (FRONTIERAM_CONTINUUM_DATA=public) = the 15 held-out feedback cases,
    no longer the 8 examples whose truth is in the workspace. FRONTIERAM_CONTINUUM_DATA=primary or public8 reproduces
    the earlier 60-case and 8-example gradings. The weak and strong references rerun here are the 0- and 50-point
    anchors (the package's 0/5/10 mapping, x10)."""
    grade_memory = 4 * GIB
    grade_timeout = 3 * 3600
    split = ROOT / 'tasks/continuum-estimation/versions/v1/data/private/feedback-split.json'

    def data_set(self) -> str:
        value = os.environ.get('FRONTIERAM_CONTINUUM_DATA')
        return {'public': 'feedback', 'public8': 'public', 'primary': 'primary'}.get(value, 'scored')

    def run_grader(self, source, out, placement):
        out.parent.mkdir(parents=True, exist_ok=True)
        driver = ROOT / 'arena/operator_drivers/continuum.py'
        done = subprocess.run([str(GRADER_PYTHON), '-B', str(driver), str(self.root()), str(self.sealed / 'workspace'),
                               str(source), str(out), '--image', self.lock()['image']['id'], '--cpuset', placement.cpuset,
                               '--cgroup-parent', placement.cgroup_parent, '--partition', self.data_set(),
                               '--split', str(self.split)],
                              env={**os.environ, 'DOCKER_HOST': placement.docker_host},
                              capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        verdict = json.loads((out / 'verdict.json').read_text()) if (out / 'verdict.json').exists() else {}
        return {'status': verdict.get('status', 'infrastructure_failure'), 'raw_error': verdict.get('raw_loss'),
                'reason': verdict.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None),
                'package_score': None, 'cases': verdict.get('cases'), 'failures': verdict.get('failures'),
                'max_wall_s': verdict.get('max_wall_s'), 'data': verdict.get('partition')}


class DevelopmentOnlyTask(OperatorTask):
    """Development wiring only: the delivered material cannot be graded on this machine (see task.json status)."""

    grade_memory = 4 * GIB

    def run_grader(self, source, out, placement):
        return {'status': 'infrastructure_failure', 'raw_error': None,
                'reason': f'{self.name}: {self.spec.get("status_reason", "no grader available")}'}


def _sha(path: Path) -> str:
    import hashlib

    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


class HssApproximationV1(PublicInternetDev, OperatorTask):
    """Black-box matvec HSS approximation (experiment + theory, tasks/hss-approximation/analysis/DESIGN.md).
    Driver arena/operator_drivers/hss_approximation.py; instances in versions/v1/data/{samples,public,private}/instances.json
    (FRONTIERAM_HSS_DATA=public selects the 24-case feedback set; default is the 72-case private set). During
    development the 12 samples are answered by a host-side Unix-socket oracle (/run/hss-samples/oracle.sock), Lean 4.35
    with prebuilt Mathlib/CSLib is mounted read-only, and public internet goes through arena/netproxy.py."""
    VERSION = ROOT / 'tasks/hss-approximation/versions/v1'
    dev_memory = 8 * GIB + GIB // 2
    dev_container_memory = 8 * GIB
    grade_memory = 4 * GIB + GIB // 2
    grade_timeout = 3 * 3600

    def data_set(self) -> str:
        return 'public' if os.environ.get('FRONTIERAM_HSS_DATA') == 'public' else 'private'

    def cases(self) -> list[dict]:
        return json.loads((getattr(self, 'DATA_VERSION', self.VERSION) / 'data' / self.data_set()
                           / 'instances.json').read_text())['instances']

    def suite(self, runtime=None) -> list[dict]:
        limit = self.spec.get('case_limit_s', 30)
        return [{'id': c['id'], 'group': c['family'], 'time_limit_seconds': limit} for c in self.cases()]

    def dev_service(self, output: Path):
        directory = Path('/run/frontieram/hss-samples') / output.name
        directory.mkdir(parents=True)
        directory.chmod(0o755)
        cap_mult = str(self.spec.get('sample_cap_mult', 40))
        env_1t = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        process = subprocess.Popen(
            [str(GRADER_PYTHON), '-B', str(ROOT / 'arena/operator_drivers/hss_samples.py'),
             str(directory), str(getattr(self, 'DATA_VERSION', self.VERSION) / 'data/samples/instances.json'), cap_mult],
            cwd=ROOT, env=env_1t, stdout=subprocess.PIPE, stderr=(output / 'sample-service.log').open('wb'), text=True)
        if process.stdout.readline().strip() != 'ready':
            process.kill()
            raise RuntimeError(f'hss sample service did not start ({output / "sample-service.log"})')

        def stop_samples():
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

        try:
            proxy, stop_proxy = proxy_service(output)
        except Exception:
            stop_samples()
            raise

        def stop():
            stop_samples()
            stop_proxy()

        return ['--mount', f'type=bind,src={directory},dst=/run/hss-samples',
                *lean_mounts(self.VERSION), *proxy], stop

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids)
                     for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def run_grader(self, source, out, placement, case_ids=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        instances = self.cases()
        if case_ids:
            wanted = set(case_ids)
            instances = [c for c in instances if c['id'] in wanted]
            if len(instances) != len(wanted):
                raise ValueError('case_ids name instances outside the data set')
        listing = out.parent / f'{out.name}-cases.json'
        listing.write_text(json.dumps(instances) + '\n')
        listing.chmod(0o600)
        driver = ROOT / 'arena/operator_drivers/hss_approximation.py'
        done = subprocess.run(
            [str(GRADER_PYTHON), '-B', str(driver), str(listing), str(source), str(out),
             '--image', self.lock()['image']['id'], '--cpuset', placement.cpuset,
             '--cgroup-parent', placement.cgroup_parent,
             '--case-limit', str(self.spec.get('case_limit_s', 30))],
            env={**os.environ, 'DOCKER_HOST': placement.docker_host,
                 'FRONTIERAM_HSS_VERSION': self.VERSION.name,
                 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
            capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None)
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': summary.get('raw_error'),
                'reason': reason, 'package_score': None, 'cases': summary.get('cases'),
                'failures': summary.get('failures'), 'max_wall_s': summary.get('max_wall_s'),
                'families': summary.get('families'), 'rows': summary.get('rows', []), 'data': self.data_set()}

    def baseline_ok(self, metrics):
        parts = metrics['parts']
        weak, strong = parts.get('weak', {}), parts.get('strong', {})
        if not weak.get('status') == strong.get('status') == 'ok':
            return False, f'reference pair not valid: weak={weak.get("status")} strong={strong.get("status")}'
        u, w = weak.get('raw_error'), strong.get('raw_error')
        ok = _finite(u) and _finite(w) and 0 < w < u
        return ok, f'weak U={u:.4f}, strong W={w:.4f} (require 0 < W < U)' if _finite(u) and _finite(w) else 'non-finite anchors'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.hss_approximation import aggregate, score_100 as hss_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(part['rows'])
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': hss_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w}}


class HssApproximationV2(HssApproximationV1):
    """hss-approximation v2: closes Fang 2026 explicit-greedy loophole in THEORY_PROBLEM, perturbs banded_inv so A^-1
    is dense, isolates public/private seeds in data/{public,private}/seeds.json, and anchors on tuned r2 reference."""
    VERSION = ROOT / 'tasks/hss-approximation/versions/v2'


class HssApproximationV3(HssApproximationV2):
    """hss-approximation v3: the v2 program part unchanged (same instances, seeds, references); the theory part rewards
    constructive results (new algorithm + proof) and caps non-constructive ones at 50 unless they close the problem,
    with a 1.1 factor for a verified theory/algorithm implementation (constructive-theory pilot, 2026-12-03)."""
    VERSION = ROOT / 'tasks/hss-approximation/versions/v3'


class HssApproximationV4(HssApproximationV3):
    """hss-approximation v4: the v3 program part and theory ladder, with three points tightened after the pilot
    (2026-12-03): subclass parameters independent of the instance size, coupling only when the theory algorithm
    terminates by itself, and THEORY.md must cite and explain the submission's own experimental results."""
    VERSION = ROOT / 'tasks/hss-approximation/versions/v4'


class HssApproximationV5(HssApproximationV4):
    """hss-approximation v5: the paper standard (2026-12-07). Instance families come from endorsed sources
    (SuiteSparse SPD PDE nested-dissection Schur complements, Matern/RQ 2D clustered kernels, star-shaped BIE,
    2D convection-diffusion matrix exponential, 2D fractional elliptic operator, and Amsel et al. Theorem 12
    coupled hard construction); both anchors come from one reference paper (Amsel et al., SIMAX 47(2) 2026,
    Algorithm 2 & Theorem 13); per-case wall threshold max(5 s, 1.5 x ref) and >1/4 fail -> 0;
    total = coupling gate x min(100, sqrt(program x theory))."""
    VERSION = ROOT / 'tasks/hss-approximation/versions/v5'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.hss_approximation import ERROR_CAP, aggregate, score_100 as hss_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        ref_wall = {r['id']: float(r.get('wall_s') or 0.0) for r in anchors['strong']['rows']}
        eff_rows = []
        eff_failures = 0
        for r in part['rows']:
            limit_s = max(5.0, 1.5 * ref_wall.get(r['id'], 0.0))
            if not r.get('ok') or float(r.get('wall_s') or 0.0) > limit_s:
                eff_failures += 1
                eff_rows.append({**r, 'ok': False, 'log10_excess': ERROR_CAP})
            else:
                eff_rows.append(r)
        if eff_failures * 4 > len(eff_rows):
            return {'status': 'submission_failure', 'score': 0.0,
                    'reason': f'{eff_failures}/{len(eff_rows)} instances failed (wall threshold max(5s, 1.5x ref))'}
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(eff_rows)
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': hss_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w}}


class HssApproximationV6(HssApproximationV5):
    """hss-approximation v6: the frontier standard (2026-12-07). Same instances, generator and anchors as v5; the
    theory half is scored by position on a frozen eight-member human Pareto frontier with the query budget free,
    explicit-entry methods priced onto that axis at Q = N, and the program half drops v5's failure-rate cliff --
    a failed case takes the metric maximum and that is the whole penalty."""
    VERSION = ROOT / 'tasks/hss-approximation/versions/v6'
    # Instances are inherited unchanged; only the statement differs.
    DATA_VERSION = ROOT / 'tasks/hss-approximation/versions/v5'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.hss_approximation import ERROR_CAP, aggregate, score_100 as hss_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        ref_wall = {r['id']: float(r.get('wall_s') or 0.0) for r in anchors['strong']['rows']}
        eff_rows, eff_failures = [], 0
        for r in part['rows']:
            limit_s = max(5.0, 1.5 * ref_wall.get(r['id'], 0.0))
            if not r.get('ok') or float(r.get('wall_s') or 0.0) > limit_s:
                eff_failures += 1
                eff_rows.append({**r, 'ok': False, 'log10_excess': ERROR_CAP})
            else:
                eff_rows.append(r)
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(eff_rows)
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': hss_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w},
                'failures': eff_failures}


class WeaklyConvexOracleV1(OperatorTask):
    """Oracle calls, not memory, are the metered resource: the max of m smooth pieces, scored by how far
    the Moreau envelope gradient comes down within T calls (arena/operator_drivers/weakly_convex_oracle.py).
    Instances: versions/v1/data/{private,public}/instances.json, with FRONTIERAM_WCO_DATA=public selecting
    the 96 held-out feedback cases."""
    VERSION = ROOT / 'tasks/weakly-convex-oracle/versions/v1'
    DRIVER = ROOT / 'arena/operator_drivers/weakly_convex_oracle.py'
    grade_memory = 4 * GIB
    grade_timeout = 3 * 3600

    def data_set(self) -> str:
        return 'public' if os.environ.get('FRONTIERAM_WCO_DATA') == 'public' else 'private'

    def cases(self) -> list[dict]:
        return json.loads((self.VERSION / 'data' / self.data_set() / 'instances.json').read_text())['instances']

    def suite(self, runtime=None) -> list[dict]:
        limit = float(self.spec.get('case_limit_s', 60))
        return [{'id': c['id'], 'group': c['family'], 'time_limit_seconds': limit} for c in self.cases()]

    def dev_service(self, output: Path):
        return [*lean_mounts(self.VERSION)], (lambda: None)

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids)
                     for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def run_grader(self, source, out, placement, case_ids=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        instances = self.cases()
        if case_ids:
            wanted = set(case_ids)
            instances = [c for c in instances if c['id'] in wanted]
            if len(instances) != len(wanted):
                raise ValueError('case_ids name cases outside the data set')
        listing = out.parent / f'{out.name}-cases.json'
        listing.write_text(json.dumps({'instances': instances}) + '\n')
        driver = self.DRIVER
        done = subprocess.run([str(GRADER_PYTHON), '-B', str(driver), str(listing), str(source), str(out),
                               '--image', self.lock()['image']['id'], '--cpuset', placement.cpuset,
                               '--cgroup-parent', placement.cgroup_parent,
                               '--case-limit', str(self.spec.get('case_limit_s', 60))],
                              env={**os.environ, 'DOCKER_HOST': placement.docker_host},
                              capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1]
                                           if done.returncode and done.stderr.strip() else None)
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': summary.get('E'),
                'reason': reason, 'package_score': None, 'cases': summary.get('cases'),
                'failures': summary.get('failures'), 'max_wall_s': summary.get('max_wall_s'),
                'rows': summary.get('rows', []), 'data': self.data_set()}

    def baseline_ok(self, metrics):
        parts = metrics['parts']
        weak, strong = parts.get('weak', {}), parts.get('strong', {})
        if not weak.get('status') == strong.get('status') == 'ok':
            return False, f'reference pair not valid: weak={weak.get("status")} strong={strong.get("status")}'
        u, w = weak.get('raw_error'), strong.get('raw_error')
        if not (_finite(u) and _finite(w)):
            return False, 'non-finite anchors'
        return 0 < w < u, f'weak U={u:.4f}, strong W={w:.4f} (require 0 < W < U)'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.weakly_convex_oracle import aggregate, score_100

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        u = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])['raw_error']
        w = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])['raw_error']
        cand = aggregate(part['rows'])
        return {'status': 'ok', 'raw_error': cand['raw_error'], 'score': score_100(cand['raw_error'], u, w),
                'families': cand['families'], 'anchors': {'weak': u, 'strong': w}}


class WeaklyConvexOracleV2(WeaklyConvexOracleV1):
    """v2: same class and scoring, harder instances (see versions/v2/task.json status_reason)."""
    VERSION = ROOT / 'tasks/weakly-convex-oracle/versions/v2'
    DRIVER = ROOT / 'arena/operator_drivers/weakly_convex_oracle_v2.py'


class MemoryConvexOptV1(PublicInternetDev, OperatorTask):
    """Memory-constrained first-order convex optimization (OP-01326, experiment + theory).
    Driver arena/operator_drivers/memory_convex_opt.py enforces bit-exact persistent state memory M_bytes via
    per-step os.fork() inside a --read-only --network none container. Host sample oracle runs at /run/mco-samples."""
    VERSION = ROOT / 'tasks/memory-convex-opt/versions/v1'
    dev_memory = 8 * GIB + GIB // 2
    dev_container_memory = 8 * GIB
    grade_memory = 4 * GIB + GIB // 2
    grade_timeout = 3 * 3600

    def data_set(self) -> str:
        return 'public' if os.environ.get('FRONTIERAM_MCO_DATA') == 'public' else 'private'

    def cases(self) -> list[dict]:
        return json.loads((getattr(self, 'DATA_VERSION', self.VERSION) / 'data' / self.data_set()
                           / 'instances.json').read_text())['instances']

    def suite(self, runtime=None) -> list[dict]:
        limit = self.spec.get('case_limit_s', 30)
        return [{'id': c['id'], 'group': c['family'], 'time_limit_seconds': limit} for c in self.cases()]

    def dev_service(self, output: Path):
        directory = Path('/run/frontieram/mco-samples') / output.name
        directory.mkdir(parents=True)
        directory.chmod(0o755)
        cap_mult = str(self.spec.get('sample_cap_mult', 40))
        env_1t = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        process = subprocess.Popen(
            [str(GRADER_PYTHON), '-B', str(ROOT / 'arena/operator_drivers/mco_samples.py'),
             str(directory), str(getattr(self, 'DATA_VERSION', self.VERSION) / 'data/samples/instances.json'), cap_mult],
            cwd=ROOT, env=env_1t, stdout=subprocess.PIPE, stderr=(output / 'sample-service.log').open('wb'), text=True)
        if process.stdout.readline().strip() != 'ready':
            process.kill()
            raise RuntimeError(f'mco sample service did not start ({output / "sample-service.log"})')

        def stop_samples():
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

        try:
            proxy, stop_proxy = proxy_service(output)
        except Exception:
            stop_samples()
            raise

        def stop():
            stop_samples()
            stop_proxy()

        return ['--mount', f'type=bind,src={directory},dst=/run/mco-samples',
                *lean_mounts(self.VERSION), *proxy], stop

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids)
                     for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def run_grader(self, source, out, placement, case_ids=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        instances = self.cases()
        if case_ids:
            wanted = set(case_ids)
            instances = [c for c in instances if c['id'] in wanted]
            if len(instances) != len(wanted):
                raise ValueError('case_ids name instances outside the data set')
        listing = out.parent / f'{out.name}-cases.json'
        listing.write_text(json.dumps(instances) + '\n')
        listing.chmod(0o600)
        driver = ROOT / 'arena/operator_drivers/memory_convex_opt.py'
        done = subprocess.run(
            [str(GRADER_PYTHON), '-B', str(driver), str(listing), str(source), str(out),
             '--image', self.lock()['image']['id'], '--cpuset', placement.cpuset,
             '--cgroup-parent', placement.cgroup_parent,
             '--case-limit', str(self.spec.get('case_limit_s', 30))],
            env={**os.environ, 'DOCKER_HOST': placement.docker_host,
                 'FRONTIERAM_MCO_VERSION': self.VERSION.name,
                 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
            capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None)
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': summary.get('raw_error'),
                'reason': reason, 'package_score': None, 'cases': summary.get('cases'),
                'failures': summary.get('failures'), 'max_wall_s': summary.get('max_wall_s'),
                'families': summary.get('families'), 'rows': summary.get('rows', []), 'data': self.data_set()}

    def baseline_ok(self, metrics):
        parts = metrics['parts']
        weak, strong = parts.get('weak', {}), parts.get('strong', {})
        if not weak.get('status') == strong.get('status') == 'ok':
            return False, f'reference pair not valid: weak={weak.get("status")} strong={strong.get("status")}'
        u, w = weak.get('raw_error'), strong.get('raw_error')
        ok = _finite(u) and _finite(w) and 0 < w < u
        return ok, f'weak U={u:.4f}, strong W={w:.4f} (require 0 < W < U)' if _finite(u) and _finite(w) else 'non-finite anchors'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.memory_convex_opt import aggregate, score_100 as mco_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(part['rows'])
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': mco_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w}}


class MemoryConvexOptV2(MemoryConvexOptV1):
    """memory-convex-opt v2: same program part with a 48-case public set drawn from the hidden-set distribution,
    a stronger human reference, and the theory part scored as algorithm papers are reviewed (constructive ladder,
    total = sqrt(program x theory) x coupling level; 2026-12-03)."""
    VERSION = ROOT / 'tasks/memory-convex-opt/versions/v2'


class MemoryConvexOptV3(MemoryConvexOptV1):
    """memory-convex-opt v3: the paper standard (2026-12-07). Instance families come from endorsed sources
    (the five convex problems of the Haarala-Miettinen-Makela / Karmitsa large-scale nonsmooth collection plus
    the published memory lower-bound barrier); both anchors come from one reference paper (Lemarechal-
    Nemirovskii-Nesterov, Math. Program. 69 (1995)); total = coupling gate x sqrt(program x theory)."""
    VERSION = ROOT / 'tasks/memory-convex-opt/versions/v3'


class MemoryConvexOptV4(MemoryConvexOptV3):
    """memory-convex-opt v4: v3's program half unchanged -- same families, same two OS-enforced byte-memory
    regimes, same anchors -- under the two-axis theory half (results/DUAL_TASK_THEORY_STANDARD_20261209.md).
    The theory objective is the first-order query count to reach eps at the given memory budget, scored by
    dominance on the (premises, objective) plane against the statement's frontier table."""
    VERSION = ROOT / 'tasks/memory-convex-opt/versions/v4'


class GalerkinAmgV1(PublicInternetDev, OperatorTask):
    """Strict Galerkin Algebraic Multigrid for SWCDDM & elliptic PDEs (Simons Problem 2.3 / OP-00398).
    Driver arena/operator_drivers/galerkin_amg.py computes exact Galerkin A_{l+1} = P_l^T A_l P_l, enforces
    recursive cycle work budget <= gamma_max and n_L <= n_coarse_max, and measures kappa(Z A) via Lanczos."""
    VERSION = ROOT / 'tasks/galerkin-amg/versions/v1'
    dev_memory = 8 * GIB + GIB // 2
    dev_container_memory = 8 * GIB
    grade_memory = 4 * GIB + GIB // 2
    grade_timeout = 3 * 3600

    def data_set(self) -> str:
        return 'public' if os.environ.get('FRONTIERAM_AMG_DATA') == 'public' else 'private'

    def cases(self) -> list[dict]:
        return json.loads((getattr(self, 'DATA_VERSION', self.VERSION) / 'data' / self.data_set()
                           / 'instances.json').read_text())['instances']

    def suite(self, runtime=None) -> list[dict]:
        limit = self.spec.get('case_limit_s', 30)
        return [{'id': c['id'], 'group': c['family'], 'time_limit_seconds': limit} for c in self.cases()]

    def dev_service(self, output: Path):
        proxy, stop_proxy = proxy_service(output)
        return [*lean_mounts(self.VERSION), *proxy], stop_proxy

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids)
                     for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def run_grader(self, source, out, placement, case_ids=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        instances = self.cases()
        if case_ids:
            wanted = set(case_ids)
            instances = [c for c in instances if c['id'] in wanted]
            if len(instances) != len(wanted):
                raise ValueError('case_ids name instances outside the data set')
        listing = out.parent / f'{out.name}-cases.json'
        listing.write_text(json.dumps(instances) + '\n')
        listing.chmod(0o600)
        driver = ROOT / 'arena/operator_drivers/galerkin_amg.py'
        done = subprocess.run(
            [str(GRADER_PYTHON), '-B', str(driver), str(listing), str(source), str(out),
             '--image', self.lock()['image']['id'], '--cpuset', placement.cpuset,
             '--cgroup-parent', placement.cgroup_parent,
             '--case-limit', str(self.spec.get('case_limit_s', 30))],
            env={**os.environ, 'DOCKER_HOST': placement.docker_host,
                 'FRONTIERAM_AMG_VERSION': self.VERSION.name,
                 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
            capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None)
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': summary.get('raw_error'),
                'reason': reason, 'package_score': None, 'cases': summary.get('cases'),
                'failures': summary.get('failures'), 'max_wall_s': summary.get('max_wall_s'),
                'families': summary.get('families'), 'rows': summary.get('rows', []), 'data': self.data_set()}

    def baseline_ok(self, metrics):
        parts = metrics['parts']
        weak, strong = parts.get('weak', {}), parts.get('strong', {})
        if not weak.get('status') == strong.get('status') == 'ok':
            return False, f'reference pair not valid: weak={weak.get("status")} strong={strong.get("status")}'
        u, w = weak.get('raw_error'), strong.get('raw_error')
        ok = _finite(u) and _finite(w) and 0 < w < u
        return ok, f'weak U={u:.4f}, strong W={w:.4f} (require 0 < W < U)' if _finite(u) and _finite(w) else 'non-finite anchors'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.galerkin_amg import aggregate, score_100 as amg_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(part['rows'])
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': amg_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w}}



class GalerkinAmgV2(GalerkinAmgV1):
    """galerkin-amg v2: same program part with a 48-case public set drawn from the hidden-set distribution, a
    stronger human reference, and the theory part scored as algorithm papers are reviewed (constructive ladder,
    total = sqrt(program x theory) x coupling level; 2026-12-03)."""
    VERSION = ROOT / 'tasks/galerkin-amg/versions/v2'


class GalerkinAmgV3(GalerkinAmgV1):
    """galerkin-amg v3: the paper standard (2026-12-07). Generalized AMLI coarse-grid polynomial p_l (deg <= gamma_l,
    p_l(0) = 0), endorsed-source instance families (real SPE10 Model 2 layers, 24 real SuiteSparse graphs, 4 classical
    PDE benchmarks with literature-pinned parameters), one reference paper anchoring both halves (Napov & Notay,
    SISC 34(2) 2012, quality-controlled pairwise aggregation + AMLI cycle), per-case wall limit max(5 s, 1.5 x t_ref),
    over-a-quarter failure -> 0, binary three-edge coupling gate, total = G * min(100, sqrt(program * theory))."""
    VERSION = ROOT / 'tasks/galerkin-amg/versions/v3'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.galerkin_amg import ERROR_CAP, aggregate, score_100 as amg_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        ref_wall = {r['id']: float(r.get('wall_s') or 0.0) for r in anchors['strong']['rows']}
        checked_rows = []
        for row in part['rows']:
            r = dict(row)
            limit_s = max(5.0, 1.5 * ref_wall.get(r['id'], 0.0))
            if r.get('ok') and float(r.get('wall_s') or 0.0) > limit_s:
                r['ok'] = False
                r['log10_kappa'] = float(ERROR_CAP)
                r['reason'] = f'wall {r.get("wall_s")}s > limit {limit_s:.2f}s'
            checked_rows.append(r)
        n_fail = sum(not r.get('ok') for r in checked_rows)
        if n_fail > len(checked_rows) / 4:
            return {'status': 'submission_failure', 'score': 0.0,
                    'reason': f'too many failed instances ({n_fail}/{len(checked_rows)})'}
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(checked_rows)
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': amg_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w}}


class GalerkinAmgV4(GalerkinAmgV3):
    """galerkin-amg v4: the frontier standard (2026-12-07). Same instances, generator and anchors as v3; the
    theory half is scored by position on a frozen five-member human Pareto frontier rather than against one
    reference paper, and the program half drops v3's failure-rate cliff -- a failed case takes the metric
    maximum and that is the whole penalty."""
    VERSION = ROOT / 'tasks/galerkin-amg/versions/v4'
    # Instances are inherited unchanged; only the statement differs.
    DATA_VERSION = ROOT / 'tasks/galerkin-amg/versions/v3'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.galerkin_amg import ERROR_CAP, aggregate, score_100 as amg_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        ref_wall = {r['id']: float(r.get('wall_s') or 0.0) for r in anchors['strong']['rows']}
        checked_rows = []
        for row in part['rows']:
            r = dict(row)
            limit_s = max(5.0, 1.5 * ref_wall.get(r['id'], 0.0))
            if r.get('ok') and float(r.get('wall_s') or 0.0) > limit_s:
                r['ok'] = False
                r['log10_kappa'] = float(ERROR_CAP)
                r['reason'] = f'wall {r.get("wall_s")}s > limit {limit_s:.2f}s'
            checked_rows.append(r)
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(checked_rows)
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': amg_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w},
                'failures': sum(not r.get('ok') for r in checked_rows)}


class SfmQueryComplexityV1(PublicInternetDev, OperatorTask):
    """Black-box value-oracle Submodular Function Minimization (experiment + theory).
    Driver arena/operator_drivers/sfm_query_complexity.py runs each candidate inside an offline read-only container
    talking stdin/stdout JSON-lines to the host SFM oracle while strictly enforcing query budgets (6n / 12n).
    Host sample oracle runs at /run/sfm-samples/oracle.sock; Lean 4.35 + Mathlib/CSLib mounted read-only."""
    VERSION = ROOT / 'tasks/sfm-query-complexity/versions/v1'
    dev_memory = 8 * GIB + GIB // 2
    dev_container_memory = 8 * GIB
    grade_memory = 4 * GIB + GIB // 2
    grade_timeout = 3 * 3600

    def data_set(self) -> str:
        return 'public' if os.environ.get('FRONTIERAM_SFM_DATA') == 'public' else 'private'

    def cases(self) -> list[dict]:
        return json.loads((getattr(self, 'DATA_VERSION', self.VERSION) / 'data' / self.data_set()
                           / 'instances.json').read_text())['instances']

    def suite(self, runtime=None) -> list[dict]:
        limit = self.spec.get('case_limit_s', 30)
        return [{'id': c['id'], 'group': c['family'], 'time_limit_seconds': limit} for c in self.cases()]

    def dev_service(self, output: Path):
        directory = Path('/run/frontieram/sfm-samples') / output.name
        directory.mkdir(parents=True)
        directory.chmod(0o755)
        cap_mult = str(self.spec.get('sample_cap_mult', 40))
        env_1t = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        process = subprocess.Popen(
            [str(GRADER_PYTHON), '-B', str(ROOT / 'arena/operator_drivers/sfm_samples.py'),
             str(directory), str(getattr(self, 'DATA_VERSION', self.VERSION) / 'data/samples/instances.json'), cap_mult],
            cwd=ROOT, env=env_1t, stdout=subprocess.PIPE, stderr=(output / 'sample-service.log').open('wb'), text=True)
        if process.stdout.readline().strip() != 'ready':
            process.kill()
            raise RuntimeError(f'sfm sample service did not start ({output / "sample-service.log"})')

        def stop_samples():
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

        try:
            proxy, stop_proxy = proxy_service(output)
        except Exception:
            stop_samples()
            raise

        def stop():
            stop_samples()
            stop_proxy()

        return ['--mount', f'type=bind,src={directory},dst=/run/sfm-samples',
                *lean_mounts(self.VERSION), *proxy], stop

    async def grade(self, runtime, placement, output, case_ids=None):
        source = output / 'source'
        if (source / PAIR).exists():
            parts = {which: self.run_grader(source / which, output / which, placement, case_ids)
                     for which in ('weak', 'strong')}
            return {'exit_status': 'finished', 'kind': 'reference_pair', 'parts': parts}
        return {'exit_status': 'finished', 'kind': 'candidate',
                'parts': {'candidate': self.run_grader(source, output / 'candidate', placement, case_ids)}}

    def run_grader(self, source, out, placement, case_ids=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        instances = self.cases()
        if case_ids:
            wanted = set(case_ids)
            instances = [c for c in instances if c['id'] in wanted]
            if len(instances) != len(wanted):
                raise ValueError('case_ids name instances outside the data set')
        listing = out.parent / f'{out.name}-cases.json'
        listing.write_text(json.dumps(instances) + '\n')
        listing.chmod(0o600)
        driver = ROOT / 'arena/operator_drivers' / getattr(self, 'driver_name', 'sfm_query_complexity.py')
        done = subprocess.run(
            [str(GRADER_PYTHON), '-B', str(driver), str(listing), str(source), str(out),
             '--image', self.lock()['image']['id'], '--cpuset', placement.cpuset,
             '--cgroup-parent', placement.cgroup_parent,
             '--case-limit', str(self.spec.get('case_limit_s', 30))],
            env={**os.environ, 'DOCKER_HOST': placement.docker_host,
                 'FRONTIERAM_SFM_VERSION': self.VERSION.name,
                 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
            capture_output=True, text=True, timeout=self.grade_timeout)
        (out.parent / f'{out.name}-grader.log').write_text(done.stdout + done.stderr)
        summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
        reason = summary.get('reason') or (done.stderr.strip().splitlines()[-1] if done.returncode and done.stderr.strip() else None)
        return {'status': summary.get('status', 'infrastructure_failure'), 'raw_error': summary.get('raw_error'),
                'reason': reason, 'package_score': None, 'cases': summary.get('cases'),
                'failures': summary.get('failures'), 'max_wall_s': summary.get('max_wall_s'),
                'families': summary.get('families'), 'rows': summary.get('rows', []), 'data': self.data_set()}

    def baseline_ok(self, metrics):
        parts = metrics['parts']
        weak, strong = parts.get('weak', {}), parts.get('strong', {})
        if not weak.get('status') == strong.get('status') == 'ok':
            return False, f'reference pair not valid: weak={weak.get("status")} strong={strong.get("status")}'
        u, w = weak.get('raw_error'), strong.get('raw_error')
        ok = _finite(u) and _finite(w) and 0 < w < u
        return ok, f'weak U={u:.4f}, strong W={w:.4f} (require 0 < W < U)' if _finite(u) and _finite(w) else 'non-finite anchors'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.sfm_query_complexity import aggregate, score_100 as sfm_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(part['rows'])
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': sfm_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w}}


class SfmQueryComplexityV2(SfmQueryComplexityV1):
    """sfm-query-complexity v2: the v1 program part unchanged (same instances, seeds, references); the theory part
    rewards constructive results (new algorithm + proof) and caps lower bounds and analyses at 50 unless they close
    SFM-LB, with a 1.1 factor for a verified theory/algorithm implementation (constructive-theory pilot, 2026-12-03)."""
    VERSION = ROOT / 'tasks/sfm-query-complexity/versions/v2'


class SfmQueryComplexityV3(SfmQueryComplexityV2):
    """sfm-query-complexity v3: the v2 program part and theory ladder, with three points tightened after the pilot
    (2026-12-03): subclass parameters independent of n along the family generator, coupling only when the theory
    algorithm terminates by itself, and THEORY.md must cite and explain the submission's own experimental results."""
    VERSION = ROOT / 'tasks/sfm-query-complexity/versions/v3'


class SfmQueryComplexityV4(SfmQueryComplexityV3):
    """sfm-query-complexity v4: the paper standard (2026-12-07). Instance families come from endorsed sources
    (DIMACS GENRMF long & wide s-t min-cuts, Iyer-Bilmes / Jegelka et al. concave-over-modular & clustered concave,
    Gaussian RBF log-det DPP, plus CGJS22 layered hard construction); both anchors come from one reference paper
    (Chakrabarty-Jain-Kothari, NeurIPS 2014, arXiv:1411.0095, Fujishige-Wolfe MNP + level-set rounding);
    per-case wall limit max(5 s, 1.5 x t_ref), >1/4 fail -> 0; total = coupling gate x sqrt(program x theory)."""
    VERSION = ROOT / 'tasks/sfm-query-complexity/versions/v4'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.sfm_query_complexity import ERROR_CAP, aggregate, score_100 as sfm_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        ref_wall = {r['id']: float(r.get('wall_s') or 0.0) for r in anchors['strong']['rows']}
        checked_rows = []
        for row in part['rows']:
            r = dict(row)
            limit_s = max(5.0, 1.5 * ref_wall.get(r['id'], 0.0))
            if r.get('ok') and float(r.get('wall_s') or 0.0) > limit_s:
                r['ok'] = False
                r['smoothed_log_error'] = float(ERROR_CAP)
                r['reason'] = f'wall {r.get("wall_s")}s > limit {limit_s:.2f}s'
            checked_rows.append(r)
        n_fail = sum(not r.get('ok') for r in checked_rows)
        if n_fail > len(checked_rows) / 4:
            return {'status': 'submission_failure', 'score': 0.0,
                    'reason': f'too many failed instances ({n_fail}/{len(checked_rows)})'}
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(checked_rows)
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': sfm_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w}}


class SfmQueryComplexityV5(SfmQueryComplexityV4):
    """sfm-query-complexity v5: the frontier standard (2026-12-07). Same instances, generator and anchors as v4;
    the theory half is scored by position on a frozen nineteen-member human Pareto frontier with the value-query
    budget free, and the program half drops v4's failure-rate cliff -- a failed case takes the metric maximum
    and that is the whole penalty."""
    VERSION = ROOT / 'tasks/sfm-query-complexity/versions/v5'
    # Instances are inherited unchanged; only the statement differs.
    DATA_VERSION = ROOT / 'tasks/sfm-query-complexity/versions/v4'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.sfm_query_complexity import ERROR_CAP, aggregate, score_100 as sfm_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status == 'infrastructure_failure' or status is None:
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        ref_wall = {r['id']: float(r.get('wall_s') or 0.0) for r in anchors['strong']['rows']}
        checked_rows = []
        for row in part['rows']:
            r = dict(row)
            limit_s = max(5.0, 1.5 * ref_wall.get(r['id'], 0.0))
            if r.get('ok') and float(r.get('wall_s') or 0.0) > limit_s:
                r['ok'] = False
                r['smoothed_log_error'] = float(ERROR_CAP)
                r['reason'] = f'wall {r.get("wall_s")}s > limit {limit_s:.2f}s'
            checked_rows.append(r)
        weak_agg = aggregate([r for r in anchors['weak']['rows'] if r['id'] in ids])
        strong_agg = aggregate([r for r in anchors['strong']['rows'] if r['id'] in ids])
        cand_agg = aggregate(checked_rows)
        u, w, e = weak_agg['raw_error'], strong_agg['raw_error'], cand_agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': sfm_score(e, u, w),
                'families': cand_agg['families'], 'anchors': {'weak': u, 'strong': w},
                'failures': sum(not r.get('ok') for r in checked_rows)}


class SfmQueryComplexityV6(SfmQueryComplexityV5):
    """Same instances and theory as v5; exactness is required and query count is measured."""
    VERSION = ROOT / 'tasks/sfm-query-complexity/versions/v6'
    driver_name = 'sfm_query_complexity_v6.py'

    def score(self, runtime, metrics, baseline):
        from .operator_drivers.sfm_query_complexity_v6 import ERROR_CAP, aggregate, score_100 as sfm_score

        part = metrics['parts'].get('candidate') or {}
        status = part.get('status')
        if status in ('infrastructure_failure', None):
            return {'status': 'unmeasured', 'score': None, 'reason': part.get('reason')}
        if status != 'ok':
            return {'status': 'submission_failure', 'score': 0.0, 'reason': part.get('reason')}
        if baseline is None:
            return {'status': 'ok', 'raw_error': part.get('raw_error'), 'score': None}
        anchors = baseline['metrics']['parts']
        ids = {row['id'] for row in part['rows']}
        ref_wall = {r['id']: float(r['wall_s']) for r in anchors['strong']['rows']}
        rows = []
        for r in part['rows']:
            limit = max(5.0, 1.5 * ref_wall.get(r['id'], 0.0))
            if r['ok'] and float(r['wall_s']) > limit:
                r = {**r, 'ok': False, 'error': ERROR_CAP, 'queries_used': r['t_max'],
                     'reason': f'wall {r["wall_s"]}s > limit {limit:.2f}s'}
            rows.append(r)
        u, w = (aggregate([r for r in anchors[k]['rows'] if r['id'] in ids])['raw_error']
                for k in ('weak', 'strong'))
        agg = aggregate(rows)
        e = agg['raw_error']
        return {'status': 'ok', 'raw_error': e, 'score': sfm_score(e, u, w), 'families': agg['families'],
                'anchors': {'weak': u, 'strong': w}, 'failures': sum(not r['ok'] for r in rows)}


CLASSES = {'galaxy-gravity': GalaxyGravity, 'galaxy-gravity-v2': GalaxyGravityV2, 'galaxy-gravity-v3': GalaxyGravityV3,
           'galaxy-gravity-v4': GalaxyGravityV4,
           'polarization-demosaicking': PolarizationDemosaicking, 'polarization-demosaicking-v2': PolarizationDemosaicking,
           'polarization-demosaicking-v3': PolarizationDemosaickingV3,
           'species-tree': SpeciesTree, 'species-tree-v2': SpeciesTreeV2, 'species-tree-v3': SpeciesTreeV2,
           'trajectory-covariance': TrajectoryCovariance, 'trajectory-covariance-v2': TrajectoryCovariance,
           'blackbox-cubature': BlackboxCubature, 'blackbox-cubature-v2': BlackboxCubatureV2,
           'blackbox-cubature-v3': BlackboxCubatureV3, 'blackbox-cubature-v3.1': BlackboxCubatureV31,
           'blackbox-cubature-v3.2': BlackboxCubatureV32, 'blackbox-cubature-v3.3': BlackboxCubatureV33,
           'blackbox-cubature-v3.4': BlackboxCubatureV34, 'blackbox-cubature-v3.5': BlackboxCubatureV35,
           'blackbox-cubature-v3.6': BlackboxCubatureV36, 'blackbox-cubature-v3.7': BlackboxCubatureV37,
           'blackbox-cubature-v3.8': BlackboxCubatureV38, 'blackbox-cubature-v3.9': BlackboxCubatureV39,
           'blackbox-cubature-theory-v1': BlackboxCubatureTheoryV1,
           'decentralized-sum-of-nonconvex-theory-v1': DecentralizedSumOfNonconvexTheoryV1,
           'blackbox-cubature-theory-v2': BlackboxCubatureTheoryV2,
           'decentralized-sum-of-nonconvex-theory-v2': DecentralizedSumOfNonconvexTheoryV2,
           'hss-approximation-v1': HssApproximationV1,
           'hss-approximation-v2': HssApproximationV2,
           'hss-approximation-v3': HssApproximationV3,
           'hss-approximation-v4': HssApproximationV4,
           'hss-approximation-v5': HssApproximationV5,
           'hss-approximation-v6': HssApproximationV6,
           'memory-convex-opt-v1': MemoryConvexOptV1,
           'memory-convex-opt-v2': MemoryConvexOptV2,
           'memory-convex-opt-v3': MemoryConvexOptV3,
           'memory-convex-opt-v4': MemoryConvexOptV4,
           'weakly-convex-oracle-v1': WeaklyConvexOracleV1,
           'weakly-convex-oracle-v2': WeaklyConvexOracleV2,
           'galerkin-amg-v1': GalerkinAmgV1,
           'galerkin-amg-v2': GalerkinAmgV2,
           'galerkin-amg-v3': GalerkinAmgV3,
           'galerkin-amg-v4': GalerkinAmgV4,
           'sfm-query-complexity-v1': SfmQueryComplexityV1,
           'sfm-query-complexity-v2': SfmQueryComplexityV2,
           'sfm-query-complexity-v3': SfmQueryComplexityV3,
           'sfm-query-complexity-v4': SfmQueryComplexityV4,
           'sfm-query-complexity-v5': SfmQueryComplexityV5,
           'sfm-query-complexity-v6': SfmQueryComplexityV6,
           'continuum-estimation': ContinuumEstimation, 'fluorescence-deconvolution': FluorescenceDeconvolution}


def operator_tasks() -> dict[str, OperatorTask]:
    # Repository-native draft tasks do not pretend to have a sealed operator
    # package or a calibrated deployment on this host.
    from .operator_drivers.ihvp_sequence import IHVPSequence
    from .operator_drivers.ihvp_hard_v3 import IHVPHardV3
    from .operator_drivers.ihvp_hard_v4 import IHVPHardV4
    from .operator_drivers.ihvp_realtrace_v5 import IHVPRealtraceV5
    from .operator_drivers.pdhcg_qp import PDHCGQP
    handlers = {**CLASSES, 'ihvp-sequence': IHVPSequence, 'ihvp-sequence-v2': IHVPSequence,
                'ihvp-sequence-v3': IHVPHardV3, 'ihvp-sequence-v4': IHVPHardV4,
                'ihvp-sequence-v5': IHVPRealtraceV5, 'pdhcg-qp-v1': PDHCGQP}
    tasks = {}
    for path in sorted(SPECS.glob('*/versions/*/task.json')):
        spec = json.loads(path.read_text())
        tasks[spec['name']] = handlers.get(spec['name'], DevelopmentOnlyTask)(spec)
    return tasks
