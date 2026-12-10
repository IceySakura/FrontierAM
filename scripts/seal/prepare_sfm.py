#!/usr/bin/env python3
"""Seal sfm-query-complexity-<version>: measure weak/strong references on the 12 samples in the container grader,
build workspace public.tar (including samples/samples.json) and lock.json under .runtime-ops/sfm-query-complexity-<version>/.

Usage: python3 scripts/seal/prepare_sfm.py [--version VERSION] [--force] [--remeasure-samples]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION_NAME = 'v1'
VERSION = ROOT / 'tasks/sfm-query-complexity/versions/v1'
DATA = VERSION / 'data'  # replaced in main() once the version is known
SEALED = ROOT / '.runtime-ops/sfm-query-complexity-v1'
EXECUTABLE = {'tools/local_eval.py', 'tools/lean_check.py', 'examples/weak_submission/run.sh'}


def _data_dir(task: str, version: str) -> Path:
    """Where this version's instances actually live.

    A version that inherits its data carries no data/ of its own and points at the
    donor through task.json, so read the path from there instead of assuming the
    directory sits beside the statement.
    """
    spec = json.loads((ROOT / 'tasks' / task / 'versions' / version / 'task.json').read_text())
    samples = (ROOT / 'tasks' / task / spec['data']['samples']).resolve()
    return samples.parent.parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_rows_path() -> Path:
    # v6 inherits the instance list, but must never overwrite older versions' scores.
    return (VERSION / 'sample_reference_rows.json' if VERSION_NAME == 'v6'
            else DATA / 'samples/reference_rows.json')


def measure_samples(image_id: str) -> Path:
    out_file = reference_rows_path()
    spec = json.loads((VERSION / 'task.json').read_text())
    refs = {which: ROOT / spec['references'][which].removeprefix('repo:') for which in ('weak', 'strong')}
    rows = {}
    driver = 'sfm_query_complexity_v6.py' if VERSION_NAME == 'v6' else 'sfm_query_complexity.py'
    with tempfile.TemporaryDirectory(prefix='sfm-sample-ref-') as tmp:
        tmp_path = Path(tmp)
        for which, ref_dir in refs.items():
            out_dir = tmp_path / which
            grader_py = ROOT / '.venv-ops/bin/python'
            env_1t = {**os.environ, 'FRONTIERAM_SFM_VERSION': VERSION_NAME,
                      'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
            done = subprocess.run(
                [str(grader_py), '-B', str(ROOT / 'arena/operator_drivers' / driver),
                 str(DATA / 'samples/instances.json'), str(ref_dir), str(out_dir),
                 '--image', image_id, '--cpuset', os.environ.get('LEASE_CPUSET', '0'), '--cgroup-parent', os.environ.get('LEASE_CGROUP', 'user.slice'), '--case-limit', '30'],
                env=env_1t, capture_output=True, text=True, check=True)
            summary = json.loads((out_dir / 'summary.json').read_text())
            if summary.get('status') != 'ok':
                raise SystemExit(f'sample reference {which} failed: {summary.get("reason")}\n{done.stderr}')
            if VERSION_NAME == 'v6':
                rows[which] = [{k: row[k] for k in ('id', 'ok', 't_max', 'queried', 'error', 'wall_s')}
                               for row in summary['rows']]
            else:
                rows[which] = summary['rows']
            print(f'  sample reference {which}: raw_error={summary["raw_error"]:.4f} '
                  f'({summary["cases"]} cases, max_wall={summary["max_wall_s"]}s)')
    out_file.write_text(json.dumps({'task': f'sfm-query-complexity-{VERSION_NAME}', 'rows': rows}, indent=1) + '\n')
    return out_file


def samples_json() -> bytes:
    data = json.loads((DATA / 'samples/instances.json').read_text())
    refs = json.loads(reference_rows_path().read_text())['rows']
    weak = {r['id']: r for r in refs['weak']}
    strong = {r['id']: r for r in refs['strong']}
    out = []
    for inst in data['instances']:
        iid = inst['id']
        if VERSION_NAME == 'v6':
            out.append({
                'id': iid, 'family': inst['family'], 'regime': inst['regime'],
                'n': inst['n'], 't_max': strong[iid]['t_max'], 'f_star': inst['f_star'],
                'weak_error': weak[iid]['error'], 'strong_error': strong[iid]['error'],
                'strong_wall_s': strong[iid]['wall_s'],
            })
            continue
        out.append({
            'id': iid, 'family': inst['family'], 'regime': inst['regime'],
            'n': inst['n'], 'budget': inst['budget'], 'f_star': inst['f_star'],
            'weak_smoothed_log_error': weak[iid]['smoothed_log_error'],
            'strong_smoothed_log_error': strong[iid]['smoothed_log_error'],
        })
    note = ('Sample submodular instances (same 6 zero-elimination hidden-permuted families and 2 subquadratic query '
            'regimes as hidden public/private, independent seeds). Oracles are served by the host socket '
            '(/run/sfm-samples/oracle.sock); run python3 /workspace/tools/local_eval.py /workspace/submission.')
    if VERSION_NAME == 'v6':
        note = ('12 samples from the same six families and two instance strata as the public/private splits. '
                'Both strata have t_max = 64*n. Use /workspace/tools/local_eval.py to count queries to exactness '
                'via the host sample oracle (/run/sfm-samples/oracle.sock).')
    return (json.dumps({'note': note, 'instances': out}, indent=1) + '\n').encode('utf-8')


def workspace_tar(destination: Path) -> int:
    ws = VERSION / 'workspace'
    members = sorted(p for p in ws.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files = {str(p.relative_to(ws)): p.read_bytes() for p in members}
    files['samples/samples.json'] = samples_json()
    with tarfile.open(destination, 'x') as tar:
        for directory in sorted({str(Path(n).parent) for n in files} - {'.'}):
            parts = Path(directory).parts
            for i in range(1, len(parts) + 1):
                name = str(Path(*parts[:i]))
                if name not in tar.getnames():
                    info = tarfile.TarInfo(name)
                    info.type, info.mode, info.mtime = tarfile.DIRTYPE, 0o755, 0
                    tar.addfile(info)
        for name, body in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(body), 0o555 if name in EXECUTABLE else 0o444, 0
            tar.addfile(info, io.BytesIO(body))
    return len(files)


def main() -> None:
    global VERSION_NAME, VERSION, DATA, SEALED
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', default='v1', choices=('v1', 'v2', 'v3', 'v4', 'v5', 'v6'))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--remeasure-samples', action='store_true')
    args = ap.parse_args()
    VERSION_NAME = args.version
    VERSION = ROOT / 'tasks/sfm-query-complexity/versions' / VERSION_NAME
    DATA = _data_dir('sfm-query-complexity', VERSION_NAME)
    SEALED = ROOT / '.runtime-ops' / f'sfm-query-complexity-{VERSION_NAME}'

    spec = json.loads((VERSION / 'task.json').read_text())
    tag = spec['images']['task']['tag']
    info = json.loads(subprocess.run(['docker', 'image', 'inspect', tag], check=True, capture_output=True, text=True).stdout)[0]
    if info['Architecture'] != 'amd64':
        raise SystemExit('task image must be linux/amd64')

    if args.remeasure_samples or not reference_rows_path().exists():
        measure_samples(info['Id'])

    if SEALED.exists():
        if not args.force:
            raise SystemExit(f'{SEALED} exists; pass --force to replace it')
        for p in SEALED.iterdir():
            p.unlink()
    SEALED.mkdir(parents=True, exist_ok=True)
    pub_tar = SEALED / 'public.tar'
    count = workspace_tar(pub_tar)
    lock = {
        'task': spec['name'],
        'sealed_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'image': {'tag': tag, 'id': info['Id'], 'architecture': info['Architecture']},
        'public_tar_sha256': sha256(pub_tar),
        'workspace_files': count,
        'data_sha256': {split: sha256(DATA / split / 'instances.json') for split in ('samples', 'public', 'private')},
    }
    (SEALED / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps(lock, indent=1))


if __name__ == '__main__':
    main()
