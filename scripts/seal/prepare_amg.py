#!/usr/bin/env python3
"""Seal galerkin-amg-<version> (default v1): measure references on the 12 samples in the container grader, build workspace
public.tar (including samples/samples.json and samples/npz/*.npz) and lock.json under .runtime-ops/galerkin-amg-v1/.

Usage: python3 scripts/seal/prepare_amg.py [--version v1|v2] [--force] [--remeasure-samples]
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
VERSION = ROOT / 'tasks/galerkin-amg/versions' / VERSION_NAME
DATA = VERSION / 'data'  # replaced in main() once the version is known
SEALED = ROOT / '.runtime-ops' / f'galerkin-amg-{VERSION_NAME}'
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


def measure_samples(image_id: str) -> Path:
    out_file = DATA / 'samples/reference_rows.json'
    spec = json.loads((VERSION / 'task.json').read_text())
    refs = {which: ROOT / spec['references'][which].removeprefix('repo:') for which in ('weak', 'strong')}
    rows = {}
    with tempfile.TemporaryDirectory(prefix='amg-sample-ref-') as tmp:
        tmp_path = Path(tmp)
        for which, ref_dir in refs.items():
            out_dir = tmp_path / which
            grader_py = ROOT / '.venv-ops/bin/python'
            env_1t = {**os.environ, 'FRONTIERAM_AMG_VERSION': VERSION_NAME,
                      'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
            done = subprocess.run(
                [str(grader_py), '-B', str(ROOT / 'arena/operator_drivers/galerkin_amg.py'),
                 str(DATA / 'samples/instances.json'), str(ref_dir), str(out_dir),
                 '--image', image_id, '--cpuset', os.environ.get('LEASE_CPUSET', '0'), '--cgroup-parent', os.environ.get('LEASE_CGROUP', 'user.slice'), '--case-limit', '30'],
                env=env_1t, capture_output=True, text=True, check=True)
            summary = json.loads((out_dir / 'summary.json').read_text())
            if summary.get('status') != 'ok':
                raise SystemExit(f'sample reference {which} failed: {summary.get("reason")}\n{done.stderr}')
            rows[which] = summary['rows']
            print(f'  sample reference {which}: raw_error={summary["raw_error"]:.4f} '
                  f'({summary["cases"]} cases, max_wall={summary["max_wall_s"]}s)')
    out_file.write_text(json.dumps({'task': spec['name'], 'rows': rows}, indent=1) + '\n')
    return out_file


def samples_json() -> bytes:
    data = json.loads((DATA / 'samples/instances.json').read_text())
    refs = json.loads((DATA / 'samples/reference_rows.json').read_text())['rows']
    weak = {r['id']: r for r in refs['weak']}
    strong = {r['id']: r for r in refs['strong']}
    out = []
    for inst in data['instances']:
        iid = inst['id']
        out.append({
            'id': iid, 'family': inst['family'], 'regime': inst['regime'],
            'n': inst['n'], 'nnz': inst['nnz'],
            'n_coarse_max': inst['n_coarse_max'], 'gamma_max': inst['gamma_max'],
            'weak_log10_kappa': weak[iid]['log10_kappa'],
            'strong_log10_kappa': strong[iid]['log10_kappa'],
            **({'strong_wall_s': strong[iid]['wall_s']} if VERSION_NAME in ('v3', 'v4') else {}),
        })
    note = ('Sample SWCDDM matrices (same 6 randomly-permuted families and 2 cycle-work regimes as hidden public/private, '
            'independent seeds). Run python3 /workspace/tools/local_eval.py /workspace/submission to test locally.')
    return (json.dumps({'note': note, 'instances': out}, indent=1) + '\n').encode('utf-8')


def workspace_tar(destination: Path) -> int:
    ws = VERSION / 'workspace'
    members = sorted(p for p in ws.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files = {str(p.relative_to(ws)): p.read_bytes() for p in members}
    files['samples/samples.json'] = samples_json()
    for npz in sorted((DATA / 'samples/npz').glob('*.npz')):
        files[f'samples/npz/{npz.name}'] = npz.read_bytes()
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', default='v1', choices=('v1', 'v2', 'v3', 'v4'))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--remeasure-samples', action='store_true')
    args = ap.parse_args()
    global VERSION_NAME, VERSION, DATA, SEALED
    VERSION_NAME = args.version
    VERSION = ROOT / 'tasks/galerkin-amg/versions' / VERSION_NAME
    DATA = _data_dir('galerkin-amg', VERSION_NAME)
    SEALED = ROOT / '.runtime-ops' / f'galerkin-amg-{VERSION_NAME}'

    spec = json.loads((VERSION / 'task.json').read_text())
    tag = spec['images']['task']['tag']
    info = json.loads(subprocess.run(['docker', 'image', 'inspect', tag], check=True, capture_output=True, text=True).stdout)[0]
    if info['Architecture'] != 'amd64':
        raise SystemExit('task image must be linux/amd64')

    if args.remeasure_samples or not (DATA / 'samples/reference_rows.json').exists():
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
