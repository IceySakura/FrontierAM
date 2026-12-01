#!/usr/bin/env python3
"""Seal hss-approximation-v1: measure references on the 12 samples (if needed), build workspace public.tar and
lock.json under .runtime-ops/hss-approximation-v1/.

Usage: python3 scripts/seal/prepare_hss.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = ROOT / 'tasks/hss-approximation/versions/v1'
DATA = VERSION / 'data'
SEALED = ROOT / '.runtime-ops/hss-approximation-v1'
EXECUTABLE = {'tools/local_eval.py', 'tools/lean_check.py', 'examples/weak_submission/run.sh'}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure_samples(image_id: str) -> Path:
    """Measure weak & strong references on the 12 sample instances via the formal grader driver."""
    out_file = DATA / 'samples/reference_rows.json'
    refs = {'weak': ROOT / 'tasks/hss-approximation/references/r1/weak',
            'strong': ROOT / 'tasks/hss-approximation/references/r1/strong'}
    rows = {}
    import tempfile
    with tempfile.TemporaryDirectory(prefix='hss-sample-ref-') as tmp:
        tmp_path = Path(tmp)
        for which, ref_dir in refs.items():
            out_dir = tmp_path / which
            grader_py = ROOT / '.venv-ops/bin/python'
            env_1t = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
            done = subprocess.run(
                [str(grader_py), '-B', str(ROOT / 'arena/operator_drivers/hss_approximation.py'),
                 str(DATA / 'samples/instances.json'), str(ref_dir), str(out_dir),
                 '--image', image_id, '--cpuset', '0', '--cgroup-parent', 'user.slice', '--case-limit', '30'],
                env=env_1t, capture_output=True, text=True, check=True)
            summary = json.loads((out_dir / 'summary.json').read_text())
            if summary.get('status') != 'ok':
                raise SystemExit(f'sample reference {which} failed: {summary.get("reason")}\n{done.stderr}')
            rows[which] = summary['rows']
            print(f'  sample reference {which}: raw_error={summary["raw_error"]:.4f} '
                  f'({summary["cases"]} cases, max_wall={summary["max_wall_s"]}s)')
    out_file.write_text(json.dumps({'task': 'hss-approximation-v1', 'rows': rows}, indent=1) + '\n')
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
            'N': inst['N'], 'L': inst['L'], 'k': inst['k'], 'budget': inst['budget'],
            'lb_frob2': inst['lb_frob2'],
            'explicit_greedy_log10_excess': inst['explicit_greedy_log10_excess'],
            'weak_log10_excess': weak[iid]['log10_excess'],
            'strong_log10_excess': strong[iid]['log10_excess'],
        })
    note = ('Sample instances (same 6 families and 2 budget regimes as the hidden public and private sets, '
            'independent seeds). Matrices are served by the host oracle (/run/hss-samples/oracle.sock); run '
            'python3 /workspace/tools/local_eval.py /workspace/submission to test locally.')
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--remeasure-samples', action='store_true')
    args = parser.parse_args()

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
