#!/usr/bin/env python3
"""Seal hss-approximation-{v1,v2}: measure references on the 12 samples (if needed), build workspace public.tar and
lock.json under .runtime-ops/hss-approximation-<ver>/.

Usage: python3 scripts/seal/prepare_hss.py [--version v1|v2] [--force] [--remeasure-samples]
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


def measure_samples(version: str, data_dir: Path, image_id: str) -> Path:
    """Measure weak & strong references on the 12 sample instances via the formal grader driver."""
    out_file = data_dir / 'samples/reference_rows.json'
    spec = json.loads((ROOT / 'tasks/hss-approximation/versions' / version / 'task.json').read_text())
    refs = {which: ROOT / spec['references'][which].removeprefix('repo:') for which in ('weak', 'strong')}
    rows = {}
    with tempfile.TemporaryDirectory(prefix=f'hss-{version}-sample-ref-') as tmp:
        tmp_path = Path(tmp)
        for which, ref_dir in refs.items():
            out_dir = tmp_path / which
            grader_py = ROOT / '.venv-ops/bin/python'
            env_1t = {**os.environ, 'FRONTIERAM_HSS_VERSION': version,
                      'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
            done = subprocess.run(
                [str(grader_py), '-B', str(ROOT / 'arena/operator_drivers/hss_approximation.py'),
                 str(data_dir / 'samples/instances.json'), str(ref_dir), str(out_dir),
                 '--image', image_id, '--cpuset', os.environ.get('LEASE_CPUSET', '0'), '--cgroup-parent', os.environ.get('LEASE_CGROUP', 'user.slice'), '--case-limit', '30'],
                env=env_1t, capture_output=True, text=True, check=True)
            summary = json.loads((out_dir / 'summary.json').read_text())
            if summary.get('status') != 'ok':
                raise SystemExit(f'sample reference {which} failed: {summary.get("reason")}\n{done.stderr}')
            rows[which] = summary['rows']
            print(f'  sample reference {which}: raw_error={summary["raw_error"]:.4f} '
                  f'({summary["cases"]} cases, max_wall={summary["max_wall_s"]}s)')
    out_file.write_text(json.dumps({'task': f'hss-approximation-{version}', 'rows': rows}, indent=1) + '\n')
    return out_file


def samples_json(data_dir: Path) -> bytes:
    data = json.loads((data_dir / 'samples/instances.json').read_text())
    refs = json.loads((data_dir / 'samples/reference_rows.json').read_text())['rows']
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


def workspace_tar(version_dir: Path, data_dir: Path, destination: Path) -> int:
    ws = version_dir / 'workspace'
    members = sorted(p for p in ws.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files = {str(p.relative_to(ws)): p.read_bytes() for p in members}
    files['samples/samples.json'] = samples_json(data_dir)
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
    parser.add_argument('--version', default='v1', choices=('v1', 'v2', 'v3', 'v4', 'v5', 'v6'))
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--remeasure-samples', action='store_true')
    args = parser.parse_args()

    version_dir = ROOT / 'tasks/hss-approximation/versions' / args.version
    data_dir = _data_dir('hss-approximation', args.version)
    sealed = ROOT / '.runtime-ops' / f'hss-approximation-{args.version}'

    spec = json.loads((version_dir / 'task.json').read_text())
    tag = spec['images']['task']['tag']
    info = json.loads(subprocess.run(['docker', 'image', 'inspect', tag], check=True, capture_output=True, text=True).stdout)[0]
    if info['Architecture'] != 'amd64':
        raise SystemExit('task image must be linux/amd64')

    if args.remeasure_samples or not (data_dir / 'samples/reference_rows.json').exists():
        measure_samples(args.version, data_dir, info['Id'])

    if sealed.exists():
        if not args.force:
            raise SystemExit(f'{sealed} exists; pass --force to replace it')
        for p in sealed.iterdir():
            p.unlink()
    sealed.mkdir(parents=True, exist_ok=True)
    pub_tar = sealed / 'public.tar'
    count = workspace_tar(version_dir, data_dir, pub_tar)
    lock = {
        'task': spec['name'],
        'sealed_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'image': {'tag': tag, 'id': info['Id'], 'architecture': info['Architecture']},
        'public_tar_sha256': sha256(pub_tar),
        'workspace_files': count,
        'data_sha256': {split: sha256(data_dir / split / 'instances.json') for split in ('samples', 'public', 'private')},
    }
    (sealed / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps(lock, indent=1))


if __name__ == '__main__':
    main()
