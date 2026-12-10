"""Seal blackbox-cubature v5 (tasks/blackbox-cubature/versions/v5/) into .runtime-ops/blackbox-cubature-v5/: lock.json
(the v2 task image, the oracle's and case files' hashes) and public.tar (workspace/: problem.md, samples/samples.json
with the samples' IDs, seeds, exact integrals and the references' errors, tools/, examples/mc_submission/, examples/lean_project/, task/).

The cases come from data/private/generation/generate.py; workspace/samples/samples.json is built from
data/private/samples.json and the frozen references (see references/v4/CALIBRATION.md).

Usage: prepare_cubature_v5.py [--force]
"""
import argparse
import hashlib
import io
import json
import sys
import tarfile

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import arena.tasks  # noqa: E402,F401  (imports the drivers in their order)
from arena.operator_drivers.blackbox_cubature_v5 import FILES, VERSION  # noqa: E402

SEALED = ROOT / '.runtime-ops/blackbox-cubature-v5'
V2 = ROOT / '.runtime-ops/blackbox-cubature-v2'
WORKSPACE = VERSION / 'workspace'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_tar() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(WORKSPACE.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                info = tar.gettarinfo(str(path), arcname=str(path.relative_to(WORKSPACE)))
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                info.mtime = 0
                info.mode = 0o755 if path.name in ('run.sh', 'local_eval.py') else 0o644
                with path.open('rb') as stream:
                    tar.addfile(info, stream)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if (SEALED / 'lock.json').exists() and not args.force:
        raise SystemExit(f'{SEALED} is sealed (--force reseals)')
    listed = {i['id'] for i in json.loads((WORKSPACE / 'samples/samples.json').read_text())['instances']}
    if listed != {c['case_id'] for c in json.loads(FILES['samples'].read_text())['cases']}:
        raise SystemExit('workspace/samples/samples.json does not list exactly the served samples')
    task = json.loads((VERSION / 'task.json').read_text())
    v2 = json.loads((V2 / 'lock.json').read_text())
    SEALED.mkdir(parents=True, exist_ok=True)
    (SEALED / 'public.tar').write_bytes(public_tar())
    lock = {'name': task['name'], 'status': task['status'], 'sealed_utc': datetime.now(timezone.utc).isoformat(),
            'spec_sha256': sha(VERSION / 'task.json'), 'image': v2['image'],
            'public_tar_sha256': sha(SEALED / 'public.tar'),
            'data': {k: str(p.relative_to(ROOT)) for k, p in FILES.items()},
            'data_sha256': {k: sha(p) for k, p in FILES.items()},
            'cases': {k: len(json.loads(FILES[k].read_text())['cases']) for k in ('private', 'public', 'samples')},
            'roots': {}, 'provisional': False}
    (SEALED / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps({'sealed': str(SEALED), 'image': lock['image']['id'][:19], 'public_tar': lock['public_tar_sha256'][:12],
                      'cases': lock['cases']}))


if __name__ == '__main__':
    main()
