"""Seal weakly-convex-oracle v1 into .runtime-ops/weakly-convex-oracle-v1/.

lock.json pins the task image and the SHA-256 of the three instance files; public.tar is the workspace the
model is served (task/, samples/, tools/, examples/). The private and public instance files stay out of the
tar: only their hashes are sealed, and the grader refuses to run if the file on disk no longer matches.

Usage: prepare_wco.py [--force]
"""
from __future__ import annotations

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

VERSION = ROOT / 'tasks/weakly-convex-oracle/versions/v1'
SEALED = ROOT / '.runtime-ops/weakly-convex-oracle-v1'
WORKSPACE = VERSION / 'workspace'
FILES = {'samples': VERSION / 'data/samples/instances.json',
         'public': VERSION / 'data/public/instances.json',
         'private': VERSION / 'data/private/instances.json'}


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if (SEALED / 'lock.json').exists() and not args.force:
        raise SystemExit(f'{SEALED} is sealed (--force reseals)')

    served = {c['id'] for c in json.loads((WORKSPACE / 'samples/instances.json').read_text())['instances']}
    if served != {c['id'] for c in json.loads(FILES['samples'].read_text())['instances']}:
        raise SystemExit('workspace/samples/instances.json does not list exactly the served samples')

    spec = json.loads((VERSION / 'task.json').read_text())
    image = json.loads((ROOT / '.runtime-ops/memory-convex-opt-v4/lock.json').read_text())['image']
    SEALED.mkdir(parents=True, exist_ok=True)
    (SEALED / 'public.tar').write_bytes(public_tar())
    lock = {'name': spec['name'], 'status': spec['status'], 'sealed_utc': datetime.now(timezone.utc).isoformat(),
            'spec_sha256': sha(VERSION / 'task.json'), 'image': image,
            'public_tar_sha256': sha(SEALED / 'public.tar'),
            'data': {k: str(p.relative_to(ROOT)) for k, p in FILES.items()},
            'data_sha256': {k: sha(p) for k, p in FILES.items()},
            'cases': {k: len(json.loads(p.read_text())['instances']) for k, p in FILES.items()},
            'roots': {}, 'provisional': False}
    (SEALED / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps({'sealed': str(SEALED), 'image': lock['image']['id'][:19],
                      'public_tar': lock['public_tar_sha256'][:12], 'cases': lock['cases']}))


if __name__ == '__main__':
    main()
