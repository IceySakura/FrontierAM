"""Seal continuum-estimation v2 (tasks/continuum-estimation/versions/v2/) into .runtime-ops/continuum-estimation-v2/:
lock.json (the task image, the grader's hash, the scored and feedback case trees' hashes) and public.tar (workspace/:
problem.md and public/ with the eight examples, plus the runtime symlink to the image's /opt/continuum-runtime).

The cases come from data/private/generation/generate.py (run it into versions/v2/data first); the 8 examples in
workspace/public/dev are copies of data/samples.

Usage: prepare_continuum_v2.py [--force]
"""
import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import arena.tasks  # noqa: E402,F401  (imports the drivers in their order)
from arena.operator_drivers.continuum_v2 import DATA, VERSION, tree_sha  # noqa: E402

SEALED = ROOT / '.runtime-ops/continuum-estimation-v2'
WORKSPACE = VERSION / 'workspace'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_examples() -> None:
    for case in sorted((VERSION / 'data/samples').iterdir()):
        for kind in ('input', 'truth'):
            if sha(case / f'{kind}.json') != sha(WORKSPACE / 'public/dev' / f'{case.name}.{kind}.json'):
                raise SystemExit(f'workspace/public/dev/{case.name}.{kind}.json differs from data/samples')


def public_tar() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(WORKSPACE.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                info = tar.gettarinfo(str(path), arcname=str(path.relative_to(WORKSPACE)))
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                info.mtime = 0
                info.mode = 0o755 if path.suffix == '.sh' else 0o644
                with path.open('rb') as stream:
                    tar.addfile(info, stream)
        link = tarfile.TarInfo('runtime')
        link.type, link.linkname, link.mode = tarfile.SYMTYPE, '/opt/continuum-runtime', 0o777
        tar.addfile(link)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if (SEALED / 'lock.json').exists() and not args.force:
        raise SystemExit(f'{SEALED} is sealed (--force reseals)')
    check_examples()
    task = json.loads((VERSION / 'task.json').read_text())
    image = task['images']['task']['tag']
    image_id = subprocess.run(['docker', 'image', 'inspect', image, '--format', '{{.Id}}'], capture_output=True,
                              text=True, check=True).stdout.strip()
    SEALED.mkdir(parents=True, exist_ok=True)
    (SEALED / 'public.tar').write_bytes(public_tar())
    lock = {'name': task['name'], 'status': task['status'], 'sealed_utc': datetime.now(timezone.utc).isoformat(),
            'spec_sha256': sha(VERSION / 'task.json'), 'image': {'tag': image, 'id': image_id, 'replaces': []},
            'public_tar_sha256': sha(SEALED / 'public.tar'), 'grader_sha256': {'grade.py': sha(VERSION / 'grader/grade.py')},
            'data': {k: str(p.relative_to(ROOT)) for k, p in DATA.items()},
            'data_sha256': {k: tree_sha(p) for k, p in DATA.items()},
            'cases': {k: sum(1 for _ in p.iterdir()) for k, p in DATA.items()}, 'roots': {}, 'provisional': False}
    (SEALED / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps({'sealed': str(SEALED), 'image': image_id[:19], 'public_tar': lock['public_tar_sha256'][:12],
                      'cases': lock['cases']}))


if __name__ == '__main__':
    main()
