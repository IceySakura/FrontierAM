"""Seal fluorescence-deconvolution v2 (tasks/fluorescence-deconvolution/versions/v2/) into
.runtime-ops/fluorescence-deconvolution-v2/: lock.json (the v1 image and its replacements, roots pointing at the v1
package for the author's runtime and RL20, the scored and feedback case trees' hashes) and public.tar (workspace/:
problem.md, requirements.txt and public-dev/ with the twelve examples).

The cases come from data/private/generation/generate.py (run it into versions/v2/data first); workspace/public-dev
holds copies of data/samples.

Usage: prepare_fluorescence_v2.py [--force]
"""
import argparse
import filecmp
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
from arena.operator_drivers.fluorescence_v2 import DATA, VERSION, tree_sha  # noqa: E402

SEALED = ROOT / '.runtime-ops/fluorescence-deconvolution-v2'
V1 = ROOT / '.runtime-ops/fluorescence-deconvolution'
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
                info.mode = 0o644
                with path.open('rb') as stream:
                    tar.addfile(info, stream)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if (SEALED / 'lock.json').exists() and not args.force:
        raise SystemExit(f'{SEALED} is sealed (--force reseals)')
    samples = VERSION / 'data/samples'
    mismatch = filecmp.dircmp(samples / 'cases', WORKSPACE / 'public-dev/cases')
    if mismatch.left_only or mismatch.right_only or mismatch.diff_files or \
            sha(samples / 'manifest.json') != sha(WORKSPACE / 'public-dev/manifest.json'):
        raise SystemExit('workspace/public-dev differs from data/samples')
    task = json.loads((VERSION / 'task.json').read_text())
    v1 = json.loads((V1 / 'lock.json').read_text())
    SEALED.mkdir(parents=True, exist_ok=True)
    (SEALED / 'public.tar').write_bytes(public_tar())
    lock = {'name': task['name'], 'status': task['status'], 'sealed_utc': datetime.now(timezone.utc).isoformat(),
            'spec_sha256': sha(VERSION / 'task.json'), 'image': v1['image'],
            'public_tar_sha256': sha(SEALED / 'public.tar'),
            'roots': {k: f'../fluorescence-deconvolution/{v}' for k, v in v1['roots'].items()},
            'data': {k: str(p.relative_to(ROOT)) for k, p in DATA.items()},
            'data_sha256': {k: tree_sha(p) for k, p in DATA.items()},
            'cases': {k: len(json.loads((p / 'manifest.json').read_text())['cases']) for k, p in DATA.items()},
            'provisional': False}
    (SEALED / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps({'sealed': str(SEALED), 'image': lock['image']['id'][:19], 'public_tar': lock['public_tar_sha256'][:12],
                      'cases': lock['cases']}))


if __name__ == '__main__':
    main()
