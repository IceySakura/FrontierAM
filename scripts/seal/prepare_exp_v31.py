#!/usr/bin/env python3
"""Seal the exponential-v3.1 development package (tasks/exponential/versions/v3.1): the sealed v3 workspace
(.runtime-exp3/public.tar, unchanged members) plus the theory part (task/DUAL.md, task/THEORY_PROBLEM.md, the Lean
template examples/lean_project and tools/lean_check.py). Grading of the program part is v3's, from v3's seals.

Writes .runtime-exp31/public.tar and .runtime-exp31/lock.json (the v3 tar's hash, the new tar's hash and the added
files' hashes); arena/exponential_v2.py ExponentialV31 refuses a package that differs from the lock.
Usage: python3 scripts/seal/prepare_exp_v31.py
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / '.runtime-exp3/public.tar'
WORKSPACE = ROOT / 'tasks/exponential/versions/v3.1/workspace'
OUT = ROOT / '.runtime-exp31'


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def member(name: str, data: bytes | None, mode: int) -> tuple[tarfile.TarInfo, io.BytesIO | None]:
    info = tarfile.TarInfo(name)
    info.uid = info.gid = 1000
    info.uname = info.gname = ''
    info.mtime = 0
    info.mode = mode
    if data is None:
        info.type = tarfile.DIRTYPE
        return info, None
    info.size = len(data)
    return info, io.BytesIO(data)


def main() -> None:
    files = sorted(p for p in WORKSPACE.rglob('*') if p.is_file())
    with tarfile.open(BASE) as base:
        existing = {m.name for m in base.getmembers()}
    added = [p.relative_to(WORKSPACE).as_posix() for p in files]
    clash = [name for name in added if name in existing]
    if clash:
        raise SystemExit(f'v3.1 files would replace v3 members: {clash}')
    directories = sorted({parent.as_posix() for name in added for parent in Path(name).parents
                          if parent.as_posix() not in ('.', 'task')} - existing)
    OUT.mkdir(exist_ok=True)
    target = OUT / 'public.tar'
    with tarfile.open(BASE) as base, tarfile.open(target, 'w', format=tarfile.PAX_FORMAT) as out:
        for item in base.getmembers():
            out.addfile(item, base.extractfile(item) if item.isfile() else None)
        for name in directories:
            out.addfile(*member(name, None, 0o755))
        for path, name in zip(files, added):
            out.addfile(*member(name, path.read_bytes(), 0o644))
    lock = {'task': 'exponential-v3.1', 'base_public_tar': str(BASE.relative_to(ROOT)), 'base_public_tar_sha256': sha(BASE),
            'public_tar_sha256': sha(target), 'added': {name: sha(path) for path, name in zip(files, added)}}
    (OUT / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps({k: lock[k] for k in ('public_tar_sha256', 'base_public_tar_sha256')}), len(added), 'files added')


if __name__ == '__main__':
    main()
