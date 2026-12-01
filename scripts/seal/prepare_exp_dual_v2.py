#!/usr/bin/env python3
"""Seal the exponential-dual v2 development package (tasks/exponential-dual/versions/v2): the sealed exponential v3
workspace (.runtime-exp3/public.tar) without its layered documents and configuration files (DROPPED), plus one
statement for both parts (task/PROBLEM.md), the Lean template examples/lean_project and tools/lean_check.py. The
samples, sdk, starter and local tools are v3's members unchanged; grading of the program part is v3's, from v3's seals.

Writes .runtime-expdual2/public.tar and .runtime-expdual2/lock.json (the v3 tar's hash, the new tar's hash, the added
files' hashes and the dropped members); arena/exponential_v2.py ExponentialDualV2 refuses a package that differs from
the lock.
Usage: python3 scripts/seal/prepare_exp_dual_v2.py
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / '.runtime-exp3/public.tar'
WORKSPACE = ROOT / 'tasks/exponential-dual/versions/v2/workspace'
OUT = ROOT / '.runtime-expdual2'
# Superseded by task/PROBLEM.md, or harness configuration of the original package that no tool reads.
DROPPED = ('task/INSTRUCTION.md', 'task/V2.md', 'task/PILOT.md', 'task/API.md', 'task/ENVIRONMENT.md',
           'task/HARNESS.json', 'task/RULES.json', 'task/PUBLIC_DISTRIBUTION.json', 'task/PUBLIC_MANIFEST.json')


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
    files = sorted(p for p in WORKSPACE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    with tarfile.open(BASE) as base:
        existing = {m.name for m in base.getmembers()}
    missing = [name for name in DROPPED if name not in existing]
    if missing:
        raise SystemExit(f'members to drop are not in the v3 package: {missing}')
    kept = existing - set(DROPPED)
    added = [p.relative_to(WORKSPACE).as_posix() for p in files]
    clash = [name for name in added if name in kept]
    if clash:
        raise SystemExit(f'v2 files would replace v3 members: {clash}')
    directories = sorted({parent.as_posix() for name in added for parent in Path(name).parents
                          if parent.as_posix() not in ('.', 'task')} - existing)
    OUT.mkdir(exist_ok=True)
    target = OUT / 'public.tar'
    with tarfile.open(BASE) as base, tarfile.open(target, 'w', format=tarfile.PAX_FORMAT) as out:
        for item in base.getmembers():
            if item.name not in DROPPED:
                out.addfile(item, base.extractfile(item) if item.isfile() else None)
        for name in directories:
            out.addfile(*member(name, None, 0o755))
        for path, name in zip(files, added):
            out.addfile(*member(name, path.read_bytes(), 0o644))
    lock = {'task': 'exponential-dual-v2', 'base_public_tar': str(BASE.relative_to(ROOT)), 'base_public_tar_sha256': sha(BASE),
            'public_tar_sha256': sha(target), 'added': {name: sha(path) for path, name in zip(files, added)},
            'dropped': list(DROPPED)}
    (OUT / 'lock.json').write_text(json.dumps(lock, indent=1) + '\n')
    print(json.dumps({k: lock[k] for k in ('public_tar_sha256', 'base_public_tar_sha256')}), len(added), 'files added,',
          len(DROPPED), 'dropped')


if __name__ == '__main__':
    main()
