"""Seal the independent final v3 batch. Run under a pinned dev lease.

Use --generate once to draw and seal. With existing data use no arguments
to seal, or --force to repack the statement without drawing new cases.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import secrets
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import arena.tasks  # noqa: E402,F401  (register operator drivers in order)
from arena.operator_drivers.fluorescence_v3 import BATCH, COUNTS, DATA, VERSION  # noqa: E402

SEALED = ROOT / '.runtime-ops/fluorescence-deconvolution-v3'
V1 = SEALED.parent / 'fluorescence-deconvolution'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generator():
    path = VERSION / 'data/private/generation/generate_final.py'
    spec = importlib.util.spec_from_file_location('deconv_final', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_once(g):
    import numpy as np

    if any(path.exists() for path in DATA.values()):
        raise SystemExit('final data already exist; --generate never redraws a batch')
    BATCH.mkdir(mode=0o700, parents=True, exist_ok=True)
    seed = BATCH / '.seed'
    if not seed.exists():
        with seed.open('x') as stream:
            seed.chmod(0o600)
            stream.write(secrets.token_hex(16))
    # A retry after an interrupted draw uses the same root. Never print it.
    streams = np.random.SeedSequence(int(seed.read_text(), 16)).spawn(len(COUNTS))
    with tempfile.TemporaryDirectory(dir=BATCH) as tmp:
        for (split, count), child in zip(COUNTS.items(), streams):
            per, remainder = divmod(count, len(g.STRATA))
            if remainder or len(g.STRATA) != 32:
                raise ValueError('unbalanced v3 plan')
            labels = g.generate(Path(tmp) / split, np.random.default_rng(child), per, split)
            (Path(tmp) / f'{split}-labels.json').write_text(json.dumps(labels, sort_keys=True) + '\n')
            print(f'{split}: {count} cases, {per} per stratum', flush=True)
        for path in Path(tmp).iterdir():
            path.rename(BATCH / path.name)


def check_cases(strata):
    """Check the plan and release boundary, not solver performance."""
    seen = set()
    for split, folder in DATA.items():
        manifest = json.loads((folder / 'manifest.json').read_text())
        labels = json.loads((BATCH / f'{split}-labels.json').read_text())
        rows = manifest['cases']
        if (manifest['version'] != f'deconvolution-v3-final-{split}' or len(rows) != COUNTS[split]
                or set(labels) != {r['case'] for r in rows}
                or Counter(labels.values()) != {s: COUNTS[split] // 32 for s in strata}):
            raise ValueError(f'{split}: invalid v3 plan')
        for row in rows:
            name = row['case']
            category = labels[name] if split == 'scored' else 'all'
            if (not name.replace('_', '').isalnum() or row['category'] != category
                    or row['observed'] != f'cases/{name}.npz' or row['truth'] != f'cases/{name}_truth.npy'
                    or row['shape'] != [32]*3 or row['psf_shape'] != [9]*3):
                raise ValueError(f'{split}: invalid case {name}')
            for key in ('observed', 'truth'):
                digest = row[key + '_sha256']
                if digest in seen or not (folder / row[key]).is_file():
                    raise ValueError(f'{split}: duplicate or missing {key} for {name}')
                seen.add(digest)


def public_tar(destination, samples):
    """Allowlist only the statement, unlabeled manifest and sample input/truth pairs."""
    manifest = samples / 'manifest.json'
    files = {'problem.md': VERSION / 'statement.md', 'public-dev/manifest.json': manifest}
    for row in json.loads(manifest.read_text())['cases']:
        for key in ('observed', 'truth'):
            files['public-dev/' + row[key]] = samples / row[key]
    with tarfile.open(destination, 'w') as tar:
        for name, path in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.uid, info.gid = path.stat().st_size, 0o644, 1000, 1000
            with path.open('rb') as stream:
                tar.addfile(info, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate', action='store_true')
    mode.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if (SEALED / 'lock.json').exists() and not args.force:
        raise SystemExit('v3 is already sealed (--force repacks without redrawing)')
    task = json.loads((VERSION / 'task.json').read_text())
    v1 = json.loads((V1 / 'lock.json').read_text())
    runtime = V1 / v1['roots']['operator'] / 'runtime'
    if json.loads((runtime / 'protocol.json').read_text())['case_wall_seconds'] != task['case_limit_s']:
        raise ValueError('runtime deadline disagrees with task.json')
    strong = ROOT / task['references']['strong'].removeprefix('repo:')
    if not os.access(strong / 'build.sh', os.X_OK) or not (strong / 'modl_usr_2s_m.npy').is_file():
        raise SystemExit('first run tasks/fluorescence-deconvolution/references/v3-r4-fast/assemble.py')
    g = generator()
    if args.generate:
        generate_once(g)
    check_cases(g.STRATA)
    SEALED.mkdir(parents=True, exist_ok=True)
    public_tar(SEALED / 'public.tar', DATA['samples'])
    lock = {'name': task['name'], 'status': task['status'], 'sealed_utc': datetime.now(timezone.utc).isoformat(),
            'spec_sha256': sha(VERSION / 'task.json'), 'image': v1['image'],
            'public_tar_sha256': sha(SEALED / 'public.tar'),
            'roots': {k: f'../fluorescence-deconvolution/{v}' for k, v in v1['roots'].items()},
            'data': {k: str(p.relative_to(ROOT)) for k, p in DATA.items()},
            'manifest_sha256': {k: sha(p / 'manifest.json') for k, p in DATA.items()},
            'case_limit_s': task['case_limit_s'], 'cases': COUNTS, 'strata': len(g.STRATA), 'provisional': False}
    (SEALED / 'lock.json').write_text(json.dumps(lock, indent=2) + '\n')
    print(json.dumps({'sealed': str(SEALED), 'cases': lock['cases'], 'strata': lock['strata']}))


if __name__ == '__main__':
    main()
