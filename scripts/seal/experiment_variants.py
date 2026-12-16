"""Build independent, internal-only data candidates without modifying a live task or seal.

FRONTIERAM_RUNTIME=$PWD/.runtime-recal .venv-ops/bin/python scripts/seal/experiment_variants.py FAMILY
Only the pilot partition may be scored by the associated frozen-panel replay.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LOCAL = ROOT / 'var/raw/experiment-variants'
POOLS = ('samples', 'feedback', 'pilot', 'scored')
# Current board version, candidate, population per pool. See results/EXPERIMENT_VARIANTS_20261216.md.
PLANS = {
    'conic': ('v3', 'v4', (6, 30, 120, 120)),
    'continuum-estimation': ('v2', 'v3', (24, 144, 144, 288)),
    'fluorescence-deconvolution': ('v2', 'v3', (32, 96, 96, 192)),
    'blackbox-cubature': ('v4', 'v6', (32, 128, 128, 256)),
}


def home(family):
    return LOCAL / f'{family}-{PLANS[family][1]}'


def source(family):
    return ROOT / 'tasks' / family / 'versions' / PLANS[family][1] / 'data/private/generation/generate.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(path):
    """Same tree digest as the v2 continuum and deconvolution drivers."""
    if path.is_file():
        return sha(path)
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob('*') if p.is_file()):
        digest.update(str(file.relative_to(path)).encode() + b'\0' + hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def inputs(family):
    paths = [source(family), Path(__file__).resolve()]
    if family != 'conic':
        previous = ROOT / 'tasks' / family / 'versions' / PLANS[family][0] / 'data/private'
        paths.append(previous / 'generation/generate.py')
        if family == 'blackbox-cubature':
            paths += [previous / 'grader/oracle.py', source(family).parents[1] / 'grader/oracle.py']
    else:
        lib = ROOT / '.runtime-conic-v3/tasks/conic/original/tests/lib/conicbench'
        paths += [lib / 'check.py', lib / 'model.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def verify(family, pools=POOLS):
    base = home(family)
    lock = json.loads((base / 'lock.json').read_text())
    if lock['family'] != family or lock['sources'] != inputs(family):
        raise ValueError(f'{family}: source drift; do not reuse the pilot')
    for split in pools:
        part = lock['pools'][split]
        if (fingerprint(base / split) != part['sha256']
                or sha(base / f'{split}-labels.json') != part['labels_sha256']):
            raise ValueError(f'{family}/{split}: data drift')
    return lock


def build(family):
    import numpy as np

    base = home(family)
    if base.exists():
        verify(family)
        print(f'{base.name}: already sealed, verified')
        return
    spec = importlib.util.spec_from_file_location('variant_generator', source(family))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old, new, counts = PLANS[family]
    lock = dict(family=family, parent=old, version=new, sources=inputs(family), pools={})
    LOCAL.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Retain the root locally for exact reproduction; no split shares a random stream with any other split.
    seed_file = LOCAL / f'.{base.name}.seed'
    if not seed_file.exists():
        with seed_file.open('x') as stream:
            stream.write(secrets.token_hex(16))
    streams = np.random.SeedSequence(int(seed_file.read_text(), 16)).spawn(len(POOLS))
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        staging = Path(tmp) / base.name
        for split, count, seed in zip(POOLS, counts, streams):
            per, remainder = divmod(count, len(module.STRATA))
            if remainder:
                raise ValueError('unbalanced plan')
            dest = staging / split
            dest.mkdir(parents=True)
            labels = module.generate(dest, np.random.default_rng(seed), per)
            if collections.Counter(labels.values()) != {s: per for s in module.STRATA}:
                raise ValueError(f'{split}: invalid stratum counts')
            registry = staging / f'{split}-labels.json'
            registry.write_text(json.dumps(labels, sort_keys=True) + '\n')
            lock['pools'][split] = dict(count=count, strata=len(module.STRATA), sha256=fingerprint(dest),
                                        labels_sha256=sha(registry))
            print(f'{base.name}/{split}: {count} cases, {len(module.STRATA)} strata', flush=True)
        if len({p['sha256'] for p in lock['pools'].values()}) != len(POOLS):
            raise ValueError('duplicate pool')
        (staging / 'lock.json').write_text(json.dumps(lock, indent=2) + '\n')
        staging.rename(base)
    verify(family)


def main():
    from arena.cli import context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=PLANS)
    args = parser.parse_args()
    _, broker, _ = context()
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONDONTWRITEBYTECODE': '1',
           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}
    with broker.acquire('dev', 2 * 2**30, f'generate {args.family} validation') as lease:
        subprocess.run(['systemd-run', '--scope', '--quiet', '--collect', f'--slice={lease.cgroup_parent}',
                        '-p', f'AllowedCPUs={lease.cpuset}', '-p', 'MemoryMax=2G', '--', 'nice', '-n', '19',
                        sys.executable, '-c', 'import os,sys; from scripts.seal.experiment_variants import build; '
                        'os.umask(0o077); build(sys.argv[1])', args.family], check=True, cwd=ROOT,
                       env=env, pass_fds=lease.fds)


if __name__ == '__main__':
    main()
