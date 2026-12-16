"""Generate second-round diagnostics under a pinned lease. No formal split or board writes."""
import argparse
import importlib.util
import json
import os
import secrets
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.grade.experiment_panel import panel, read
from scripts.seal.experiment_variants import LOCAL, home, fingerprint

# The old versions, controls and program identities remain those in experiment_panel.
STUDIES = {'blackbox-cubature': ('v7', (32, 128, 128)), 'continuum-estimation': ('v4', (24, 144, 144))}
SPLITS = ('samples', 'feedback', 'pilot')


def directory(family, arm='initial'):
    if not arm:
        return home(family)
    suffix = '-coupled' if arm == 'coupled' else ''
    return LOCAL / f'{family}-{STUDIES[family][0]}{suffix}'


def arm_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--challenge', dest='challenge', action='store_const', const='initial',
                       help='First draw of the second-round study')
    group.add_argument('--coupled', dest='challenge', action='store_const', const='coupled',
                       help='Separate draw testing the coupled mechanisms')


def generator(family):
    path = ROOT / 'tasks' / family / 'versions' / STUDIES[family][0] / 'data/private/generation/generate.py'
    spec = importlib.util.spec_from_file_location('challenge_cases', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freeze(family):
    """Keep the exact original panel even if the v4 public feedback repairs are published meanwhile."""
    rows = [row for _, _, row in panel(family)]
    prior = read(home(family) / 'comparison.json')['cells']
    if {row.get('submission') for row in rows} != {row.get('submission') for row in prior.values()}:
        raise ValueError('current board is no longer the original panel; restore the archived cohort')
    return rows


def build(family, *, coupled=False):
    import numpy as np

    arm = 'coupled' if coupled else 'initial'
    dest = directory(family, arm)
    if dest.exists():
        print(f'{dest.name} already drawn; reusing all three pools')
        return
    rows = read(directory(family) / 'frozen-panel.json') if coupled else freeze(family)
    version, counts = STUDIES[family]
    g = generator(family)
    LOCAL.mkdir(parents=True, exist_ok=True)
    seed = LOCAL / f'.{dest.name}.seed'
    if not seed.exists():
        with seed.open('x') as stream:
            stream.write(secrets.token_hex(16))
    streams = np.random.SeedSequence(int(seed.read_text(), 16)).spawn(len(SPLITS))
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        out = Path(tmp) / dest.name
        out.mkdir()
        (out / 'frozen-panel.json').write_text(json.dumps(rows, ensure_ascii=False) + '\n')
        pools = {}
        for split, count, child in zip(SPLITS, counts, streams):
            folder = out / split
            folder.mkdir()
            per, remainder = divmod(count, len(g.STRATA))
            if remainder:
                raise ValueError('unbalanced challenge')
            labels = g.generate(folder, np.random.default_rng(child), per, coupled=coupled)
            if Counter(labels.values()) != {s: per for s in g.STRATA}:
                raise ValueError('incorrect coverage')
            (out / f'{split}-labels.json').write_text(json.dumps(labels, sort_keys=True) + '\n')
            pools[split] = dict(count=count, strata=len(g.STRATA))
            if family == 'continuum-estimation' and split == 'pilot':
                # The existing isolated continuum driver checks this field before grading.
                pools[split]['sha256'] = fingerprint(folder)
            print(f'{dest.name}/{split}: {count} cases, {per} per stratum', flush=True)
        (out / 'lock.json').write_text(json.dumps(dict(family=family, version=version, arm=arm, pools=pools), indent=1) + '\n')
        out.rename(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('families', nargs='+', choices=STUDIES)
    parser.add_argument('--coupled', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('LEASE_CPUSET'):
        parser.error('run with scripts/ops/with_lease.py --pin')
    os.umask(0o077)
    for name in args.families:
        build(name, coupled=args.coupled)
