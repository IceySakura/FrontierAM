#!/usr/bin/env python3
"""Rewrite the v5 instance manifests' matrix_sha256 under the runtime that will grade them.

Four of the six families (suitesparse_schur, convdiff_exp, frac_laplacian, adversarial_coupled)
build A through a dense factorisation, so their last bits move with the NumPy/LAPACK build while
the matrix itself stays the same to machine precision. The grading driver regenerates A on the
host and compares the byte hash, so a host upgrade turns into a hard OracleFault on exactly
those families. Measured on 2026-12-07: 60/60 reproduce under NumPy 2.2.6 and 2.3.5, 50/60 under
2.1.3 (frac_laplacian fails), 20/60 under 2.4.6.

The comparison cannot be loosened instead. Every instance is normalised to ||A||_F^2 = N, so a
norm tolerance accepts another family's matrix outright.

Run with --check first. Only rewrite after confirming the generator itself is unchanged: this
redefines the instances at the 1e-16 level, which is far below scoring noise but should still be
a deliberate act. Each manifest records the runtime it was written under in gen_numpy/gen_scipy.

    python3 rehash.py --check            # report, change nothing
    python3 rehash.py --write            # rewrite the hashes and stamp the runtime
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hss_core import make_matrix  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / 'data'
SPLITS = ('samples', 'public', 'private')
FROB2_TOL = 1e-10


def sha(A: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(A, dtype='<f8').tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true', help='report without writing')
    g.add_argument('--write', action='store_true', help='rewrite hashes and stamp the runtime')
    args = ap.parse_args()

    print(f'runtime: numpy {np.__version__}, scipy {scipy.__version__}')
    drifted = 0
    for split in SPLITS:
        path = DATA / split / 'instances.json'
        if not path.exists():
            print(f'{split:9s} absent, skipped')
            continue
        doc = json.loads(path.read_text())
        rows = doc['instances']
        changed, suspect = [], []
        for inst in rows:
            A = make_matrix(inst)
            got = sha(A)
            if got == inst.get('matrix_sha256'):
                continue
            # A changed generator moves the matrix, not just its last bits. The norm is
            # normalised and so cannot see that, but lb_frob2 is instance-specific.
            f2 = float(np.sum(A * A))
            if abs(f2 - float(inst['frob2'])) > FROB2_TOL * abs(float(inst['frob2'])):
                suspect.append(inst['id'])
            changed.append((inst, got))

        print(f'{split:9s} {len(rows) - len(changed):3d}/{len(rows):3d} reproduce'
              + (f', {len(suspect)} with a moved Frobenius norm' if suspect else ''))
        if suspect:
            print('  the generator itself looks different, not just the build:')
            for sid in suspect[:10]:
                print(f'    {sid}')
            print('  refusing to rewrite; investigate before stamping a new runtime')
            return 2
        drifted += len(changed)

        if args.write and changed:
            for inst, got in changed:
                inst['matrix_sha256'] = got
            doc['gen_numpy'] = np.__version__
            doc['gen_scipy'] = scipy.__version__
            for inst in rows:
                inst['gen_numpy'] = np.__version__
            path.write_text(json.dumps(doc, indent=1) + '\n')
            print(f'          rewrote {len(changed)} hashes and stamped the runtime')

    if args.check:
        print(f'total drifted: {drifted}')
        return 1 if drifted else 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
