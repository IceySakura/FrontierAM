"""Build a standalone r4 derivative outside the source tree; never copy weights into git."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
R4 = HERE.parent / 'r4' / 'source'
WORK = ROOT / 'var/raw/fluorescence-v3-fast'
SELECTED = 'direct'


def pack_weights(dest, direct):
    # The only 2-D r4 weights with fan-in divisible by 27 are 3x3x3 filters.
    chunks, layout, start = [], [], 0
    with np.load(R4 / 'modl_usr_2s_m.npz', allow_pickle=False) as archive:
        meta = json.loads(archive['__meta_json__'].tobytes())
        for name in archive.files:
            if name == '__meta_json__':
                continue
            a = archive[name]
            assert a.dtype == np.float32
            is_conv = a.ndim == 2 and a.shape[1] % 27 == 0
            order = 'F' if direct and is_conv else 'C'
            chunks.append(a.ravel(order=order))
            layout.append((name, a.shape, order, start, start + a.size))
            start += a.size
    np.save(dest / 'modl_usr_2s_m.npy', np.concatenate(chunks), allow_pickle=False)
    (dest / 'modl_usr_2s_m.json').write_text(json.dumps((meta, layout)) + '\n')


def assemble(backend=SELECTED, *, trial=False, build=False):
    direct = backend == 'direct'
    dest = WORK / (f'trial-{backend}' if trial else 'source')
    dest.mkdir(parents=True, exist_ok=True)
    pack_weights(dest, direct)

    # Keep the actual physics, inference graph and CLI from the human reference.
    # Inline the replacements so isolated `python -I -B` needs no path tweaks.
    source = (R4 / 'solution.py').read_text()
    for old, following in [('_silu', '_softplus'), ('_conv3x3x3', '_film_resblock'),
                           ('_load_weights', 'solve')]:
        start = source.index(f'def {old}(')
        source = source[:start] + source[source.index(f'def {following}(', start):]
    kernels = (HERE / 'kernels.py').read_text().split('\n', 1)[1]
    kernels = kernels.replace('DIRECT = False', f'DIRECT = {direct}')
    body = source[source.index('# Frozen selected r4 configuration'):]
    body = body.replace('modl_usr_2s_m.npz', 'modl_usr_2s_m.npy')
    body = body.replace('_WEIGHT_CACHE: dict[str, tuple[dict, dict]] = {}\n', '')
    body = body.replace('Pure-NumPy neural inference', 'Neural inference')
    (dest / 'solution.py').write_text(
        '"""MoDL-USRNet-3D: unchanged r4 reconstruction; see README.md."""\n'
        'from __future__ import annotations\n\nimport sys\n' + kernels + '\n\n' + body)

    instructions = 'Requires Python 3 and NumPy.'
    if direct:
        shutil.copyfile(HERE / 'direct.c', dest / 'direct.c')
        script = dest / 'build.sh'
        script.write_text('#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\n'
                          'TMPDIR="$PWD" cc -std=c11 -O3 -march=native -ffp-contract=fast '
                          '-fPIC -shared direct.c -o direct.so\n')
        script.chmod(0o755)
        instructions += ' Run `./build.sh` once with GCC on the inference host.'
        if build:
            subprocess.run(['./build.sh'], cwd=dest, check=True)

    method = (R4 / 'README.md').read_text().split('- **Method**: ')[1].split('\n')[0]
    (dest / 'README.md').write_text(
        '# Fluorescence v3: MoDL-USRNet-3D (r4 CPU engineering variant)\n\n'
        f'{instructions} Run `python3 -I -B solution.py INPUT.npz OUTPUT.npy`.\n\n'
        f'{method}\n\n'
        'Parameters: human reference r4/modl_usr_2s_m.npz, trained on 8,000 simulated '
        'volumes from the v2 problem statement; repacked losslessly as float32 NPY + JSON '
        '(Kern, NEP 1). No retraining. Convolution layout: '
        f'{backend} (Chellapilla et al. 2006; Goto & van de Geijn 2008; Georganas et al. SC 2018).\n')
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', help='also compile the local shared library')
    args = parser.parse_args()
    print(assemble(build=args.build))
