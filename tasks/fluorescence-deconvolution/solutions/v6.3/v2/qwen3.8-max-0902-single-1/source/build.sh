#!/bin/sh
# Offline build step.  Nothing needs compiling or downloading: solution.py uses
# only the preinstalled numpy.  This script byte-compiles it and re-runs the
# robustness self-checks so a broken submission directory fails here rather than
# silently during a scored case.  solution.py never reads anything this creates.
set -e
cd "$(dirname "$0")"

python3 -m py_compile solution.py

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT INT TERM

SUBDIR="$(pwd)" python3 -I -B - "$TMP" <<'PY'
import sys, os, subprocess, numpy as np
tmp = sys.argv[1]
sol = os.path.join(os.environ['SUBDIR'], 'solution.py')
assert os.path.exists(sol), sol

def run(tag, y, h):
    p = os.path.join(tmp, tag + '.npz'); o = os.path.join(tmp, tag + '.npy')
    np.savez(p, observed=y.astype(np.float32), psf=h.astype(np.float32))
    r = subprocess.run([sys.executable, '-I', '-B', sol, p, o], capture_output=True)
    assert r.returncode == 0, (tag, r.returncode, r.stderr.decode()[:400])
    a = np.load(o)
    assert a.dtype == np.float32, (tag, a.dtype)
    assert a.shape == y.shape, (tag, a.shape)
    assert np.isfinite(a).all(), tag
    assert (a >= 0).all(), tag
    print(f'  ok {tag}: shape={a.shape} dtype={a.dtype} finite nonneg')

g = np.random.RandomState(0)
base = g.rand(32, 32, 32).astype(np.float32)
delta = np.zeros((9, 9, 9), np.float32); delta[4, 4, 4] = 1.0
one = np.ones((1, 1, 1), np.float32)
rnd = g.rand(15, 9, 11).astype(np.float32); rnd /= rnd.sum()
zero = np.zeros((32, 32, 32), np.float32)

run('typical', base, delta)
run('all_zero_observed', zero, delta)
run('identity_psf', base, one)
run('noncubic_psf', base, rnd)
print('build self-checks passed')
PY
