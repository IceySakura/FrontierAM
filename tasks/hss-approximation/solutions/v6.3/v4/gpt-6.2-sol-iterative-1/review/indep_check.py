"""Author's independent check of the hss-approximation v4 trial theory algorithm (theory/algorithm/run.sh --panels):
random nonsymmetric exact HSS matrices built from the official HSSFactors format and assembled with the official
expand_hss, served through the JSON-lines protocol at the theorem's full query width; outputs assembled with the
official code. Runs inside the task image with /sub (submission, read-only) and /gen (official generation code)."""
import base64
import json
import subprocess
import sys

import numpy as np

sys.path.insert(0, '/gen')
from hss_core import HSSFactors, expand_hss, exact_hss_lower_bound, validate_factors  # noqa: E402


def enc(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype='<f8').tobytes()).decode('ascii')


def dec(s, shape):
    return np.frombuffer(base64.b64decode(s), dtype='<f8').reshape(shape).copy()


def random_factors(rng, L, k):
    U = {ell: rng.standard_normal((2 ** ell, 2 * k, k)) for ell in range(1, L + 1)}
    V = {ell: rng.standard_normal((2 ** ell, 2 * k, k)) for ell in range(1, L + 1)}
    D = {ell: rng.standard_normal((2 ** ell, 2 * k, 2 * k)) for ell in range(1, L + 1)}
    return HSSFactors(L=L, k=k, D0=rng.standard_normal((2 * k, 2 * k)), U=U, V=V, D=D)


def solve(A, L, k, budget):
    n = A.shape[0]
    p = subprocess.Popen(['/sub/theory/algorithm/run.sh'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.stdin.write(json.dumps({'op': 'init', 'id': 'indep', 'N': n, 'L': L, 'k': k, 'budget': budget, 'time_limit_s': 30.0}) + '\n')
    p.stdin.flush()
    used = 0
    while True:
        msg = json.loads(p.stdout.readline())
        if msg.get('op') == 'result':
            break
        cols = int(msg['cols'])
        used += cols
        if used > budget:
            raise RuntimeError(f'over budget {used} > {budget}')
        X = dec(msg['data_b64'], (n, cols))
        Y = A @ X if msg['op'] == 'matvec' else A.T @ X
        p.stdin.write(json.dumps({'op': 'values', 'data_b64': enc(Y)}) + '\n')
        p.stdin.flush()
    p.stdin.close()
    p.wait(timeout=60)
    F = HSSFactors(L=L, k=k, D0=dec(msg['D0'], (2 * k, 2 * k)),
                   U={i + 1: dec(u, (2 ** (i + 1), 2 * k, k)) for i, u in enumerate(msg['U'])},
                   V={i + 1: dec(v, (2 ** (i + 1), 2 * k, k)) for i, v in enumerate(msg['V'])},
                   D={i + 1: dec(d, (2 ** (i + 1), 2 * k, 2 * k)) for i, d in enumerate(msg['D'])})
    validate_factors(F)
    return expand_hss(F), used


rng = np.random.default_rng(20261203)
for L, k in ((3, 3), (4, 2), (5, 1)):
    q = (10 * k + 32) * L + 4 * k + 2
    A = expand_hss(random_factors(rng, L, k))
    asym = np.linalg.norm(A - A.T) / np.linalg.norm(A)
    B, used = solve(A, L, k, q)
    rel = np.linalg.norm(A - B) / np.linalg.norm(A)
    noise = rng.standard_normal(A.shape)
    noise *= 1e-2 * np.linalg.norm(A) / np.linalg.norm(noise)
    An = A + noise
    Bn, _ = solve(An, L, k, q)
    lb = exact_hss_lower_bound(An, L, k)
    lbv = lb['lb_frob2'] if isinstance(lb, dict) and 'lb_frob2' in lb else min(v for v in lb.values() if isinstance(v, float) and v > 0)
    err = np.linalg.norm(An - Bn) ** 2
    print(f'L={L} k={k} N={A.shape[0]} q={q} used={used} asym={asym:.2f} exact rel err={rel:.2e} | noisy: err/noise={err / np.linalg.norm(noise) ** 2:.3f} '
          f'err/LB={err / lbv:.3f} (theorem factor {2 * (1 + (L + 2) * k / ((L + 2) * k + 1)) * (3072 * np.e ** 4 + 2) * L:.3g})', flush=True)
