"""Selection sweep inside the grader image: a fresh python3 process per case, wall clock from spawn to exit (as the
grader times a case), nMSE against the public truth. Usage: python3 sweep.py STAGE [REPEATS]"""
import itertools, json, os, subprocess, sys, time
import numpy as np
W = '/work'
cases = json.load(open(f'{W}/data/manifest.json'))['cases']
stage, repeats = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1

def configs():
    if stage == 'stage1':
        accels = [('none', 0.0)] + [('momentum', b) for b in (0.2, 0.4, 0.6, 0.8)] + [('biggs', c) for c in (0.8, 0.9, 0.95)]
        for (accel, beta), k in itertools.product(accels, (20, 40, 80, 120, 160, 240, 320)):
            yield {'FD_K': str(k), 'FD_ACCEL': accel, 'FD_BETA': str(beta), 'FD_TV': '0', 'FD_TV_C': '0'}
    else:
        for line in open(f'{W}/{stage}.txt'):
            if line.strip():
                yield json.loads(line)

for cfg in configs():
    for _ in range(repeats):
        for case in cases:
            out = f'{W}/out/pred-{stage}.npy'
            env = dict(os.environ, **cfg, SEED='1', TIME_BUDGET_SECONDS='0.5')
            t = time.monotonic()
            done = subprocess.run(['python3', f'{W}/solution.py', f"{W}/data/{case['observed']}", out], env=env,
                                  capture_output=True, text=True)
            wall = time.monotonic() - t
            row = {'stage': stage, **cfg, 'case': case['case'], 'category': case['category'], 'wall_s': round(wall, 4),
                   'ok': done.returncode == 0}
            if row['ok']:
                pred = np.load(out).astype(np.float64)
                truth = np.load(f"{W}/data/{case['truth']}").astype(np.float64)
                row['finite_nonneg'] = bool(np.all(np.isfinite(pred)) and np.all(pred >= 0))
                row['nmse'] = float(np.mean((pred - truth) ** 2) / max(float(np.mean(truth ** 2)), 1e-12))
            else:
                row['stderr'] = done.stderr[-300:]
            with open(f'{W}/results.jsonl', 'a') as f:
                f.write(json.dumps(row) + '\n')
    print(json.dumps(cfg), flush=True)
