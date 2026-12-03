"""fluorescence-deconvolution v2 r3 wall-clock check (references/r3/SELECTION.md): the frozen solution.py on the twelve
public examples, three fresh processes each (`python3 -I -B solution.py INPUT OUTPUT`, timed from spawn to exit as the
grader times a case), inside the grader image on one leased core. Prints one JSON line per run and a summary line.

Mounts: /work/solution.py (r3/source), /work/data/{manifest.json,cases/} (versions/v2/data/samples).
Run: docker run --rm --network none --cpus 1 --cpuset-cpus $LEASE_CPUSET -v ...:/work IMAGE python3 /work/timing.py
"""
import json
import os
import subprocess
import time

cases = json.load(open('/work/data/manifest.json'))['cases']
walls = []
for repeat in range(3):
    for case in cases:
        env = {**os.environ, 'SEED': '1', 'TIME_BUDGET_SECONDS': '1.25', 'DECONV_DEADLINE_MONOTONIC': str(time.monotonic() + 1.25)}
        start = time.monotonic()
        done = subprocess.run(['python3', '-I', '-B', '/work/solution.py', f"/work/data/{case['observed']}", '/tmp/pred.npy'],
                              env=env, capture_output=True, text=True)
        wall = time.monotonic() - start
        walls.append(wall)
        print(json.dumps({'case': case['case'], 'repeat': repeat, 'wall_s': round(wall, 4), 'ok': done.returncode == 0}), flush=True)
print(json.dumps({'runs': len(walls), 'max_wall_s': max(walls), 'mean_wall_s': sum(walls) / len(walls),
                  'over_1s': sum(w > 1.0 for w in walls)}), flush=True)
