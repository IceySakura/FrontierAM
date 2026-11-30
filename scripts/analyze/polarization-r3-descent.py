"""Coordinate descent over LEIC's parameters (SELECTION.md) inside the grader image: a fresh process per scene, wall
from spawn to exit, RMSE per direction against reference.npy. Usage: python3 descent.py descent | check JSON_CONFIG"""
import json, os, subprocess, sys, time
import numpy as np
W = '/work'
scenes = json.load(open(f'{W}/scenes.json'))
GRID = {'PL_K': ['0.5', '1', '2', '4', '8'], 'PL_G': ['0.5', '0.75', '1', '1.25', '1.5'],
        'PL_R': ['1', repr(2 ** 0.5), '2', '3'], 'PL_S': ['0.5', '1', '1.5'], 'PL_KERNEL': ['bilinear3', 'binomial5']}

def evaluate(cfg, which=('feedback',), repeats=1, tag='descent'):
    rmses, walls = [], []
    for _ in range(repeats):
        for s in scenes:
            if s['set'] not in which:
                continue
            out = f'{W}/out/pred.npy'
            t = time.monotonic()
            done = subprocess.run(['python3', f'{W}/run_one.py', f"{W}/data/{s['scene']}/raw.npy", out],
                                  env=dict(os.environ, **cfg), capture_output=True, text=True)
            wall = time.monotonic() - t
            row = {'tag': tag, **cfg, 'scene': s['scene'], 'wall_s': round(wall, 4), 'ok': done.returncode == 0}
            if row['ok']:
                p = np.load(out).astype(np.float64)
                g = np.load(f"{W}/data/{s['scene']}/reference.npy").astype(np.float64)
                row['finite'] = bool(np.isfinite(p).all())
                row['rmse'] = float(np.mean([np.sqrt(np.mean((p[i] - g[i]) ** 2)) for i in range(4)]))
                if s['set'] == 'feedback':
                    rmses.append(row['rmse'])
            else:
                row['stderr'] = done.stderr[-300:]
            walls.append(wall)
            with open(f'{W}/results.jsonl', 'a') as f:
                f.write(json.dumps(row) + '\n')
    return (float(np.mean(rmses)) if rmses else None), max(walls)

if sys.argv[1] == 'descent':
    cfg = {'PL_K': '1', 'PL_G': '1', 'PL_R': repr(2 ** 0.5), 'PL_S': '1', 'PL_KERNEL': 'bilinear3'}
    best, _ = evaluate(cfg)
    print(json.dumps({'start': cfg, 'objective': best}), flush=True)
    for rnd in (1, 2):
        for name, values in GRID.items():
            for v in values:
                if v == cfg[name]:
                    continue
                trial = dict(cfg, **{name: v})
                obj, wall = evaluate(trial)
                if obj < best:
                    best, cfg = obj, trial
            print(json.dumps({'round': rnd, 'after': name, 'cfg': cfg, 'objective': best}), flush=True)
    print(json.dumps({'final': cfg, 'objective': best}), flush=True)
else:
    cfg = json.loads(sys.argv[2])
    obj, wall = evaluate(cfg, which=('feedback', 'sample'), repeats=3, tag='check')
    print(json.dumps({'check': cfg, 'objective': obj, 'max_wall': wall}), flush=True)
