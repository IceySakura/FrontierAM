"""species-tree r2 tuning (tasks/species-tree/references/r2/SELECTION.md): exhaustive grid of 17 configs on the 22
public cases, one pinned core per run through the slot broker; `check CONFIG_JSON` repeats a config 3x on all cases.

Usage: sweep.py grid [WORKERS] | sweep.py check CONFIG_JSON [WORKERS] | sweep.py report"""
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT, WORK = Path('/data/workspace/FrontierAM'), Path('/tmp/sp-r2')
RESULTS = WORK / 'results.jsonl'
IMAGE = 'frontieram-species-tree:amd64-b1'
CASES = sorted(p.name for p in (WORK / 'data').iterdir())
CONFIGS = ([{'method': 'tqmc', 'weight': w, 'norm': n} for w in ('h', 's', 'l') for n in ('2', '1', '0')]
           + [{'method': 'wastral', 'mode': m, 'rounds': r} for m in ('1', '2') for r in ('4', '3', '2', '1')])
LOCK = threading.Lock()


def key(cfg: dict) -> str:
    return json.dumps({k: cfg[k] for k in sorted(cfg) if k in ('method', 'weight', 'norm', 'mode', 'rounds')})


def done() -> set:
    if not RESULTS.exists():
        return set()
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    return {(r['tag'], r.get('repeat', 0), key(r), r['case']) for r in rows}


def run(cfg: dict, case: str, tag: str, repeat: int = 0) -> None:
    docker = (f'docker run --rm --network none --read-only --cpuset-cpus "$LEASE_CPUSET" --cpus 1 --memory 4g '
              f'--memory-swap 4g --pids-limit 128 --tmpfs /tmp --tmpfs /out -v {WORK}:/work:ro --entrypoint python3 '
              f"{IMAGE} /work/run_one.py '{json.dumps(cfg)}' {case}")
    cmd = [str(ROOT / 'nexus/.venv/bin/python'), str(ROOT / 'scripts/ops/with_lease.py'), '--kind', 'grade', '--pin',
           '--memory-gib', '5', '--label', f'species r2 {tag}', '--timeout', '86400', '--', 'bash', '-c', docker]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin', 'HOME': '/root'})
    lines = [line for line in proc.stdout.splitlines() if line.startswith('{')]
    row = json.loads(lines[-1]) if lines else {**cfg, 'case': case, 'ok': False, 'wall_s': None, 'missed': 247,
                                                   'error': (proc.stderr or '')[-300:]}
    with LOCK, RESULTS.open('a') as f:
        f.write(json.dumps({**row, 'tag': tag, 'repeat': repeat}) + '\n')


def report() -> None:
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    by = {}
    for r in rows:
        if r['tag'] == 'grid':
            by.setdefault(key(r), []).append(r)
    for k, rs in sorted(by.items(), key=lambda kv: sum(r['missed'] for r in kv[1])):
        walls = sorted(r['wall_s'] or 999 for r in rs)
        print(f"{k:70s} n={len(rs):2d} missed={sum(r['missed'] for r in rs):5d} err={sum(r['missed'] for r in rs) / (len(rs) * 247):.5f}"
              f" fail={sum(not r['ok'] for r in rs)} wall_med={walls[len(walls) // 2]:.1f} wall_max={walls[-1]:.1f}")


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'report':
        report()
        sys.exit()
    seen = done()
    if mode == 'grid':
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        jobs = [(cfg, case, 'grid', 0) for cfg in CONFIGS for case in CASES if ('grid', 0, key(cfg), case) not in seen]
    else:
        cfg, workers = json.loads(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8
        jobs = [(cfg, case, 'check', rep) for rep in (1, 2, 3) for case in CASES if ('check', rep, key(cfg), case) not in seen]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: run(*job), jobs))
