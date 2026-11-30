"""One species-tree r2 tuning run inside the grader image: config JSON, case -> one JSON line (wall, missed splits)."""
import json
import subprocess
import sys
import time

sys.path.insert(0, '/work')
from check_rf import score_files  # noqa: E402

cfg, case = json.loads(sys.argv[1]), sys.argv[2]
genes, out = f'/work/data/{case}/genes.tre', '/out/pred.tre'
if cfg['method'] == 'tqmc':
    weight = ['--hybrid'] if cfg['weight'] == 'h' else ['-w', cfg['weight']]
    cmd = ['/work/tqmc/tree-qmc', *weight, '--bayes', '--norm_atax', cfg['norm'], '--polyseed', '12345', '--cutseed', '1',
           '-i', genes, '-o', out]
else:
    cmd = ['/work/wastral/wastral', '-B', '-u', '0', '-t', '1', '--mode', cfg['mode'], '-r', cfg['rounds'],
           '-s', cfg['rounds'], '-o', out, genes]
start = time.perf_counter()
try:
    ok = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=135).returncode == 0
except subprocess.TimeoutExpired:
    ok = False
wall, missed = time.perf_counter() - start, 247
if ok:
    try:
        missed = score_files(f'/work/data/{case}/truth.tre', out)[1]
    except Exception:  # noqa: BLE001  unreadable or wrong-taxa output counts as a failed case
        ok = False
print(json.dumps({**cfg, 'case': case, 'ok': ok, 'wall_s': wall, 'missed': missed if ok else 247}))
