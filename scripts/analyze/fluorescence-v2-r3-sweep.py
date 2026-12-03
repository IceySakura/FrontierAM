"""fluorescence-deconvolution v2 r3 selection (tasks/fluorescence-deconvolution/references/r3/SELECTION.md): error of
each configuration on the 108 public v2 cases, inside the grader image, in one process (solution.main per case with
the module parameters set; the per-case wall-clock check of the selected configuration is separate).

Mounts: /work/solution.py (r2/source), /work/data/<split>/{manifest.json,cases/} for samples and public (feedback),
/work/configs.jsonl (one JSON object of module parameters per line). One JSON line per configuration on stdout: the
mean of min(nMSE, 1), the raw mean nMSE and the per-case nMSE.

Run: docker run --rm --network none --cpuset-cpus $LEASE_CPUSET -v ...:/work IMAGE python3 /work/sweep.py
"""
import json
import sys
import tempfile

from pathlib import Path

import numpy as np

sys.path.insert(0, '/work')
import solution  # noqa: E402

DEFAULTS = {'K': 50, 'ACCEL': 'none', 'BETA': 0.0, 'TV': 0.0, 'TV_C': 0.0, 'L1_C': 0.0, 'METHOD': 'pd', 'LAMBDA': 0.0,
            'DATA': 'kl'}
cases = []
for split in ('samples', 'public'):
    root = Path('/work/data') / split
    for case in json.loads((root / 'manifest.json').read_text())['cases']:
        cases.append((f'{split}/{case["case"]}', root / case['observed'], np.load(root / case['truth']).astype(np.float64)))
out = Path(tempfile.mkdtemp()) / 'pred.npy'
for line in open('/work/configs.jsonl'):
    if not line.strip():
        continue
    cfg = json.loads(line)
    for key, value in {**DEFAULTS, **cfg}.items():
        setattr(solution, key, value)
    errors = {}
    for name, observed, truth in cases:
        solution.main(str(observed), str(out))
        pred = np.load(out).astype(np.float64)
        ok = bool(np.all(np.isfinite(pred)) and np.all(pred >= 0))
        errors[name] = float(np.mean((pred - truth) ** 2) / max(float(np.mean(truth ** 2)), 1e-12)) if ok else float('inf')
    capped = [min(v, 1.0) for v in errors.values()]
    print(json.dumps({**cfg, 'ok': all(np.isfinite(v) for v in errors.values()), 'E': sum(capped) / len(capped),
                      'E_raw': float(np.mean(list(errors.values()))), 'per_case': errors}), flush=True)
