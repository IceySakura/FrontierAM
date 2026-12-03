"""blackbox-cubature v4 strong-reference selection (tasks/blackbox-cubature/references/v4/SELECTION.md): the twelve
methods of references/v4/source/reference.py on the 152 public v4 cases (24 samples + 128 held-out feedback), inside
the task image, in one process (the method calls the v4 oracle directly instead of the query protocol).

Mounts: /work/reference.py, /work/oracle.py (versions/v4/data/private/grader/oracle.py), /work/samples.json and
/work/feedback.json ({"cases": [...]}). One JSON line per method: mean clipped e per dimension, per-case e and the
slowest case.

Run: docker run --rm --network none --cpuset-cpus $LEASE_CPUSET -v ...:/work IMAGE python3 /work/sweep.py
"""
import importlib.util
import json
import math
import sys
import time

from collections import defaultdict

sys.path.insert(0, '/work')
import reference  # noqa: E402

spec = importlib.util.spec_from_file_location('oracle', '/work/oracle.py')
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)

cases = json.load(open('/work/samples.json'))['cases'] + json.load(open('/work/feedback.json'))['cases']
METHODS = ['pcubature', 'dnb2', 'lattice', 'lattice-baker', 'halton', 'qreg-1', 'qreg-2', 'qreg-3', 'qreg-4', 'qreg-cv',
           'hcubature', 'gauss-tensor']   # the last two: rule v2 (SELECTION.md)
for method in METHODS:
    per_case, by_dim, worst = {}, defaultdict(list), 0.0
    for case in cases:
        d, exact = case['dimension'], oracle.exact(case)
        start = time.perf_counter()
        try:
            value = reference.estimate(lambda x, c=case: oracle.values(c, x), d, 2048, int(case['seed']), method)
            e = math.log10(max(abs(value - exact) / abs(exact), 1e-300)) if math.isfinite(value) else 0.0
        except Exception:  # noqa: BLE001
            e = 0.0
        worst = max(worst, time.perf_counter() - start)
        e = min(0.0, max(-15.0, e))
        per_case[case['case_id']] = e
        by_dim[d].append(e)
    print(json.dumps({'method': method, 'mean_e': {str(d): sum(v) / len(v) for d, v in sorted(by_dim.items())},
                      'max_s': worst, 'per_case': per_case}), flush=True)
