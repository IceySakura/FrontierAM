"""continuum r2 grid (tasks/continuum-estimation/references/r2/SELECTION.md): 48 configs on the 23 public cases."""
import itertools
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, '/work')
import gre_maintainer  # noqa: E402
import gre_reference  # noqa: E402

data = [(p.name, json.loads((p / 'input.json').read_text()), json.loads((p / 'truth.json').read_text())['truth'])
        for p in sorted(Path('/work/data').iterdir())]
BASE = {'r': 'base', 's': 'all', 'ell': 'base', 'select': 'ml', 'nugget': 1e-12}
for name, case, _ in data:
    a, b = gre_reference.gre(case['x'], case['y'], BASE)[0], gre_maintainer.gre(case['x'], case['y'])[0]
    assert a == b, (name, a, b)
print(json.dumps({'event': 'base_equals_maintainer', 'cases': len(data)}), flush=True)
for r, s, ell, select, nugget in itertools.product(('base', 'fine'), ('all', 'no0', 'smooth'), ('base', 'log16'),
                                                    ('ml', 'bma'), (1e-12, 1e-8)):
    cfg = {'r': r, 's': s, 'ell': ell, 'select': select, 'nugget': nugget}
    errors, worst, ok = [], 0.0, True
    for name, case, truth in data:
        start = time.perf_counter()
        try:
            z = gre_reference.gre(case['x'], case['y'], cfg)[0]
            ok = ok and math.isfinite(z)
        except Exception:  # noqa: BLE001
            ok = False
        worst = max(worst, time.perf_counter() - start)
        errors.append(abs(z - truth) / max(1, abs(truth)) if ok else None)
    print(json.dumps({**cfg, 'ok': ok, 'E': sum(errors) / len(errors) if ok else None, 'max_s': worst,
                      'per_case': dict(zip([d[0] for d in data], errors))}), flush=True)
