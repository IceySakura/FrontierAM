"""continuum-estimation v2 r3 selection (tasks/continuum-estimation/references/r3/SELECTION.md): the 68 configurations
on the 136 public cases (8 samples + 128 held-out feedback), inside the evaluation image.

Mounts: /work/reference.py (r3/source), /work/gre_r2.py (r2/source/gre_reference.py, for the GRE identity check),
/work/data/<case>/{input,truth}.json. One JSON line per configuration: R = 12 + mean log10 loss (loss clipped to
[1e-12, 1]), validity, the slowest case and the per-case losses.

Run: docker run --rm --network none --cpuset-cpus $LEASE_CPUSET -v ...:/work IMAGE /opt/continuum-runtime/bin/python3 THIS
"""
import itertools
import json
import math
import sys
import time

from pathlib import Path

sys.path.insert(0, '/work')
import gre_r2  # noqa: E402
import reference  # noqa: E402

data = [(p.name, json.loads((p / 'input.json').read_text()), json.loads((p / 'truth.json').read_text())['truth'])
        for p in sorted(Path('/work/data').iterdir())]
R2 = {'family': 'gre', 'r': 'base', 's': 'smooth', 'ell': 'base', 'select': 'ml', 'nugget': 1e-12}
for name, case, _ in data:
    a, b = reference.estimate(case['x'], case['y'], R2), gre_r2.gre(case['x'], case['y'], {k: v for k, v in R2.items() if k != 'family'})[0]
    assert a == b, (name, a, b)
print(json.dumps({'event': 'gre_equals_r2', 'cases': len(data)}), flush=True)

configs = [{'family': 'gre', 'r': r, 's': s, 'ell': ell, 'select': select, 'nugget': nugget}
           for r, s, ell, select, nugget in itertools.product(('base', 'fine'), ('all', 'no0', 'smooth'), ('base', 'log16'),
                                                              ('ml', 'bma'), (1e-12, 1e-8))]
configs += [{'family': 'varpro', 'delta': delta, 'pmin': pmin, 'points': points}
            for delta, pmin, points in itertools.product((None, 1, 2), (0.2, 0.5), ('all', 'finest'))]
configs += [{'family': 'rational', 'gamma': gamma, 'points': points}
            for gamma, points in itertools.product((1, 2, 'order'), ('all', 'finest4'))]
configs += [{'family': 'order', 'bounds': bounds} for bounds in ([0.2, 8.0], [0.5, 4.0])]
assert len(configs) == 68

for cfg in configs:
    losses, worst, ok = {}, 0.0, True
    for name, case, truth in data:
        start = time.perf_counter()
        try:
            z = reference.estimate(case['x'], case['y'], cfg)
            ok = ok and math.isfinite(z)
        except Exception:  # noqa: BLE001
            z, ok = float('nan'), False
        worst = max(worst, time.perf_counter() - start)
        losses[name] = min(1.0, max(1e-12, abs(z - truth) / max(1, abs(truth)))) if math.isfinite(z) else 1.0
    R = 12 + sum(math.log10(v) for v in losses.values()) / len(losses)
    print(json.dumps({**cfg, 'ok': ok, 'R': R, 'max_s': worst, 'per_case': losses}), flush=True)
