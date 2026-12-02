"""Program score of every graded exponential v6.3 submission if the per-case reference were F times faster on the
stiff grid families (syn_diffusion2d, syn_diffusion3d; optionally syn_geometric), recomputed from the stored per-case
relative times with the board's per-case rule. A what-if for a stronger rational member, not a measurement."""

import copy
import glob
import json
import sys
from pathlib import Path

ROOT = Path('/data/workspace/FrontierAM')
sys.path.insert(0, str(ROOT))
import arena.tasks  # noqa: E402,F401
from arena.exponential_v2 import per_case_score  # noqa: E402
from arena.tasks import TASKS  # noqa: E402

cases = TASKS['exponential-v3'].cases()
fam = {c['id']: c.get('family') or c['id'] for c in cases}


def rescored(case_results, families, factor):
    out = copy.deepcopy(case_results)
    for cid, r in out.items():
        if r.get('role') == 'scored' and r.get('valid') and any(f in cid for f in families):
            r['relative_time'] *= factor
    return per_case_score(cases, out)


files = sorted(glob.glob(str(ROOT / 'tasks/exponential/solutions/v6.3/*/score.json')))
files += [str(ROOT / 'tasks/exponential-dual/solutions/v6.3/gpt-6.2-sol-iterative-1/score.json'),
          str(ROOT / 'var/grade-out/exp31-dsflash-iterative-1/score.json')]
grids = ('syn_diffusion2d', 'syn_diffusion3d')
print(f'{"submission":40s} {"now":>6s} {"x2 grid":>8s} {"x4 grid":>8s} {"x4 grid+geo":>12s}')
for f in files:
    d = json.loads(Path(f).read_text())
    if not d.get('case_results') or not d.get('score'):
        continue
    name = ('dual-' if 'exponential-dual' in f or 'dsflash' in f else '') + (Path(f).parent.name if 'solutions' in f else 'deepseek-flash-iterative-1')
    base = per_case_score(cases, d['case_results'])
    print(f'{name:40s} {base:6.1f} {rescored(d["case_results"], grids, 2):8.1f} {rescored(d["case_results"], grids, 4):8.1f} '
          f'{rescored(d["case_results"], grids + ("syn_geometric",), 4):12.1f}')
