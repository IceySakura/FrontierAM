"""One public evaluation of an exponential-v3 panel-member candidate for the r3 panel (rational Krylov member).

The measurement is exactly that of exp-r2-eval.py (the source directory is frozen as a submission of
var/stores/store-public-exp2 and graded on the 43 public-feedback cases with the image, limits and accuracy checks of
the iterative tests). Each case is additionally compared with the fastest member of panel r2 on the public set: the
frozen r2 members' public evaluations (tasks/exponential/references/r2/tuning/evals, 2026-11-30) and, for the members
r2 kept from r1 (KIOPS, expmv, SciPy, ExponentialUtilities.jl), their 2026-11-09 measurement. LABEL.json gains per case
r2_best_member, r2_best_seconds and ratio_r2, and the summary faster_than_r2 and panel_gain_r2 (geometric mean over the
cases of min(candidate, r2 best) / r2 best: how much faster the r2 panel's per-case best gets with the candidate).

Usage: PYTHONPATH=. exp-r3-eval.py SOURCE_DIR LABEL OUT_DIR [SUITE (summarise an already graded run)]"""
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('exp_r2_eval', ROOT / 'scripts/analyze/exp-r2-eval.py')
r2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2)
R2_EVALS = ROOT / 'tasks/exponential/references/r2/tuning/evals'
R2_MEMBERS = {'lanczos-phi': 'lanczos-phi-final2', 'chebyshev-r2': 'chebyshev-r2', 'expokit-r2': 'expokit-r2',
              'slepc-r2': 'slepc-r2'}
KEPT_FROM_R1 = ('kiops', 'expmv', 'scipy', 'exputils')
summarise_r1 = r2.summarise


def r2_best(store, cases: list[str]) -> dict:
    evals = {m: json.loads((R2_EVALS / f'{label}.json').read_text())['rows'] for m, label in R2_MEMBERS.items()}
    r1 = r2.panel_best(store, cases)
    best = {}
    for case in cases:
        times = {m: rows[case]['seconds'] for m, rows in evals.items() if rows.get(case, {}).get('valid')}
        times.update({m: t for m, t in r1[case]['members'].items() if m in KEPT_FROM_R1})
        member = min(times, key=times.get) if times else None
        best[case] = {'member': member, 'seconds': times.get(member)}
    return best


def summarise(store, record: dict, label: str, out_dir: Path) -> None:
    summarise_r1(store, record, label, out_dir)
    path = out_dir / f'{label}.json'
    data = json.loads(path.read_text())
    best = r2_best(store, list(data['rows']))
    gains = []
    for case, row in data['rows'].items():
        b = best[case]['seconds']
        row.update(r2_best_member=best[case]['member'], r2_best_seconds=b,
                   ratio_r2=row['seconds'] / b if row['valid'] and row['seconds'] and b else None)
        if b:
            gains.append(math.log(min(row['ratio_r2'], 1.0) if row['ratio_r2'] else 1.0))
    data['faster_than_r2'] = sum(1 for r in data['rows'].values() if r['ratio_r2'] and r['ratio_r2'] < 1)
    data['panel_gain_r2'] = math.exp(sum(gains) / len(gains)) if gains else None
    path.write_text(json.dumps(data, indent=1) + '\n')
    print(json.dumps({k: data[k] for k in ('label', 'valid', 'cases', 'faster_than_r2', 'panel_gain_r2')}), flush=True)


r2.summarise = summarise

if __name__ == '__main__':
    r2.main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
