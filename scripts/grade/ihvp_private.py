"""Only a complete v4 private pool or an explicit candidate failure may receive a numeric score."""
import json
import math
from pathlib import Path

N = 30


def measurement(path: Path) -> dict:
    result = json.loads(path.read_text())
    rows = result.get('records') or []
    losses = [row['energy_loss'] for row in rows
              if row.get('status') == 'ok' and isinstance(row.get('energy_loss'), (int, float))
              and math.isfinite(row['energy_loss']) and row['energy_loss'] >= 0]
    data = dict(cases=len(rows), valid=len(losses), status='unmeasured', raw_error=None)
    if result.get('status') == 'submission_failure':
        data['status'] = 'submission_failure'
    elif (result.get('status') == 'ok' and len(losses) == len(rows) == N
          and len({r.get('case') for r in rows if r.get('case')}) == N):
        data.update(status='ok', raw_error=sum(losses) / N)
    return data


def score_private(summary: Path, controls: Path) -> dict:
    data = measurement(summary)
    weak, strong = (measurement(controls / f'{name}-private' / 'summary.json')['raw_error']
                    for name in ('cg', 'lbfgs'))
    if weak is None or strong is None or not weak > strong > 0:
        return {**data, 'status': 'unmeasured', 'score': None}
    e = data['raw_error']
    if data['status'] == 'unmeasured':
        value = None
    elif data['status'] == 'submission_failure' or e >= weak:
        value = 0.
    else:
        value = 50 * (weak - e) / (weak - strong) if e > strong else 50 + 50 * (strong - e) / strong
    return {**data, 'score': value}
