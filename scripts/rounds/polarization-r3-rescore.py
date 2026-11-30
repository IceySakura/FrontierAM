"""Rescore every polarization-demosaicking v3 cell on the r3 anchors (results/BASELINE_POLICY.md, 11-27: a new
reference rescores all cells; raw RMSE unchanged). The previous score file is kept as score.leic-author.json.

Usage: fluorescence-r2-rescore.py WEAK STRONG
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import arena.tasks  # noqa: E402,F401
from arena.operator_tasks import score_100  # noqa: E402

weak, strong = float(sys.argv[1]), float(sys.argv[2])
for path in sorted((ROOT / 'tasks/polarization-demosaicking/solutions/v6.3/v3').glob('*/score.json')):
    record = json.loads(path.read_text())
    archive = path.with_name('score.leic-author.json')
    if not archive.exists():
        shutil.copy2(path, archive)
    old = json.loads(archive.read_text()).get('score')
    candidate = record.get('candidate') or {}
    raw = candidate.get('raw_error')
    if record.get('status') == 'ok' and raw is not None and candidate.get('status') == 'ok':
        record['score'] = score_100(raw, weak, strong)
    record['anchors'] = {'weak': weak, 'strong': strong, 'reference': 'r3 (since 2026-11-30)'}
    path.write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({'cell': path.parent.name, 'raw': raw, 'old': old, 'new': record.get('score')}))
