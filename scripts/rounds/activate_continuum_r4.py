"""Apply the separately measured r4 anchors on the existing v2 cases, keeping every old observation."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.store import Store, read_json, write_json
from scripts.seal.experiment_variants import home

TASK = 'continuum-estimation-v2'
V2 = ROOT / 'tasks/continuum-estimation/versions/v2'
MEASURED = home('continuum-estimation') / 'controls/parent-r4'


def activate():
    references = read_json(V2 / 'task.json')['references']
    if not references['strong'].endswith('/references/r4/source'):
        raise ValueError('select the frozen v2 configuration first')
    public = read_json(MEASURED / 'public-baseline.json')
    stores = {'scored': Store(ROOT / 'var/stores/store-v63'), 'feedback': Store(ROOT / 'var/stores/store-public-v63')}
    records = {k: read_json(MEASURED / f'{k}.json') for k in stores}
    for split, store in stores.items():
        record = records[split]
        pair = read_json(store.baseline_root(TASK) / record['baseline'] / 'baseline.json')
        if not pair['qualified'] or record['max_s'] > 48 or record['cases'] != (256 if split == 'scored' else 128):
            raise ValueError(f'{split}: reference not qualified')
    path = stores['feedback'].root / 'public-baselines' / f'{TASK}.json'
    old = read_json(path)
    if old['job'] != public['job']:
        write_json(MEASURED / 'public-before-r4.json', old)
        records['feedback'].update(old_W=old['strong_raw'], previous_job=old['job'])
        write_json(MEASURED / 'feedback.json', records['feedback'])
    original = V2 / 'statement-before-r4.md'
    if not original.exists():
        shutil.copyfile(V2 / 'statement.md', original)
    shutil.copyfile(V2 / 'workspace/problem.md', V2 / 'statement.md')
    for split, store in stores.items():
        store.activate_baseline(TASK, records[split]['baseline'])
    write_json(path, public)
    subprocess.run([sys.executable, 'scripts/grade/rescore-new-anchors.py', TASK], cwd=ROOT, check=True)
    subprocess.run([sys.executable, 'scripts/rounds/v63-publish.py', TASK], cwd=ROOT, check=True)


if __name__ == '__main__':
    activate()
