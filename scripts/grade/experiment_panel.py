"""Read the locked experiment cohort. Replays consume only the original source archives, never task-page excerpts."""
import json
from pathlib import Path

from scripts.seal.experiment_variants import PLANS, ROOT

MODELS = ('gpt-6.2-sol', 'gpt-6-astra', 'gpt-6.1-sol', 'claude-opus-5-5', 'hy4', 'qwen4-max', 'qwen3.8-max-0902',
          'minimax-m4', 'minimax-m3.1-flash', 'glm-5.4', 'glm-5.3')
SETTINGS = {'iterative': '迭代', 'single': '单轮'}


def read(path: Path):
    return json.loads(path.read_text())


def existing_suite(args):
    """Recover the original full suite, never choose between attempts by score."""
    folder = Path(args.store) / 'suites'
    hits = []
    for path in folder.glob(f'suite-{args.task}-*.json'):
        if path.name.endswith('.report.json'):
            continue
        record = read(path)
        if record.get('submission') == args.submission:
            hits.append(record)
    if not hits:
        return None
    if (len(hits) != 1 or hits[0]['task'] != args.task or hits[0].get('reference')
            or len(hits[0]['shards']) != args.shards):
        raise ValueError(f'{args.submission}: ambiguous or unexpected previous suite')
    return hits[0]


def panel(family: str, label: str | None = None, *, snapshot: Path | None = None):
    previous = PLANS[family][0]
    if snapshot is None:
        meta = read(ROOT / 'tasks' / family / 'meta.json')
        group, = (g for g in meta['result_groups'] if g.get('version') == previous and g.get('protocol') == 'v6.3')
        rows = group['results']
    else:
        rows = read(snapshot)
    task = family if family == 'conic' else f'{family}-{previous}'
    for setting, title in SETTINGS.items():
        for model in MODELS:
            key = f'{model}-{setting}'
            if label is not None and key != label:
                continue
            row, = (r for r in rows if (r['model'], r['setting']) == (model, title))
            frozen = ROOT / row['store'] / 'submissions' / row['submission']
            record = read(frozen / 'meta.json')
            identity = (record['id'], record['model'], record['setting'], record['task'], record['protocol'])
            if (identity != (row['submission'], model, setting, task, 'v6.3')
                    or record.get('smoke') or row['score'] is None or not row['raw'] or not row['mapping']):
                raise ValueError(f'{model}/{task}/{setting}: incomplete or mismatched cell')
            archive = frozen / 'source.tar'
            if record['status'] == 'invalid_submission' and row['score'] == 0:
                archive = None
            elif record['status'] not in ('frozen', 'graded') or not archive.is_file():
                raise ValueError(f'{model}/{task}/{setting}: missing archive')
            yield key, archive, row


def old_score(family, row):
    setting = next(k for k, v in SETTINGS.items() if row['setting'] == v)
    folder = row.get('folder', f'{row["model"]}-{setting}-{row["attempt"]}')
    path = ROOT / 'tasks' / family / 'solutions/v6.3' / folder / 'score.json'
    if not path.exists() and row['score'] == 0 and read(path.with_name('develop_result.json'))['task_status'] == 'invalid_submission':
        return None
    record = read(path)
    if abs(record['score'] - row['score']) > 0.00051:
        raise ValueError(f'{family}/{folder}: score and board differ')
    return record
