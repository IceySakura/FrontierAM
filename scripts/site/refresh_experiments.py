"""Update selected published experiment results and the aggregate board without repacking unrelated tasks."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import build_task_pages as pages
from scripts.site.board_stats import HIDDEN


def read(path):
    return json.loads(path.read_text())


def refresh(selected):
    metas = sorted((read(p) for p in pages.TASKS.glob('*/meta.json')), key=lambda m: m['order'])
    for meta in metas:
        family = pages.TASKS / meta['name']
        update = meta['name'] in selected
        solutions = []
        old = (family / 'README.md').read_text() if update else ''
        for group in meta['result_groups']:
            group['results'] = [r for r in group['results'] if r['model'] not in HIDDEN]
            protocol = group.get('protocol')
            if protocol is None:
                continue
            for r in group['results']:
                r['_group'] = group
                if not r.get('submission'):
                    solutions.append((r, '', []))
                    continue
                folder = pages.attempt_dir(r)
                dst = family / 'solutions' / protocol / folder
                path = dst / 'result.json'
                record = read(path) if path.is_file() else {}
                r['_process'] = record.get('process')
                if not update:
                    continue
                if not record:
                    dst.mkdir(parents=True, exist_ok=True)
                    omitted = pages.extract_solution(r['store'], r['submission'], dst)
                    store = ROOT / r['store']
                    run = read(store / 'submissions' / r['submission'] / 'meta.json').get('dev_run')
                    if run:
                        index = ({r['submission']: run}, {run: store / 'dev-runs' / run})
                        r['_process'] = pages.process_stats(r['submission'], index, r['setting'], protocol)
                else:
                    hit = re.search(re.escape(r['submission']) + r'`）：?；未复制的二进制或大文件：(.+)。', old)
                    omitted = [hit[1]] if hit else []
                if group is meta['result_groups'][0] or not record:
                    result = {k: r.get(k) for k in ('model', 'protocol', 'setting', 'submission', 'raw', 'mapping', 'score', 'review')}
                    result['process'] = r['_process']
                    if result != record:
                        path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
                solutions.append((r, folder, omitted))
        if update:
            (family / 'README.md').write_text(pages.readme(meta, solutions, []))
    pages.write_board(metas, [m['name'] for m in metas])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('families', nargs='+')
    refresh(set(parser.parse_args().families))
