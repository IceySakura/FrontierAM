"""Grade fluorescence-deconvolution programs on a generated v2 case set with the formal driver
(arena/operator_drivers/fluorescence.py): the v1 task's runtime, image warm-up and docker shim on one grade lease from
the slot broker, with the dataset replaced. A design tool for v2, not a formal grading.

  --data DIR            a private-format set (manifest.json with 96 formal_* cases and 16 strata): formal mode
  --data DIR --public   a public-dev-format set (any number of case_* cases): the driver's public mode

Usage: PYTHONPATH=. grade_on.py --data DIR [--public] --out DIR NAME=SOURCE ...
       (prints per program: status, mean nMSE, failures, slowest case; summaries stay in OUT/NAME/)
"""
import argparse
import json
import shutil
import subprocess

from pathlib import Path

from arena.cli import context, placement_for
from arena.operator_tasks import GRADER_PYTHON, ROOT
from arena.tasks import TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--public', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('programs', nargs='+')
    args = parser.parse_args()
    task = TASKS['fluorescence-deconvolution']
    driver = ROOT / 'arena/operator_drivers/fluorescence.py'
    layout, broker, _ = context()
    args.out.mkdir(parents=True, exist_ok=True)
    with broker.acquire('grade', task.grade_memory, 'fluorescence-v2-design', timeout=4 * 3600,
                        isolation=task.grade_isolation) as lease:
        placement = placement_for(lease, layout)
        for item in args.programs:
            name, source = item.split('=', 1)
            out = args.out / name
            shutil.rmtree(out, ignore_errors=True)
            task.warm_image(placement, args.out / f'{name}-warmup.json')
            dataset = task.root() / 'private-data' if args.public else args.data.resolve()
            command = [str(GRADER_PYTHON), '-B', str(driver), str(task.root() / 'runtime'), str(dataset),
                       str(Path(source).resolve()), str(out)]
            if args.public:
                command += ['--public', str(args.data.resolve())]
            env = task.shim_environment(placement, args.out / f'{name}-docker.jsonl')
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=3 * 3600)
            (args.out / f'{name}-grader.log').write_text(done.stdout + done.stderr)
            summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
            rows = json.loads((out / 'records.json').read_text()) if (out / 'records.json').exists() else []
            print(json.dumps({'program': name, 'status': summary.get('status'), 'mean_nmse': summary.get('mean_nmse'),
                              'failures': summary.get('failure_cases'), 'cases': len(rows),
                              'max_wall_s': max((r.get('wall_s') or 0 for r in rows), default=None)}), flush=True)


if __name__ == '__main__':
    main()
