"""Run blackbox-cubature programs on generated v4 cases with the formal interactive driver
(arena/operator_drivers/blackbox_cubature.py) and the v4 oracle, on one grade lease from the slot broker (the v2
task's image and sandbox); then, with --score, the paired gain G against a reference program and the 0-100 score
with a Monte Carlo program as 0. A design tool for v4, not a formal grading.

Usage: PYTHONPATH=. grade_on.py run --cases CASES.json --out DIR NAME=SOURCE ...
       PYTHONPATH=. grade_on.py score --out DIR --reference portfolio --mc mc [--split feedback|private]
"""
import argparse
import importlib.util
import json
import subprocess
import sys

from pathlib import Path

from arena.cli import context, placement_for
from arena.operator_tasks import GRADER_PYTHON, ROOT
from arena.tasks import TASKS

ORACLE = ROOT / 'tasks/blackbox-cubature/versions/v4/data/private/grader/oracle.py'
DRIVER = ROOT / 'arena/operator_drivers/blackbox_cubature.py'


def run(args):
    task = TASKS['blackbox-cubature-v2']
    layout, broker, _ = context()
    args.out.mkdir(parents=True, exist_ok=True)
    with broker.acquire('grade', task.grade_memory, 'cubature-v4-design', timeout=4 * 3600,
                        isolation=task.grade_isolation) as lease:
        placement = placement_for(lease, layout)
        for item in args.programs:
            name, source = item.split('=', 1)
            out = args.out / name
            done = subprocess.run([str(GRADER_PYTHON), '-B', str(DRIVER), str(ORACLE), str(args.cases.resolve()),
                                   str(Path(source).resolve()), str(out), '--image', task.lock()['image']['id'],
                                   '--cpuset', placement.cpuset, '--cgroup-parent', placement.cgroup_parent],
                                  env={**__import__('os').environ, 'DOCKER_HOST': placement.docker_host},
                                  capture_output=True, text=True, timeout=6 * 3600)
            (args.out / f'{name}-driver.log').write_text(done.stdout + done.stderr)
            summary = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
            print(json.dumps({'program': name, 'status': summary.get('status'), 'cases': summary.get('cases'),
                              'failures': summary.get('failures'), 'max_wall_s': summary.get('max_wall_s'),
                              'reason': summary.get('reason')}), flush=True)


def score(args):
    spec = importlib.util.spec_from_file_location('cubature_driver', DRIVER)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    rows = {}
    for path in sorted(args.out.glob('*/summary.json')):
        summary = json.loads(path.read_text())
        rows[path.parent.name] = [r for r in summary.get('rows', [])
                                  if not args.split or r['id'].startswith(args.split + '/')]
    reference, mc = rows[args.reference], driver.gain(rows[args.mc], rows[args.reference], guard=())
    for name, rs in rows.items():
        if not rs:
            continue
        failed = sum(not r['ok'] for r in rs)
        g = driver.gain(rs, reference, guard=())
        dims = {}
        for r in rs:
            dims.setdefault(r['dimension'], []).append(driver.clipped_error(r))
        print(f"{name:16s} cases {len(rs):3d} failed {failed:2d}  G {g['gain']:+.3f}  score {driver.score_100(g, mc):5.1f}"
              f"  mean e by d " + ' '.join(f'{d}:{sum(v) / len(v):6.2f}' for d, v in sorted(dims.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--cases', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('programs', nargs='+')
    s = sub.add_parser('score')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--reference', default='portfolio')
    s.add_argument('--mc', default='mc')
    s.add_argument('--split')
    args = parser.parse_args()
    (run if args.command == 'run' else score)(args)


if __name__ == '__main__':
    main()
