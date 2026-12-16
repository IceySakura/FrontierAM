"""Time both frozen references on all released examples. Does not activate anchors.

By default acquire one grade lease. For a host-only diagnostic use --dev
inside a pinned dev lease (not a replacement for the container calibration).
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from arena.cli import context, placement_for
from arena.operator_drivers.fluorescence_v3 import BATCH, DATA, VERSION, FluorescenceDeconvolutionV3


def host_reference(task, which, out):
    """Only the two trusted references, built in disposable copies, never a submission."""
    import grade
    import runner

    source = shutil.copytree(task.reference_dir(which), out / 'source')
    if (source / 'build.sh').is_file():
        subprocess.run(['./build.sh'], cwd=source, check=True, timeout=300)
    samples = DATA['samples']
    env = dict(os.environ, SEED='1', TIME_BUDGET_SECONDS=str(grade.CASE_LIMIT_S))
    errors, times = [], []
    for row in json.loads((samples / 'manifest.json').read_text())['cases']:
        pred = out / f'{row["case"]}.npy'
        command = [sys.executable, '-I', '-B', 'solution.py', samples / row['observed'], pred]
        start = time.monotonic()
        env['DECONV_DEADLINE_MONOTONIC'] = str(start + grade.CASE_LIMIT_S)
        subprocess.run(command, cwd=source, env=env, check=True)
        times.append(time.monotonic() - start)
        runner.validate_output(pred, tuple(row['shape']))
        errors.append(grade.nmse(pred, samples / row['truth'], tuple(row['shape'])))
    return {'cases': len(errors), 'max_wall_s': max(times), 'mean_nmse_uncapped': statistics.mean(errors),
            'raw_error': statistics.mean(min(e, 1.) for e in errors)}, times


def measure(task, placement=None):
    slot = placement.slot if placement else 'dev-' + os.environ['LEASE_CPUSET']
    report = {'split': 'samples', 'calibration': False, 'slot': slot, 'container': placement is not None}
    with tempfile.TemporaryDirectory(dir=BATCH) as tmp:
        for which in ('weak', 'strong'):
            out = Path(tmp) / which
            if placement:
                result = task._run_split('samples', task.reference_dir(which), out, placement)
                if result['status'] != 'ok':
                    raise RuntimeError(f'{which}: {result["reason"]}')
                rows = json.loads((out / 'records.json').read_text())
                times = [r['wall_s'] for r in rows]
            else:
                result, times = host_reference(task, which, out)
            result.update(mean_wall_s=statistics.mean(times), over_1s=sum(t > 1. for t in times),
                          over_1_25s=sum(t > 1.25 for t in times))
            print(json.dumps({'slot': slot, which: result}), flush=True)
            report[which] = {**result, 'times_s': times}
    name = 'sample-smoke.json' if placement else 'sample-smoke-dev.json'
    (BATCH / name).write_text(json.dumps(report, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    if args.dev:
        if not os.environ.get('LEASE_CPUSET') or len(os.sched_getaffinity(0)) != 1:
            parser.error('--dev requires with_lease.py --kind dev --pin')
        task = FluorescenceDeconvolutionV3(json.loads((VERSION / 'task.json').read_text()))
        sys.path.insert(0, str(task.root() / 'runtime'))
        measure(task)
    else:
        layout, broker, _ = context()
        with broker.acquire('grade', FluorescenceDeconvolutionV3.grade_memory, 'deconv v3 final', timeout=600) as lease:
            task = FluorescenceDeconvolutionV3(json.loads((VERSION / 'task.json').read_text()))
            measure(task, placement_for(lease, layout))


if __name__ == '__main__':
    main()
