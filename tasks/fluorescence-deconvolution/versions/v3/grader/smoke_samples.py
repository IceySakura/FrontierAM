"""Time both frozen references on all released examples, on one grade lease.

From the repository root with PYTHONPATH=. and FRONTIERAM_RUNTIME set, run
this file directly with .venv-ops/bin/python. No baseline is activated.
"""
import json
import statistics
import tempfile
from pathlib import Path

from arena.cli import context, placement_for
from arena.operator_drivers.fluorescence_v3 import BATCH, VERSION, FluorescenceDeconvolutionV3


def main():
    layout, broker, _ = context()
    with broker.acquire('grade', FluorescenceDeconvolutionV3.grade_memory, 'deconv v3 final') as lease:
        placement = placement_for(lease, layout)
        task = FluorescenceDeconvolutionV3(json.loads((VERSION / 'task.json').read_text()))
        report = {'split': 'samples', 'calibration': False, 'slot': placement.slot}
        with tempfile.TemporaryDirectory(dir=BATCH) as tmp:
            for which in ('weak', 'strong'):
                out = Path(tmp) / which
                result = task._run_split('samples', task.reference_dir(which), out, placement)
                if result['status'] != 'ok':
                    raise RuntimeError(f'{which}: {result["reason"]}')
                rows = json.loads((out / 'records.json').read_text())
                times = [r['wall_s'] for r in rows]
                result.update(mean_wall_s=statistics.mean(times), over_1s=sum(t > 1. for t in times))
                print(json.dumps({which: result}), flush=True)
                report[which] = {**result, 'times_s': times}
        (BATCH / 'sample-smoke.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
