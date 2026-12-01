"""R = max(0, ln(MSE / bound)) of a solution on the public samples (samples.json), as the grader computes it.

Usage: python check.py path/to/solution.py
"""
import importlib.util
import json
import math
import sys
import time

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generator import make_scene, mse  # noqa: E402


def main() -> None:
    path = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('solution', path)
    solution = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solution)
    values = []
    for sample in json.loads((HERE / 'samples.json').read_text()):
        scene = make_scene(int(sample['seed']))
        start = time.process_time()
        out = np.asarray(solution.reconstruct(scene['mosaic'].copy(), scene['sigma_n']), dtype=np.float64)
        cpu = time.process_time() - start
        if out.shape != scene['truth'].shape or not np.all(np.isfinite(out)):
            raise SystemExit(f'{sample["id"]}: output shape {out.shape} or non-finite values')
        error = mse(out, scene['truth'])
        values.append(max(0.0, math.log(error / sample['bound_mse'])))
        print(json.dumps({'id': sample['id'], 'materials': sample['materials'], 'mse': round(error, 5),
                          'bound_mse': round(sample['bound_mse'], 5), 'R': round(values[-1], 4), 'cpu_s': round(cpu, 2)}))
    print(json.dumps({'mean_R': sum(values) / len(values), 'scenes': len(values)}))


if __name__ == '__main__':
    main()
