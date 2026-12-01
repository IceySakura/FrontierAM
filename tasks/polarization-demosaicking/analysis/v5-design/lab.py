"""Difficulty calibration of a scene model, run inside the task image: per seed, the lower bound and the error of each
estimator, as R = ln(MSE / bound).

Estimators are directories with a solution.py defining reconstruct(mosaic, sigma_n), each imported in a fresh module;
a partial oracle defines reconstruct_oracle(scene) instead and is given the whole scene, hidden structure included.

Usage: lab.py GRADER_DIR OUT SEED [SEED ...] --solution NAME=DIR [--solution NAME=DIR ...]
GRADER_DIR holds bound.py and the generator.py of the scene model under test.
"""

import argparse
import importlib.util
import json
import math
import sys
import time

from pathlib import Path


def load(name: str, directory: str):
    sys.path.insert(0, directory)
    spec = importlib.util.spec_from_file_location(f'solution_{name}', Path(directory) / 'solution.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.remove(directory)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('grader')
    parser.add_argument('out')
    parser.add_argument('seeds', nargs='+', type=int)
    parser.add_argument('--solution', action='append', default=[])
    args = parser.parse_args()
    sys.path.insert(0, args.grader)
    from bound import posterior_mean
    from generator import make_scene, mse
    solutions = {name: load(name, path) for name, path in (s.split('=', 1) for s in args.solution)}
    rows = []
    for seed in args.seeds:
        scene = make_scene(seed)
        start = time.process_time()
        estimate, iterations = posterior_mean(scene)
        bound = mse(estimate, scene['truth'])
        row = {'seed': seed, 'materials': len(scene['regions']), 'sigma_n': round(scene['sigma_n'], 3),
               'bound_mse': bound, 'cg_iterations': iterations, 'bound_cpu_s': round(time.process_time() - start, 1)}
        for name, module in solutions.items():
            start = time.process_time()
            try:
                if hasattr(module, 'reconstruct_oracle'):
                    estimate = module.reconstruct_oracle(scene)
                else:
                    estimate = module.reconstruct(scene['mosaic'].copy(), float(scene['sigma_n']))
                value = mse(estimate, scene['truth'])
                row[name] = round(math.log(value / bound), 4)
            except Exception as error:  # noqa: BLE001
                row[name] = f'error: {type(error).__name__}: {str(error)[:120]}'
            row[f'{name}_cpu_s'] = round(time.process_time() - start, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
        Path(args.out).write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
