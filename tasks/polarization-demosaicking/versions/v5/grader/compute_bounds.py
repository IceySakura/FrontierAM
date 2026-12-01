"""Lower bounds of a list of scenes, computed inside the task image (the NumPy the grader regenerates scenes with).

IN is a JSON list of {"id", "seed"}; OUT receives the same list with bound_mse (grader/bound.py), truth_sha256, the
conjugate-gradient iterations and the scene's region count and noise level.

Usage: compute_bounds.py IN OUT
"""

import json
import sys
import time

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bound import posterior_mean  # noqa: E402
from generator import make_scene, mse  # noqa: E402
from grade import truth_hash  # noqa: E402


def main() -> None:
    scenes = json.loads(Path(sys.argv[1]).read_text())
    out = []
    for scene in scenes:
        start = time.process_time()
        drawn = make_scene(int(scene['seed']))
        estimate, iterations = posterior_mean(drawn)
        out.append({**scene, 'bound_mse': mse(estimate, drawn['truth']), 'truth_sha256': truth_hash(drawn['truth']),
                    'cg_iterations': iterations, 'regions': len(drawn['regions']), 'sigma_n': drawn['sigma_n'],
                    'cpu_s': round(time.process_time() - start, 2)})
        print(json.dumps(out[-1]), flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
