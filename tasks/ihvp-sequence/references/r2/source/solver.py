"""r2: the r1 algorithm library with a fixed amount of work per step (references/r2/SELECTION.md).

Each step runs at most `step_iterations` preconditioned CG iterations (fewer on convergence to the target residual);
the sequence deadline is only a guard, so the result does not depend on the machine's speed."""
import json
from pathlib import Path

from _algorithms import make_solver as _make

CONFIG = {'method': 'lbfgs_pcg', 'memory': 12, 'step_iterations': 100}
_override = Path(__file__).with_name('config.json')
if _override.exists():
    CONFIG = {**CONFIG, **json.loads(_override.read_text())}


class Solver:
    def __init__(self, d, seed, options):
        config = dict(CONFIG)
        method = config.pop('method')
        self.inner = _make(method, d, seed, {**config, **options})

    def solve(self, hvp, b, context):
        return self.inner.solve(hvp, b, dict(context, deadline=context['sequence_deadline']))


def make_solver(d, seed, options):
    return Solver(d, seed, options)
