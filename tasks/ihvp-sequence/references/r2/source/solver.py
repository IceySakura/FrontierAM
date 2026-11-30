"""r2: the r1 algorithm library with a fixed amount of work per sequence (references/r2/SELECTION.md, rule v2).

A sequence gets `mean_iterations` x steps preconditioned CG iterations in total; each step may use the remaining
iterations divided by the remaining steps (fewer on convergence to the target residual, the rest passing to later
steps) -- r1's equal share of the remaining time, counted in iterations. The sequence deadline is only a guard, so the
result does not depend on the machine's speed."""
import json
from pathlib import Path

from _algorithms import make_solver as _make

CONFIG = {'method': 'lbfgs_pcg', 'memory': 12, 'mean_iterations': 100}
_override = Path(__file__).with_name('config.json')
if _override.exists():
    CONFIG = {**CONFIG, **json.loads(_override.read_text())}


class Solver:
    def __init__(self, d, seed, options):
        config = dict(CONFIG)
        method, self.mean = config.pop('method'), int(config.pop('mean_iterations'))
        self.inner = _make(method, d, seed, {**config, **options})
        self.used = 0

    def solve(self, hvp, b, context):
        steps, step = int(context['steps']), int(context['step'])
        self.inner.options['step_iterations'] = max(1, (self.mean * steps - self.used) // max(1, steps - step))
        x, diag = self.inner.solve(hvp, b, dict(context, deadline=context['sequence_deadline']))
        self.used += int(diag.get('iterations') or 0)
        return x, diag


def make_solver(d, seed, options):
    return Solver(d, seed, options)
