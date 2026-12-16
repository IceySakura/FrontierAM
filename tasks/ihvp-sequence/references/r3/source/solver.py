"""r3: a recycling Krylov reference whose budget is counted in Hessian-vector products.

The configuration is frozen here once the public sweep of references/r3/SELECTION.md has chosen one; a config.json
beside this file overrides it while the sweep runs. Unlike r1 this does not divide the remaining wall clock among the
remaining steps, so the anchor does not move with the machine's speed (results/BASELINE_POLICY.md rule 2).
"""
import json

from pathlib import Path

from solvers import make_solver as _make

CONFIG = {'method': 'dcg', 'rank': 20, 'update': 'step', 'mean_hvps': 50}
_override = Path(__file__).with_name('config.json')
if _override.exists():
    CONFIG = {**CONFIG, **json.loads(_override.read_text())}


def make_solver(d, seed, options):
    # evaluate.py supplies rank=16 to *all* solvers, including a sweep job whose frozen rank differs.
    return _make(d, seed, {**(options or {}), **CONFIG})
