"""`bench baseline --replace` for a timing-sensitive task, graded only while no development lease is held (dev_idle),
as its formal candidates are (polarization's 1-second per-scene limit), or with nothing else running (--isolation quiet).
Usage: baseline-dev-idle.py --store STORE [--isolation dev_idle|quiet] TASK"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import arena.tasks  # noqa: E402,F401
from arena.cli import enqueue_reference, run_workers  # noqa: E402
from arena.runtime import load_runtime  # noqa: E402
from arena.store import Store  # noqa: E402
from arena.tasks import TASKS  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--store', type=Path, required=True)
parser.add_argument('--isolation', default='dev_idle', choices=('dev_idle', 'quiet'))
parser.add_argument('task')
args = parser.parse_args()
store, runtime, task = Store(args.store), load_runtime(), TASKS[args.task]
jobs = [enqueue_reference(store, runtime, task, kind='baseline', note='activate', isolation=args.isolation)]
run_workers(argparse.Namespace(store=args.store, drain=True, task=[task.name], workers=1), job_ids=jobs)
