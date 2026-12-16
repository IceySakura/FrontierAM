"""Host-only public research harness. Run from the root, in one pinned grade lease.

Only two fixed, public pools are inputs. As in cubature-v4-r2/kit, opaque
oracle arguments stay in this process. A fresh solver sees JSONL, never files
from the pools. Trial protocols can return several estimates for one design.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
R3 = HERE.parent
TASK = R3.parents[1]
ROOT = TASK.parents[1]
V6 = TASK / "versions/v6"
WORK = V6 / "workspace"
RAW = ROOT / "var/raw/cubature-v6-r3"
PUBLIC = ROOT / "var/raw/experiment-variants/blackbox-cubature-v6"
POOLS = {"samples": PUBLIC / "samples/cases.json", "feedback": PUBLIC / "feedback/cases.json"}
COUNTS = {"samples": 8, "feedback": 32}
DIMS = (2, 3, 5, 8)
IMAGE = "frontieram-blackbox-cubature:amd64-v5-r1"
SOURCES = {"r2": TASK / "references/v4-r2/source",
           "mc": WORK / "examples/mc_submission", "r3": R3 / "source"}


def public_oracle():
    # Prefer the two vectorized operations from the kit. Older interfaces
    # expose a scalar query returning its scoring label alongside the value.
    path = V6 / "data/private/grader/oracle.py"
    spec = importlib.util.spec_from_file_location("cubature_public_query", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if hasattr(mod, "values") and hasattr(mod, "exact"):
        return mod.values, mod.exact
    from arena.operator_drivers.blackbox_cubature import load_oracle
    single = load_oracle(path)

    def values(case, x):
        return np.fromiter((single(case, p.tolist())[0] for p in x), dtype=float)

    def exact(case):
        return single(case, [0.] * case["dimension"])[1]
    return values, exact


def single_cpu():
    if not os.environ.get("LEASE_CPUSET"):
        raise RuntimeError("must run inside the pinned grade lease")
    allowed = os.sched_getaffinity(0)
    if len(allowed) > 1:
        os.sched_setaffinity(0, {min(allowed)})
    return str(min(allowed))


def read_pool(split):
    sys.path.insert(0, str(WORK / "tools"))
    from local_eval import sample_seed

    cases = json.loads(POOLS[split].read_bytes())["cases"]
    dims = collections.Counter(int(c["dimension"]) for c in cases)
    if dims != {d: COUNTS[split] for d in DIMS}:
        raise ValueError("Unexpected public split shape")
    for idx, case in enumerate(cases):
        d = int(case["dimension"])
        # Published local_eval for samples; kit/sweep.py init for feedback.
        seed = sample_seed(case["case_id"]) if split == "samples" else int(case["seed"])
        init = dict(type="init", dimension=d, budget=2048, seed=seed, bounds=[[0, 1]] * d)
        yield idx, init, case


def image_cmd(kind, host):
    source = SOURCES.get(kind, SOURCES["r3"])
    if host:
        return [sys.executable, str(HERE / "worker.py"), str(source), kind]
    cmd = ["docker", "run", "-i", "--rm", "--pull=never", "--network", "none",
           "--memory", "2g", "--cpus", "1", "--cpuset-cpus", single_cpu(),
           "--cgroup-parent", os.environ["LEASE_CGROUP"], "--read-only", "--tmpfs", "/tmp:size=64m",
           "-v", f"{source}:/solver:ro", "-v", f"{HERE / 'worker.py'}:/worker.py:ro"]
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
        cmd.extend(["-e", f"{name}=1"])
    return cmd + [IMAGE, "nice", "-n", "19", "python3", "/worker.py", "/solver", kind]


class Session:
    """Persistent empty launcher; workers use a new Python process per case."""

    def __init__(self, kind, host):
        self.cmd = image_cmd(kind, host)
        self.kind = kind
        self.proc = None

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.sel.close()
            self.proc.wait(timeout=35)
            self.proc = None

    def send(self, msg):
        self.proc.stdin.write((json.dumps(msg, allow_nan=False) + "\n").encode())
        self.proc.stdin.flush()

    def receive(self, deadline):
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0 or not self.sel.select(left):
                raise TimeoutError("30 s limit")
            chunk = os.read(self.proc.stdout.fileno(), 131072)
            if not chunk:
                raise RuntimeError("launcher exited")
            self.buf += chunk
        msg, self.buf = self.buf.split(b"\n", 1)
        return json.loads(msg)

    def start(self):
        self.buf = b""
        env = os.environ.copy()
        env.pop("R4_CONFIG", None)
        env.pop("PYTHONPATH", None)
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     bufsize=0, env=env)
        self.sel = selectors.DefaultSelector()
        self.sel.register(self.proc.stdout, selectors.EVENT_READ)
        if self.receive(time.monotonic() + 60).get("type") != "ready":
            raise RuntimeError("launcher unavailable")

    def run(self, init, cache, fun, trial):
        if self.proc is None:
            self.start()
        used = misses = largest = 0
        d = init["dimension"]
        begin = time.monotonic()
        try:
            self.send({"trial": trial})
            self.send(init)
            while True:
                msg = self.receive(begin + 30.0)
                if msg["type"] == "result":
                    estimates = {self.kind: float(msg["estimate"])}
                    if trial:
                        estimates = {k: float(v) for k, v in msg["estimates"].items()}
                    if not estimates or not all(math.isfinite(v) for v in estimates.values()):
                        raise ValueError("nonfinite")
                    break
                if msg["type"] != "query":
                    raise ValueError("invalid solver action")
                x = np.asarray(msg["points"], dtype="<f8")
                if (x.ndim != 2 or x.shape[1] != d or not 1 <= len(x) <= 512 or
                        used + len(x) > 2048 or not np.all((x >= 0) & (x <= 1))):
                    raise ValueError("invalid points or budget")
                used += len(x)
                largest = max(largest, len(x))
                key = hashlib.sha256(x.tobytes()).hexdigest()
                fpath = cache / f"{key}.npy"
                if fpath.is_file():
                    y = np.load(fpath, allow_pickle=False)
                else:
                    y = np.asarray(fun(x), dtype=float)
                    if y.shape != (len(x),) or not np.isfinite(y).all():
                        raise RuntimeError("oracle response invalid")
                    misses += len(x)
                    # Ignore partial files after an interruption.
                    cache.mkdir(exist_ok=True, parents=True)
                    tmp = cache / f"{key}.tmp.npy"
                    np.save(tmp, y, allow_pickle=False)
                    tmp.replace(fpath)
                self.send({"type": "values", "values": y.tolist()})
            seconds = time.monotonic() - begin
            return dict(used=used, misses=misses, batch=largest, seconds=seconds,
                        ok=seconds <= 24.0, failure=None if seconds <= 24 else "wall24",
                        diagnostics=msg.get("diagnostics", {}) if trial else {}), estimates
        except (TimeoutError, ValueError, KeyError, TypeError, BrokenPipeError) as exc:
            elapsed = time.monotonic() - begin
            self.close()
            return dict(used=used, misses=misses, batch=largest, seconds=elapsed,
                        ok=False, failure=type(exc).__name__), {}


def error(est, exact):
    return min(0., max(-15., math.log10(max(1.e-300, abs(est - exact) / abs(exact)))))


def measure(args, kind, split, values, exact):
    trial = args.trial if kind == "trial" else ""
    name = trial or kind
    target = RAW / f"{split}-{name}.jsonl"
    rows = {}
    if target.is_file():
        for line in target.read_text().splitlines():
            row = json.loads(line)
            rows[row["slot"]] = row
    session = Session(kind, args.host)
    try:
        with target.open("a") as out:
            for slot, init, opaque in read_pool(split):
                if slot in rows or init["dimension"] not in args.dims:
                    continue
                if args.smoke and rows:
                    break
                rec, predictions = session.run(init, RAW / "cache" / split / str(slot),
                                               lambda x: values(opaque, x), trial)
                truth = float(exact(opaque))
                es = {k: error(est, truth) for k, est in predictions.items()}
                rec.update(slot=slot, d=init["dimension"], e=es)
                print(json.dumps(rec, allow_nan=False), file=out, flush=True)
                rows[slot] = rec
                if not rec["ok"] or len(rows) % 8 == 0:
                    print(f"{split} {name}: n={len(rows)}, failures="
                          f"{sum(not r['ok'] for r in rows.values())},"
                          f" max_s={max(r['seconds'] for r in rows.values()):.2f},"
                          f" elapsed_s={sum(r['seconds'] for r in rows.values()):.1f}", flush=True)
                if not rec["ok"] and len(rows) < 2:
                    break
    finally:
        session.close()
    print(f"{name} {split} stored {len(rows)} records", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kinds", nargs="+", choices=["mc", "r2", "r3", "trial"])
    ap.add_argument("--splits", nargs="+", choices=list(POOLS), default=list(POOLS))
    ap.add_argument("--dims", nargs="+", type=int, choices=DIMS, default=DIMS)
    ap.add_argument("--host", action="store_true", help="Use the pinned host Python instead of task image")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trial", default="")
    args = ap.parse_args()
    if "trial" in args.kinds and (args.splits != ["samples"] or not args.trial.isalnum()):
        ap.error("trial names must be alphanumeric and --splits samples is mandatory")
    single_cpu()
    RAW.mkdir(exist_ok=True, parents=True)
    values, exact = public_oracle()
    for split in args.splits:
        for kind in args.kinds:
            measure(args, kind, split, values, exact)


if __name__ == "__main__":
    main()
