#!/usr/bin/env python3
"""Public-only preregistered r5 HSS sweep. Use --verify for frozen JSONL replay."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import scipy
from strong import solve

HERE = Path(__file__).resolve().parent
V5 = HERE.parents[1] / "versions/v5"
sys.path.insert(0, str(V5 / "generation"))
from hss_core import ERROR_CAP, HSSFactors, expand_hss, log10_excess, make_matrix

# Use r3's actual nested aggregation, not a numerically different flattened mean.
_mod = importlib.util.spec_from_file_location("r3_sweep", HERE.parent / "r3/sweep.py")
r3 = importlib.util.module_from_spec(_mod)
_mod.loader.exec_module(r3)
TARGETS = ("2", "10", "4k", "5k", "8k", "40", "80", "160")
RESULTS = HERE / "sweep_results_public.json"
_MATS = []


def public_specs():
    specs = []
    for split, count in (("samples", 12), ("public", 48)):
        rows = json.loads((V5 / "data" / split / "instances.json").read_text())["instances"]
        assert len(rows) == count and all(sp["split"] == split for sp in rows)
        specs.extend(rows)
    assert len({sp["id"] for sp in specs}) == 60
    return specs


def sha(A):
    return hashlib.sha256(np.ascontiguousarray(A, dtype="<f8")).hexdigest()


def init_worker(specs):
    global _MATS
    _MATS = []
    for sp in specs:
        A = make_matrix(sp)
        digest = sha(A)
        if digest != sp["matrix_sha256"]:
            raise RuntimeError(f"oracle infrastructure: public matrix SHA-256 mismatch on {sp['id']}; "
                               "use the documented generator runtime, do not score this as a failure")
        _MATS.append((sp, A, digest))


def wire_solver(folder, sp, query, command=None):
    """Run the actual frozen command on JSON lines (all baseline and replay cases)."""
    L, k, N = (sp[key] for key in ("L", "k", "N"))
    proc = subprocess.Popen(command or [str(folder / "run.sh")], cwd=folder, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    def alarm(*_):
        raise TimeoutError("JSON-lines process did not finish in 30 s")

    def send(msg):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    old = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, 30)
    try:
        send({key: sp[key] for key in ("id", "N", "k", "L", "budget")}
             | {"op": "init", "time_limit_s": 30})
        while True:
            msg = json.loads(proc.stdout.readline())
            op = msg["op"]
            if op == "result":
                break
            if op not in ("matvec", "rmatvec"):
                raise ValueError(f"unknown oracle operation: {op}")
            X = solve.decode(msg["data_b64"], (N, msg["cols"]))
            send(dict(op="values", data_b64=solve.encode(query(op, X))))
        factor = [solve.decode(msg["D0"], (2*k, 2*k))]
        for key in ("U", "V", "D"):
            if len(msg[key]) != L:
                raise ValueError("invalid level count")
            factor.append({i: solve.decode(x, (1 << i, 2*k, 2*k if key == "D" else k))
                           for i, x in enumerate(msg[key], 1)})
        if proc.wait() != 0:
            raise RuntimeError(f"solver exit {proc.returncode}")
        return factor
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()


def eval_cfg(cfg, external_command=None):
    mode, target, offset = cfg
    rows = []
    for sp, A, digest in _MATS:
        L, k, N, Q = (sp[key] for key in ("L", "k", "N", "budget"))
        plan = (solve.schedule(L, k, Q, target, "reduced" if mode == "replay" else mode)
                if mode in ("full", "reduced", "carried", "replay") else {})
        ceiling = plan["forward"] + plan["adjoint"] if mode == "full" else Q
        counts = {"matvec": 0, "rmatvec": 0}
        def query(op, X):
            if X.ndim != 2 or X.shape[0] != N or X.shape[1] <= 0 or not np.isfinite(X).all():
                raise ValueError("invalid probe")
            counts[op] += X.shape[1]
            if sum(counts.values()) > ceiling:
                raise ValueError("oracle ceiling exceeded")
            return np.ascontiguousarray((A.T if op == "rmatvec" else A) @ np.ascontiguousarray(X))

        t0 = time.perf_counter()
        fail = None
        err = factor_sha = None
        try:
            if external_command:
                raw = wire_solver(None, sp, query, command=external_command)
            elif mode in ("r1", "r2", "r3", "replay"):
                folder = HERE / "strong" if mode == "replay" else HERE.parent / mode / (
                    "weak" if mode == "r1" else "strong")
                raw = wire_solver(folder, sp, query)
            else:
                raw = solve.recover(N, L, k, Q, query, target, mode, offset)
            wall = time.perf_counter() - t0
            if plan and (counts["matvec"], counts["rmatvec"]) != (plan["forward"], plan["adjoint"]):
                raise ValueError("observed counts differ from the schedule")
            fac = HSSFactors(L, k, *raw)
            err = float(np.sum((A - expand_hss(fac)) ** 2))
            if not math.isfinite(err):
                raise ValueError("nonfinite squared error")
            error = log10_excess(err, sp["lb_frob2"], cap=ERROR_CAP)
            h = hashlib.sha256()
            for x in (fac.D0, *(a[i] for a in (fac.U, fac.V, fac.D) for i in range(1, L+1))):
                h.update(np.ascontiguousarray(x, dtype="<f8"))
            factor_sha = h.hexdigest()
        except Exception as exc:
            wall = time.perf_counter() - t0
            fail, error = f"{type(exc).__name__}: {exc}", ERROR_CAP
        rows.append(dict(id=sp["id"], family=sp["family"], regime=sp["regime"], split=sp["split"],
                         budget=Q, ceiling=ceiling, queried=sum(counts.values()), **counts,
                         plan=plan, wall_s=wall, ok=fail is None, failure=fail, log10_excess=error,
                         error_frob2=err, factor_sha256=factor_sha, matrix_sha256=digest))
    all_ = r3._aggregate(rows)
    return dict(id=f"{mode}_{target}" if target else mode, mode=mode, target=target, offset=offset,
                E_60=all_["raw"], tight=all_["tight"], moderate=all_["moderate"],
                E_sam12=r3._aggregate([r for r in rows if r["split"] == "samples"])["raw"],
                E_pub48=r3._aggregate([r for r in rows if r["split"] == "public"])["raw"],
                families=all_["families"], failures=sum(not r["ok"] for r in rows),
                max_case_s=max(r["wall_s"] for r in rows), sum_case_s=sum(r["wall_s"] for r in rows),
                rows=rows)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2, choices=(1, 2))
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--packet-container", metavar="NAME",
                    help="separate matched-budget Packet HSS comparator; read-only /solver mount only")
    ap.add_argument("--frozen-container", metavar="NAME",
                    help="additional task-image smoke/replay, mounted with the frozen artifact at /solver")
    args = ap.parse_args()
    specs = public_specs()
    if args.packet_container or args.frozen_container:
        init_worker(specs)
        name = args.packet_container or args.frozen_container
        cfg = ("packet", None, 0) if args.packet_container else ("replay", solve.FROZEN_TARGET, 0)
        run = eval_cfg(cfg, external_command=["docker", "exec", "-i", "-w", "/solver", name, "./run.sh"])
        save(HERE / ("packet_public.json" if args.packet_container else "task_image_public.json"), run)
        print(f"{cfg[0]} task-image: E={run['E_60']:.10f}, failures={run['failures']}, "
              f"max={run['max_case_s']:.3f}s")
        return
    if args.verify:
        report = json.loads(RESULTS.read_text())
        winner = next(r for r in report["results"] if r["id"] == report["winner"])
        if solve.FROZEN_TARGET != winner["target"]:
            raise ValueError("wrong frozen configuration")
        init_worker(specs)
        repeat = eval_cfg(("replay", solve.FROZEN_TARGET, 0))
        diffs = [(x["id"], key) for x, y in zip(winner["rows"], repeat["rows"], strict=True)
                 for key in ("id", "matrix_sha256", "ok", "matvec", "rmatvec", "factor_sha256",
                             "error_frob2", "log10_excess") if x[key] != y[key]]
        same = not diffs and repeat["E_60"].hex() == winner["E_60"].hex() and not repeat["failures"]
        save(HERE / "replay_public.json", dict(bit_exact=same, differences=diffs, result=repeat))
        print(f"JSONL replay: bit_exact={same}, E={repeat['E_60'].hex()}, max={repeat['max_case_s']:.3f}s")
        if not same:
            raise RuntimeError(f"replay differences: {diffs[:10]}")
        return

    grid = [(m, t, 0) for m in ("reduced", "full", "carried") for t in TARGETS]
    grid += [(m, None, 0) for m in ("r1", "r3", "r2")]
    output = dict(meta=dict(n_instances=len(specs), error_cap=ERROR_CAP,
                            python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                            prereg_sha256="548360f6a43a46bba9831621fb91b1e0140546bef677e1764ddd47ac7ea664a9",
                            workers=args.workers), results=[])
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(specs,)) as pool:
        for res in pool.map(eval_cfg, grid):
            output["results"].append(res)
            print(f"{res['id']:16s} E60={res['E_60']:.10f}, failures={res['failures']}, "
                  f"max={res['max_case_s']:.3f}s", flush=True)
        valid = [r for r in output["results"] if r["mode"] == "reduced" and not r["failures"]
                 and r["max_case_s"] <= 15.]
        if not valid:
            output.update(winner=None, stability=[])
            output["meta"]["wall_s"] = time.perf_counter() - start
            save(RESULTS, output)
            raise RuntimeError("no preregistered candidate qualified")
        emin = min(r["E_60"] for r in valid)
        winner = min((r for r in valid if r["E_60"]-emin < 1e-4), key=lambda r: TARGETS.index(r["target"]))
        output["winner"] = winner["id"]
        print("Selected", winner["id"], flush=True)
        seeds = [winner] + list(pool.map(eval_cfg, [("reduced", winner["target"], j) for j in (1, 2)]))
        output["stability"] = [{key: r[key] for key in ("offset", "E_60", "failures")} for r in seeds]
    output["meta"]["wall_s"] = time.perf_counter() - start
    output["meta"]["matrix_digest_mismatches"] = [sp["id"] for row, sp in zip(winner["rows"], specs)
                                                  if row["matrix_sha256"] != sp["matrix_sha256"]]
    save(RESULTS, output)


if __name__ == "__main__":
    main()
