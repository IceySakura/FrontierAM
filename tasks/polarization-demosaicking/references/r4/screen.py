"""Whitelisted, CPU-only development and timing; never an official evaluation."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "versions/v3/data"
WORK = HERE.parents[3] / "var/raw/polar-v3-r4"
SOURCES = {
    "weak": HERE.parent / "r2/references/bilinear",
    "r3": HERE.parent / "r3/source",
    "r4": HERE / "source",
}


def feedback_names():
    """Read only the designated feedback partition, never publish its identifiers."""
    with (DATA / "private/feedback-split.json").open() as stream:
        for line in stream:
            if line.strip() != '"feedback": [':
                continue
            names = tuple(json.loads(next(stream).strip().rstrip(",")) for _ in range(16))
            if (len(set(names)) != 16 or next(stream).strip().rstrip(",") != "]"
                    or any(not s.startswith("qiu/" if i < 4 else "wen/") for i, s in enumerate(names))):
                raise ValueError("feedback partition changed")
            return names
    raise ValueError("missing feedback partition")


FEEDBACK = feedback_names()
HOLDOUT = FEEDBACK[3::4]
DEV = tuple(s for s in FEEDBACK if s not in HOLDOUT)
WEN5 = ("43", "55", "72", "91", "99")


def paths():
    if tuple((DATA / "samples/wen5/scenes.txt").read_text().split()) != WEN5:
        raise ValueError("Wen5 whitelist changed")
    roots = {"qiu": DATA / "private/qiu32", "wen": DATA / "private/wen100"}
    out = {}
    for s in FEEDBACK:
        dataset, name = s.split("/")
        out[s] = roots[dataset] / name
    for name in WEN5:
        out["sample/" + name] = DATA / "samples/wen5" / name
    return out


def load(source):
    spec = importlib.util.spec_from_file_location(source, SOURCES[source] / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reconstruct


def check(pred, raw):
    if not (isinstance(pred, np.ndarray) and pred.shape == (4, *raw.shape)
            and pred.dtype in (np.float32, np.float64) and np.isfinite(pred).all()):
        raise ValueError("invalid prediction")


def check_samples(pred, raw):
    for c, (i, j) in enumerate(((1, 1), (0, 1), (0, 0), (1, 0))):
        if not np.array_equal(pred[c, i::2, j::2], raw[i::2, j::2]):
            raise ValueError("observed samples changed")


def smoke():
    from trials import predict
    selected = json.loads((HERE / "FROZEN.json").read_text())["config"]
    print("r4 SHA-256", hashlib.sha256((SOURCES["r4"] / "solution.py").read_bytes()).hexdigest())
    run = load("r4")
    for tile in ([[0, 0], [0, 0]], [[255, 255], [255, 255]], [[40, 36], [24, 20]]):
        raw = np.tile(np.array(tile, dtype=np.uint8), (104, 64))
        pred = run(raw)
        check(pred, raw)
        check_samples(pred, raw)
        z = np.array([tile[1][1], tile[0][1], tile[0][0], tile[1][0]])
        if np.max(np.abs(pred-z[:, None, None])) > .001:
            raise ValueError("constant Stokes field failed")
    sample = paths()[DEV[0]]
    test = np.random.default_rng(1).integers(0, 256, (256, 256), dtype=np.uint8)
    for raw in (test, inputs(sample)[0]):
        pred = run(raw)
        check(pred, raw)
        check_samples(pred, raw)
        delta = np.abs(pred - predict(raw, tile=raw.shape[0], **selected))
        print("maximum implementation difference", float(delta.max()), flush=True)
        if delta.max() > .002:
            raise ValueError("tile or configuration mismatch")
    print("synthetic checks passed", flush=True)


def rmse(pred, truth):
    err = np.subtract(pred, truth, dtype=np.float64)
    np.square(err, out=err)
    return float(np.sqrt(err.mean((1, 2))).mean())


def inputs(path):
    raw = np.load(path / "raw.npy", allow_pickle=False, mmap_mode="r")
    truth = np.load(path / "reference.npy", allow_pickle=False, mmap_mode="r")
    if raw.shape != (1024, 1024) or raw.dtype != np.uint8 or truth.shape != (4, *raw.shape):
        raise ValueError("unexpected scene layout")
    return raw, truth


def diagnose():
    """Dev only: estimate how closely the physical Stokes model fits the measurements."""
    weak, leic = load("weak"), load("r3")
    errors = [[], []]
    scene_paths = paths()
    for s in DEV:
        raw, truth = inputs(scene_paths[s])
        vals = []
        for j, run in enumerate((weak, leic)):
            start = time.monotonic()
            pred = run(raw)
            elapsed = time.monotonic() - start
            check(pred, raw)
            value = rmse(pred, truth)
            vals.append((round(value, 5), round(elapsed, 4)))
            errors[j].append(value)
            del pred
        a, b, c, d = truth.astype(np.float32)
        stats = [float(np.sqrt(np.mean(v * v))) for v in (a-c, b-d, a+c-b-d)]
        print(s, vals, "RMS Stokes S1/S2/closure", np.round(stats, 3), flush=True)
    print("dev E weak/r3", [statistics.mean(row) for row in errors], flush=True)


# Same validation and I/O as the human v3 Python adapter, without process management.
CHILD = """\
import json, os, resource, select, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
from solution import reconstruct
raw = np.load(sys.argv[2], mmap_mode="r", allow_pickle=False)
p = reconstruct(raw)
if not (isinstance(p, np.ndarray) and p.shape == (4,*raw.shape)
        and p.dtype.kind == "f" and p.dtype.itemsize in (4,8) and np.isfinite(p).all()):
    raise ValueError("invalid prediction")
with open(sys.argv[3], "wb") as out:
    np.save(out, p, allow_pickle=False)
"""


def paired(repeats, dev_only):
    scene_paths = paths()
    dest = WORK / ("dev-cold.jsonl" if dev_only else "validation.jsonl")
    prediction = WORK / "pred.npy"
    with dest.open("w") as log:
        for rep in range(repeats):
            for s in DEV if dev_only else scene_paths:
                path = scene_paths[s]
                for source in ("r4",) if dev_only or rep else SOURCES:
                    cmd = [sys.executable, "-I", "-B", "-c", CHILD, str(SOURCES[source]),
                           str(path / "raw.npy"), str(prediction)]
                    start = time.monotonic()
                    subprocess.run(cmd, cwd=SOURCES[source], check=True)
                    wall = time.monotonic() - start
                    raw, truth = inputs(path)
                    pred = np.load(prediction, allow_pickle=False)
                    check(pred, raw)
                    if source == "r4":
                        check_samples(pred, raw)
                    result = dict(scene=s, method=source, rep=rep+1, E=rmse(pred, truth), wall_s=wall)
                    print(json.dumps(result), file=log, flush=True)
                    print(s, source, rep+1, round(result["E"], 6), round(wall, 4), flush=True)
    prediction.unlink(missing_ok=True)
    if not dev_only:
        summarize(dest)


def summarize(dest):
    rows = [json.loads(line) for line in dest.read_text().splitlines()]
    scores = {}
    for r in rows:
        key = (r["scene"], r["method"])
        if scores.setdefault(key, r["E"]) != r["E"]:
            raise ValueError("non-deterministic prediction errors")
    for group, labels in [("dev", DEV), ("holdout", HOLDOUT), ("feedback", FEEDBACK),
                          ("Qiu", FEEDBACK[:4]), ("Wen", FEEDBACK[4:]),
                          ("Wen5", ["sample/" + i for i in WEN5])]:
        u, w, e = [statistics.mean(scores[s, method] for s in labels) for method in SOURCES]
        diffs = [scores[s, "r3"] - scores[s, "r4"] for s in labels]
        loo = [(sum(diffs)-v) / (len(diffs)-1) for v in diffs]
        score = 0 if e >= u else 50*(u-e)/(u-w) if e >= w else 100-50*e/w
        print(group, dict(U=u, W=w, E=e, score=score if group == "feedback" else None,
                          gain=w-e, relative_gain=(w-e)/w, improved=sum(v > 0 for v in diffs),
                          min_gain=min(diffs), max_gain=max(diffs), loo_gain=(min(loo), max(loo))))
    for method in SOURCES:
        times = [r["wall_s"] for r in rows if r["method"] == method]
        print(method, len(times), "p50/p95/max", np.percentile(times, [50, 95, 100]),
              ">0.8", sum(t > .8 for t in times), ">1", sum(t > 1 for t in times))


def setup():
    if len(os.sched_getaffinity(0)) != 1 or not os.environ.get("LEASE_CPUSET") or os.nice(0) != 19:
        raise RuntimeError("run under nice 19 and a pinned shared grade lease")
    if any(k.startswith("PL_") for k in os.environ):
        raise RuntimeError("remove r3 overrides")
    WORK.mkdir(parents=True, exist_ok=True)
    print("Python", sys.version.split()[0], "NumPy", np.__version__, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("diagnose", "dev-cold", "validate", "summarize"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    setup()
    if args.phase == "diagnose":
        diagnose()
    elif args.phase == "summarize":
        summarize(WORK / "validation.jsonl")
    else:
        smoke()
        paired(args.repeats, args.phase == "dev-cold")
