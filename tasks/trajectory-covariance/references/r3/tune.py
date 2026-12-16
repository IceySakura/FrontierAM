"""Public-only blocked selection and single-core fresh-process audit for r3.

Run inside scripts/ops/with_lease.py --kind grade --pin; see README.md.
No source changes outside r3. Only the two selected tuples are exported to
the submission. Raw measurements are written to var/raw/traj-v2-r3/.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from poisson.estimator import Projection


HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
PUBLIC = TASK / "versions/v2/data/public"
OUTPUT = TASK.parents[1] / "var/raw/traj-v2-r3" / str(time.time_ns())
PROGRAM = HERE / "poisson"
GIB2 = 2 * 1024**3
START = time.monotonic()
GRID = {
    "smooth": list(itertools.product(
        ("linear", "adjusted", "half", "full", "spectrum", "trace"),
        ("none", "global", "local", "hybrid"), (0, 0.5, 1, 2))),
    "recurrent": [(w, b, eta) for w in (1, 0.75, 0.5, 0) for b in (0, 4, 16, 64)
                  if w or not b for eta in (0, 0.5, 1)],
}


def cpu_seconds():
    return sum(usage.ru_utime + usage.ru_stime for usage in
               (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)))


def check_budget():
    if max(cpu_seconds(), time.monotonic() - START) > 1185:
        raise SystemExit("Stopped at the pre-specified lease budget; see completed phase logs.")


def configure():
    if not os.environ.get("LEASE_CPUSET"):
        raise SystemExit("Use the slot broker with --pin.")
    allowed = set()
    for interval in os.environ["LEASE_CPUSET"].split(","):
        bounds = interval.split("-")
        allowed.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    cpu = min(allowed & os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(key) != "1":
            raise SystemExit(f"Expected {key}=1 on entry")
    resource.setrlimit(resource.RLIMIT_AS, (GIB2, GIB2))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    os.environ.update(PATH=str(Path(sys.executable).parent) + ":" + os.environ["PATH"],
                      SEED="1", TMPDIR=str(OUTPUT), PYTHONDONTWRITEBYTECODE="1")
    (PROGRAM / "run.sh").chmod(0o755)
    print("Artifacts:", OUTPUT, flush=True)


def write_json(name, obj):
    (OUTPUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def groups(cases):
    """Group complete prefixes, assigning the same fold to each parent."""
    assert len(cases) == 150
    grouped, fold = [], []
    models = sorted({row["model"] for row in cases})
    assert len(models) == 6
    for model in models:
        parents = sorted({row["parent"] for row in cases if row["model"] == model})
        assert len(parents) == 5
        for j, parent in enumerate(parents):
            indices = [i for i, row in enumerate(cases) if row["parent"] == parent]
            assert len(indices) == len({cases[i]["length"] for i in indices}) == 5
            grouped.append(sorted(indices, key=lambda i: cases[i]["length"]))
            fold.append(j)
    groups = np.array(grouped)
    assert np.array_equal(np.sort(groups.ravel()), np.arange(150))
    return groups, np.array(fold), models


def error(h, whitener):
    d = len(whitener)
    if (h.shape != (d, d) or h.dtype != np.dtype("<f8") or
            not h.flags.c_contiguous or not np.isfinite(h).all()):
        raise ValueError("invalid matrix")
    tolerance = 1e-10 * max(1, np.linalg.norm(h))
    if np.linalg.norm(h - h.T) > tolerance:
        raise ValueError("not symmetric")
    h = 0.5 * (h + h.T)
    vals, u = np.linalg.eigh(h)
    if vals[0] < -tolerance:
        raise ValueError("not PSD")
    if vals[0] < 0.0:
        h = (u * np.maximum(0, vals)) @ u.T
    # Cholesky whitening and symmetric whitening differ by an orthogonal map.
    return float(np.linalg.norm(whitener @ h @ whitener.T - np.eye(d)))


def evaluate_grid(cases, whiteners):
    losses = {key: np.zeros((len(cases), len(arms))) for key, arms in GRID.items()}
    details = []
    for i, row in enumerate(cases):
        check_budget()
        x = np.load(PUBLIC / row["input"], allow_pickle=False)
        fit = Projection(x)
        key = fit.regime
        for j, arm in enumerate(GRID[key]):
            try:
                losses[key][i, j] = error(fit.predict(arm), whiteners[i])
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                losses[key][i, j] = np.inf
        details.append({"regime": key, "states": len(fit.indicators[0]) if fit.indicators else None})
    np.savez(OUTPUT / "grid.npz", **losses)
    write_json("grid.json", {"arms": GRID, "features": details})
    return losses


def choose(values):
    """Rows are parent contributions; never use individual-prefix SEs."""
    allowed = np.flatnonzero(np.isfinite(values).all(axis=0))
    good = values[:, allowed]
    best = np.argmin(good.mean(axis=0))
    diff = good - good[:, [best]]
    se = diff.std(axis=0, ddof=1) / np.sqrt(len(diff))
    return int(allowed[np.flatnonzero(diff.mean(axis=0) <= 0.25 * se)[0]])


def select(losses, parent, fold):
    parent_loss = {key: value[parent].mean(axis=1) for key, value in losses.items()}

    def train(idx):
        chosen = {key: choose(value[idx]) for key, value in parent_loss.items()}
        params = {key: GRID[key][j] for key, j in chosen.items()}
        errors = sum(losses[key][:, j] for key, j in chosen.items())
        return params, errors

    held_out = np.empty(parent.size)
    folds = []
    for j in range(5):
        test = parent[fold == j].ravel()
        params, errors = train(fold != j)
        held_out[test] = errors[test]
        folds.append({"fold": j, "test_indices": test.tolist(), "settings": params,
                      "L": float(held_out[test].mean())})
    frozen, refit = train(slice(None))
    baseline = losses["smooth"][:, 0] + losses["recurrent"][:, GRID["recurrent"].index((0, 0, 0))]
    print(f"Selection: L={refit.mean():.9f} OOF={held_out.mean():.9f} "
          f"linear={baseline.mean():.9f} settings={frozen}", flush=True)
    write_json("selection.json", {"groups": parent.tolist(), "folds": folds, "settings": frozen,
                                  "OOF": held_out.tolist(), "refit": refit.tolist(),
                                  "linear": baseline.tolist()})
    (PROGRAM / "parameters.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return {"linear": baseline, "OOF": held_out, "refit": refit}, frozen


def _alarm():
    signal.alarm(5)


def cold(name, entry, cases, whiteners):
    """Wall clock through exit, including shell, Python, NPY read and write."""
    command = [str(entry)] if entry.suffix == ".sh" else [sys.executable, "-B", str(entry)]
    if entry.suffix == ".sh" and not os.access(entry, os.X_OK):
        command.insert(0, "/bin/sh")
    measurements = []
    for i, row in enumerate(cases):
        check_budget()
        output = OUTPUT / f"{name}-{i}.npy"
        with (OUTPUT / "stderr.log").open("ab") as log:
            start = time.perf_counter()
            child = subprocess.Popen(command + [str(PUBLIC / row["input"]), str(output)],
                                     cwd=entry.parent, preexec_fn=_alarm,
                                     stdout=subprocess.DEVNULL, stderr=log)
            _, status, usage = os.wait4(child.pid, 0)
            elapsed = time.perf_counter() - start
            child.returncode = os.waitstatus_to_exitcode(status)
        failure, digest = None, None
        try:
            if elapsed > 5 or child.returncode:
                raise ValueError(f"status={child.returncode} wall={elapsed:.3f}")
            h = np.load(output, allow_pickle=False)
            loss = error(h, whiteners[i])
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
        except (OSError, ValueError, EOFError, np.linalg.LinAlgError) as exc:
            loss = float(np.sqrt(row["d"]))
            failure = str(exc)
        measurements.append(dict(error=loss, seconds=elapsed, rss_kib=usage.ru_maxrss,
                                 failure=failure, sha256=digest))
    write_json(name + ".json", measurements)
    values = np.array([r["error"] for r in measurements])
    wall = np.array([r["seconds"] for r in measurements])
    summary = {"L": float(values.mean()), "valid": sum(r["failure"] is None for r in measurements),
               "max_rss_kib": max(r["rss_kib"] for r in measurements),
               "mean_s": float(wall.mean()), "p95_s": float(np.quantile(wall, 0.95)),
               "max_s": float(wall.max())}
    print(name, summary, flush=True)
    return values, summary, [r["sha256"] for r in measurements]


def r_available():
    if not shutil.which("Rscript"):
        return False
    test = ["Rscript", "--vanilla", "-e", 'stopifnot(packageVersion("mcmcse") == "1.5.0")']
    return subprocess.run(test, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          preexec_fn=_alarm).returncode == 0


def score(loss, u, w):
    if loss >= u:
        return 0.0
    if loss >= w:
        return 50 * (u - loss) / (u - w)
    return 100 - 50 * loss / w


def main():
    configure()
    cases = json.loads((PUBLIC / "manifest.json").read_text())["cases"]
    parent, fold, models = groups(cases)
    whiteners = [np.linalg.inv(np.linalg.cholesky(np.load(PUBLIC / c["reference"], allow_pickle=False)))
                 for c in cases]
    losses = evaluate_grid(cases, whiteners)
    errors, settings = select(losses, parent, fold)
    weak = "obm" if r_available() else "obm_check"
    if weak != "obm":
        print("Original R/mcmcse 1.5-0 unavailable. U below is a separate numerical reproduction.",
              flush=True)
    entries = {
        "r2": HERE.parent / "r2/var/run.sh",
        weak: HERE.parent / "r1/obm/run.sh" if weak == "obm" else HERE / "obm_check.py",
        **{f"r3-{j}": PROGRAM / "run.sh" for j in range(1, 4)},
        "var1": HERE.parent / "r1/var1/run.sh",
    }
    times, digests = {}, {}
    for name, entry in entries.items():
        errors[name], times[name], digests[name] = cold(name, entry, cases, whiteners)
    u, w = times[weak]["L"], times["r2"]["L"]
    valid_anchors = u > w > 0 and times[weak]["valid"] == times["r2"]["valid"] == len(cases)
    report = {"machine": platform.machine(), "numpy": np.__version__, "python": platform.python_version(),
              "settings": settings, "timing": times, "weak_entry": weak, "methods": {},
              "deterministic": digests["r3-1"] == digests["r3-2"] == digests["r3-3"],
              "refit_max_error_diff": float(np.max(np.abs(errors["refit"] - errors["r3-1"])))}
    for name, values in errors.items():
        by_parent = values[parent].mean(axis=1)
        paired = by_parent - errors["r2"][parent].mean(axis=1)
        loss = float(by_parent.mean())
        report["methods"][name] = {
            "L": loss, "score" if weak == "obm" else "proxy_score": score(loss, u, w) if valid_anchors else None,
            "delta_r2": float(paired.mean()), "delta_se": float(paired.std(ddof=1) / np.sqrt(len(parent))),
            "parents_better": int((paired < 0).sum()),
            "strata": dict(zip(models, by_parent.reshape(6, 5).mean(axis=1).tolist())),
        }
    report["cpu_s"] = cpu_seconds()
    report["elapsed_s"] = time.monotonic() - START
    write_json("summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
