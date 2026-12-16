"""Run one public selection experiment. Invoke only via the dev lease in README."""

import argparse
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from source import reference


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = HERE / "data"
V2 = HERE.parents[1] / "versions/v2/data"
V3 = ROOT / "var/raw/experiment-variants/continuum-estimation-v3"
V4 = ROOT / "var/raw/experiment-variants/continuum-estimation-v4-coupled"
PUBLIC = {"v2": [(V2 / "samples", 8), (V2 / "public", 128)],
          "v3": [(V3 / "samples", 24), (V3 / "feedback", 144)],
          "v4-coupled": [(V4 / "samples", 24), (V4 / "feedback", 144)]}


def public_inputs(version):
    for folder, count in PUBLIC[version]:
        paths = sorted(folder.glob("*/input.json"))
        assert len(paths) == count, (folder.name, len(paths), count)
        for path in paths:
            yield path, json.loads(path.with_name("truth.json").read_text())["truth"]


def load_control():
    if os.environ.get("R3_CONFIG"):
        raise ValueError("Please unset the r3 sweep override")
    spec = importlib.util.spec_from_file_location("original_r3", HERE.parent / "r3/source/reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.CONFIG == dict(family="gre", r="fine", s="smooth", ell="log16", select="ml", nugget=1e-8)
    return mod


def grid(incumbent=None):
    if incumbent is not None:
        additions = [dict(incumbent, tail=tail, odds=odds, eta=eta, beta=beta, action=action)
                     for tail, odds, eta, beta, action in itertools.product(
                         ("em", "shift", "both"), (1/32, 1/8, 1/2, 2),
                         reference.ETA, (incumbent["beta"], 1.0), ("median", "log"))]
        assert len(additions) == 144
        return [incumbent, *additions]
    mixtures = [[1, 0, 0, 0], [1, 1, 0, 0], [2, 1, 1, 0], [2, 1, 1, 1],
                [6, 1, 1, 1], [1, 2, 2, 1], [0, 1, 1, 1]]
    configs = [dict(mix=mix, integer=integer, scale=scale, beta=beta, action=action)
               for mix, integer, scale, beta, action in itertools.product(
                   mixtures, ("flat", "classic"), ("flat", "sqrt", "central"),
                   (0.8, 1.0, 1.3), ("mean", "median", "log"))]
    assert len(configs) == 378
    return configs


def error(z, truth):
    if not math.isfinite(z):
        raise ValueError("Nonfinite output")
    return 12 + math.log10(min(1.0, max(1e-12, abs(z - truth) / max(1, abs(truth)))))


def write(path, obj):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sweep(version, stage):
    cpu, wall = time.process_time(), time.perf_counter()
    control = load_control()
    previous = None
    if stage == 2:
        previous = json.loads((DATA / f"round1-{version}.json").read_text())["selected"]
    configs = grid(previous["config"] if previous else None)
    compare_frozen = version == "v4-coupled" and stage == 2
    if compare_frozen:
        configs += [json.loads((HERE / folder / "config.json").read_text()) for folder in ("source", "source-v3")]
    rows, times = [], []
    for path, truth in public_inputs(version):
        case = json.loads(path.read_text())
        x, y = case["x"], case["y"]
        t0 = time.perf_counter()
        r3 = control.estimate(x, y)
        t1 = time.perf_counter()
        estimates = reference.predict_many(x, y, configs)
        t2 = time.perf_counter()
        times.append((t1 - t0, t2 - t1))
        rows.append([error(z, truth) for z in [r3, *estimates]])
        if len(rows) % 40 == 0:
            print(f"{version} {len(rows)} inputs, {time.process_time() - cpu:.2f} CPU s", flush=True)
    assert np.max(times) < 48
    losses = np.asarray(rows)
    averages = losses.mean(axis=0)
    best = int(averages.argmin())
    if compare_frozen and averages[-2] <= averages[best] + 1e-10:
        best = len(averages) - 2
    diff = losses[:, best] - losses[:, 0]
    summary = {
        "public_selection": version, "round": stage, "count": len(rows),
        "metric": "R = 12 + mean(log10(clip(abs(z-t)/max(1,abs(t)),1e-12,1)))",
        "control": {"id": "r3", "config": control.CONFIG, "R": averages[0]},
        "selected": {"id": best, "config": configs[best - 1] if best else control.CONFIG, "R": averages[best]},
        "paired": {"delta_R": diff.mean(), "SE_descriptive": diff.std(ddof=1) / math.sqrt(len(rows)),
                   "lower_loss": int((diff < 0).sum()), "equal_loss": int((diff == 0).sum()),
                   "higher_loss": int((diff > 0).sum())},
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                    "cpu_s": time.process_time() - cpu, "wall_s": time.perf_counter() - wall,
                    "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "max_control_s": max(row[0] for row in times),
                    "max_shared_sweep_s": max(row[1] for row in times)},
    }
    if previous:
        assert abs(previous["R"] - averages[1]) < 1e-9
        summary["round1_incumbent"] = previous
        summary["paired"]["delta_from_round1"] = averages[best] - averages[1]
    if compare_frozen:
        summary["distinct_configs"] = len({json.dumps(c, sort_keys=True) for c in configs})
        summary["same_pool"] = {"v2_r4": averages[-2], "v3_r4": averages[-1],
                                "delta_from_v2": averages[best] - averages[-2],
                                "wins_over_v2": int((losses[:, best] < losses[:, -2]).sum())}
    print(json.dumps(summary), flush=True)
    summary["grid"] = [dict(id=i, **cfg, R=averages[i]) for i, cfg in enumerate(configs, start=1)]
    write(DATA / f"round{stage}-{version}.json", summary)
    for item in sorted(summary["grid"], key=lambda x: x["R"])[:5]:
        print(json.dumps(item))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=PUBLIC)
    parser.add_argument("--round", dest="stage", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    sweep(args.version, args.stage)
