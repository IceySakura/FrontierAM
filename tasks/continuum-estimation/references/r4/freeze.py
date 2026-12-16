"""Materialize and check one selected artifact; keep the coupled study outside live source trees."""

import argparse
import json
import math
import os
from pathlib import Path
import resource
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

from sweep import DATA, HERE, PUBLIC, V4, error, public_inputs, write


def freeze(version):
    selection = json.loads((DATA / f"round2-{version}.json").read_text())
    winner = selection["selected"]
    assert selection["public_selection"] == version
    assert winner["id"] and winner["R"] < selection["control"]["R"]
    coupled = version == "v4-coupled"
    best = min(selection["grid"], key=lambda row: row["R"])
    if coupled and selection["same_pool"]["v2_r4"] <= best["R"] + 1e-10:
        best = selection["grid"][-2]
    assert winner["id"] == best["id"]
    package = {"v2": HERE / "source", "v3": HERE / "source-v3",
               "v4-coupled": V4 / "controls/tuned-r4"}[version]
    if version != "v2":
        package.mkdir(parents=True, exist_ok=True)
        for name in ("run.sh", "reference.py", "README.md"):
            shutil.copyfile(HERE / "source" / name, package / name)
    write(package / "config.json", winner["config"])

    # Use the lease's interpreter via the same `python3` lookup as run.sh.
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    losses, times, weak = [], [], []
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        for i, (path, truth) in enumerate(public_inputs(version)):
            output = Path(tmp) / str(i) / "output.json"
            start = time.perf_counter()
            subprocess.run(["/bin/sh", str(package / "run.sh"), str(path), str(output)],
                           cwd=package, check=True, timeout=48, env=env, stdout=subprocess.PIPE)
            times.append(time.perf_counter() - start)
            assert times[-1] < 48 and output.stat().st_size <= 65536
            result = json.loads(output.read_text())
            assert set(result) == {"estimate"} and type(result["estimate"]) in (float, int)
            losses.append(error(result["estimate"], truth))
            if coupled:
                subprocess.run(["/bin/sh", str(HERE.parent / "zero/run.sh"), str(path), str(output)],
                               check=True, timeout=48, env=env, stdout=subprocess.PIPE)
                weak.append(error(json.loads(output.read_text())["estimate"], truth))
    mean = math.fsum(losses) / len(losses)
    assert len(losses) == selection["count"] and abs(mean - winner["R"]) < 1e-9
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = {
        "public_replay": version, "source": package.name, "round2_id": winner["id"],
        "valid": len(times), "R": mean, "fresh_process_per_case": True,
        "median_wall_s": median(times), "max_wall_s": max(times), "sum_wall_s": sum(times),
        "child_cpu_s": usage.ru_utime + usage.ru_stime, "peak_child_rss_kib": usage.ru_maxrss,
    }
    if coupled:
        u, w = math.fsum(weak)/len(weak), selection["same_pool"]["v2_r4"]
        assert 0 < mean <= w + 1e-10 and 0 < w < u
        summary.update(U=u, W=w, reference=50, maximum=100,
                       mapping="R>=U:0; W<=R<U:50*(U-R)/(U-W); R<W:100-50*R/W",
                       score=100-50*mean/w if mean < w else 50*(u-mean)/(u-w),
                       scope="168 public development inputs; selection, not a board score")
    write(DATA / f"replay-{version}.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=PUBLIC)
    freeze(parser.parse_args().version)
