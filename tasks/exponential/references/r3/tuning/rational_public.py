"""Screen the r3 rational member with the public FAMEXP2 runner, not an official score.

Invoked in a disposable, single-threaded container by rational_public.sh.
There is intentionally no option to change the input or program directory.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/task/tools")
from run_local import run_session  # noqa: E402


def sample_info(path):
    with np.load(path, allow_pickle=False) as z:
        n = int(z["shape"][0])
        row = np.diff(z["indptr"]).astype(np.int64)
        sums = np.bincount(np.repeat(np.arange(n), row), np.abs(z["data"]), minlength=n)
        return n, float(z["t"]) * max(sums), len(z["b0"]), float(z["rtol"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "direct", "reuse", "all", "short"))
    parser.add_argument("--config", action="append", help="a quoted set of solver flags; repeat for a grid")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    data = Path("/public")
    manifest = {c["file"] for c in json.loads((data / "manifest.json").read_text())["cases"]}
    cases = sorted(data.glob("*.npz"))
    if len(cases) != 72 or len(manifest) != 43 or not manifest <= {p.name for p in cases}:
        raise ValueError("public data set mismatch")
    configs = [shlex.split(c) for c in (args.config or [""])]
    rows = [[] for _ in configs]
    for path in cases:
        n, eta, k, rtol = sample_info(path)
        # Only numerical properties for screening. The full pass never filters.
        if args.stage == "screen" and not (n < 1000 or (eta > 128 and k == 1)):
            continue
        if args.stage == "direct" and not (eta > 128 and k == 1 and n >= 1000):
            continue
        if args.stage == "reuse" and not (eta > 128 and k > 1 and n >= 1000):
            continue
        if args.stage == "short" and not (eta <= 128 and k == 1):
            continue
        cap = 15 if k == 1 else 150
        for i, flags in enumerate(configs):
            cmd = ["/tmp/rational", *flags] + (["--trace"] if args.trace else [])
            r = run_session(cmd, path, wall_timeout=cap, cpu_timeout=cap, memory_limit=3 * 1024**3)
            errors = [e["scaled_error"] for e in r["errors"]]
            peak = max(errors) if len(errors) == k and None not in errors else None
            ok = r["valid"] and peak is not None and peak < .1
            row = dict(config=i, case=path.stem, valid=ok, status=r["status"], peak=peak,
                       worst_request=errors.index(peak) + 1 if peak is not None else None,
                       k=k, eta=eta, rtol=rtol, public_manifest=path.name in manifest,
                       wall=r["time_seconds"], cpu=r["cpu_seconds"], memory=r["memory_bytes"])
            if r["stderr"]:
                row["diagnostics"] = r["stderr"].strip()
            rows[i].append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    for flags, batch in zip(configs, rows):
        qualified = [r for r in batch if r["valid"]]
        complete = [r for r in batch if r["peak"] is not None]
        worst = max(complete, key=lambda r: r["peak"], default=None)
        summary = dict(stage=args.stage, flags=flags, cases=len(batch), valid=len(qualified),
                       requests=sum(r["k"] for r in qualified), worst=worst,
                       failed=[r["case"] for r in batch if not r["valid"]],
                       total_seconds=sum(r["wall"] or 0 for r in batch),
                       max_memory=max((r["memory"] or 0 for r in batch), default=None))
        print(json.dumps(summary, allow_nan=False), flush=True)
    if not all(batch and all(r["valid"] for r in batch) for batch in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
