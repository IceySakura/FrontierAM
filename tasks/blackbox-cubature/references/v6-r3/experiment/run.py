"""One pinned lease per computation phase. No background workers or nested leases."""
import argparse
import subprocess
import sys
from types import SimpleNamespace

from public import DIMS, HERE, IMAGE, RAW, SOURCES, image_cmd, measure, public_oracle, single_cpu
from summary import print_summary


def check(host):
    if host:
        cmd = [sys.executable, str(HERE / "check.py")]
    else:
        base = image_cmd("r3", False)
        cmd = base[:base.index(IMAGE)] + ["-v", f"{HERE / 'check.py'}:/check.py:ro",
                                          IMAGE, "nice", "-n", "19", "python3", "/check.py"]
    subprocess.run(cmd, check=True, timeout=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("start", "trial", "final", "anchor", "check"))
    ap.add_argument("--host", action="store_true")
    ap.add_argument("--trial", choices=("T1", "T2", "E3", "T3", "T4"), default="T1")
    ap.add_argument("--dims", nargs="+", type=int, choices=DIMS, default=DIMS)
    args = ap.parse_args()
    single_cpu()
    print("Pinned public cubature computation started", flush=True)
    (SOURCES["r3"] / "run.sh").chmod(0o755)
    RAW.mkdir(parents=True, exist_ok=True)
    if args.phase == "check":
        check(args.host)
        return
    values, exact = public_oracle()

    def run(kind, split, dims=DIMS, trial=""):
        opts = SimpleNamespace(trial=trial, host=args.host, smoke=False, dims=dims)
        measure(opts, kind, split, values, exact)

    if args.phase in ("anchor", "start"):
        for k in ("mc", "r2"):
            run(k, "samples")
        for k in ("mc", "r2"):
            print_summary("samples", k)
    if args.phase in ("start", "trial"):
        trials = ("T1", "T2") if args.phase == "start" else (args.trial,)
        for trial in trials:
            eligible = {"E3": (2,), "T3": (3, 5, 8), "T4": (3, 5, 8)}.get(trial, DIMS)
            dims = [d for d in args.dims if d in eligible]
            if not dims:
                ap.error("no eligible dimensions")
            run("trial", "samples", dims, trial)
            print_summary("samples", trial, DIMS, [d for d in DIMS if d not in dims])
    if args.phase in ("anchor", "start"):
        for k in ("mc", "r2"):
            run(k, "feedback")
        # Do not unblind feedback numbers during selection.
    if args.phase == "final":
        if not (HERE.parent / "FROZEN.md").is_file():
            ap.error("record the per-dimension decision before evaluating feedback")
        check(args.host)
        for split in ("samples", "feedback"):
            run("r3", split)
            for k in ("mc", "r2", "r3"):
                print_summary(split, k)


if __name__ == "__main__":
    main()
