"""Run the existing 43-session public grader in a throwaway candidate store.

The exp-r3-eval driver acquires its own single shared, non-priority lease.
Do not nest it under with_lease.py. Only its store and result summarizer
are local to this process. No shared-store writes or reference activation.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RAW = ROOT / "var/raw/exp3-r4"
SEAL = ROOT / ".runtime-exp3-public"
SOURCE = HERE / "fused-cheb"
RESULTS = HERE / "results"


def source_hashes():
    return {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
            for name in ("build.sh", "fused_cheb.cpp", "run.sh")}


def capture(store, record, label, out_dir):
    from arena.public_eval import exp2_parts

    parts, missing = exp2_parts(store, record)
    part = parts.get("candidate", {})
    result = {
        "protocol": "exponential-v3 public sealed Docker feedback",
        "suite": record["id"], "store": "disposable; no shared-store writes",
        "source_sha256": source_hashes(), "status": part.get("status"),
        "missing_shards": missing, "aggregates": part.get("aggregates", {}), "rows": {},
    }
    runs = []
    for shard in record["shards"]:
        path = store.result_dir(shard["job"]) / "grade/evaluation.json"
        if path.is_file():
            runs.extend(json.loads(path.read_text())["runs"])
    for run in runs:
        errors = [e.get("scaled_error") for e in run["errors"]]
        finite = bool(errors) and all(e is not None for e in errors)
        result["rows"].setdefault(run["id"], {"fused": []})["fused"].append({
            "status": run["status"], "requests": run["request_count"],
            "seconds": run["time_seconds"], "cpu": run["cpu_seconds"],
            "rss": run["memory_bytes"], "stderr_bytes": run["stderr_bytes"],
            "scaled_max": max(errors) if finite else None,
            "worst_request": 1 + errors.index(max(errors)) if finite else None,
        })
    result["cases"] = len(result["rows"])
    counts = {a["repeat_count"] for a in result["aggregates"].values()}
    result["repeats"] = next(iter(counts)) if len(counts) == 1 else None
    result["valid"] = sum(a["all_repeats_valid"] for a in result["aggregates"].values())
    (out_dir / (label + ".json")).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print({k: result[k] for k in ("status", "cases", "repeats", "valid")}, flush=True)
    if missing or part.get("status") != "ok" or result["cases"] != 43:
        raise RuntimeError("incomplete public run; no timing comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", nargs="?", default="feedback43")
    parser.add_argument("--strict", default="strict72", help="already completed 72-case local run")
    args = parser.parse_args()
    if not args.label.replace("-", "").isalnum() or (RESULTS / (args.label + ".json")).exists():
        parser.error("use a new alphanumeric label")
    if not args.strict.replace("-", "").isalnum():
        parser.error("invalid strict-run label")
    if os.environ.get("LEASE_CPUSET") or os.nice(0) != 19:
        parser.error("run with nice -n 19, outside any other lease")
    if Path(os.environ.get("FRONTIERAM_RUNTIME", "")).resolve() != ROOT / ".runtime-recal":
        parser.error("expected local recalibration runtime")

    # Decline to schedule anything until the full local strict check is present.
    strict = json.loads((RESULTS / (args.strict + ".json")).read_text())
    public_inputs = {p.stem for p in (SEAL / "data").glob("*.npz")}
    if (len(public_inputs) != 72 or set(strict["rows"]) != public_inputs
            or strict["commands"] != ["fused=fused-cheb"]
            or strict["sha256"]["fused"] != hashlib.sha256((RAW / "fused-cheb").read_bytes()).hexdigest()
            or any(not row["fused"] or any(s["status"] != "ok" or s["scaled_max"] >= .1
                                            for s in row["fused"]) for row in strict["rows"].values())):
        raise RuntimeError("strict 72-case prerequisite not met")

    os.environ["FRONTIERAM_EXP3_SEAL"] = str(SEAL)
    os.environ["TMPDIR"] = str(RAW)
    spec = importlib.util.spec_from_file_location("r3_feedback", ROOT / "scripts/analyze/exp-r3-eval.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    from arena.tasks import TASKS

    task = TASKS["exponential-v3"]
    if task.seal.resolve() != SEAL or len(task.cases()) != 43:
        raise RuntimeError("incorrect public seal")
    # The store holds ephemeral tar/build artifacts. Keep it with the binary
    # scratch, not the source, and preserve only this member's public report.
    with tempfile.TemporaryDirectory(prefix="r4-candidate-", dir=RAW) as work:
        driver.r2.STORE = Path(work)
        driver.r2.summarise = capture
        driver.r2.main(SOURCE, args.label, RESULTS)


if __name__ == "__main__":
    main()
