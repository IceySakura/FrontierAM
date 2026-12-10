#!/usr/bin/env python3
"""Verify an official public replay, and summarize it without optimum values."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
SPEC = json.loads((TASK / "versions/v5/task.json").read_text())
sys.path[:0] = [str(HERE / "strong"), str((TASK / SPEC["data"]["generator"]).parent)]
from anchor import DEFAULT
from sfm_core import aggregate, score_100


def load(prefix, name):
    rows = []
    for split, expected in (("samples", 12), ("public", 48)):
        file = Path(f"{prefix}-{name}-{split}") / "summary.json"
        result = json.loads(file.read_text())
        if result["status"] != "ok" or len(result["rows"]) != expected:
            raise RuntimeError(f"invalid or incomplete public run: {file}")
        rows.extend({**r, "split": split} for r in result["rows"])
    return rows


def summarize(rows, weak, strong):
    item = aggregate(rows)
    item["program_score_vs_r4"] = score_100(item["raw_error"], weak, strong)
    item["failures"] = sum(not r["ok"] for r in rows)
    item["max_wall_s"] = max(r["wall_s"] for r in rows)
    item["query_utilization"] = sum(r["queried"] / r["budget"] for r in rows) / len(rows)
    item["zero_error_cases"] = sum(r["ok"] and r["smoothed_log_error"] == 0 for r in rows)
    for label, key in (("samples", "split"), ("public", "split"),
                       ("tight", "regime"), ("moderate", "regime")):
        item[label] = aggregate([r for r in rows if r[key] == label])["raw_error"]
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=Path, required=True, help="prefix of -NAME-SPLIT/summary.json")
    p.add_argument("--candidate", default="final")
    p.add_argument("--direct", type=Path, required=True, help="frozen direct run JSON from tune_anchor.py")
    p.add_argument("--ablations", type=Path)
    p.add_argument("--plateau", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runs = {name: load(args.prefix, name) for name in ("weak", "r4", "r2", args.candidate)}
    witness = runs[args.candidate]
    fields = ("id", "n", "family", "regime", "budget", "split")

    def signature(rows):
        return {tuple(r[k] for k in fields) for r in rows}

    if len(signature(witness)) != 60 or any(signature(r) != signature(witness) for r in runs.values()):
        raise RuntimeError("public case lists differ")
    (trial,) = json.loads(args.direct.read_text())
    direct = {r["id"]: r for r in trial["rows"]}
    replay_fields = ("ok", "queried", "f_hat", "smoothed_log_error")
    for r in witness:
        if not r["ok"] or r["queried"] > r["budget"] or r["wall_s"] > 5.0:
            raise RuntimeError(f"failed case or exceeded allowance: {r['id']}")
        if any(r[k] != direct[r["id"]][k] for k in replay_fields):
            raise RuntimeError(f"direct and offline driver disagree: {r['id']}")
    u, w = (aggregate(runs[x])["raw_error"] for x in ("weak", "r4"))
    evidence = {
        "task": SPEC["name"], "data": "12 samples + 48 public cases", "cases": len(witness),
        "config": asdict(DEFAULT),
        "solver_sha256": sha256((HERE / "strong/anchor.py").read_bytes()).hexdigest(),
        "program_mapping": "0 if E>=U; 50*(U-E)/(U-W) if W<=E<U; otherwise 100-50*E/W",
        "public_anchors": {"weak": u, "r4": w},
        "runs": {("r5" if k == args.candidate else k): summarize(v, u, w) for k, v in runs.items()},
        "replay_matches_direct": True,
        "candidate_rows": [{k: r[k] for k in (*fields, "queried", "wall_s", "smoothed_log_error")}
                           for r in witness],
    }
    for label in ("ablations", "plateau"):
        path = getattr(args, label)
        if path:
            evidence[label] = [{k: trial[k] for k in ("tag", "options", "raw_error")}
                               for trial in json.loads(path.read_text())]
    args.out.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: evidence[k] for k in ("task", "public_anchors", "runs")}, indent=2))


if __name__ == "__main__":
    main()
