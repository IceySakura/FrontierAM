#!/usr/bin/env python3
"""Verify slepc-r2 mult in {10, 1, 0.1, 0.01} on all non-geometric k=16 cases + all k=1 cases."""
import json, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")
MANIFEST72 = json.loads(Path("/work/work_tmp/manifest_all72.json").read_text())["cases"]
# Skip geometric k=16 and diffusion3d k=16 which are huge/timeout for SLEPc
cases = [c for c in MANIFEST72 if not (
    (c["id"].startswith("syn_geometric") or c["id"].startswith("syn_diffusion3d")) and c["request_count"] == 16
)]

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

res = {}
for mult in ["10", "1", "0.1", "0.01"]:
    acc_fail, res_fail = [], []
    max_err, worst_c, tot_t = 0.0, "", 0.0
    for c in cases:
        r = eval_one(f"/work/members/slepc-r2/run.sh {mult}", c["id"])
        if not r["valid"]:
            if r["reason"] in ("wall_timeout", "cpu_limit", "memory_limit"): res_fail.append(c["id"])
            else: acc_fail.append((c["id"], r["reason"], r["err"]))
        else:
            tot_t += r["time"] or 0.0
            if r["err"] > max_err: max_err, worst_c = r["err"], c["id"]
    qual = (len(acc_fail) == 0) and (max_err <= 0.1)
    res[mult] = {"qualifies": qual, "max_err": max_err, "worst_c": worst_c,
                 "acc_fail": acc_fail, "res_fail": res_fail, "sum_t": tot_t}
    print(f"slepc mult={mult:5s} qual={str(qual):5s} max_err={max_err:.3e}({worst_c}) acc={len(acc_fail)} res={len(res_fail)} sum_t={tot_t:.2f}s", flush=True)
    if acc_fail: print("  acc_fail:", acc_fail[:5], flush=True)

Path("/work/work_tmp/slepc_sweep2.json").write_text(json.dumps(res, indent=2))
print("DONE slepc sweep2", flush=True)
