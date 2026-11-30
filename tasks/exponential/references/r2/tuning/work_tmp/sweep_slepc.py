#!/usr/bin/env python3
"""Sweep for slepc-r2: tolerance multiplier grid on representative + hard public cases."""
import json, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

cases = [
    "control_zero", "control_time_zero", "control_diagonal", "control_scalar_stiff", "control_reuse",
    "standard_DIMACS10_fe_4elt2_p4_k1", "standard_DIMACS10_fe_4elt2_p10_k1",
    "standard_HB_bcsstk17_p4_k1", "standard_HB_bcsstk17_p7_k1", "standard_HB_bcsstk17_p10_k1",
    "syn_diffusion2d_p4_k1", "syn_diffusion2d_p7_k1", "syn_diffusion2d_p10_k1",
    "syn_diffusion2d_b_p4_k1", "syn_diffusion2d_b_p7_k1", "syn_diffusion2d_b_p10_k1",
    "syn_diffusion3d_p4_k1", "syn_diffusion3d_p7_k1", "syn_diffusion3d_p10_k1",
    "syn_geometric_p4_k1", "syn_geometric_p7_k1", "syn_geometric_p10_k1",
    "syn_heavytail_p7_k1", "syn_logspectrum_p10_k1", "syn_signed_p7_k1",
]
mults = ["10", "1", "0.1", "0.01", "0.001"]
res = {}
for mult in mults:
    print(f"\n=== slepc mult={mult} ===", flush=True)
    acc_fail, res_fail = [], []
    max_err, worst_c, tot_t = 0.0, "", 0.0
    rows = {}
    for cid in cases:
        r = eval_one(f"/work/members/slepc-r2/run.sh {mult}", cid)
        rows[cid] = r
        if not r["valid"]:
            if r["reason"] in ("wall_timeout", "cpu_limit", "memory_limit"): res_fail.append(cid)
            else: acc_fail.append((cid, r["reason"], r["err"]))
        else:
            tot_t += r["time"] or 0.0
            if r["err"] > max_err: max_err, worst_c = r["err"], cid
    qual = (len(acc_fail) == 0) and (max_err <= 0.1)
    res[mult] = {"qualifies": qual, "max_err": max_err, "worst_c": worst_c,
                 "acc_fail": acc_fail, "res_fail": res_fail, "sum_t": tot_t, "cases": rows}
    print(f"  mult={mult:5s} qual={str(qual):5s} max_err={max_err:.3e}({worst_c}) acc={len(acc_fail)} res={len(res_fail)} sum_t={tot_t:.2f}s", flush=True)

Path("/work/work_tmp/slepc_sweep1.json").write_text(json.dumps(res, indent=2))
print("DONE slepc sweep1", flush=True)
