#!/usr/bin/env python3
"""Quick sweep for kiops-r2: tolerance multiplier and (mmin, mmax) on representative public cases."""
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
    "control_zero", "control_time_zero", "control_diagonal", "control_reuse",
    "standard_DIMACS10_fe_4elt2_p4_k1", "standard_DIMACS10_fe_4elt2_p10_k1",
    "standard_HB_bcsstk17_p4_k1", "standard_HB_bcsstk17_p7_k1", "standard_HB_bcsstk17_p10_k1",
    "syn_diffusion2d_p4_k1", "syn_diffusion2d_p7_k1", "syn_diffusion2d_p10_k1",
    "syn_heavytail_p7_k1", "syn_logspectrum_p10_k1", "syn_signed_p7_k1",
    "syn_diffusion3d_p4_k1", "syn_geometric_p4_k1",
]

res = {}
for mult in ["1.0", "0.1", "0.01", "0.001"]:
    acc, resf = [], []
    me, wc, tot = 0.0, "", 0.0
    for cid in cases:
        r = eval_one(f"/work/members/kiops-r2/run.sh {mult}", cid)
        if not r["valid"]:
            if r["reason"] in ("wall_timeout", "cpu_limit", "memory_limit"): resf.append(cid)
            else: acc.append((cid, r["reason"], r["err"]))
        else:
            tot += r["time"] or 0.0
            if r["err"] > me: me, wc = r["err"], cid
    qual = (len(acc) == 0) and (me <= 0.1)
    res[mult] = {"qualifies": qual, "max_err": me, "worst_c": wc, "acc_fail": acc, "res_fail": resf, "sum_t": tot}
    print(f"kiops mult={mult:5s} qual={str(qual):5s} max_err={me:.3e}({wc}) acc={len(acc)} res={len(resf)} sum_t={tot:.2f}s", flush=True)

Path("/work/work_tmp/kiops_sweep1.json").write_text(json.dumps(res, indent=2))
print("DONE kiops sweep1", flush=True)
