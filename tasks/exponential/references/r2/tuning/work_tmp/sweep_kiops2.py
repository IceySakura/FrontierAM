#!/usr/bin/env python3
"""Interleaved test of kiops-r2 (mult=0.01, mmin=5, mmax=256) vs panel/kiops."""
import json, math, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

cases = [
    "standard_DIMACS10_fe_4elt2_p4_k16", "standard_DIMACS10_fe_4elt2_p10_k16",
    "standard_HB_bcsstk17_p4_k16", "standard_HB_bcsstk17_p10_k16",
    "syn_diffusion2d_p4_k16", "syn_diffusion2d_p7_k16",
    "syn_heavytail_p4_k16", "syn_heavytail_p10_k16",
    "syn_logspectrum_p4_k16", "syn_logspectrum_p10_k16",
    "syn_signed_p4_k16", "syn_signed_p10_k16",
    "syn_diffusion3d_p4_k1", "syn_diffusion3d_p10_k1",
    "syn_geometric_p4_k1", "syn_geometric_p10_k1",
]
cmp = {}
rats = []
max_err, worst_c = 0.0, ""
for cid in cases:
    r0 = eval_one("/work/panel/kiops/run.sh", cid)
    r1 = eval_one("/work/members/kiops-r2/run.sh", cid)
    cmp[cid] = {"panel": r0, "r2": r1}
    rat = (r1["time"] / r0["time"]) if (r0["valid"] and r1["valid"] and r0["time"] and r1["time"]) else -1.0
    if rat > 0: rats.append(rat)
    if r1["err"] > max_err: max_err, worst_c = r1["err"], cid
    print(f"  {cid:36s} panel={r0['time'] or -1:.3f}s  r2={r1['time'] or -1:.3f}s (x{rat:.3f})  err_r2={r1['err']:.2e}", flush=True)
gmean = math.exp(sum(math.log(x) for x in rats)/len(rats)) if rats else -1.0
print(f"Geomean kiops-r2 / panel = {gmean:.3f}, max_err={max_err:.3e} ({worst_c})", flush=True)
Path("/work/work_tmp/kiops_sweep2.json").write_text(json.dumps({"cmp": cmp, "gmean": gmean, "max_err": max_err, "worst_c": worst_c}, indent=2))
