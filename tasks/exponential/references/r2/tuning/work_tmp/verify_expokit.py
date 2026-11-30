#!/usr/bin/env python3
"""Full 72-case accuracy verification + interleaved timing vs panel/expokit for expokit-r2."""
import json, math, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")
MANIFEST72 = json.loads(Path("/work/work_tmp/manifest_all72.json").read_text())["cases"]

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

# 1. Interleaved timing vs panel/expokit across 18 representative cases
cmp_cases = [
    "standard_DIMACS10_fe_4elt2_p4_k16", "standard_DIMACS10_fe_4elt2_p10_k16",
    "standard_HB_bcsstk17_p4_k1", "standard_HB_bcsstk17_p7_k1", "standard_HB_bcsstk17_p10_k1",
    "standard_HB_bcsstk17_p4_k16", "standard_HB_bcsstk17_p10_k16",
    "syn_diffusion2d_p4_k16", "syn_diffusion2d_p7_k16", "syn_diffusion2d_p10_k1",
    "syn_heavytail_p4_k16", "syn_heavytail_p10_k16",
    "syn_logspectrum_p4_k16", "syn_logspectrum_p10_k16",
    "syn_signed_p4_k16", "syn_signed_p7_k16", "syn_signed_p10_k16",
    "syn_diffusion3d_p4_k1", "syn_diffusion3d_p10_k1",
    "syn_geometric_p4_k1", "syn_geometric_p7_k1", "syn_geometric_p10_k1",
    "syn_geometric_b_p4_k1",
]
print("=== 1. Interleaved panel/expokit vs expokit-r2 ===", flush=True)
cmp = {}
rats = []
for cid in cmp_cases:
    r0 = eval_one("/work/panel/expokit/run.sh", cid)
    r1 = eval_one("/work/members/expokit-r2/run.sh", cid)
    cmp[cid] = {"panel": r0, "r2": r1}
    rat = (r1["time"] / r0["time"]) if (r0["valid"] and r1["valid"] and r0["time"] and r1["time"]) else -1.0
    if rat > 0: rats.append(rat)
    print(f"  {cid:36s} panel={r0['time'] or -1:.4f}s  r2={r1['time'] or -1:.4f}s (x{rat:.3f})  err_r2={r1['err']:.2e}", flush=True)
print("Geomean expokit-r2 / panel = %.3f" % math.exp(sum(math.log(x) for x in rats)/len(rats)), flush=True)

# 2. Full 72-case accuracy check (including all 43 manifest cases + all 29 extra cases!)
print("\n=== 2. Full 72-case verification for expokit-r2 ===", flush=True)
acc_fail, res_fail = [], []
max_err, worst_c = 0.0, ""
rows = {}
for c in MANIFEST72:
    r = eval_one("/work/members/expokit-r2/run.sh", c["id"])
    rows[c["id"]] = r
    if not r["valid"]:
        if r["reason"] in ("wall_timeout", "cpu_limit", "memory_limit"): res_fail.append(c["id"])
        else: acc_fail.append((c["id"], r["reason"], r["err"]))
    if r["err"] > max_err:
        max_err, worst_c = r["err"], c["id"]
print(f"expokit-r2 72-case: acc_fail={len(acc_fail)} res_fail={len(res_fail)} max_err={max_err:.4e} ({worst_c})", flush=True)
if acc_fail: print("ACC FAILS:", acc_fail, flush=True)
if res_fail: print("RES FAILS:", res_fail, flush=True)

Path("/work/work_tmp/expokit_final_verify.json").write_text(json.dumps({
    "cmp": cmp, "rows": rows, "max_err": max_err, "worst_c": worst_c,
    "acc_fail": acc_fail, "res_fail": res_fail}, indent=2))
print("DONE expokit final verify", flush=True)
