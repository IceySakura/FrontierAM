#!/usr/bin/env python3
"""Sweep for chebyshev-r2: separate degree, skip probe, safety factor, build flags."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")
MANIFEST72 = json.loads(Path("/work/work_tmp/manifest_all72.json").read_text())["cases"]

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

# 1. Safety factor qualification on all non-slow cases (all 72 except geometric/geometric_b k=16)
# plus geometric_p4_k1, geometric_p7_k1, geometric_p10_k1, geometric_b_p4_k1, p7_k1, p10_k1
screen_cases = [c for c in MANIFEST72 if not (c["id"].startswith("syn_geometric") and c["request_count"] == 16)]

print(f"=== 1. Safety factor sweep (separate=1, skip_probe=1) on {len(screen_cases)} cases ===", flush=True)
sf_res = {}
for sf in [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]:
    acc_fail = []
    res_fail = []
    max_err = 0.0
    worst_cid = ""
    max_err_large = 0.0
    worst_large = ""
    tot_t = 0.0
    for c in screen_cases:
        r = eval_one(f"/work/members/chebyshev-r2/chebyshev_avx2 --safety {sf} --separate 1 --skip-probe 1", c["id"])
        if not r["valid"]:
            if r["reason"] in ("wall_timeout", "cpu_limit"):
                res_fail.append(c["id"])
            else:
                acc_fail.append((c["id"], r["reason"], r["err"]))
        else:
            tot_t += r["time"] or 0.0
            if r["err"] > max_err:
                max_err = r["err"]
                worst_cid = c["id"]
            if c["n"] >= 1000 and r["err"] > max_err_large:
                max_err_large = r["err"]
                worst_large = c["id"]
    qual = (len(acc_fail) == 0) and (max_err <= 0.1)
    sf_res[str(sf)] = {
        "qualifies": qual, "max_err": max_err, "worst_cid": worst_cid,
        "max_err_large": max_err_large, "worst_large": worst_large,
        "acc_fail": acc_fail, "res_fail": res_fail, "tot_time": tot_t
    }
    print(f"  sf={sf:5.1f} qual={str(qual):5s} max_err={max_err:.4e}({worst_cid}) large_err={max_err_large:.4e}({worst_large}) sum_t={tot_t:.2f}s", flush=True)

# 2. Interleaved timing comparison: panel/chebyshev vs chebyshev-r2 (separate=1, skip_probe=1, sf=12)
cmp_cases = [
    "standard_DIMACS10_fe_4elt2_p4_k16", "standard_DIMACS10_fe_4elt2_p10_k16",
    "standard_HB_bcsstk17_p4_k16", "standard_HB_bcsstk17_p7_k16", "standard_HB_bcsstk17_p10_k16",
    "syn_diffusion2d_p4_k16", "syn_diffusion2d_p7_k16", "syn_diffusion2d_p10_k1",
    "syn_heavytail_p4_k16", "syn_heavytail_p7_k16", "syn_heavytail_p10_k16",
    "syn_logspectrum_p4_k16", "syn_logspectrum_p10_k16",
    "syn_signed_p4_k16", "syn_signed_p7_k16", "syn_signed_p10_k16",
    "syn_diffusion3d_p4_k1", "syn_diffusion3d_p10_k1",
    "syn_geometric_p4_k1", "syn_geometric_p7_k1", "syn_geometric_p10_k1",
    "syn_geometric_b_p4_k1", "syn_geometric_b_p10_k1",
]
print("\n=== 2. Interleaved panel/chebyshev vs chebyshev-r2 (sep=1, skip=1, sf=12) vs (sep=0, skip=0, sf=12) ===", flush=True)
cmp_res = {}
for cid in cmp_cases:
    r0 = eval_one("/work/panel/chebyshev/chebyshev_avx2", cid)
    r1 = eval_one("/work/members/chebyshev-r2/chebyshev_avx2 --safety 12 --separate 1 --skip-probe 1", cid)
    r2 = eval_one("/work/members/chebyshev-r2/chebyshev_avx2 --safety 12 --separate 0 --skip-probe 0", cid)
    cmp_res[cid] = {"panel": r0, "r2_sep": r1, "r2_common": r2}
    rat = (r1["time"] / r0["time"]) if (r0["time"] and r1["time"]) else -1
    print(f"  {cid:36s} panel={r0['time']:.4f}s  r2_sep={r1['time']:.4f}s (x{rat:.3f})  r2_com={r2['time']:.4f}s  err={r1['err']:.2e}", flush=True)

Path("/work/work_tmp/chebyshev_sweep1.json").write_text(json.dumps({"sf": sf_res, "cmp": cmp_res}, indent=2))
print("DONE chebyshev sweep1", flush=True)
