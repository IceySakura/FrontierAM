#!/usr/bin/env python3
"""Sweep 2 for expokit-r2: tol_multiplier qualification & speed per precision level + high-m test."""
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

# 1. Check high-m (200, 250, 300) and OpenBLAS vs ref-BLAS at m=200
print("=== 1. High-m (150, 200, 250, 300) and OpenBLAS vs ref-BLAS at m=200 ===", flush=True)
high_cases = ["syn_diffusion3d_p10_k1", "syn_geometric_p10_k1", "syn_geometric_b_p10_k1", "syn_geometric_b_p7_k1"]
high_res = {}
for cid in high_cases:
    row = {}
    for m in [150, 200, 250, 300]:
        res = eval_one(f"/work/members/expokit-r2/expokit_avx2 --tol-multiplier 0.0003 --krylov {m}", cid)
        row[f"ob_m{m}"] = res
    res_ref = eval_one("/work/panel/expokit/expokit_avx2 --tol-multiplier 0.0003 --krylov 200", cid)
    row["ref_m200"] = res_ref
    high_res[cid] = row
    print(f"  {cid:30s} " + " ".join(
        f"{k}={v['time']:.3f}" if v['valid'] and v['time'] else f"{k}={v['reason'][:5]}"
        for k, v in row.items()), flush=True)

# 2. Tolerance multiplier sweep per precision level using bucket-appropriate m (fast!)
# Note: use one_shot + fast reuse cases first, plus ALL 72 cases for qualifying multipliers!
tol_grid = [10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003]

def pick_m_for_case(c):
    # Use rough bucket m just so tol sweep is fast and accurate (no timeouts)
    cid = c["id"]
    if cid.startswith("control_"):
        return 30
    if any(cid.startswith(x) for x in ("standard_DIMACS10_fe_4elt2", "syn_heavytail")):
        return 10
    if any(cid.startswith(x) for x in ("syn_logspectrum", "standard_DIMACS10_wing_nodal")):
        return 16
    if any(cid.startswith(x) for x in ("standard_HB_bcsstk17", "syn_signed")):
        return 24
    if any(cid.startswith(x) for x in ("syn_diffusion2d",)):
        return 45
    if any(cid.startswith(x) for x in ("syn_diffusion3d",)):
        return 80
    return 120 if c["precision"] != "p10" else 200

# Screen on all k=1 cases + all non-geometric k=16 cases + all control cases first (fast ~66 cases, skipping slow geometric_b k=16 during grid scan)
screen_cases = [c for c in MANIFEST72 if not (c["id"].startswith("syn_geometric") and c["request_count"] == 16)]
print(f"\n=== 2. Tol multiplier sweep across {len(screen_cases)} public cases (per precision) ===", flush=True)
tol_res = {"p4": {}, "p7": {}, "p10": {}}
for prec in ["p4", "p7", "p10"]:
    pcases = [c for c in screen_cases if c["precision"] == prec]
    print(f"\n--- Precision {prec} ({len(pcases)} cases) ---", flush=True)
    for mult in tol_grid:
        acc_fail = []
        res_fail = []
        max_err = 0.0
        worst_cid = ""
        tot_t = 0.0
        for c in pcases:
            m = pick_m_for_case(c)
            r = eval_one(f"/work/members/expokit-r2/expokit_avx2 --tol-multiplier {mult} --krylov {m}", c["id"])
            if not r["valid"]:
                if r["reason"] in ("wall_timeout", "cpu_limit", "memory_limit"):
                    res_fail.append(c["id"])
                else:
                    acc_fail.append((c["id"], r["reason"], r["err"]))
            else:
                tot_t += r["time"] or 0.0
                if r["err"] > max_err:
                    max_err = r["err"]
                    worst_cid = c["id"]
        qual = (len(acc_fail) == 0) and (max_err <= 0.1)
        tol_res[prec][str(mult)] = {
            "qualifies": qual, "max_err": max_err, "worst_cid": worst_cid,
            "acc_fail": acc_fail, "res_fail": res_fail, "tot_time": tot_t
        }
        print(f"  mult={mult:8.4g} qual={str(qual):5s} max_err={max_err:.3e} ({worst_cid}) acc_fail={len(acc_fail)} res_fail={len(res_fail)} sum_t={tot_t:.3f}s", flush=True)

Path("/work/work_tmp/expokit_sweep2.json").write_text(json.dumps({"high_m": high_res, "tol": tol_res}, indent=2))
print("DONE sweep2", flush=True)
