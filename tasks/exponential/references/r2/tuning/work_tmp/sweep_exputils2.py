#!/usr/bin/env python3
"""Sweep 2 for exputils-r2: tune m (by stiffness) and tol_multiplier (by precision) using precompiled sysimage signature."""
import json, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

# 1. m-sweep at tol_mult=1e-6 across stiffness buckets
buckets = [
    ("low_eta", ["standard_DIMACS10_fe_4elt2_p10_k16", "syn_heavytail_p10_k16", "syn_logspectrum_p10_k16"], [10, 15, 20, 30, 60]),
    ("mod_eta", ["standard_HB_bcsstk17_p10_k16", "syn_signed_p7_k16", "syn_signed_p10_k16"], [15, 24, 35, 60]),
    ("mid_eta", ["syn_diffusion2d_p4_k16", "syn_diffusion2d_p7_k16", "syn_diffusion2d_b_p7_k1"], [24, 36, 48, 60, 90]),
    ("high_eta", ["syn_diffusion3d_p4_k1", "syn_diffusion3d_p10_k1", "syn_geometric_p4_k1", "syn_geometric_p10_k1", "syn_geometric_b_p7_k1"], [60, 100, 150, 200, 256]),
]
m_res = {}
for bname, cases, mvals in buckets:
    print(f"\n=== exputils m-sweep {bname} ===", flush=True)
    m_res[bname] = {}
    for cid in cases:
        row = {}
        parts = []
        for m in mvals:
            r = eval_one(f"/work/members/exputils-r2/run.sh 1e-6 {m}", cid)
            row[str(m)] = r
            tstr = f"{r['time']:.3f}" if (r["valid"] and r["time"]) else r["reason"][:6]
            parts.append(f"m{m}={tstr}({r['err']:.1e})")
        m_res[bname][cid] = row
        print(f"  {cid:36s} " + " ".join(parts), flush=True)

# 2. tol_mult sweep per precision on hard cases (including syn_logspectrum_p10_k16 and syn_geometric_p4_k16!)
tol_cases = {
    "p4": ["standard_HB_bcsstk17_p4_k16", "syn_diffusion2d_p4_k16", "syn_logspectrum_p4_k16", "syn_geometric_p4_k1"],
    "p7": ["standard_HB_bcsstk17_p7_k16", "syn_diffusion2d_p7_k16", "syn_logspectrum_p7_k16", "syn_geometric_p7_k1", "syn_geometric_b_p7_k1"],
    "p10": ["standard_HB_bcsstk17_p10_k16", "syn_logspectrum_p10_k16", "syn_geometric_p10_k1"],
}
tol_res = {}
for prec, cases in tol_cases.items():
    print(f"\n=== exputils tol-sweep {prec} ===", flush=True)
    tol_res[prec] = {}
    for mult in ["1e-2", "1e-3", "1e-4", "1e-5", "1e-6", "1e-7"]:
        row = {}
        max_err, ok_all, sum_t = 0.0, True, 0.0
        for cid in cases:
            m = 150 if "geometric" in cid else 30
            r = eval_one(f"/work/members/exputils-r2/run.sh {mult} {m}", cid)
            row[cid] = r
            if not r["valid"]: ok_all = False
            else:
                sum_t += r["time"] or 0.0
                if r["err"] > max_err: max_err = r["err"]
        tol_res[prec][mult] = {"ok": ok_all and max_err <= 0.1, "max_err": max_err, "sum_t": sum_t, "cases": row}
        print(f"  mult={mult:5s} qual={str(ok_all and max_err <= 0.1):5s} max_err={max_err:.3e} sum_t={sum_t:.2f}s", flush=True)

Path("/work/work_tmp/exputils_sweep2.json").write_text(json.dumps({"m": m_res, "tol": tol_res}, indent=2))
print("DONE exputils sweep2", flush=True)
