#!/usr/bin/env python3
"""Interleaved build comparison and Krylov dimension / tolerance sweep for expokit-r2."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=-1.0)
    return {
        "valid": rec["valid"],
        "reason": rec["reason"],
        "time": rec["time_seconds"],
        "err": worst,
    }

# 1. Interleaved BLAS comparison at frozen (m=30, tol=0.0003)
blas_cases = [
    "standard_DIMACS10_fe_4elt2_p7_k16",
    "standard_HB_bcsstk17_p7_k16",
    "syn_diffusion2d_p7_k16",
    "syn_signed_p7_k16",
    "syn_heavytail_p7_k16",
    "syn_geometric_p4_k1",
    "syn_geometric_p10_k1",
]
print("=== 1. Interleaved ref-BLAS vs OpenBLAS (m=30, tol_mult=0.0003) ===", flush=True)
cmd_ref = "/work/panel/expokit/expokit_avx2 --tol-multiplier 0.0003 --krylov 30"
cmd_ob  = "/work/members/expokit-r2/expokit_avx2 --tol-multiplier 0.0003 --krylov 30"
blas_results = {}
for cid in blas_cases:
    r_ref = eval_one(cmd_ref, cid)
    r_ob  = eval_one(cmd_ob, cid)
    ratio = (r_ob["time"] / r_ref["time"]) if (r_ref["time"] and r_ob["time"]) else -1.0
    blas_results[cid] = {"ref": r_ref, "openblas": r_ob, "ratio": ratio}
    print(f"  {cid:36s} ref={r_ref['time']:.4f}s  ob={r_ob['time']:.4f}s  ratio={ratio:.3f}  err_ob={r_ob['err']:.2e}", flush=True)

# 2. Krylov m sweep per stiffness bucket (at tol_mult=0.0003, OpenBLAS)
buckets = [
    ("low_eta_le_1",
     ["standard_DIMACS10_fe_4elt2_p4_k16", "standard_DIMACS10_fe_4elt2_p10_k16",
      "syn_heavytail_p4_k16", "syn_heavytail_p10_k16",
      "syn_logspectrum_p4_k16", "syn_logspectrum_p10_k16",
      "standard_DIMACS10_wing_nodal_p10_k16"],
     [6, 8, 10, 12, 16, 20, 30]),
    ("mod_eta_1_to_20",
     ["standard_HB_bcsstk17_p4_k1", "standard_HB_bcsstk17_p7_k1", "standard_HB_bcsstk17_p10_k1",
      "standard_HB_bcsstk17_p4_k16", "standard_HB_bcsstk17_p10_k16",
      "syn_signed_p4_k16", "syn_signed_p7_k16", "syn_signed_p10_k16"],
     [10, 14, 18, 24, 30, 40]),
    ("mid_eta_20_to_1500",
     ["syn_diffusion2d_p4_k16", "syn_diffusion2d_p7_k16", "syn_diffusion2d_p10_k1",
      "syn_diffusion2d_b_p4_k1", "syn_diffusion2d_b_p7_k1", "syn_diffusion2d_b_p10_k1"],
     [20, 30, 45, 60, 80, 100]),
    ("high_eta_gt_1500",
     ["syn_diffusion3d_p4_k1", "syn_diffusion3d_p7_k1", "syn_diffusion3d_p10_k1",
      "syn_geometric_p4_k1", "syn_geometric_p7_k1", "syn_geometric_p10_k1",
      "syn_geometric_b_p4_k1", "syn_geometric_b_p7_k1", "syn_geometric_b_p10_k1"],
     [30, 60, 80, 100, 120, 150, 200]),
]

m_results = {}
for bname, cases, m_vals in buckets:
    print(f"\n=== 2. m-sweep bucket {bname} ===", flush=True)
    m_results[bname] = {}
    for cid in cases:
        row = {}
        line = f"  {cid:36s}"
        for m in m_vals:
            cmd = f"/work/members/expokit-r2/expokit_avx2 --tol-multiplier 0.0003 --krylov {m}"
            res = eval_one(cmd, cid)
            row[str(m)] = res
            tstr = f"{res['time']:.4f}" if res["valid"] and res["time"] else res["reason"][:6]
            line += f"  m{m}={tstr}({res['err']:.1e})"
        m_results[bname][cid] = row
        print(line, flush=True)

out = {"blas": blas_results, "m_sweep": m_results}
Path("/work/work_tmp/expokit_sweep1.json").write_text(json.dumps(out, indent=2))
print("DONE sweep1", flush=True)
