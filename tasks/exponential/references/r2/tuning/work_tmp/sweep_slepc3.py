#!/usr/bin/env python3
"""Check slepc-r2 mult=10, 1, 0.1, 0.001 on diffusion3d_k16 + interleaved speed comparison."""
import json, math, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

# 1. Check diffusion3d k=16 accuracy at mult=10, 1, 0.1
d3d = ["syn_diffusion3d_p4_k16", "syn_diffusion3d_p7_k16", "syn_diffusion3d_p10_k16"]
d3d_res = {}
for mult in ["10", "1", "0.1"]:
    d3d_res[mult] = {}
    for cid in d3d:
        r = eval_one(f"/work/members/slepc-r2/run.sh {mult}", cid)
        d3d_res[mult][cid] = r
        tstr = f"{r['time']:.2f}s" if (r["valid"] and r["time"]) else r["reason"]
        print(f"slepc d3d mult={mult:4s} {cid:28s} ok={r['valid']} {tstr:12s} err={r['err']:.3e}", flush=True)

# 2. Interleaved timing: panel/slepc (0.001) vs slepc-r2 (10) vs slepc-r2 (1)
cmp_cases = [
    "standard_HB_bcsstk17_p10_k1", "standard_HB_bcsstk17_p10_k16",
    "syn_diffusion2d_p4_k16", "syn_diffusion2d_p7_k16", "syn_diffusion2d_p10_k1",
    "syn_diffusion3d_p4_k1", "syn_diffusion3d_p7_k1", "syn_diffusion3d_p10_k1",
    "syn_geometric_p4_k1", "syn_geometric_p7_k1", "syn_geometric_p10_k1",
    "syn_signed_p10_k16",
]
cmp = {}
print("\n=== Interleaved panel/slepc(0.001) vs slepc-r2(10) vs slepc-r2(1) ===", flush=True)
for cid in cmp_cases:
    r0 = eval_one("/work/panel/slepc/run.sh 0.001", cid)
    r10 = eval_one("/work/members/slepc-r2/run.sh 10", cid)
    r1 = eval_one("/work/members/slepc-r2/run.sh 1", cid)
    cmp[cid] = {"0.001": r0, "10": r10, "1": r1}
    print(f"  {cid:30s} 0.001={r0['time'] or -1:.3f}({r0['reason'][:4]})  10={r10['time'] or -1:.3f}({r10['reason'][:4]},e={r10['err']:.1e})  1={r1['time'] or -1:.3f}({r1['reason'][:4]},e={r1['err']:.1e})", flush=True)

Path("/work/work_tmp/slepc_sweep3.json").write_text(json.dumps({"d3d": d3d_res, "cmp": cmp}, indent=2))
print("DONE slepc sweep3", flush=True)
