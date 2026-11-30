#!/usr/bin/env python3
"""Verify exputils-r2 adaptive-m policy and per-precision tol multipliers across public cases."""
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

# First check syn_geometric_p4_k16 and syn_geometric_p10_k16 with m=100/256 and tight tol
print("=== 1. Check geometric k=16 accuracy for exputils-r2 ===", flush=True)
geo_res = {}
for cid, m, mults in [
    ("syn_geometric_p4_k16", 100, ["1e-4", "1e-6", "1e-7"]),
    ("syn_geometric_p7_k16", 200, ["1e-6", "1e-7"]),
    ("syn_geometric_p10_k16", 256, ["1e-6", "1e-7"]),
]:
    geo_res[cid] = {}
    for mult in mults:
        r = eval_one(f"/work/members/exputils-r2/run.sh {mult} {m}", cid)
        geo_res[cid][mult] = r
        tstr = f"{r['time']:.2f}s" if (r["valid"] and r["time"]) else r["reason"]
        print(f"  {cid:28s} m={m} mult={mult} ok={r['valid']} {tstr:12s} err={r['err']:.3e}", flush=True)

# 2. Check all 66 non-geometric-k16 cases with our proposed stiffness-adapted m policy (auto_r2)
# Update stream_exputils.jl first? We can pass m=0 after updating stream_exputils.jl, OR pass explicit m per bucket here!
# Wait: better to test exact code in stream_exputils.jl! Let's run interleaved vs panel/exputils on 16 cases right here.
Path("/work/work_tmp/exputils_sweep3.json").write_text(json.dumps(geo_res, indent=2))
print("DONE exputils sweep3", flush=True)
