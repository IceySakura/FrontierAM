#!/usr/bin/env python3
"""Check safe high-eta m for exputils-r2 on syn_geometric_*_k16."""
import json, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

tests = [
    ("syn_geometric_p4_k16",  "1e-4", 180),
    ("syn_geometric_p7_k16",  "1e-6", 180),
    ("syn_geometric_p10_k16", "1e-6", 150),
    ("syn_geometric_p10_k16", "1e-6", 120),
    ("syn_diffusion3d_p7_k16", "1e-6", 180),
]
res = {}
for cid, mult, m in tests:
    r = eval_one(f"/work/members/exputils-r2/run.sh {mult} {m}", cid)
    key = f"{cid}_m{m}_{mult}"
    res[key] = r
    tstr = f"{r['time']:.2f}s" if (r["valid"] and r["time"]) else r["reason"]
    print(f"  {key:40s} ok={r['valid']} {tstr:12s} err={r['err']:.3e}", flush=True)

Path("/work/work_tmp/exputils_mcheck.json").write_text(json.dumps(res, indent=2))
print("DONE exputils mcheck", flush=True)
