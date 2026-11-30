#!/usr/bin/env python3
"""Check exact safe m ceiling for expokit-r2 on syn_geometric_p10_k16 and syn_geometric_b_p10_k16."""
import json, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst,
            "n_done": len(rec["errors"])}

res = {}
for cid in ["syn_geometric_p10_k16", "syn_geometric_b_p10_k16"]:
    res[cid] = {}
    print(f"\n=== {cid} ===", flush=True)
    for m in [45, 60, 80, 100, 120, 150]:
        r = eval_one(f"/work/members/expokit-r2/expokit_avx2 --tol-multiplier 0.01 --krylov {m}", cid)
        res[cid][str(m)] = r
        tstr = f"{r['time']:.2f}s" if (r["valid"] and r["time"]) else r["reason"]
        print(f"  m={m:3d} ok={str(r['valid']):5s} {tstr:12s} n_done={r['n_done']:2d} err={r['err']:.3e}", flush=True)

Path("/work/work_tmp/expokit_p10_mcheck.json").write_text(json.dumps(res, indent=2))
print("DONE p10 mcheck", flush=True)
