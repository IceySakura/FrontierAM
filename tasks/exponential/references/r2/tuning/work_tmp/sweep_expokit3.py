#!/usr/bin/env python3
"""Sweep 3 for expokit-r2: test tol_multiplier on the 6 heavy geometric k=16 cases (no -funroll-loops)."""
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
    ("syn_geometric_p4_k16", 80,  [1.0, 0.1, 0.01, 0.001, 0.0003]),
    ("syn_geometric_p7_k16", 100, [1.0, 0.1, 0.01, 0.001, 0.0003]),
    ("syn_geometric_p10_k16", 200, [1.0, 0.1, 0.01, 0.003, 0.001]),
    ("syn_geometric_b_p4_k16", 100, [1.0, 0.1, 0.01, 0.001]),
    ("syn_geometric_b_p7_k16", 120, [1.0, 0.1, 0.01, 0.001]),
    ("syn_geometric_b_p10_k16", 220, [1.0, 0.1, 0.01]),
]

res = {}
for cid, m, mults in tests:
    print(f"\n=== {cid} (m={m}) ===", flush=True)
    res[cid] = {}
    for mult in mults:
        r = eval_one(f"/work/members/expokit-r2/expokit_avx2 --tol-multiplier {mult} --krylov {m}", cid)
        res[cid][str(mult)] = r
        tstr = f"{r['time']:.2f}s" if (r["valid"] and r["time"]) else r["reason"]
        print(f"  mult={mult:7.4g} ok={str(r['valid']):5s} {tstr:12s} err={r['err']:.3e}", flush=True)

Path("/work/work_tmp/expokit_sweep3.json").write_text(json.dumps(res, indent=2))
print("DONE sweep3", flush=True)
