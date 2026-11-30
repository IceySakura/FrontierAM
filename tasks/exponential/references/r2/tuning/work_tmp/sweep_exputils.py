#!/usr/bin/env python3
"""Sweep for exputils-r2: m, tol, opnorm, correct."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

# First test exputils-r2 knobs on key representative cases including the ones where panel/exputils was inaccurate or slow
cases = [
    "standard_DIMACS10_fe_4elt2_p4_k16",
    "standard_HB_bcsstk17_p10_k16",
    "syn_diffusion2d_p7_k16",
    "syn_logspectrum_p10_k16",
    "syn_signed_p7_k16",
    "syn_diffusion3d_p7_k1",
    "syn_geometric_p4_k1",
    "syn_geometric_p10_k1",
    "syn_geometric_b_p7_k1",
    "syn_geometric_b_p10_k1",
]

# Args: multiplier m opnorm_mode(norm|nothing) correct(false|true)
configs = [
    ("base_1e-6_norm",     "1e-6 auto norm false"),
    ("1e-5_norm_corr",     "1e-5 auto norm true"),
    ("1e-4_norm_corr",     "1e-4 auto norm true"),
    ("1e-6_nothing",       "1e-6 auto nothing false"),
    ("1e-4_nothing",       "1e-4 auto nothing false"),
    ("1e-3_nothing",       "1e-3 auto nothing false"),
    ("1e-2_nothing",       "1e-2 auto nothing false"),
    ("1e-4_nothing_corr",  "1e-4 auto nothing true"),
    ("1e-3_nothing_corr",  "1e-3 auto nothing true"),
    ("1e-2_nothing_corr",  "1e-2 auto nothing true"),
]

res = {}
for name, args in configs:
    print(f"\n=== exputils config: {name} ({args}) ===", flush=True)
    res[name] = {}
    for cid in cases:
        r = eval_one(f"/work/members/exputils-r2/run.sh {args}", cid)
        res[name][cid] = r
        tstr = f"{r['time']:.4f}s" if r['valid'] and r['time'] else r['reason']
        print(f"  {cid:36s} {tstr:12s} err={r['err']:.3e}", flush=True)

Path("/work/work_tmp/exputils_sweep1.json").write_text(json.dumps(res, indent=2))
print("DONE exputils sweep1", flush=True)
