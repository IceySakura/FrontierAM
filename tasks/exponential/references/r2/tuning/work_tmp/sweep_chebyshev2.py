#!/usr/bin/env python3
"""Verify chebyshev-r2 without -funroll-loops: interleaved vs panel/chebyshev + full 72-case accuracy check."""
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
print("=== Interleaved panel/chebyshev vs chebyshev-r2 (no -funroll-loops, sf=10 vs sf=12) ===", flush=True)
cmp_res = {}
ratios10, ratios12 = [], []
for cid in cmp_cases:
    r0 = eval_one("/work/panel/chebyshev/chebyshev_avx2", cid)
    r10 = eval_one("/work/members/chebyshev-r2/chebyshev_avx2 --safety 10 --separate 1 --skip-probe 1", cid)
    r12 = eval_one("/work/members/chebyshev-r2/chebyshev_avx2 --safety 12 --separate 1 --skip-probe 1", cid)
    cmp_res[cid] = {"panel": r0, "sf10": r10, "sf12": r12}
    rat10 = r10["time"] / r0["time"] if (r0["time"] and r10["time"]) else -1
    rat12 = r12["time"] / r0["time"] if (r0["time"] and r12["time"]) else -1
    if rat10 > 0: ratios10.append(rat10)
    if rat12 > 0: ratios12.append(rat12)
    print(f"  {cid:36s} panel={r0['time']:.4f}s  sf10={r10['time']:.4f}s(x{rat10:.3f})  sf12={r12['time']:.4f}s(x{rat12:.3f})  err12={r12['err']:.2e}", flush=True)

print("Geomean sf10/panel = %.3f, sf12/panel = %.3f" % (
    math.exp(sum(math.log(x) for x in ratios10)/len(ratios10)),
    math.exp(sum(math.log(x) for x in ratios12)/len(ratios12))), flush=True)

# Also test the 6 heavy geometric k=16 cases for sf=12!
heavy = [c["id"] for c in MANIFEST72 if c["id"].startswith("syn_geometric") and c["request_count"] == 16]
print("\n=== Heavy geometric k=16 cases (sf=12, separate=1, skip_probe=1) ===", flush=True)
heavy_res = {}
for cid in heavy:
    r12 = eval_one("/work/members/chebyshev-r2/chebyshev_avx2 --safety 12 --separate 1 --skip-probe 1", cid)
    heavy_res[cid] = r12
    print(f"  {cid:36s} ok={r12['valid']} {r12['reason']:12s} t={r12['time']:.2f}s  err={r12['err']:.3e}", flush=True)

Path("/work/work_tmp/chebyshev_sweep2.json").write_text(json.dumps({"cmp": cmp_res, "heavy": heavy_res}, indent=2))
print("DONE chebyshev sweep2", flush=True)
