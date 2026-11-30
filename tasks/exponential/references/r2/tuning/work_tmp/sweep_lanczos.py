#!/usr/bin/env python3
"""Parameter sweep for lanczos-phi (per SELECTION.md) after removing -funroll-loops."""
import json, math, sys
from pathlib import Path

sys.path.insert(0, "/work/task/task/tools")
import run_local

DATA = Path("/work/data")
MANIFEST72 = json.loads(Path("/work/work_tmp/manifest_all72.json").read_text())["cases"]
screen66 = [c for c in MANIFEST72 if not (c["id"].startswith("syn_geometric") and c["request_count"] == 16)]

def eval_one(cmd, case_id):
    rec = run_local.run_session(cmd, DATA / f"{case_id}.npz", repeat=1)
    worst = max((e["scaled_error"] for e in rec["errors"] if e.get("scaled_error") is not None), default=0.0)
    return {"valid": rec["valid"], "reason": rec["reason"], "time": rec["time_seconds"], "err": worst}

# 1. Safety factor sweep on 66 cases (all except 6 heavy geometric k=16)
print("=== 1. lanczos-phi safety sweep (66 cases, cancel_guard=1e-13, check_div=12) ===", flush=True)
sf_res = {}
for sf in [2.0, 4.0, 6.0, 8.0, 12.0, 16.0]:
    acc_fail, res_fail = [], []
    max_err, worst_cid, tot_t = 0.0, "", 0.0
    for c in screen66:
        r = eval_one(f"/work/members/lanczos-phi/lanczos_avx2 --safety {sf} --cancel-guard 1e-13 --check-div 12", c["id"])
        if not r["valid"]:
            if r["reason"] in ("wall_timeout", "cpu_limit", "memory_limit"):
                res_fail.append(c["id"])
            else:
                acc_fail.append((c["id"], r["reason"], r["err"]))
        else:
            tot_t += r["time"] or 0.0
            if r["err"] > max_err:
                max_err, worst_cid = r["err"], c["id"]
    qual = (len(acc_fail) == 0) and (max_err <= 0.1)
    sf_res[str(sf)] = {
        "qualifies": qual, "max_err": max_err, "worst_cid": worst_cid,
        "acc_fail": acc_fail, "res_fail": res_fail, "tot_time": tot_t
    }
    print(f"  sf={sf:4.1f} qual={str(qual):5s} max_err={max_err:.4e}({worst_cid}) acc_fail={len(acc_fail)} sum_t={tot_t:.2f}s", flush=True)

# 2. Compare cancel_guard and check_div on stiff/key cases (interleaved!)
key_cases = [
    "standard_HB_bcsstk17_p10_k16",
    "syn_diffusion2d_p4_k16", "syn_diffusion2d_p7_k16", "syn_diffusion2d_p10_k1",
    "syn_signed_p7_k16", "syn_signed_p10_k16",
    "syn_diffusion3d_p4_k1", "syn_diffusion3d_p7_k1", "syn_diffusion3d_p10_k1",
    "syn_geometric_p4_k1", "syn_geometric_p7_k1", "syn_geometric_p10_k1",
    "syn_geometric_b_p4_k1", "syn_geometric_b_p7_k1", "syn_geometric_b_p10_k1",
]
configs = [
    ("cg1e-13_cd12", "--safety 8 --cancel-guard 1e-13 --check-div 12"),
    ("cg1e-12_cd12", "--safety 8 --cancel-guard 1e-12 --check-div 12"),
    ("cg1e-14_cd12", "--safety 8 --cancel-guard 1e-14 --check-div 12"),
    ("cg1e-13_cd8",  "--safety 8 --cancel-guard 1e-13 --check-div 8"),
    ("cg1e-13_cd16", "--safety 8 --cancel-guard 1e-13 --check-div 16"),
    ("force_sep",    "--safety 8 --force-separate 1 --check-div 12"),
]
print("\n=== 2. cancel_guard & check_div comparison (interleaved on 15 key cases) ===", flush=True)
cfg_res = {name: {} for name, _ in configs}
for cid in key_cases:
    parts = []
    for name, args in configs:
        r = eval_one(f"/work/members/lanczos-phi/lanczos_avx2 {args}", cid)
        cfg_res[name][cid] = r
        tstr = f"{r['time']:.3f}" if (r['valid'] and r['time']) else r['reason'][:5]
        flag = "" if (r['valid'] and r['err'] <= 0.1) else "!"
        parts.append(f"{name}={tstr}{flag}({r['err']:.1e})")
    print(f"  {cid:30s} " + " ".join(parts), flush=True)

Path("/work/work_tmp/lanczos_sweep1.json").write_text(json.dumps({"sf": sf_res, "cfg": cfg_res}, indent=2))
print("DONE lanczos sweep1", flush=True)
