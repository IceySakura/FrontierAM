import json, sys
sys.path.insert(0, "/work/task/task/tools")
import run_local
out = {}
for cid in ["syn_geometric_p4_k16", "syn_geometric_p7_k16", "syn_geometric_p10_k16", "syn_diffusion3d_p4_k16", "syn_diffusion3d_p10_k16"]:
    r = run_local.run_session("/work/members/exputils-r2/run.sh", f"/work/data/{cid}.npz")
    err = max((e["scaled_error"] for e in r["errors"] if e.get("scaled_error") is not None), default=0.0)
    out[cid] = {"ok": r["valid"], "reason": r["reason"], "time": r["time_seconds"], "err": err}
    print(f"{cid:30s} ok={r['valid']} {r['reason']:12s} t={r['time_seconds'] or -1:.2f}s err={err:.3e}", flush=True)
open("/work/work_tmp/exputils_final_check.json", "w").write(json.dumps(out, indent=2))
