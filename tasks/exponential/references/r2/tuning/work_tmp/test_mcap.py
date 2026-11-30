import json, sys
sys.path.insert(0, "/work/task/task/tools")
import run_local
out = {}
for cid in ["syn_diffusion3d_p10_k1", "syn_geometric_p10_k1", "syn_geometric_p4_k1"]:
    r = run_local.run_session("/work/members/lanczos-phi/lanczos_avx2 --m-cap 150", f"/work/data/{cid}.npz")
    err = max(e["scaled_error"] for e in r["errors"]) if r["errors"] else -1.0
    out[cid] = {"ok": r["valid"], "reason": r["reason"], "time": r["time_seconds"], "err": err}
    print(f"{cid:28s} m_cap=150: ok={r['valid']} {r['reason']:12s} t={r['time_seconds']:.3f}s err={err:.3e}", flush=True)
open("/work/work_tmp/test_mcap.json", "w").write(json.dumps(out, indent=2))
