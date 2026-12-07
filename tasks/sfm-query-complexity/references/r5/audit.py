#!/usr/bin/env python3
"""Public, evaluator-only cross-checks. Not imported by the solver."""
import hashlib
import json
import math
import sys

from sweep import HERE, V4, SFMOracle, aggregate, np


def wide_lower_bound(n):
    gamma=2.**-28
    eta=4*math.sqrt(gamma)
    log_c=math.log1p(gamma)-2*math.log1p(-eta)
    neg_log_delta=20*(100*math.log(2)+math.log(n+1))
    return 1+math.floor((2*neg_log_delta-math.log(2*gamma))/log_c)


def main():
    prereg=(HERE/"SELECTION.md").read_bytes().split(b"\n## 4. Measurements")[0]
    assert hashlib.sha256(prereg).hexdigest()=="81fa1a630ae7cdda1afebdda69616b6107a61f63cde672af7545ec8c116da6a9"
    def report(path):
        return json.loads(path.read_text())["results"]
    direct,=report(HERE/"sweep_results_public.json")
    replay,=report(HERE/"replay_public.json")
    controls=report(HERE/"controls_public.json")
    archive=report(HERE.parent/"r4/sweep_results_public.json")
    en_keys=("id","ok","queried","subset","f_hat","smoothed_log_error")
    for a,b in zip(direct["rows"],replay["rows"],strict=True):
        assert all(a[k]==b[k] for k in en_keys)
        assert a["ok"] and a["queried"]==a["budget"] and a["status"]=="budget"
        assert a["thin"]==a["arcs"]==0 and b["wall_s"]<5
    assert direct["E60"].hex()==replay["E60"].hex()
    for r,tag in zip(controls,("CJK_18_fh_sing_r0_cf","anchor_r1_weak"),strict=True):
        ref=next(x for x in archive if x["id"]==tag)
        assert r["E60"]==ref["E60"]
        assert all(a["ok"] and a["id"]==b["id"] and a["smoothed_log_error"]==b["smoothed_log_error"]
                   for a,b in zip(r["rows"],ref["rows"],strict=True))
    margins=[]
    for split in ("samples","public"):
        for inst in json.loads((V4/f"data/{split}/instances.json").read_text())["instances"]:
            o=SFMOracle(inst)
            assert o.instance_sha256==inst["instance_sha256"]
            n=inst["n"]
            h0=o.eval_mask(np.zeros(n,dtype=bool))
            margins.append(float(np.min(o.eval_batch(np.eye(n,dtype=bool)))-h0))
    assert len(margins)==60 and min(margins)>0
    print("Preregistration, 60 candidate replays, 120 baseline errors and 60 fingerprints match.")
    print("Smallest singleton margin over h(empty) across all cases:",min(margins))
    for n in (160,384):
        k=wide_lower_bound(n)
        print(f"n={n}: before first thin, at least {k:,} wide rows; normals alone {k*n*8/2**30:.4f} GiB.")
    if "--full" in sys.argv:
        high,=report(HERE/"unlimited_query_public.json")
        rows=high["rows"]
        for r in rows:
            assert r["ok"] and r["status"]=="cpu_censored" and r["thin"]==0 and r["cpu_s"]>=60
        assert high["E60"]==aggregate(rows)["raw_error"]
        ranges={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in ("queried","wide","cpu_s","wall_s")}
        summary=dict(description="Unlimited EO, 60 process-CPU seconds per case; measured incumbent, not a certificate",
                     instances=len(rows),normal_terminations=sum(r["status"] not in ("budget","cpu_censored") for r in rows),
                     completed_schedule_E60=None,cpu_censored=sum(r["status"]=="cpu_censored" for r in rows),
                     incumbent_E60=high["E60"],task_budget_E60=direct["E60"],
                     observed_error_reduction=direct["E60"]-high["E60"],
                     zero_measured_error=sum(r["smoothed_log_error"]==0 for r in rows),
                     fresh_queries_total=sum(r["queried"] for r in rows),cpu_seconds_total=sum(r["cpu_s"] for r in rows),
                     ranges=ranges,incumbent_family_means=high["families"])
        print(json.dumps(summary,indent=2))
        if "--save-summary" in sys.argv:
            (HERE/"full_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
