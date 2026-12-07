#!/usr/bin/env python3
"""Public-only paired benchmark: direct sweep, independent wire replay, controls, full-query diagnostic."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
V4 = HERE.parents[1] / "versions/v4"
sys.path[:0] = [str(HERE/"strong"), str(V4/"generation")]
from graph import bits
from sfm_core import SFMOracle, aggregate, smoothed_log_error, subset_to_mask, unpack_masks_b64
from solve import Session, run

EN = "EN26_det_published"
EXEC = {EN: HERE/"strong", "CJK14": HERE.parent/"r4/strong", "weak": HERE.parent/"r1/weak"}
FILES = {"task":"sweep_results_public.json", "replay":"replay_public.json",
         "controls":"controls_public.json", "full":"unlimited_query_public.json"}


def expired(*_):
    raise TimeoutError("per-case wall limit exceeded")


def wire(inst, oracle, name, limit):
    n, budget = inst["n"], inst["budget"]
    q, subset = 0, None
    with subprocess.Popen(["./run.sh"], cwd=EXEC[name], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"}) as p:
        def send(obj):
            p.stdin.write(json.dumps(obj)+"\n")
            p.stdin.flush()
        try:
            send(dict(op="init",n=n,budget=budget,id=inst["id"],time_limit_s=limit))
            for line in p.stdout:
                msg = json.loads(line)
                if msg["op"] == "result":
                    subset = msg["subset"]
                    subset_to_mask(subset,n)
                    break
                if msg["op"] != "eval_bits":
                    raise ValueError(f"unexpected message: {msg['op']}")
                b = msg["count"]
                if type(b) is not int or b <= 0 or q+b > budget:
                    raise ValueError("invalid batch count")
                masks = unpack_masks_b64(msg["bits_b64"],b,n)
                q += b
                send(dict(op="values",values=oracle.eval_batch(masks).tolist()))
            p.stdin.close()
            if p.wait() != 0 or subset is None or p.stdout.read():
                raise ValueError("invalid exit or stray output")
        finally:
            if p.poll() is None:
                p.kill()
    return subset,q


def one(job):
    inst,name,mode,cpu_limit,limit,decimal_audit = job
    n,budget = inst["n"],inst["budget"]
    oracle = SFMOracle(inst)
    if oracle.instance_sha256 != inst["instance_sha256"]:
        raise RuntimeError(f"regenerated oracle fingerprint mismatch: {inst['id']}")
    base = {k:inst[k] for k in ("id","split","family","regime","n","budget","f_star")}
    t0, c0 = time.monotonic(), time.process_time()
    stats, q, subset, status, reason = {},0,None,None,None
    fhat, err = None, 1.
    try:
        if mode != "full":
            signal.signal(signal.SIGALRM,expired)
            signal.setitimer(signal.ITIMER_REAL,limit)
        if mode in ("full","task"):
            def raw(packed,count):
                a = np.frombuffer(packed,np.uint8).reshape(count,-1)
                return oracle.eval_batch(np.unpackbits(a,axis=1,bitorder="little")[:,:n].astype(bool))
            s = Session(n,None if mode=="full" else budget,raw,cpu_limit if mode=="full" else None,
                        Decimal if decimal_audit else float)
            try:
                status = run(s)
            finally:
                stats,q,subset = s.stats,s.used,list(bits(s.witness))
        else:
            subset,q = wire(inst,oracle,name,limit)
            status = "protocol_result"
        fhat = oracle.eval_mask(subset_to_mask(subset,n))
        err = smoothed_log_error(fhat,inst["f_star"])
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    return {**base, "ok":reason is None, "status":status, "reason":reason, "queried":q,
            "wall_s":time.monotonic()-t0, "cpu_s":time.process_time()-c0,
            "f_hat":fhat,"smoothed_log_error":err, "subset":subset, **stats}


def report(name, rows):
    agg = aggregate(rows)
    return dict(id=name, E60=agg["raw_error"], cells=agg["families"],
                families={k:v["mean_smoothed_log_error"] for k,v in agg["families"].items()},
                **{f"E_{s}":aggregate([r for r in rows if r["split"]==s])["raw_error"]
                   for s in ("samples","public")},
                **{s:aggregate([r for r in rows if r["regime"]==s])["raw_error"]
                   for s in ("tight","moderate")},
                failures=sum(not r["ok"] for r in rows),max_wall_s=max(r["wall_s"] for r in rows),
                total_wall_s=sum(r["wall_s"] for r in rows),rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode",choices=FILES,default="task")
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--full-cpu-seconds",type=float,default=60,
                    help="diagnostic only; 0 means no EO/time/iteration ceiling")
    ap.add_argument("--full-decimal",action="store_true",
                    help="unscored arithmetic audit: same equations with a wider exponent/significand")
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    if args.full_decimal and (args.mode!="full" or args.out is None):
        ap.error("--full-decimal requires --mode full and a separate --out file")
    out = args.out or HERE/FILES[args.mode]
    samples,public = [json.loads((V4/f"data/{split}/instances.json").read_text())["instances"]
                      for split in ("samples","public")]
    assert len(samples)==12 and len(public)==48
    cases = samples+public
    archive = json.loads((HERE.parent/"r4/sweep_results_public.json").read_text())["results"]
    frozen = next(z for z in archive if z["id"]=="CJK_18_fh_sing_r0_cf")
    limits = {r["id"]:min(15.,max(5.,1.5*r["wall_s"])) for r in frozen["rows"]}
    t = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in (("CJK14","weak") if args.mode=="controls" else (EN,)):
            jobs = [(i,name,args.mode,args.full_cpu_seconds or None,limits[i["id"]],args.full_decimal)
                    for i in cases]
            rows = []
            for r in pool.map(one,jobs):
                rows.append(r)
                print(name,r["id"],r["status"],r["queried"],r["smoothed_log_error"],
                      f"{r['wall_s']:.3f}s",r["reason"] or "",flush=True)
            results.append(report(name,rows))
    payload = dict(task="sfm-query-complexity-v4", mode=args.mode,instances_count=60,
                   workers=args.workers,numpy=np.__version__,elapsed_s=time.monotonic()-t,
                   arithmetic="Decimal" if args.full_decimal else "binary64",
                   diagnostic_cpu_limit_s=(args.full_cpu_seconds or None) if args.mode=="full" else None,
                   results=results)
    out.write_text(json.dumps(payload,indent=1,allow_nan=False)+"\n")
    for r in results:
        print(f"{r['id']}: E60={r['E60']:.12f}, failures={r['failures']}",flush=True)
    if args.mode=="replay":
        old=json.loads((HERE/FILES["task"]).read_text())["results"][0]
        for a,b in zip(old["rows"],results[0]["rows"],strict=True):
            if not (a["ok"] and b["ok"] and all(a[k]==b[k] for k in
                    ("id","subset","queried","f_hat","smoothed_log_error"))):
                raise AssertionError(f"replay mismatch: {a['id']}, {b['id']}")
        assert old["E60"].hex()==results[0]["E60"].hex()
        print("Replayed all 60: identical witnesses, query counts, f_hat, errors and E60.")


if __name__=="__main__":
    main()
