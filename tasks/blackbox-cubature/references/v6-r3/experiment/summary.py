"""Aggregate matched errors by dimension, never choose by individual truth."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from public import COUNTS, DIMS, RAW


def score(g, g0):
    if g >= 0.:
        return min(100., 50 + 25 * g)
    if g0 >= 0:
        raise ValueError("MC has not established the lower anchor")
    return max(0., 50 * (g - g0) / (-g0))


def read(split, tag):
    rows = [json.loads(line) for line in (RAW / f"{split}-{tag}.jsonl").read_text().splitlines()]
    keyed = {r["slot"]: r for r in rows}
    if len(rows) != len(keyed):
        raise ValueError("Duplicate observation in a run")
    return keyed


def average(values):
    return float(np.mean(values))


def compute(split, tag, dims, fallbacks=()):
    anchor = read(split, "r2")
    mc = read(split, "mc")
    method = read(split, tag)
    labels = sorted(set().union(*(r["e"] for r in method.values())))
    if not labels:
        raise RuntimeError("No successful estimates; check protocol failures")
    out = {}
    for label in labels:
        rng = np.random.default_rng(18471)
        folded = np.random.default_rng(10717)
        gains = []
        mcs = []
        by_dim = {}
        resamples = []
        rows = []
        for d in dims:
            keys = sorted(k for k, r in anchor.items() if r["d"] == d)
            assert len(keys) == COUNTS[split]
            assert all(anchor[k]["ok"] and mc[k]["ok"] for k in keys)
            test = [anchor[k] if d in fallbacks else method[k] for k in keys]
            assert all(mc[k]["d"] == d and r["d"] == d for k, r in zip(keys, test))
            name = "r2" if d in fallbacks else label
            e = np.array([r["e"][name] if r["ok"] else 0. for r in test])
            e2 = np.array([anchor[k]["e"]["r2"] for k in keys])
            e0 = np.array([mc[k]["e"]["mc"] for k in keys])
            g = np.clip(e2 - e, -2., 2.)
            g0 = np.clip(e2 - e0, -2., 2.)
            gains.append(average(g))
            mcs.append(average(g0))
            ci = rng.choice(g, size=(10000, len(g))).mean(axis=1)
            resamples.append(ci)
            by_dim[d] = dict(n=len(keys), e=average(e), e2=average(e2), e0=average(e0),
                             g=average(g), g0=average(g0), wins=int(np.sum(g > 0.)),
                             interval=np.quantile(ci, [.025, .975]).tolist(),
                             worst=max(r["seconds"] for r in test))
            if split == "samples":
                by_dim[d]["halves"] = [average(a) for a in np.split(folded.permutation(g), 2)]
                diagnostics = [r.get("diagnostics") for r in test if r.get("diagnostics")]
                if diagnostics:
                    by_dim[d]["diagnostics"] = {k: average([r[k] for r in diagnostics])
                                                for k in diagnostics[0]}
            rows.extend(test)
        gain, g0 = average(gains), average(mcs)
        fails = sum(not r["ok"] for r in rows)
        out[label] = dict(dims=by_dim, n=len(rows), failures=fails, G=gain, G0=g0,
                          e=average([v["e"] for v in by_dim.values()]),
                          score=0. if fails else score(gain, g0),
                          interval=np.quantile(np.mean(resamples, axis=0), [.025, .975]).tolist(),
                          max_seconds=max(r["seconds"] for r in rows),
                          total_seconds=sum(r["seconds"] for r in rows),
                          max_queries=max(r["used"] for r in rows),
                          max_batch=max(r["batch"] for r in rows),
                          oracle_queries=sum(r["misses"] for r in rows))
    return out


def print_summary(split, tag, dims=DIMS, fallbacks=()):
    out = compute(split, tag, dims, fallbacks)
    print(f"{split} / {tag} G>=0:50+25G; G<0:max(0,50(G-G0)/(-G0)); failure:0")
    for i, (label, result) in enumerate(out.items()):
        print(f"{label}: n={result['n']} e={result['e']:.5f} G={result['G']:.5f} "
              f"G0={result['G0']:.5f} score={result['score']:.3f}/100 "
              f"CI95(G)=[{result['interval'][0]:.4f},{result['interval'][1]:.4f}] "
              f"failed={result['failures']} max_s={result['max_seconds']:.2f} "
              f"sum_s={result['total_seconds']:.1f} q={result['max_queries']}/{result['max_batch']}")
        for d, r in result["dims"].items():
            halves = ", ".join(f"{t:+.3f}" for t in r.get("halves", []))
            print(f"  d{d}: e/e2/e0={r['e']:.4f}/{r['e2']:.4f}/{r['e0']:.4f}"
                  f" g={r['g']:+.4f} g0={r['g0']:+.4f} wins={r['wins']} "
                  f"max_s={r['worst']:.2f} {halves}")
            if not i and "diagnostics" in r:
                print("   " + " ".join(f"{k}={v:.4g}" for k, v in r["diagnostics"].items()))
    suffix = "-retained" if fallbacks else ""
    (RAW / f"{split}-{tag}{suffix}.summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--split", choices=COUNTS, default="samples")
    p.add_argument("--dims", type=int, choices=DIMS, nargs="+", default=DIMS)
    p.add_argument("--retain", type=int, choices=DIMS, nargs="+", default=())
    args = p.parse_args()
    if not os.environ.get("LEASE_CPUSET"):
        p.error("use the grade broker")
    for t in args.tags:
        print_summary(args.split, t, args.dims, args.retain)
