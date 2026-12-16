"""Verify paired run coverage and export aggregate public measurements only."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from extra import TESTS
from public import COUNTS, DIMS, IMAGE, R3, SOURCES, single_cpu
from summary import compute, read


def solver_id():
    digest = hashlib.sha256()
    for path in sorted(SOURCES["r3"].iterdir()):
        if path.suffix in (".py", ".sh"):
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def round_numbers(data):
    if isinstance(data, dict):
        return {k: round_numbers(v) for k, v in data.items()}
    if isinstance(data, (tuple, list)):
        return [round_numbers(v) for v in data]
    if isinstance(data, float):
        return round(data, 8)
    return data


def main():
    single_cpu()
    assert (R3 / "FROZEN.md").is_file()
    sys.path.insert(0, str(SOURCES["r3"]))
    from parameters import CONFIG
    use = Counter()
    stats = {
        "image": IMAGE, "source_sha256": solver_id(), "config": CONFIG,
        "metric": "e=clip(log10(abs(est-I)/abs(I)),-15,0); g=clip(e_r2-e,-2,2); "
                  "G=mean_d(mean(g|d)); G0=G(MC)",
        "mapping": "failure:0; G>=0:50+25*G; G<0:max(0,50*(G-G0)/(-G0))",
        "interval": "95% percentile; 10000 paired, dimension-stratified resamples of g",
    }
    timed = []
    samples = {}
    for split, n in COUNTS.items():
        measurements = {}
        for name in ("mc", "r2", "r3"):
            records = read(split, name)
            assert set(records) == set(range(n * len(DIMS)))
            assert Counter(r["d"] for r in records.values()) == {d: n for d in DIMS}
            measurements[name] = compute(split, name, DIMS)[name]
            timed.extend(records.values())
            for i, rec in records.items():
                use[split, i] += rec["misses"]
            if split == "samples":
                samples[name] = records
        stats[split] = measurements

    trials = {}
    for tag in ("T1", "T2", "E3", "T3", "T4"):
        dims = TESTS.get(tag, DIMS)
        keep = tuple(d for d in DIMS if d not in dims)
        records = samples[tag] = read("samples", tag)
        assert Counter(r["d"] for r in records.values()) == {d: 8 for d in dims}
        for i, rec in records.items():
            use["samples", i] += rec["misses"]
        timed.extend(records.values())
        trial = dict(tested=dims, r2_for=keep, n=len(records),
                     failures=sum(not r["ok"] for r in records.values()),
                     seconds=sum(r["seconds"] for r in records.values()),
                     max_seconds=max(r["seconds"] for r in records.values()),
                     fresh_points=sum(r["misses"] for r in records.values()), estimates={})
        for method, scores in compute("samples", tag, DIMS, keep).items():
            trial["estimates"][method] = dict(
                e=scores["e"], G=scores["G"], G0=scores["G0"], score=scores["score"],
                gain_by_d={d: scores["dims"][d]["g"] for d in dims},
                halves={d: scores["dims"][d]["halves"] for d in dims})
        trials[tag] = trial
    stats["screens"] = trials

    delta = []
    for i, rec in samples["r3"].items():
        tag, label = CONFIG[rec["d"]]
        if label == "gauss":
            tag, label = "r2", "r2"
        if rec["ok"]:
            delta.append(abs(rec["e"]["r3"] - samples[tag][i]["e"][label]))
    assert all(r["used"] <= 2048 and r["batch"] <= 512 for r in timed)
    assert max(delta) < 1.e-8, "Cold run differs from the selected sample stream"
    assert max(use["samples", i] for i in range(32)) <= 2**18
    stats["audit"] = dict(sessions=len(timed), failures=sum(not r["ok"] for r in timed),
                          total_timed_seconds=sum(r["seconds"] for r in timed),
                          max_timed_seconds=max(r["seconds"] for r in timed),
                          charged_points=sum(r["used"] for r in timed),
                          actual_points=sum(use.values()),
                          max_actual_per_sample=max(use["samples", i] for i in range(32)),
                          max_cold_sample_delta_e=max(delta))
    target = Path(R3) / "PUBLIC.json"
    target.write_text(json.dumps(round_numbers(stats), indent=2, allow_nan=False) + "\n")
    print("Verified:", stats["audit"])


if __name__ == "__main__":
    main()
