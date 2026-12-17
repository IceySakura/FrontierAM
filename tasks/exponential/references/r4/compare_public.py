"""Case-level public human r3 comparisons, without mutating a Store.

Read exactly the human public suites from r3/public-members.json and the
retained public panel in exp-r3-eval.py via the public exp2_parts layout.
No suite enumeration, submission lookup or other result access.
"""

import argparse
import collections
import importlib.util
import json
import os
import statistics

from bench import FEEDBACK, HERE, ROOT


STORE = ROOT / "var/stores/store-public-exp2"
BASELINE = "suite-exponential-v2-20261109T080413Z-5a0343"
RETAINED = ("kiops", "expmv", "scipy", "exputils")
ORIGINAL = HERE.parent / "r3/public-members.r3.json"
PUBLIC = json.loads((ORIGINAL if ORIGINAL.is_file() else HERE.parent / "r3/public-members.json").read_text())["members"]
assert set(PUBLIC) == {"lanczos-phi", "chebyshev-r2", "expokit-r2", "slepc-r2", "rational"}
_spec = importlib.util.spec_from_file_location(
    "public_scoring", ROOT / ".runtime-exp3-public/public/tools/scoring.py")
SCORING = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SCORING)


def read_times():
    # Mirrors arena.public_eval.exp2_parts; constructing Store would mkdir.
    values = {case["id"]: {} for case in FEEDBACK}
    scenarios = {case["id"]: case["scenario"] for case in FEEDBACK}
    missing = []
    for member, suite in [("baseline", BASELINE), *PUBLIC.items()]:
        path = STORE / "suites" / (suite + ".json")
        if not path.is_file():
            missing.append(member)
            continue
        found = set()
        slots = {m: m for m in RETAINED} if member == "baseline" else {"candidate": member}
        for shard in json.loads(path.read_text())["shards"]:
            path = STORE / "results" / shard["job"] / "grade/metrics.json"
            if not path.is_file():
                missing.append(member)
                continue
            parts = json.loads(path.read_text())["parts"]
            for key, target in slots.items():
                part = parts.get(key)
                if not part:
                    continue
                found.add(target)
                if part.get("status") != "ok":
                    continue
                for case, agg in part["aggregates"].items():
                    if case not in values:
                        continue
                    if not SCORING.validate_measurement(agg, scenario=scenarios[case])["valid"]:
                        continue
                    seconds = agg.get("time_seconds")
                    if seconds and seconds > 0:
                        values[case][target] = (seconds, agg.get("repeat_count"))
        missing.extend(sorted(set(slots.values()) - found))
    if missing:
        print("Incomplete public human evidence:", sorted(set(missing)))
        return None
    return values


def nested(pairs):
    groups = collections.defaultdict(list)
    for case, value in pairs:
        key = tuple(case[k] for k in ("precision", "scenario", "family", "mother"))
        groups[key].append(value)
    for _ in range(4):
        parents = collections.defaultdict(list)
        for key, values in groups.items():
            parents[key[:-1]].append(statistics.mean(values))
        groups = parents
    return statistics.mean(groups[()])


def compare(values, run, column, output):
    if (run["protocol"] != "exponential-v3 public sealed Docker feedback"
            or run["status"] != "ok" or run["missing_shards"] or len(run["rows"]) != len(FEEDBACK)):
        raise ValueError("cannot compare dev harness times or incomplete evidence with the sealed panel")
    rows = {}
    scores = []
    ratios = []
    for case in FEEDBACK:
        name = case["id"]
        parts = values[name]
        if not parts:
            raise ValueError("no qualified panel timing: " + name)
        member = min(parts, key=lambda m: parts[m][0])
        ref, repeats = parts[member]
        samples = run["rows"][name][column]
        if len(samples) != run["repeats"] or not all(s["status"] == "ok" for s in samples):
            raise ValueError("incomplete public evidence: " + name)
        agg = run["aggregates"][name]
        if not SCORING.validate_measurement(agg, scenario=case["scenario"])["valid"]:
            raise ValueError("candidate not qualified: " + name)
        time = agg["time_seconds"]
        if time != statistics.median(s["seconds"] for s in samples):
            raise ValueError("incorrect timing aggregate: " + name)
        r = time / ref
        row = {"role": case["role"], "seconds": time, "r3_member": member,
               "r3_seconds": ref, "r3_repeats": repeats, "ratio": r,
               "qualified_r3_members": len(parts),
               "max_scaled_error": max(s["scaled_max"] for s in samples)}
        if case["role"] == "scored":
            ratios.append(r)
            row["case_score"] = 100 / (1 + r)
            scores.append((case, row["case_score"]))
        rows[name] = row
        print(name, member, "r=%.4f" % r)
    assert len(scores) == 41 and len(rows) == 43
    summary = {
        "scope": "sealed public feedback only, not a formal score or recalibration",
        "suite": run["suite"],
        "human_public_suites": {"retained": BASELINE, **PUBLIC},
        "candidate_repeats": run["repeats"],
        "scored_cases": len(scores), "controls": len(rows) - len(scores),
        "faster": sum(r < 1 for r in ratios),
        "faster_over_10pct": sum(r < .9 for r in ratios),
        "geomean_ratio": statistics.geometric_mean(ratios),
        "panel_geomean_capped_ratio": statistics.geometric_mean(min(r, 1) for r in ratios),
        "nested_mean_ratio": nested([(c, rows[c["id"]]["ratio"]) for c, _ in scores]),
        "mapping": "r=T/T_ref; 100/(1+r), within mother then mothers/families/scenarios/precisions",
        "public_diagnostic_0_100": nested(scores),
    }
    print(json.dumps(summary, indent=1))
    output.write_text(json.dumps({**summary, "rows": rows}, indent=1, allow_nan=False) + "\n")


def main():
    if len(os.sched_getaffinity(0)) != 1 or os.nice(0) != 19:
        raise RuntimeError("requires the nice -n 19 pinned dev lease")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run")
    p.add_argument("--column", default="fused")
    args = p.parse_args()
    values = read_times()
    if values is None:
        return
    if not args.run:
        for case, vals in values.items():
            if vals:
                name = min(vals, key=lambda key: vals[key][0])
                print(case, len(vals), "qualified;", name, vals[name])
        return
    if not args.run.replace("-", "").isalnum():
        p.error("bad run label")
    path = HERE / "results" / (args.run + ".json")
    compare(values, json.loads(path.read_text()), args.column,
            path.with_name(args.run + "-vs-r3.json"))


if __name__ == "__main__":
    main()
