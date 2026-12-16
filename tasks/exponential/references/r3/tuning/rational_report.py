"""Audit a completed rational-only public timing, including the tenfold margin.

Pass the label used with exp-r3-eval.py. This reads only that public suite,
its own request errors and the public manifest. Panel ratios are diagnostics,
not calibrated task scores.
"""
import json
import math
from pathlib import Path
import re
import sys


def audit(label):
    if not re.fullmatch(r"rational[-_a-z0-9]+", label):
        raise ValueError("expected a rational public evaluation label")
    summary = json.loads((Path(__file__).parent / "evals" / f"{label}.json").read_text())
    if summary["label"] != label or summary["missing_shards"] or summary["status"] != "ok":
        raise ValueError("not a complete public evaluation")
    store = Path("var/stores/store-public-exp2")
    suite = json.loads((store / "suites" / f'{summary["suite"]}.json').read_text())
    if (suite["submission"] != summary["submission"] or suite["reference"]
            or suite["task"] != "exponential-v3" or len(suite["shards"]) != 1):
        raise ValueError("expected this member's single public shard")
    job = suite["shards"][0]["job"]
    grade = store / "results" / job / "grade" / "evaluation.json"
    report = json.loads(grade.read_text())
    cases = json.loads(Path(".runtime-exp3-public/data/manifest.json").read_text())["cases"]
    rows = summary["rows"]
    if len(cases) != 43 or set(report["aggregates"]) != set(rows) or set(rows) != {c["id"] for c in cases}:
        raise ValueError("unexpected public cases")
    errors = []
    counts = {case: 0 for case in rows}
    for row in report["runs"]:
        counts[row["id"]] += 1
        if not row["valid"] or len(row["errors"]) != row["request_count"]:
            raise ValueError(f'incomplete public case: {row["id"]}')
        for request, error in enumerate(row["errors"], 1):
            e = error["scaled_error"]
            if e is None or not math.isfinite(e):
                raise ValueError("invalid scaled error")
            errors.append((e, row["id"], row["repeat"], request))
    if len(set(counts.values())) != 1 or not errors:
        raise ValueError("unbalanced public repeats")
    for case, aggregate in report["aggregates"].items():
        row = rows[case]
        if (not aggregate["all_repeats_valid"] or not row["valid"] or counts[case] != aggregate["repeat_count"]
                or row["seconds"] != aggregate["time_seconds"] or not row["r2_best_seconds"]
                or not math.isclose(row["seconds"] / row["r2_best_seconds"], row["ratio_r2"])):
            raise ValueError(f"public timing mismatch: {case}")

    def gains(ids):
        ratios = [rows[x]["ratio_r2"] for x in ids]
        if any(not r or r <= 0 or not math.isfinite(r) for r in ratios):
            raise ValueError("incomplete reference comparison")
        return dict(cases=len(ids), faster=sum(r < 1 for r in ratios),
                    faster_by_10pct=sum(r < .9 for r in ratios),
                    panel_ratio=math.exp(sum(math.log(min(1, r)) for r in ratios) / len(ids)))

    scored = [c["id"] for c in cases if c["role"] == "scored"]
    full = gains(list(rows))
    scored_only = gains(scored)
    if not math.isclose(full["panel_ratio"], summary["panel_gain_r2"]):
        raise ValueError("public gain mismatch")
    result = dict(label=label, suite=suite["id"], repeats=next(iter(counts.values())),
                  requests_checked=len(errors), worst_error_case_repeat_request=max(errors),
                  margin_pass=max(errors)[0] < .1, all_cases=full, scored_only=scored_only,
                  timing_pass=scored_only["faster_by_10pct"] > 0 and scored_only["panel_ratio"] < 1,
                  peak_bytes=max(r["memory_bytes"] for r in rows.values()))
    print(json.dumps(result, indent=2))
    for case in scored:
        row = rows[case]
        if row["ratio_r2"] < 1:
            print(f'{case}: {row["seconds"]:.6g}s vs {row["r2_best_member"]} '
                  f'{row["r2_best_seconds"]:.6g}s; ratio {row["ratio_r2"]:.6g}')
    return result


if __name__ == "__main__":
    result = audit(sys.argv[1])
    raise SystemExit(0 if result["margin_pass"] and result["timing_pass"] else 1)
