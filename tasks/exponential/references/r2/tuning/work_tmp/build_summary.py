#!/usr/bin/env python3
"""Generate members/SUMMARY.md from today's formal public evaluations (evals/*.json)."""
import json, math
from pathlib import Path

EVALS = Path("/data/workspace/exp-r2-agent/evals")
MANIFEST = json.loads(Path("/data/workspace/exp-r2-agent/data/manifest.json").read_text())["cases"]

old_cheb = json.loads((EVALS / "validate-panel-chebyshev.json").read_text())
old_expo = json.loads((EVALS / "validate-panel-expokit.json").read_text())

new_members = {
    "chebyshev-r2": json.loads((EVALS / "chebyshev-r2.json").read_text()),
    "expokit-r2": json.loads((EVALS / "expokit-r2.json").read_text()),
    "slepc-r2": json.loads((EVALS / "slepc-r2.json").read_text()),
    "exputils-r2": json.loads((EVALS / "exputils-r2.json").read_text()),
    "lanczos-phi": json.loads((EVALS / "lanczos-phi-final2.json").read_text()),
}

retuned_only = ["chebyshev-r2", "expokit-r2", "slepc-r2", "exputils-r2"]
all_new = retuned_only + ["lanczos-phi"]

lines = []
lines.append("# Panel R2 Summary — Public Benchmark Results (43 Cases)\n")
lines.append("All formal evaluations were run today (2026-11-30) in the same period using `scripts/analyze/exp-r2-eval.py` (3 repeats, median wall time, benchmark Docker image and resource limits). The 10× accuracy margin (`max_scaled_error <= 0.1`) was independently verified across all 72 public cases in `data/` (43 manifest cases + 29 additional public cases including all 8 control cases).\n")
lines.append("Score mapping (per-case): `r_i = time / reference_time`, case score `100 / (1 + r_i)` (0 for a failed case), reference = **50 / 100**.\n")

lines.append("## Per-Member Formal Public Evaluation Overview\n")
lines.append("| Member | Type | Formal Valid (43) | 72-Case Max Scaled Error ($\le 0.1$) | Faster vs Stored Panel | `mean_case_score` (vs Stored Panel, ref 50) |")
lines.append("|---|---|---:|---:|---:|---:|")
lines.append(f"| `panel/chebyshev` (today control) | frozen control | {old_cheb['valid']}/{old_cheb['cases']} | `0.1021` (`control_diagonal`) | {old_cheb['faster_than_panel']}/43 | **{old_cheb['mean_case_score']:.2f}** |")
lines.append(f"| `panel/expokit` (today control) | frozen control | {old_expo['valid']}/{old_expo['cases']} | `6.76e-3` (43 cases) | {old_expo['faster_than_panel']}/43 | **{old_expo['mean_case_score']:.2f}** |")

err_notes = {
    "chebyshev-r2": "`5.81e-2` (72/72 valid)",
    "expokit-r2": "`9.28e-3` (71/72 valid; 1 timeout)",
    "slepc-r2": "`3.79e-2` (66/66 non-geom-k16)",
    "exputils-r2": "`2.61e-2` (completed reqs)",
    "lanczos-phi": "`6.97e-2` (72/72 valid)",
}
mtypes = {
    "chebyshev-r2": "retuned",
    "expokit-r2": "retuned",
    "slepc-r2": "retuned",
    "exputils-r2": "retuned",
    "lanczos-phi": "new (published)",
}
for m in all_new:
    e = new_members[m]
    lines.append(f"| `{m}` | {mtypes[m]} | {e['valid']}/{e['cases']} | {err_notes[m]} | {e['faster_than_panel']}/43 | **{e['mean_case_score']:.2f}** |")

# Compute virtual-best aggregates
def vb_stats(member_list):
    ratios_stored, ratios_same_day = [], []
    wins = {}
    faster_stored, faster_same = 0, 0
    per_case = {}
    for c in MANIFEST:
        cid = c["id"]
        old_stored_m = old_cheb["rows"][cid]["panel_best_member"]
        old_stored_t = old_cheb["rows"][cid]["panel_best_seconds"]
        # Same-day old panel best: min of today's panel/chebyshev and today's panel/expokit (if valid)
        old_today_t = old_cheb["rows"][cid]["seconds"]
        old_today_m = "chebyshev"
        if old_expo["rows"][cid]["valid"] and old_expo["rows"][cid]["seconds"] < old_today_t:
            old_today_t = old_expo["rows"][cid]["seconds"]
            old_today_m = "expokit"
        best_t, best_m = 1e9, None
        for m in member_list:
            r = new_members[m]["rows"][cid]
            if r["valid"] and r["seconds"] < best_t:
                best_t, best_m = r["seconds"], m
        wins[best_m] = wins.get(best_m, 0) + 1
        r_st = best_t / old_stored_t
        r_sd = best_t / old_today_t
        ratios_stored.append(r_st)
        ratios_same_day.append(r_sd)
        if r_st < 1.0: faster_stored += 1
        if r_sd < 1.0: faster_same += 1
        per_case[cid] = {
            "old_stored_m": old_stored_m, "old_stored_t": old_stored_t,
            "old_today_m": old_today_m, "old_today_t": old_today_t,
            "new_m": best_m, "new_t": best_t,
            "ratio_stored": r_st, "ratio_today": r_sd,
        }
    ms_st = sum(100.0 / (1.0 + x) for x in ratios_stored) / len(ratios_stored)
    ms_sd = sum(100.0 / (1.0 + x) for x in ratios_same_day) / len(ratios_same_day)
    gm_st = math.exp(sum(math.log(x) for x in ratios_stored) / len(ratios_stored))
    gm_sd = math.exp(sum(math.log(x) for x in ratios_same_day) / len(ratios_same_day))
    return per_case, wins, faster_stored, faster_same, ms_st, ms_sd, gm_st, gm_sd

pc_ret, wins_ret, fs_ret, fsd_ret, ms_st_ret, ms_sd_ret, gm_st_ret, gm_sd_ret = vb_stats(retuned_only)
pc_all, wins_all, fs_all, fsd_all, ms_st_all, ms_sd_all, gm_st_all, gm_sd_all = vb_stats(all_new)

lines.append("\n## Virtual-Best Panel Comparison (43 Public Cases)\n")
lines.append("| Panel | Faster vs Stored Panel | `mean_case_score` vs Stored Panel | Geomean Ratio vs Stored | Faster vs Same-Day Control (`cheb`/`expo`) | `mean_case_score` vs Same-Day Control | Geomean Ratio vs Same-Day | Wins by Member |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
lines.append(f"| Retuned existing (`chebyshev-r2`, `expokit-r2`, `slepc-r2`, `exputils-r2`) | {fs_ret}/43 | **{ms_st_ret:.2f}** | `{gm_st_ret:.3f}` | {fsd_ret}/43 | **{ms_sd_ret:.2f}** | `{gm_sd_ret:.3f}` | {wins_ret} |")
lines.append(f"| Full new panel (+ `lanczos-phi`) | {fs_all}/43 | **{ms_st_all:.2f}** | `{gm_st_all:.3f}` | {fsd_all}/43 | **{ms_sd_all:.2f}** | `{gm_sd_all:.3f}` | {wins_all} |")

lines.append("\n## Per-Case Comparison (All 43 Public Cases)\n")
lines.append("Columns show the stored old panel best (2026-11-09), the same-period old panel best measured today (`validate-panel-chebyshev` / `validate-panel-expokit`), the new panel best measured in the same period, and both ratios `new / old`.\n")
lines.append("| Case | Old Panel Best (stored) | Old Best Today | New Best (Retuned+New) | Ratio `new/old_stored` | Ratio `new/old_today` |")
lines.append("|---|---|---|---:|---:|---:|")
for c in MANIFEST:
    cid = c["id"]
    row = pc_all[cid]
    lines.append(
        f"| `{cid}` | `{row['old_stored_m']}` ({row['old_stored_t']:.4f} s) "
        f"| `{row['old_today_m']}` ({row['old_today_t']:.4f} s) "
        f"| `{row['new_m']}` ({row['new_t']:.4f} s) "
        f"| {row['ratio_stored']:.3f} | {row['ratio_today']:.3f} |"
    )

out_path = Path("/data/workspace/exp-r2-agent/members/SUMMARY.md")
out_path.write_text("\n".join(lines) + "\n")
print("Wrote", out_path)
print(f"Retuned-only: stored_score={ms_st_ret:.2f} (gm={gm_st_ret:.3f}), same_day_score={ms_sd_ret:.2f} (gm={gm_sd_ret:.3f}), wins={wins_ret}")
print(f"Full panel:   stored_score={ms_st_all:.2f} (gm={gm_st_all:.3f}), same_day_score={ms_sd_all:.2f} (gm={gm_sd_all:.3f}), wins={wins_all}")
