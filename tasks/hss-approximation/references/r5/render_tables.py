"""Reproduce the numeric tables in SELECTION.md §4 from public run records."""
import argparse
import contextlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = ("suitesparse_schur", "matern_kernel", "bie_kernel", "convdiff_exp",
            "frac_laplacian", "adversarial_coupled")


def main():
    cases = json.loads((HERE / "sweep_results_public.json").read_text())["results"]
    cases += [json.loads((HERE / "packet_public.json").read_text())]
    print("### Every run: splits, budgets, actual spend and timing\n")
    print("`full` has its own enlarged oracle ceiling; `>Q` counts violations of the *task* ceiling, not failures of that diagnostic. Wall is the sum and maximum of case wall times, in seconds; reference/challenger commands include JSONL startup and I/O, whereas grid rows use r3's in-process convention.\n")
    print("| Protocol / p | E60 | samples12 | public48 | tight | moderate | queries min–max | >Q | fail | wall sum / max (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in cases:
        rows = r["rows"]
        counts = [x["queried"] for x in rows]
        over = sum(x["queried"] > x["budget"] for x in rows)
        print(f"| `{r['id']}` | {r['E_60']:.8f} | {r['E_sam12']:.6f} | {r['E_pub48']:.6f} | "
              f"{r['tight']:.6f} | {r['moderate']:.6f} | {min(counts)}–{max(counts)} | {over} | "
              f"{r['failures']} | {r['sum_case_s']:.2f} / {r['max_case_s']:.3f} |")
    print("\n### Every family × regime cell\n")
    print("Each cell is **tight / moderate**, five cases per side. The family mean is their arithmetic mean; unrounded means are in the JSON records.\n")
    print("| Protocol / p | Schur | Matérn | BIE | convection–diffusion | fractional Laplacian | coupled |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in cases:
        cells = [r["families"][f]["regimes"] for f in FAMILIES]
        print(f"| `{r['id']}` | " + " | ".join(f"{c['tight']:.4f} / {c['moderate']:.4f}" for c in cells) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace only the generated table suffix")
    if parser.parse_args().write:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main()
        doc = HERE / "SELECTION.md"
        prefix = doc.read_text().split("\n### Every run: splits, budgets, actual spend and timing\n")[0]
        doc.write_text(prefix.rstrip() + "\n\n" + buf.getvalue())
    else:
        main()
