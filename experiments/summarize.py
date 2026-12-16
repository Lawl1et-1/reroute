"""Aggregate per-seed sweep CSVs into mean ± 95% CI tables.

Outputs (in the sweep directory):
    summary.csv       – every (lesion, severity, method, budget) cell, all metrics
    lesion_table.csv  – accuracy of f0 vs the damaged network per lesion
    summary.md        – human-readable tables used by the README

Usage:
    python experiments/summarize.py [--sweep results/sweep]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from reroute.metrics import summarize

METRICS = ["acc", "recovery", "kl_to_f0", "disagree_f0", "n_modified", "frac_modified", "w0_l2_alive", "w0_rel_alive", "w0_l2_full", "w0_cosine", "cka_h1", "cka_h2", "compute_used", "f0_acc", "damaged_acc"]
GROUP = ["lesion", "severity", "method", "budget"]
METHOD_ORDER = ["none", "global_ft", "local_ft", "random_subset_ft", "random_search", "retrain"]
BUDGET_ORDER = ["0.0", "0.01", "0.05", "0.1", "0.2", "0.3", "all"]


def load_runs(sweep: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in sorted((sweep / "runs").glob("seed_*.csv")):
        with open(p, encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def sort_key(r: dict[str, Any]) -> tuple:
    return (r["lesion"], float(r["severity"]), METHOD_ORDER.index(r["method"]), BUDGET_ORDER.index(r["budget"]))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(r: dict[str, Any], m: str, scale: float = 100.0, nd: int = 1) -> str:
    return f"{r[m + '_mean'] * scale:.{nd}f} [{r[m + '_lo'] * scale:.{nd}f}, {r[m + '_hi'] * scale:.{nd}f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/sweep")
    args = ap.parse_args()
    sweep = Path(args.sweep)
    runs = load_runs(sweep)
    seeds = sorted({int(r["seed"]) for r in runs})
    summ = sorted(summarize(runs, GROUP, METRICS), key=sort_key)
    write_csv(summ, sweep / "summary.csv")

    lesion_rows = [r for r in summ if r["method"] == "none"]
    write_csv([{k: r[k] for k in ["lesion", "severity", "n", "f0_acc_mean", "f0_acc_lo", "f0_acc_hi", "acc_mean", "acc_lo", "acc_hi"]} for r in lesion_rows], sweep / "lesion_table.csv")

    md = [f"# Sweep summary\n\n{len(seeds)} seeds ({seeds[0]}–{seeds[-1]}), {len(runs)} runs. Values: mean [95% CI] over seeds, test set.\n"]
    md.append("## Lesions (no repair)\n\n| lesion | severity | f0 acc (%) | damaged acc (%) |\n|---|---|---|---|")
    for r in lesion_rows:
        md.append(f"| {r['lesion']} | {r['severity']} | {fmt(r, 'f0_acc')} | {fmt(r, 'acc')} |")
    for lesion in dict.fromkeys(r["lesion"] for r in summ):
        md.append(f"\n## {lesion}: test accuracy (%) after repair\n")
        sevs = list(dict.fromkeys(r["severity"] for r in summ if r["lesion"] == lesion))
        md.append("| method | budget | " + " | ".join(f"sev {s}" for s in sevs) + " |")
        md.append("|---|---|" + "---|" * len(sevs))
        cells = {(r["method"], r["budget"], r["severity"]): r for r in summ if r["lesion"] == lesion}
        for m in METHOD_ORDER:
            for b in BUDGET_ORDER:
                if (m, b, sevs[0]) in cells:
                    md.append(f"| {m} | {b} | " + " | ".join(fmt(cells[(m, b, s)], "acc") for s in sevs) + " |")
    (sweep / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(seeds)} seeds, {len(runs)} runs -> {sweep / 'summary.csv'}, {sweep / 'summary.md'}")


if __name__ == "__main__":
    main()
