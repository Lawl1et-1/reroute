"""Generic summary of an arms study directory (``<dir>/runs/seed_*.csv``).

Writes ``<dir>/summary.csv`` (mean and 95% CI per lesion × severity × arm ×
budget for all numeric metrics) and ``<dir>/summary.md`` (accuracy table plus
a second table of the selected extra metrics).

Usage:
    python experiments/arms_report.py results/emir_v2/matched [--extra w0_l2_full,cka_h1,cka_h2]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from reroute.metrics import summarize

BASE_METRICS = ["acc", "recovery", "n_modified", "kl_to_f0", "disagree_f0", "cka_h1", "cka_h2", "w0_l2_alive", "w0_l2_full", "w0_rel_alive",
                "w0_cosine", "compute_used", "time_s", "damaged_acc", "f0_acc", "n_regrown_edges", "n_regrown_neurons", "c_repair"]
LESION_ORDER = ["random", "neuron", "targeted_magnitude", "targeted_saliency"]


def load(d: Path) -> list[dict]:
    rows = []
    for p in sorted((d / "runs").glob("seed_*.csv")):
        with open(p, encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("study_dir")
    ap.add_argument("--extra", default="n_modified,disagree_f0,cka_h1,cka_h2,w0_l2_full")
    args = ap.parse_args()
    d = Path(args.study_dir)
    rows = load(d)
    if not rows:
        raise SystemExit(f"no runs in {d}")
    metrics = [m for m in BASE_METRICS if m in rows[0]]
    summ = summarize(rows, ["lesion", "severity", "arm", "budget"], metrics)
    arm_order = list(dict.fromkeys(r["arm"] for r in rows))
    summ.sort(key=lambda r: (LESION_ORDER.index(r["lesion"]) if r["lesion"] in LESION_ORDER else 99, float(r["severity"]), arm_order.index(r["arm"]), str(r["budget"])))
    with open(d / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    seeds = sorted({int(r["seed"]) for r in rows})
    conds = list(dict.fromkeys((r["lesion"], r["severity"]) for r in summ))
    cols = list(dict.fromkeys((r["arm"], r["budget"]) for r in summ))
    cell = {(r["lesion"], r["severity"], r["arm"], r["budget"]): r for r in summ}
    md = [f"# {d.as_posix()}\n\n{len(seeds)} seeds ({seeds[0]}–{seeds[-1]}), {len(rows)} runs. Test accuracy (%), mean [95% CI].\n"]
    md.append("| lesion | sev | damaged | " + " | ".join(f"{a} ({b})" for a, b in cols) + " |")
    md.append("|---|---|---|" + "---|" * len(cols))
    for les, sev in conds:
        first = next(cell[(les, sev, a, b)] for a, b in cols if (les, sev, a, b) in cell)
        vals = []
        for a, b in cols:
            r = cell.get((les, sev, a, b))
            vals.append("–" if r is None else f"{r['acc_mean'] * 100:.1f} [{r['acc_lo'] * 100:.1f}, {r['acc_hi'] * 100:.1f}]")
        md.append(f"| {les} | {sev} | {first['damaged_acc_mean'] * 100:.1f} | " + " | ".join(vals) + " |")
    extra = [m for m in args.extra.split(",") if m in metrics]
    if extra:
        md.append("\n## Other metrics (means)\n")
        md.append("| lesion | sev | arm | budget | " + " | ".join(extra) + " |")
        md.append("|---|---|---|---|" + "---|" * len(extra))
        for les, sev in conds:
            for a, b in cols:
                r = cell.get((les, sev, a, b))
                if r is None:
                    continue
                vals = []
                for m in extra:
                    v = r[f"{m}_mean"]
                    vals.append(f"{v * 100:.1f}%" if m in ("disagree_f0",) else (f"{v:.0f}" if m in ("n_modified", "n_regrown_edges", "n_regrown_neurons", "c_repair") else f"{v:.3f}"))
                md.append(f"| {les} | {sev} | {a} | {b} | " + " | ".join(vals) + " |")
    (d / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{d}: {len(seeds)} seeds, {len(rows)} runs -> summary.md")


if __name__ == "__main__":
    main()
