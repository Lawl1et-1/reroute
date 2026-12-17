"""Summaries for Experiments B (multiplicity), C (transfer, corrected) and D (second lesion).

Pairwise quantities in B are averaged within each seed first; 95% CIs are
over seeds. C uses ``results/emir_v2/transfer`` (genuinely unseen lesions).
Writes ``results/emir_v2/bcd/summary.md``.

Usage:
    python experiments/bcd_report.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from reroute.metrics import mean_ci

BCD = Path("results/emir_v2/bcd/runs")
TR = Path("results/emir_v2/transfer/runs")


def load(d: Path, pattern: str) -> list[dict]:
    rows = []
    for p in sorted(d.glob(pattern)):
        with open(p, encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def per_seed_ci(rows: list[dict], group: tuple[str, ...], key: str, scale: float = 1.0) -> dict:
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[tuple(r[g] for g in group)][r["seed"]].append(float(r[key]))
    out = {}
    for g, seeds in by.items():
        vals = [sum(v) / len(v) * scale for v in seeds.values()]
        out[g] = mean_ci(vals) + (len(vals),)
    return out


def fmt(t: tuple, nd: int = 1) -> str:
    m, lo, hi, n = t
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def main() -> None:
    md = ["# Experiments B, C, D (test set, 95% CI over seeds)\n"]
    b = load(BCD, "b_seed_*.csv")
    if b:
        pairs = [r for r in b if r["kind"] == "pair"]
        singles = [r for r in b if r["kind"] == "single"]
        md.append(f"## B – several repairs of the same damaged network ({len({r['seed'] for r in b})} seeds)\n")
        md.append("Pairs of runs of the same method on the same damaged network (6 runs → 15 pairs per seed).\n")
        md.append("| method | lesion | Jaccard of modified sets | prediction disagreement (%) | CKA h1 | CKA h2 |")
        md.append("|---|---|---|---|---|---|")
        J = per_seed_ci(pairs, ("method", "lesion"), "jaccard")
        D = per_seed_ci(pairs, ("method", "lesion"), "disagree_pair", 100)
        C1 = per_seed_ci(pairs, ("method", "lesion"), "cka_h1_pair")
        C2 = per_seed_ci(pairs, ("method", "lesion"), "cka_h2_pair")
        for g in J:
            md.append(f"| {g[0]} | {g[1]} | {fmt(J[g], 3)} | {fmt(D[g], 1)} | {fmt(C1[g], 3)} | {fmt(C2[g], 3)} |")
        md.append("\nReference: two independently trained f0s disagree on 2.6% of test images (CKA 0.92 / 0.90).\n")
        A = per_seed_ci(singles, ("method", "lesion"), "acc", 100)
        L = per_seed_ci(singles, ("method", "lesion"), "n_modified")
        DF = per_seed_ci(singles, ("method", "lesion"), "disagree_f0", 100)
        md.append("| method | lesion | accuracy (%) | modified params | disagreement with f0 (%) |")
        md.append("|---|---|---|---|---|")
        for g in A:
            md.append(f"| {g[0]} | {g[1]} | {fmt(A[g])} | {L[g][0]:.0f} | {fmt(DF[g])} |")
    t = load(TR, "seed_*.csv")
    if t:
        md.append(f"\n## C – transfer of a repair to an unseen lesion ({len({r['seed'] for r in t})} seeds)\n")
        md.append("Δ_A = intervention found for lesion A, added unchanged to lesion B's surviving weights.\n")
        md.append("| A → B | lesion-mask Jaccard | method | B unrepaired | B + Δ_A | B repaired directly |")
        md.append("|---|---|---|---|---|---|")
        g = ("lesion_a", "lesion_b", "method")
        ov = per_seed_ci(t, g, "dead_jaccard_ab")
        dm = per_seed_ci(t, g, "acc_b_damaged", 100)
        tr = per_seed_ci(t, g, "acc_b_transferred", 100)
        di = per_seed_ci(t, g, "acc_b_direct", 100)
        for k in tr:
            md.append(f"| {k[0]} → {k[1]} | {ov[k][0]:.2f} | {k[2]} | {fmt(dm[k])} | {fmt(tr[k])} | {fmt(di[k])} |")
    d = load(BCD, "d_seed_*.csv")
    if d:
        md.append(f"\n## D – a second random 10% lesion after repair ({len({r['seed'] for r in d})} seeds × 5 second lesions)\n")
        md.append("| first lesion | network | accuracy before (%) | after (%) | drop (points) |")
        md.append("|---|---|---|---|---|")
        for r in d:
            r["drop"] = float(r["acc_before"]) - float(r["acc_after"])
        B_ = per_seed_ci(d, ("lesion", "net"), "acc_before", 100)
        A_ = per_seed_ci(d, ("lesion", "net"), "acc_after", 100)
        DR = per_seed_ci(d, ("lesion", "net"), "drop", 100)
        for k in B_:
            md.append(f"| {k[0]} | {k[1]} | {fmt(B_[k])} | {fmt(A_[k])} | {fmt(DR[k])} |")
    Path("results/emir_v2/bcd/summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote results/emir_v2/bcd/summary.md")


if __name__ == "__main__":
    main()
