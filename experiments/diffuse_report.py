"""Paired comparison where EMIR led, after per-family re-tuning (test set).

Writes results/emir_v2/diffuse_retuned/paired.md. Differences are paired by
seed (same damaged network and repair set); 95% CI over seeds.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from reroute.metrics import mean_ci


def load(d: str, arm: str, budget: str) -> dict:
    out = defaultdict(dict)
    for p in sorted(Path(d, "runs").glob("seed_*.csv")):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["arm"] == arm and r["budget"] == budget:
                out[(r["lesion"], r["severity"])][r["seed"]] = float(r["acc"])
    return out


def main() -> None:
    V = "results/emir_v2"
    mn = {
        "EMIR v2-lean (4-lesion tuned)": load(f"{V}/lean_matched", "emir_v2_lean@3k", "0.001"),
        "EMIR v2-lean (diffuse tuned)": load(f"{V}/diffuse_v2_retuned", "emir_v2_lean_diffuse_tuned", "0.001"),
        "global FT lr 1e-2 (4-lesion tuned)": load(f"{V}/matched", "global_ft@3k", "0.001"),
        "global FT lr 1e-3 (diffuse tuned)": load(f"{V}/diffuse_retuned", "global_ft_diffuse_tuned", "0.001"),
        "IHT lr 3e-3 (diffuse tuned)": load(f"{V}/diffuse_retuned", "iht_diffuse_tuned", "0.001"),
    }
    md = ["# Where EMIR led, re-checked with per-family tuned baselines (test set)\n",
          "## MNIST, budget 0.1% (109 parameters), 3k passes, 30 seeds\n",
          "| lesion | " + " | ".join(mn) + " | Δ diffuse-tuned EMIR − diffuse-tuned FT (paired) |", "|---|" + "---|" * (len(mn) + 1)]
    for cond in sorted(mn["EMIR v2-lean (diffuse tuned)"]):
        cells = []
        for name, d in mn.items():
            m, lo, hi = mean_ci(list(d[cond].values()))
            cells.append(f"{m * 100:.2f} [{lo * 100:.2f}, {hi * 100:.2f}]")
        a, b = mn["EMIR v2-lean (diffuse tuned)"][cond], mn["global FT lr 1e-3 (diffuse tuned)"][cond]
        seeds = sorted(set(a) & set(b))
        m, lo, hi = mean_ci([(a[s] - b[s]) * 100 for s in seeds])
        md.append(f"| {cond[0]} {cond[1]} | " + " | ".join(cells) + f" | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] (n={len(seeds)}) |")
    fa_e = load(f"{V}/gen_fashion", "emir_v2", "0.05")
    fa_g = load(f"{V}/fashion_diffuse_retuned", "global_ft_diffuse_tuned", "0.05")
    fa_g0 = load(f"{V}/gen_fashion_ft_tuned", "global_ft_fashion_tuned", "0.05")
    md += ["\n## Fashion-MNIST, budget 5%, 3k passes, 10 seeds\n",
           "| lesion | EMIR v2 | global FT lr 3e-4 (4-lesion tuned) | global FT lr 3e-5 (diffuse tuned) | Δ EMIR − diffuse-tuned FT (paired) |", "|---|---|---|---|---|"]
    for cond in sorted(fa_g):
        cells = []
        for d in (fa_e, fa_g0, fa_g):
            m, lo, hi = mean_ci(list(d[cond].values()))
            cells.append(f"{m * 100:.2f} [{lo * 100:.2f}, {hi * 100:.2f}]")
        seeds = sorted(set(fa_e[cond]) & set(fa_g[cond]))
        m, lo, hi = mean_ci([(fa_e[cond][s] - fa_g[cond][s]) * 100 for s in seeds])
        md.append(f"| {cond[0]} {cond[1]} | " + " | ".join(cells) + f" | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    text = "\n".join(md) + "\n"
    Path(f"{V}/diffuse_retuned/paired.md").write_text(text, encoding="utf-8")
    print(text.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
