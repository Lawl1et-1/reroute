"""Headline comparison table (README): EMIR v1 / v2 / v2-lean vs tuned baselines.

All arms share seeds, lesions, damaged networks and repair sets (identical seed
derivation), compute 3k passes. Uses only seeds present in every study.
Writes ``results/emir_v2/headline.md`` and prints it.

Usage:
    python experiments/headline_table.py
"""

from __future__ import annotations

import csv
from pathlib import Path

from reroute.metrics import summarize

SOURCES = {
    "emir_v1": (Path("results/emir/matched"), "emir@3k"),
    "emir_v2": (Path("results/emir_v2/matched"), "emir_v2@3k"),
    "emir_v2_lean": (Path("results/emir_v2/lean_matched"), "emir_v2_lean@3k"),
    "global_ft": (Path("results/emir_v2/ft3k_retuned"), "global_ft@3k"),           # val-chosen lr 3e-4 (budgets 1-10%)
    "global_ft_0.1": (Path("results/emir_v2/matched"), "global_ft@3k"),            # val-chosen lr 1e-2 at the 0.1% budget
    "random_search": (Path("results/emir_v2/matched"), "random_search@3k"),
    "spsa": (Path("results/emir_v2/spsa_matched"), "spsa@3k"),
}
COLUMNS = [("emir_v1", "0.05"), ("emir_v2", "0.05"), ("emir_v2_lean", "0.05"), ("global_ft", "0.05"), ("random_search", "0.05"), ("spsa", "0.05"),
           ("emir_v2", "0.001"), ("emir_v2_lean", "0.001"), ("global_ft_0.1", "0.001"), ("spsa", "0.001")]
LESIONS = ["random", "neuron", "targeted_magnitude", "targeted_saliency"]


def load(d: Path) -> list[dict]:
    rows = []
    for p in sorted((d / "runs").glob("seed_*.csv")):
        with open(p, encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def main() -> None:
    cache: dict[Path, list[dict]] = {}
    rows = []
    for name, (d, arm) in SOURCES.items():
        if d not in cache:
            cache[d] = load(d)
        rows += [dict(r, arm=name) for r in cache[d] if r["arm"] == arm]
    seeds_by = {}
    for name in SOURCES:
        seeds_by[name] = {r["seed"] for r in rows if r["arm"] == name}
    common = set.intersection(*[s for s in seeds_by.values() if s]) if any(seeds_by.values()) else set()
    rows = [r for r in rows if r["seed"] in common]
    S = {(r["lesion"], r["severity"], r["arm"], r["budget"]): r for r in summarize(rows, ["lesion", "severity", "arm", "budget"], ["acc", "damaged_acc", "f0_acc", "n_modified"])}
    md = [f"Test accuracy (%), mean [95% CI] over {len(common)} common seeds; 3k passes; same damaged networks and repair sets for every column. "
          f"f0: {next(iter(S.values()))['f0_acc_mean'] * 100:.1f}%.\n"]
    md.append("| lesion | sev | damaged | " + " | ".join(f"{a} ({float(b):.1%})" for a, b in COLUMNS) + " |")
    md.append("|---|---|---|" + "---|" * len(COLUMNS))
    for les in LESIONS:
        for sev in ("0.1", "0.3", "0.5"):
            cells = [S.get((les, sev, a, b)) for a, b in COLUMNS]
            if all(c is None for c in cells):
                continue
            dam = next(c for c in cells if c)["damaged_acc_mean"]
            best = max(c["acc_mean"] for c in cells if c)
            out = []
            for c in cells:
                if c is None:
                    out.append("–")
                    continue
                txt = f"{c['acc_mean'] * 100:.1f} [{c['acc_lo'] * 100:.1f}, {c['acc_hi'] * 100:.1f}]"
                out.append(f"**{txt}**" if c["acc_mean"] == best else txt)
            md.append(f"| {les} | {sev} | {dam * 100:.1f} | " + " | ".join(out) + " |")
    md.append("\nBold = highest mean in the row (not a significance test). EMIR v1 at a 5% budget uses ~100 parameters in practice. "
              "global FT uses its validation-chosen learning rate (3e-4 at 1-10% budgets, 1e-2 at 0.1%).")
    text = "\n".join(md) + "\n"
    Path("results/emir_v2/headline.md").write_text(text, encoding="utf-8")
    print(text.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
