"""Summaries and figures for the EMIR studies (results/emir/{matched,scaling}).

Outputs (results/emir/):
    matched_summary.csv, scaling_summary.csv   mean ± 95% CI per (lesion, severity, arm, budget)
    summary.md                                 tables used in the README
    fig4_emir_vs_severity.png                  accuracy vs severity, budget 5%, matched compute
    fig5_emir_cost.png                         accuracy vs modified parameters (L0), severity 30% / 10%
    fig6_emir_scaling.png                      accuracy vs compute (300 / 3k / 30k passes), seeds 0-9

Usage:
    python experiments/emir_report.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reroute.metrics import summarize  # noqa: E402

ROOT = Path("results/emir")
FIG = Path("results/figures")
METRICS = ["acc", "recovery", "n_modified", "kl_to_f0", "disagree_f0", "cka_h1", "cka_h2", "w0_rel_alive", "compute_used", "time_s", "damaged_acc", "f0_acc"]
GROUP = ["lesion", "severity", "arm", "budget"]
LESIONS = ["random", "neuron", "targeted_magnitude", "targeted_saliency"]
TITLES = {"random": "Random weights", "neuron": "Neurons (hidden layer 1)", "targeted_magnitude": "Targeted: |w|", "targeted_saliency": "Targeted: saliency"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
GREEN, BLUE, YELLOW = "#008a17", "#257de0", "#f2a600"
# arm -> (colour, marker, linestyle, label); compute level is encoded by fill/linestyle, method by colour+marker
ARMS = {
    "emir@300": (GREEN, "o", ":", "EMIR, 300 passes"),
    "emir@3k": (GREEN, "o", "-", "EMIR, 3k passes"),
    "global_ft@300": (BLUE, "s", ":", "global FT, 300 passes"),
    "global_ft@3k": (BLUE, "s", "-", "global FT, 3k passes"),
    "random_search@300": (YELLOW, "D", ":", "random search, 300 passes"),
    "random_search@3k": (YELLOW, "D", "-", "random search, 3k passes"),
}


def load(study: str) -> list[dict]:
    rows = []
    for p in sorted((ROOT / study / "runs").glob("seed_*.csv")):
        with open(p, encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def write(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def get(summ: list[dict], **kw) -> dict | None:
    for r in summ:
        if all(str(r[k]) == str(v) for k, v in kw.items()):
            return r
    return None


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_severity(summ: list[dict]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, les in zip(axes, LESIONS):
        style(ax)
        sevs = sorted({float(r["severity"]) for r in summ if r["lesion"] == les})
        f0 = get(summ, lesion=les, arm="emir@3k", budget="0.05")["f0_acc_mean"]
        ax.axhline(f0, color=INK, linestyle="--", linewidth=1.2, label="intact f0")
        dam = [get(summ, lesion=les, severity=s, arm="emir@3k", budget="0.05")["damaged_acc_mean"] for s in sevs]
        ax.plot(sevs, dam, color=MUTED, marker="x", linewidth=2, label="damaged (no repair)")
        for arm, (col, mk, ls, lab) in ARMS.items():
            rs = [get(summ, lesion=les, severity=s, arm=arm, budget="0.05") for s in sevs]
            if None in rs:
                continue
            ax.plot(sevs, [r["acc_mean"] for r in rs], color=col, marker=mk, linestyle=ls, linewidth=2, markersize=6,
                    markerfacecolor=col if ls == "-" else "white", label=lab)
            ax.fill_between(sevs, [r["acc_lo"] for r in rs], [r["acc_hi"] for r in rs], color=col, alpha=0.12, linewidth=0)
        ax.set_title(TITLES[les], fontsize=10, color=INK)
        ax.set_xticks(sevs)
        ax.set_xlabel("lesion severity", fontsize=9, color=INK)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("test accuracy (budget 5% of params)", fontsize=9, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("EMIR vs baselines at matched compute (30 seeds, 95% CI bands)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    fig.savefig(FIG / "fig4_emir_vs_severity.png", dpi=150)
    plt.close(fig)


def fig_cost(summ: list[dict]) -> None:
    sev_for = {"random": "0.3", "neuron": "0.3", "targeted_magnitude": "0.1", "targeted_saliency": "0.1"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, les in zip(axes, LESIONS):
        style(ax)
        s = sev_for[les]
        ref = get(summ, lesion=les, severity=s, arm="emir@3k", budget="0.05")
        ax.axhline(ref["f0_acc_mean"], color=INK, linestyle="--", linewidth=1.2, label="intact f0")
        ax.axhline(ref["damaged_acc_mean"], color=MUTED, linewidth=1.5, label="damaged (no repair)")
        for arm, (col, mk, ls, lab) in ARMS.items():
            rs = sorted([r for r in summ if r["lesion"] == les and str(r["severity"]) == s and r["arm"] == arm], key=lambda r: r["n_modified_mean"])
            if not rs:
                continue
            ax.errorbar([r["n_modified_mean"] for r in rs], [r["acc_mean"] for r in rs],
                        yerr=[[r["acc_mean"] - r["acc_lo"] for r in rs], [r["acc_hi"] - r["acc_mean"] for r in rs]],
                        color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=6, capsize=2,
                        markerfacecolor=col if ls == "-" else "white", label=lab)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(-2, 2e4)
        ax.set_title(f"{TITLES[les]}, severity {float(s):.0%}", fontsize=10, color=INK)
        ax.set_xlabel("modified parameters (L0, symlog)", fontsize=9, color=INK)
    axes[0].set_ylabel("test accuracy", fontsize=9, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Cost vs accuracy: EMIR budgets 1/5/10% (it uses far fewer), global FT 0.1/1/5/10%, random search 1/5/10%", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    fig.savefig(FIG / "fig5_emir_cost.png", dpi=150)
    plt.close(fig)


def fig_scaling(matched_rows: list[dict], scaling_rows: list[dict]) -> None:
    seeds = {r["seed"] for r in scaling_rows}
    rows = [r for r in matched_rows if r["seed"] in seeds and r["budget"] == "0.05"] + [r for r in scaling_rows if r["budget"] == "0.05"]
    for r in rows:
        name, _, comp = r["arm"].partition("@")
        r["family"], r["compute_k"] = name, {"300": "300", "3k": "3000", "30k": "30000"}[comp.split("_")[0]]
    summ = summarize(rows, ["lesion", "severity", "family", "compute_k"], ["acc", "n_modified", "damaged_acc", "f0_acc"])
    conds = sorted({(r["lesion"], r["severity"]) for r in scaling_rows}, key=lambda t: (LESIONS.index(t[0]), float(t[1])))
    fam = {"emir": (GREEN, "o", "EMIR (GA)"), "emir_es": (GREEN, "^", "EMIR + ES refinement"), "global_ft": (BLUE, "s", "global FT"), "random_search": (YELLOW, "D", "random search")}
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharex=True)
    for ax, (les, s) in zip(axes.T.reshape(-1), conds):
        style(ax)
        ref = get(summ, lesion=les, severity=s, family="emir", compute_k="30000")
        ax.axhline(ref["f0_acc_mean"], color=INK, linestyle="--", linewidth=1.2, label="intact f0")
        ax.axhline(ref["damaged_acc_mean"], color=MUTED, linewidth=1.5, label="damaged (no repair)")
        for f, (col, mk, lab) in fam.items():
            pts = sorted([r for r in summ if r["lesion"] == les and r["severity"] == s and r["family"] == f], key=lambda r: int(r["compute_k"]))
            if not pts:
                continue
            x = [int(r["compute_k"]) for r in pts]
            ax.errorbar(x, [r["acc_mean"] for r in pts], yerr=[[r["acc_mean"] - r["acc_lo"] for r in pts], [r["acc_hi"] - r["acc_mean"] for r in pts]],
                        color=col, marker=mk, linewidth=2, markersize=6, capsize=2, linestyle="--" if f == "emir_es" else "-", label=lab)
        ax.set_xscale("log")
        ax.set_title(f"{TITLES[les]}, {float(s):.0%}", fontsize=9.5, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("compute (repair-set passes, log)", fontsize=9, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("test accuracy (budget 5%)", fontsize=9, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle(f"Compute scaling ({len(seeds)} seeds, 95% CI)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(FIG / "fig6_emir_scaling.png", dpi=150)
    plt.close(fig)
    write(summ, ROOT / "scaling_summary.csv")
    return summ


def pct(r: dict | None, m: str = "acc") -> str:
    if r is None:
        return "–"
    return f"{r[m + '_mean'] * 100:.1f} [{r[m + '_lo'] * 100:.1f}, {r[m + '_hi'] * 100:.1f}]"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    matched = load("matched")
    summ = summarize(matched, GROUP, METRICS)
    write(summ, ROOT / "matched_summary.csv")
    md = [f"# EMIR results\n\nMatched study: {len({r['seed'] for r in matched})} seeds, {len(matched)} runs. Test accuracy (%), mean [95% CI].\n"]
    md.append("## Budget 5%: accuracy and modified parameters\n")
    md.append("| lesion | sev | damaged | EMIR@300 | EMIR@3k | L0 EMIR@3k | global FT@300 | global FT@3k | global FT 0.1% @3k | random search@3k |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for les in LESIONS:
        for s in ("0.1", "0.3", "0.5"):
            e3 = get(summ, lesion=les, severity=s, arm="emir@3k", budget="0.05")
            if e3 is None:
                continue
            md.append(f"| {les} | {s} | {e3['damaged_acc_mean'] * 100:.1f} | {pct(get(summ, lesion=les, severity=s, arm='emir@300', budget='0.05'))} | {pct(e3)} | "
                      f"{e3['n_modified_mean']:.0f} | {pct(get(summ, lesion=les, severity=s, arm='global_ft@300', budget='0.05'))} | "
                      f"{pct(get(summ, lesion=les, severity=s, arm='global_ft@3k', budget='0.05'))} | {pct(get(summ, lesion=les, severity=s, arm='global_ft@3k', budget='0.001'))} | "
                      f"{pct(get(summ, lesion=les, severity=s, arm='random_search@3k', budget='0.05'))} |")
    md.append("\n## Behaviour / representation at severity 30% (budget 5%, 3k passes; global FT 0.1% shown for equal-L0 comparison)\n")
    md.append("| lesion | arm | budget | acc | L0 | disagree f0 (%) | KL | CKA h1 | CKA h2 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for les in LESIONS:
        for arm, b in (("emir@3k", "0.05"), ("global_ft@3k", "0.001"), ("global_ft@3k", "0.05"), ("random_search@3k", "0.05")):
            r = get(summ, lesion=les, severity="0.3", arm=arm, budget=b)
            if r:
                md.append(f"| {les} | {arm} | {b} | {r['acc_mean'] * 100:.1f} | {r['n_modified_mean']:.0f} | {r['disagree_f0_mean'] * 100:.1f} | {r['kl_to_f0_mean']:.3f} | {r['cka_h1_mean']:.3f} | {r['cka_h2_mean']:.3f} |")
    fig_severity(summ)
    fig_cost(summ)
    scaling = load("scaling")
    if scaling:
        ssum = fig_scaling(matched, scaling)
        md.append(f"\n## Compute scaling (budget 5%, seeds {min(int(r['seed']) for r in scaling)}–{max(int(r['seed']) for r in scaling)})\n")
        md.append("| lesion | sev | family | 300 | 3k | 30k | L0 @30k |")
        md.append("|---|---|---|---|---|---|---|")
        for r30 in sorted([r for r in ssum if r["compute_k"] == "30000"], key=lambda r: (LESIONS.index(r["lesion"]), float(r["severity"]), r["family"])):
            cells = [get(ssum, lesion=r30["lesion"], severity=r30["severity"], family=r30["family"], compute_k=c) for c in ("300", "3000", "30000")]
            md.append(f"| {r30['lesion']} | {r30['severity']} | {r30['family']} | " + " | ".join(pct(c) for c in cells) + f" | {r30['n_modified_mean']:.0f} |")
    (ROOT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", ROOT / "summary.md")


if __name__ == "__main__":
    main()
