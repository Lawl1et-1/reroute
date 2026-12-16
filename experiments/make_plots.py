"""Figures from ``summary.csv`` (run ``experiments/summarize.py`` first).

fig1_recovery_vs_severity.png   accuracy after repair vs lesion severity, per method
                                (rows: repair budget; columns: lesion type)
fig2_cost_vs_accuracy.png       accuracy vs number of modified parameters, per method
                                (rows: lesion type; columns: severity)
fig3_representation.png         CKA(h1, f0) vs budget: restoration vs reorganisation

Shaded bands / error bars are 95% CIs over seeds.

Usage:
    python experiments/make_plots.py [--sweep results/sweep] [--out results/figures]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (fixed order; markers give a second, colour-free encoding)
STYLE = {
    "global_ft": ("#257de0", "o", "global FT (top-|grad| k)"),
    "local_ft": ("#f47230", "s", "local FT (damaged units)"),
    "random_subset_ft": ("#00b894", "^", "FT of random k params"),
    "random_search": ("#f2a600", "D", "random search (no grad)"),
    "retrain": ("#ee7fac", "v", "retrain from scratch"),
}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
LESION_TITLES = {
    "random": "Random weights",
    "neuron": "Neurons (hidden layer 1)",
    "targeted_magnitude": "Targeted: |w|",
    "targeted_saliency": "Targeted: saliency",
}
BUDGETS = ["0.01", "0.05", "0.1", "0.2", "0.3", "all"]


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k.endswith(("_mean", "_lo", "_hi")):
                r[k] = float(v)
    return rows


def style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def lesion_order(rows: list[dict]) -> list[str]:
    present = list(dict.fromkeys(r["lesion"] for r in rows))
    return [l for l in LESION_TITLES if l in present] + [l for l in present if l not in LESION_TITLES]


def cell(rows: list[dict], **kw) -> list[dict]:
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def fig_recovery(rows: list[dict], out: Path) -> None:
    lesions = lesion_order(rows)
    budgets = ["0.01", "0.1", "all"]
    fig, axes = plt.subplots(len(budgets), len(lesions), figsize=(3.2 * len(lesions), 2.7 * len(budgets)), sharey=True, sharex=True)
    for i, b in enumerate(budgets):
        for j, les in enumerate(lesions):
            ax = axes[i, j]
            style_axes(ax)
            dam = sorted(cell(rows, lesion=les, method="none"), key=lambda r: float(r["severity"]))
            sev = [float(r["severity"]) for r in dam]
            f0 = sum(r["f0_acc_mean"] for r in dam) / len(dam)
            ax.axhline(f0, color=INK, linestyle="--", linewidth=1.2, label="intact f0")
            ax.plot(sev, [r["acc_mean"] for r in dam], color=MUTED, linewidth=2, marker="x", markersize=7, label="damaged (no repair)")
            ax.fill_between(sev, [r["acc_lo"] for r in dam], [r["acc_hi"] for r in dam], color=MUTED, alpha=0.15, linewidth=0)
            for m, (col, mk, lab) in STYLE.items():
                bb = "all" if m == "retrain" else b
                rs = sorted(cell(rows, lesion=les, method=m, budget=bb), key=lambda r: float(r["severity"]))
                if not rs:
                    continue
                ls = ":" if (m == "retrain" and b != "all") else "-"
                ax.plot(sev, [r["acc_mean"] for r in rs], color=col, marker=mk, markersize=6, linewidth=2, linestyle=ls, label=lab)
                ax.fill_between(sev, [r["acc_lo"] for r in rs], [r["acc_hi"] for r in rs], color=col, alpha=0.15, linewidth=0)
            if i == 0:
                ax.set_title(LESION_TITLES.get(les, les), fontsize=10, color=INK)
            if j == 0:
                bl = "unconstrained" if b == "all" else f"budget {float(b):.0%} of params"
                ax.set_ylabel(f"{bl}\ntest accuracy", fontsize=9, color=INK)
            if i == len(budgets) - 1:
                ax.set_xlabel("lesion severity", fontsize=9, color=INK)
            ax.set_xticks(sev)
            ax.set_ylim(0, 1.0)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Recovery vs damage severity (retrain always modifies all surviving params; dotted where it exceeds the row budget)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out / "fig1_recovery_vs_severity.png", dpi=150)
    plt.close(fig)


def fig_cost(rows: list[dict], out: Path) -> None:
    lesions = lesion_order(rows)
    sevs = sorted({r["severity"] for r in rows}, key=float)
    fig, axes = plt.subplots(len(lesions), len(sevs), figsize=(3.4 * len(sevs), 2.6 * len(lesions)), sharex=True)
    for i, les in enumerate(lesions):
        for j, s in enumerate(sevs):
            ax = axes[i, j]
            style_axes(ax)
            dam = cell(rows, lesion=les, severity=s, method="none")[0]
            ax.axhline(dam["f0_acc_mean"], color=INK, linestyle="--", linewidth=1.2, label="intact f0")
            ax.axhline(dam["acc_mean"], color=MUTED, linewidth=1.5, label="damaged (no repair)")
            for m, (col, mk, lab) in STYLE.items():
                rs = [r for b in BUDGETS for r in cell(rows, lesion=les, severity=s, method=m, budget=b)]
                if not rs:
                    continue
                rs = sorted(rs, key=lambda r: r["n_modified_mean"])  # draw lines in cost order
                x = [r["n_modified_mean"] for r in rs]
                y = [r["acc_mean"] for r in rs]
                yerr = [[r["acc_mean"] - r["acc_lo"] for r in rs], [r["acc_hi"] - r["acc_mean"] for r in rs]]
                ax.errorbar(x, y, yerr=yerr, color=col, marker=mk, markersize=6, linewidth=2, capsize=2, label=lab)
            ax.set_xscale("symlog", linthresh=100)  # 0 = "left unchanged" stays visible
            ax.set_xlim(-20, 2e5)
            if i == 0:
                ax.set_title(f"severity {float(s):.0%}", fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"{LESION_TITLES.get(les, les)}\ntest accuracy", fontsize=9, color=INK)
            if i == len(lesions) - 1:
                ax.set_xlabel("modified parameters (L0, symlog)", fontsize=9, color=INK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Repair cost vs accuracy (points = budgets 1%, 5%, 10%, 20%, 30%, unconstrained; x = mean L0 over seeds, 0 = network left unchanged)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out / "fig2_cost_vs_accuracy.png", dpi=150)
    plt.close(fig)


def fig_repr(rows: list[dict], out: Path, severity: str = "0.3") -> None:
    lesions = lesion_order(rows)
    fig, axes = plt.subplots(2, len(lesions), figsize=(3.2 * len(lesions), 5.2), sharex=True, sharey="row")
    xs = list(range(len(BUDGETS)))
    for j, les in enumerate(lesions):
        dam = cell(rows, lesion=les, severity=severity, method="none")[0]
        for i, metric in enumerate(["cka_h1", "cka_h2"]):
            ax = axes[i, j]
            style_axes(ax)
            ax.axhline(dam[f"{metric}_mean"], color=MUTED, linewidth=1.5, label="damaged (no repair)")
            for m, (col, mk, lab) in STYLE.items():
                if m == "retrain":
                    r = cell(rows, lesion=les, severity=severity, method=m, budget="all")[0]
                    ax.errorbar([xs[-1]], [r[f"{metric}_mean"]], yerr=[[r[f"{metric}_mean"] - r[f"{metric}_lo"]], [r[f"{metric}_hi"] - r[f"{metric}_mean"]]], color=col, marker=mk, markersize=7, linestyle="none", capsize=2, label=lab)
                    continue
                rs = [cell(rows, lesion=les, severity=severity, method=m, budget=b)[0] for b in BUDGETS]
                ax.plot(xs, [r[f"{metric}_mean"] for r in rs], color=col, marker=mk, markersize=6, linewidth=2, label=lab)
                ax.fill_between(xs, [r[f"{metric}_lo"] for r in rs], [r[f"{metric}_hi"] for r in rs], color=col, alpha=0.15, linewidth=0)
            if i == 0:
                ax.set_title(LESION_TITLES.get(les, les), fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"linear CKA to f0, {'hidden 1' if metric == 'cka_h1' else 'hidden 2'}", fontsize=9, color=INK)
            ax.set_xticks(xs, ["1%", "5%", "10%", "20%", "30%", "all"])
            if i == 1:
                ax.set_xlabel("repair budget", fontsize=9, color=INK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"Representation similarity to f0 after repair (severity {float(severity):.0%}); 1 = same representation", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(out / "fig3_representation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/sweep")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(Path(args.sweep) / "summary.csv")
    fig_recovery(rows, out)
    fig_cost(rows, out)
    fig_repr(rows, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
