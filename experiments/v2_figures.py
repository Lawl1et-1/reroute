"""Figures for the EMIR v2 studies (each figure is skipped if its data is missing).

fig7_v2_vs_severity.png     accuracy vs severity: EMIR v1, EMIR v2, tuned global FT, tuned random search
fig8_v2_cost.png            accuracy vs modified parameters (L0): EMIR v2 vs global FT
fig9_pareto_fronts.png      final NSGA-II fronts (C_repair vs repair loss), and the behaviour-objective front
fig10_repair_path.png       best repair loss vs compute across generations + front snapshots of one run
fig11_restoration.png       Experiment A: accuracy, distance to W0 and CKA to f0 (with f0-vs-f0 reference)
fig12_ablations.png         component ablations
fig13_generalization.png    MNIST vs Fashion-MNIST vs wider/deeper MLP
fig14_bcd.png               B multiplicity, C transfer, D second lesion

Usage:
    python experiments/v2_figures.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from reroute.metrics import mean_ci, summarize  # noqa: E402

FIG = Path("results/figures")
V2 = Path("results/emir_v2")
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
TITLES = {"random": "Random weights", "neuron": "Neurons (h1)", "targeted_magnitude": "Targeted |w|", "targeted_saliency": "Targeted saliency"}
LESIONS = ["random", "neuron", "targeted_magnitude", "targeted_saliency"]


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def runs(d: Path) -> list[dict]:
    rows = []
    for p in sorted((d / "runs").glob("seed_*.csv")):
        with open(p, encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def infos(d: Path) -> list[dict]:
    out = []
    for p in sorted((d / "info").glob("seed_*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            out += [json.loads(line) for line in fh]
    return out


def summ(rows: list[dict], metrics=("acc", "n_modified", "damaged_acc", "f0_acc", "cka_h1", "cka_h2", "w0_l2_full", "w0_rel_alive", "disagree_f0")) -> dict:
    metrics = [m for m in metrics if rows and m in rows[0]]
    return {(r["lesion"], r["severity"], r["arm"], r["budget"]): r for r in summarize(rows, ["lesion", "severity", "arm", "budget"], metrics)}


def legend_below(fig, ax, ncol=4, y=0.0) -> None:
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, y))


def fig7_and_8() -> None:
    v2 = runs(V2 / "matched")
    if not v2:
        return
    seeds = {r["seed"] for r in v2}
    v1 = [r for r in runs(Path("results/emir/matched")) if r["arm"] == "emir@3k" and r["seed"] in seeds]
    for r in v1:
        r["arm"] = "emir_v1@3k"
    lean = [r for r in runs(V2 / "lean_matched") if r["seed"] in seeds]
    vt = [r for r in runs(V2 / "ft3k_retuned") if r["seed"] in seeds]
    if vt:  # validation-chosen lr (3e-4) replaces the 3e-3 runs at 1-10% budgets
        v2 = [r for r in v2 if not (r["arm"] == "global_ft@3k" and r["budget"] != "0.001")] + vt
    S = summ(v2 + v1 + lean)
    n = len(seeds)
    arms = [("emir_v1@3k", "0.05", GREEN, "o", ":", "EMIR v1 (GA), budget 5% (uses ~100 params)"),
            ("emir_v2@3k", "0.05", GREEN, "o", "-", "EMIR v2, budget 5%"),
            ("emir_v2@3k", "0.001", GREEN, "^", "--", "EMIR v2, budget 0.1%"),
            ("emir_v2_lean@3k", "0.05", AQUA, "o", "-", "EMIR v2-lean, budget 5%"),
            ("global_ft@3k", "0.05", BLUE, "s", "-", "global FT (val-tuned lr), 5%"),
            ("global_ft@3k", "0.001", BLUE, "v", "--", "global FT (tuned), 0.1%"),
            ("random_search@3k", "0.05", YELLOW, "D", "-", "random search (tuned), 5%")]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), sharey=True)
    for ax, les in zip(axes, LESIONS):
        style(ax)
        sevs = sorted({k[1] for k in S if k[0] == les}, key=float)
        ref = S[(les, sevs[0], "emir_v2@3k", "0.05")]
        ax.axhline(ref["f0_acc_mean"], color=INK, ls="--", lw=1.2, label="intact f0")
        ax.plot([float(s) for s in sevs], [S[(les, s, "emir_v2@3k", "0.05")]["damaged_acc_mean"] for s in sevs], color=MUTED, marker="x", lw=2, label="damaged")
        for arm, b, col, mk, ls, lab in arms:
            pts = [S.get((les, s, arm, b)) for s in sevs]
            if None in pts:
                continue
            xs = [float(s) for s in sevs]
            ax.plot(xs, [p["acc_mean"] for p in pts], color=col, marker=mk, ls=ls, lw=2, ms=6, label=lab,
                    markerfacecolor=col if ls == "-" else "white")
            ax.fill_between(xs, [p["acc_lo"] for p in pts], [p["acc_hi"] for p in pts], color=col, alpha=0.12, lw=0)
        ax.set_title(TITLES[les], fontsize=10, color=INK)
        ax.set_xticks([float(s) for s in sevs])
        ax.set_xlabel("lesion severity", fontsize=9)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("test accuracy, 3k passes", fontsize=9)
    legend_below(fig, axes[0], ncol=4)
    fig.suptitle(f"EMIR v2 vs tuned baselines at matched compute ({n} seeds, 95% CI)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.15, 1, 0.94))
    fig.savefig(FIG / "fig7_v2_vs_severity.png", dpi=150)
    plt.close(fig)

    sev_for = {"random": "0.3", "neuron": "0.3", "targeted_magnitude": "0.1", "targeted_saliency": "0.1"}
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8))
    for ax, les in zip(axes, LESIONS):
        style(ax)
        s = sev_for[les]
        ref = S[(les, s, "emir_v2@3k", "0.05")]
        ax.axhline(ref["f0_acc_mean"], color=INK, ls="--", lw=1.2, label="intact f0")
        ax.axhline(ref["damaged_acc_mean"], color=MUTED, lw=1.5, label="damaged")
        for arm, col, mk, lab in (("emir_v2@3k", GREEN, "o", "EMIR v2, 3k"), ("emir_v2@300", GREEN, "o", "EMIR v2, 300"), ("emir_v2_lean@3k", AQUA, "^", "EMIR v2-lean, 3k"),
                                  ("global_ft@3k", BLUE, "s", "global FT, 3k"), ("global_ft@300", BLUE, "s", "global FT, 300"),
                                  ("random_search@3k", YELLOW, "D", "random search, 3k")):
            pts = sorted([v for k, v in S.items() if k[0] == les and k[1] == s and k[2] == arm], key=lambda p: p["n_modified_mean"])
            if not pts:
                continue
            ls = "-" if arm.endswith("3k") else ":"
            ax.errorbar([p["n_modified_mean"] for p in pts], [p["acc_mean"] for p in pts],
                        yerr=[[p["acc_mean"] - p["acc_lo"] for p in pts], [p["acc_hi"] - p["acc_mean"] for p in pts]],
                        color=col, marker=mk, ls=ls, lw=1.8, ms=6, capsize=2, label=lab, markerfacecolor=col if ls == "-" else "white")
        ax.set_xscale("log")
        ax.set_title(f"{TITLES[les]}, severity {float(s):.0%}", fontsize=10)
        ax.set_xlabel("modified parameters (L0, log)", fontsize=9)
    axes[0].set_ylabel("test accuracy", fontsize=9)
    legend_below(fig, axes[0], ncol=4)
    fig.suptitle("Cost vs accuracy (budgets 0.1%, 1%, 5%, 10%)", fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    fig.savefig(FIG / "fig8_v2_cost.png", dpi=150)
    plt.close(fig)


def fig9_and_10() -> None:
    inf = [i for i in infos(V2 / "matched") if i["arm"] == "emir_v2@3k" and str(i["budget"]) == "0.05"]
    beh = [i for i in infos(V2 / "ablations") if i["arm"] == "plus_behavior_obj"]
    if not inf:
        return
    sev_for = {"random": 0.3, "neuron": 0.3, "targeted_magnitude": 0.1, "targeted_saliency": 0.1}
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
    cmap = plt.get_cmap("viridis")
    for ax, les in zip(axes[:4], LESIONS):
        style(ax)
        sel = [i for i in inf if i["lesion"] == les and abs(float(i["severity"]) - sev_for[les]) < 1e-9][:5]
        for j, i in enumerate(sel):
            pts = sorted((p[0], p[1]) for p in i["front"])
            ax.step([max(p[0], 0.5) for p in pts], [p[1] for p in pts], where="post", color=cmap(j / max(len(sel) - 1, 1)), lw=1.6, label=f"seed {i['seed']}")
            ax.plot([max(p[0], 0.5) for p in pts], [p[1] for p in pts], ".", color=cmap(j / max(len(sel) - 1, 1)), ms=4)
        ax.set_xscale("log")
        ax.set_title(f"{TITLES[les]} {sev_for[les]:.0%}", fontsize=10)
        ax.set_xlabel("C_repair (modified params; 0 plotted at 0.5)", fontsize=8.5)
    axes[0].set_ylabel("repair-set loss (front)", fontsize=9)
    ax = axes[4]
    style(ax)
    if beh:
        for j, i in enumerate([b for b in beh if b["lesion"] == "random"][:5]):
            pts = np.array([p[:3] for p in i["front"]])
            sc = ax.scatter(pts[:, 1], pts[:, 2], c=np.log10(np.maximum(pts[:, 0], 1)), cmap="viridis", s=12)
        plt.colorbar(sc, ax=ax, label="log10 C_repair")
        ax.set_xlabel("repair-set loss", fontsize=9)
        ax.set_ylabel("KL(f0 || f) on repair images", fontsize=9)
        ax.set_title("3-objective front (random 30%)", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Final NSGA-II fronts of EMIR v2 (budget 5%, 3k passes): every point is a valid repair; EMIR returns the lowest-loss one", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig9_pareto_fronts.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    style(ax)
    cols = {"random": BLUE, "neuron": ORANGE, "targeted_magnitude": AQUA, "targeted_saliency": MAGENTA}
    for les in LESIONS:
        sel = [i for i in inf if i["lesion"] == les and abs(float(i["severity"]) - sev_for[les]) < 1e-9]
        if not sel:
            continue
        grid = np.linspace(0, 3000, 61)
        curves = []
        for i in sel:
            c = np.array([h["compute"] for h in i["history"]])
            lsv = np.array([h["best_loss"] for h in i["history"]])
            curves.append(np.interp(grid, c, lsv, left=np.nan))
        curves = np.array(curves)
        m = np.nanmean(curves, 0)
        ax.plot(grid, m, color=cols[les], lw=2, label=f"{TITLES[les]} {sev_for[les]:.0%} (n={len(sel)})")
    ax.set_yscale("log")
    ax.set_xlabel("compute spent (repair-set passes)", fontsize=9)
    ax.set_ylabel("best repair-set loss (mean over seeds)", fontsize=9)
    ax.set_title("Repair path across generations", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    style(ax)
    one = next((i for i in inf if i["lesion"] == "targeted_magnitude" and i["snapshots"]), None)
    if one:
        snaps = one["snapshots"]
        for j, sn in enumerate(snaps):
            pts = sorted((p[0], p[1]) for p in sn["front"])
            ax.step([max(p[0], 0.5) for p in pts], [p[1] for p in pts], where="post", color=cmap(j / max(len(snaps) - 1, 1)), lw=1.5,
                    label=f"gen {sn['gen']} ({sn['compute']:.0f} passes)")
        ax.set_xscale("log")
        ax.set_xlabel("C_repair", fontsize=9)
        ax.set_ylabel("repair-set loss", fontsize=9)
        ax.set_title(f"Front over generations (targeted |w| {one['severity']}, seed {one['seed']})", fontsize=10)
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_repair_path.png", dpi=150)
    plt.close(fig)


def fig11() -> None:
    rows = runs(V2 / "exp_a2")
    if not rows:
        return
    S = summ(rows)
    ref_path = Path("results/sweep/f0_reference.json")
    ref = json.loads(ref_path.read_text())["independent_f0_pairs"] if ref_path.exists() else None
    lesions = list(dict.fromkeys((r["lesion"], r["severity"]) for r in rows))
    style_of = {"restore_w0": (MAGENTA, "D", "restore W0 (largest lost weights, needs W0)"), "restoration_seeded": (ORANGE, "^", "EMIR v2 restoration mode (needs W0)"),
                "reorg": (GREEN, "o", "EMIR v2 reorganisation (no W0)"), "global_ft": (BLUE, "s", "global FT (no W0)")}
    fig, axes = plt.subplots(2, len(lesions), figsize=(4.4 * len(lesions), 7.4))
    for j, (les, sev) in enumerate(lesions):
        ax = axes[0, j]
        style(ax)
        f0 = next(v for k, v in S.items() if k[0] == les)["f0_acc_mean"]
        dam = next(v for k, v in S.items() if k[0] == les)["damaged_acc_mean"]
        ax.axhline(f0, color=INK, ls="--", lw=1.1, label="intact f0")
        ax.axhline(dam, color=MUTED, lw=1.3, label="damaged")
        for arm, (col, mk, lab) in style_of.items():
            pts = sorted([v for k, v in S.items() if k[0] == les and k[2] == arm], key=lambda v: v["n_modified_mean"])
            if pts:
                ax.errorbar([p["n_modified_mean"] for p in pts], [p["acc_mean"] for p in pts],
                            yerr=[[p["acc_mean"] - p["acc_lo"] for p in pts], [p["acc_hi"] - p["acc_mean"] for p in pts]],
                            color=col, marker=mk, lw=1.8, ms=6, capsize=2, label=lab)
        ax.set_xscale("log")
        ax.set_title(f"{TITLES[les]} {float(sev):.0%}", fontsize=10)
        ax.set_xlabel("modified parameters (L0, log)", fontsize=9)
        ax.set_ylabel("test accuracy", fontsize=9)
        ax = axes[1, j]
        style(ax)
        for arm, (col, mk, lab) in style_of.items():
            pts = [v for k, v in S.items() if k[0] == les and k[2] == arm]
            ax.scatter([p["w0_l2_full_mean"] for p in pts], [p["cka_h2_mean"] for p in pts], color=col, marker=mk, s=40, label=lab)
        ax.scatter([next(v for k, v in S.items() if k[0] == les)["w0_l2_full_mean"] * 0 + 0], [1.0], color=INK, marker="*", s=80, label="f0 itself")
        if ref:
            ax.axhline(ref["cka_h2"]["mean"], color=INK, ls=":", lw=1.1, label="independent f0 vs f0")
        ax.set_xlabel("‖W_eff − W0‖₂ (all positions)", fontsize=9)
        ax.set_ylabel("linear CKA to f0 (hidden 2)", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h + [h2[-1]] + [h2[-2]], l + [l2[-1]] + [l2[-2]], loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Experiment A: restoration (needs W0) vs reorganisation (no W0); 10 seeds, 3k passes", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(FIG / "fig11_restoration.png", dpi=150)
    plt.close(fig)


def fig12() -> None:
    rows = runs(V2 / "ablations")
    if not rows:
        return
    S = summ(rows)
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    lesions = list(dict.fromkeys((r["lesion"], r["severity"]) for r in rows))
    fig, axes = plt.subplots(1, len(lesions), figsize=(3.6 * len(lesions), 5.2), sharey=True)
    for ax, (les, sev) in zip(axes, lesions):
        style(ax)
        ys = np.arange(len(arms))
        vals = [S[(les, sev, a, "0.05")] for a in arms]
        cols = [BLUE if a.startswith("global") else (GREEN if a == "v2_full" else MUTED) for a in arms]
        ax.barh(ys, [v["acc_mean"] for v in vals], color=cols, xerr=[[v["acc_mean"] - v["acc_lo"] for v in vals], [v["acc_hi"] - v["acc_mean"] for v in vals]], capsize=2)
        ax.axvline(vals[0]["damaged_acc_mean"], color=INK, ls=":", lw=1)
        ax.set_yticks(ys, arms, fontsize=8)
        ax.set_title(f"{TITLES[les]} {float(sev):.0%}", fontsize=10)
        ax.set_xlabel("test accuracy", fontsize=9)
        lo = min(v["acc_lo"] for v in vals)
        ax.set_xlim(max(0, lo - 0.05), 1)
    axes[0].invert_yaxis()  # shared y: invert once
    fig.suptitle("Ablations of EMIR v2 (green = full v2, grey = one component changed, blue = gradient baselines; dotted = damaged); 10 seeds", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig12_ablations.png", dpi=150)
    plt.close(fig)


def fig13() -> None:
    sets = [("MNIST, 784-128-64-10", None), ("Fashion-MNIST, 784-128-64-10", V2 / "gen_fashion"), ("MNIST, 784-256-128-64-10", V2 / "gen_wide")]
    data = {}
    for name, d in sets:
        if d is None:
            rows = [r for r in runs(V2 / "matched") if int(r["seed"]) < 10 and not (r["arm"] == "global_ft@3k" and r["budget"] != "0.001")]
            rows += [r for r in runs(V2 / "ft3k_retuned") if int(r["seed"]) < 10]  # validation-chosen lr
            rows += [dict(r, arm="emir_v1@3k") for r in runs(Path("results/emir/matched")) if int(r["seed"]) < 10 and r["arm"] == "emir@3k"]
            ren = {"emir_v1@3k": "emir_v1", "emir_v2@3k": "emir_v2", "global_ft@3k": "global_ft", "random_search@3k": "random_search"}
            rows = [dict(r, arm=ren[r["arm"]]) for r in rows if r["arm"] in ren]
        else:
            rows = runs(d)
            tuned = runs(Path(str(d) + "_ft_tuned"))  # global FT re-tuned on this setting's validation data
            if tuned:
                rows = [r for r in rows if not (r["arm"] == "global_ft" and r["budget"] == "0.05")]
                rows += [dict(r, arm="global_ft") for r in tuned]
        if rows and any(r["arm"] == "emir_v2" for r in rows):
            data[name] = summ(rows)
    if len(data) < 2:
        return
    sev_for = {"random": "0.3", "neuron": "0.3", "targeted_magnitude": "0.1", "targeted_saliency": "0.1"}
    arms = [("emir_v1", "0.05", GREEN, "EMIR v1, 5%", 0.35), ("emir_v2", "0.05", GREEN, "EMIR v2, 5%", 1.0), ("emir_v2", "0.001", AQUA, "EMIR v2, 0.1%", 1.0),
            ("global_ft", "0.05", BLUE, "global FT, 5%", 1.0), ("global_ft", "0.001", BLUE, "global FT, 0.1%", 0.45), ("random_search", "0.05", YELLOW, "random search, 5%", 1.0)]
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 4), sharey=True)
    for ax, (name, S) in zip(np.atleast_1d(axes), data.items()):
        style(ax)
        width = 0.13
        for j, (arm, b, col, lab, alpha) in enumerate(arms):
            xs, ys, err = [], [], [[], []]
            for i, les in enumerate(LESIONS):
                r = S.get((les, sev_for[les], arm, b))
                if r is None:
                    continue
                xs.append(i + (j - 2.5) * width)
                ys.append(r["acc_mean"])
                err[0].append(r["acc_mean"] - r["acc_lo"])
                err[1].append(r["acc_hi"] - r["acc_mean"])
            ax.bar(xs, ys, width * 0.92, color=col, alpha=alpha, yerr=err, capsize=1.5, label=lab)
        dam = [S[(les, sev_for[les], "emir_v2", "0.05")]["damaged_acc_mean"] for les in LESIONS]
        f0 = S[(LESIONS[0], sev_for[LESIONS[0]], "emir_v2", "0.05")]["f0_acc_mean"]
        ax.scatter(range(4), dam, marker="_", s=400, color=INK, zorder=5, label="damaged")
        ax.axhline(f0, color=INK, ls="--", lw=1, label="intact f0")
        ax.set_xticks(range(4), [f"{TITLES[l]}\n{float(sev_for[l]):.0%}" for l in LESIONS], fontsize=8)
        ax.set_title(name, fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("test accuracy (3k passes)", fontsize=9)
    legend_below(fig, np.atleast_1d(axes)[0], ncol=4)
    fig.suptitle("Generalisation (10 seeds each; EMIR hyper-parameters from MNIST; global FT 5% with its validation-chosen lr per setting)", fontsize=10)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    fig.savefig(FIG / "fig13_generalization.png", dpi=150)
    plt.close(fig)


def fig14() -> None:
    d = V2 / "bcd" / "runs"
    if not d.exists():
        return

    def load(prefix):
        rows = []
        for p in sorted(d.glob(f"{prefix}_seed_*.csv")):
            with open(p, encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
        return rows

    b, c, dd = load("b"), load("c"), load("d")
    if not b:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    style(ax)
    pairs = [r for r in b if r["kind"] == "pair"]
    for meth, col in (("emir_v2", GREEN), ("emir_v2_0.1pct", AQUA), ("random_subset_ft_0.1pct", ORANGE)):
        for les, mk in (("random", "o"), ("targeted_magnitude", "s")):
            sel = [r for r in pairs if r["method"] == meth and r["lesion"] == les]
            if sel:
                ax.scatter([float(r["jaccard"]) for r in sel], [float(r["disagree_pair"]) * 100 for r in sel], color=col, marker=mk, s=14, alpha=0.6,
                           label=f"{meth}, {TITLES[les]}")
    ref = Path("results/sweep/f0_reference.json")
    if ref.exists():
        ax.axhline(json.loads(ref.read_text())["independent_f0_pairs"]["disagree"]["mean"] * 100, color=INK, ls=":", lw=1, label="independent f0 vs f0")
    ax.set_xlabel("Jaccard overlap of modified-parameter sets", fontsize=9)
    ax.set_ylabel("prediction disagreement between the two repairs (%)", fontsize=9)
    ax.set_title("B: same damage, different EMIR runs", fontsize=10)
    ax.legend(frameon=False, fontsize=6.5)
    ax = axes[1]
    style(ax)
    t = []
    for p in sorted(Path("results/emir_v2/transfer/runs").glob("seed_*.csv")):
        with open(p, encoding="utf-8") as fh:
            t += list(csv.DictReader(fh))
    if t:
        pairs_ab = list(dict.fromkeys((r["lesion_a"], r["lesion_b"]) for r in t))
        meths = ["emir_v2", "global_ft_5pct"]
        width = 0.13
        k = 0
        for mi, meth in enumerate(meths):
            for key, alpha, lab in (("acc_b_damaged", 0.25, "B unrepaired"), ("acc_b_transferred", 0.6, "B + repair found for A"), ("acc_b_direct", 1.0, "B repaired directly")):
                vals = [mean_ci([float(r[key]) for r in t if r["method"] == meth and (r["lesion_a"], r["lesion_b"]) == ab]) for ab in pairs_ab]
                ax.bar(np.arange(len(pairs_ab)) + (k - 2.5) * width, [v[0] for v in vals], width * 0.9, color=GREEN if meth == "emir_v2" else BLUE, alpha=alpha,
                       yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], capsize=1.5, label=f"{meth}: {lab}")
                k += 1
        short = lambda s_: s_.replace("targeted_magnitude", "|w|").replace("targeted_saliency", "sal").replace("random", "rand").replace("neuron", "neur")
        ax.set_xticks(range(len(pairs_ab)), [f"{short(a)}\n→ {short(b)}" for a, b in pairs_ab], fontsize=7)
        ax.set_ylabel("test accuracy on unseen lesion B", fontsize=9)
        ax.set_title("C: transfer of a 5% repair to an unseen lesion", fontsize=10)
        ax.legend(frameon=False, fontsize=6.2, ncol=2)
    ax = axes[2]
    style(ax)
    nets = list(dict.fromkeys(r["net"] for r in dd))
    for i, les in enumerate(dict.fromkeys(r["lesion"] for r in dd)):
        drops = [mean_ci([float(r["acc_before"]) - float(r["acc_after"]) for r in dd if r["net"] == n and r["lesion"] == les]) for n in nets]
        ax.bar(np.arange(len(nets)) + (i - 0.5) * 0.4, [d_[0] * 100 for d_ in drops], 0.38, color=BLUE if les == "random" else MAGENTA,
               yerr=[[(d_[0] - d_[1]) * 100 for d_ in drops], [(d_[2] - d_[0]) * 100 for d_ in drops]], capsize=2, label=TITLES[les])
    ax.set_xticks(range(len(nets)), nets, fontsize=7, rotation=15)
    ax.set_ylabel("accuracy drop from a 2nd random 10% lesion (points)", fontsize=9)
    ax.set_title("D: robustness after repair", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig14_bcd.png", dpi=150)
    plt.close(fig)


def fig15() -> None:
    tiny = runs(V2 / "tiny_budget")
    sizes = {n: runs(V2 / f"repair_size_{n}") + runs(V2 / f"repair_size_ft_{n}") for n in (250, 1000, 4000)}
    if not tiny and not any(sizes.values()):
        return
    fig, axes = plt.subplots(1, 6, figsize=(20, 3.8))
    if tiny:
        S = summ(tiny)
        for ax, les in zip(axes[:4], LESIONS):
            style(ax)
            sev = next(k[1] for k in S if k[0] == les)
            for arm, col, mk, lab in (("v2_lean", AQUA, "o", "EMIR v2-lean"), ("v2_lean_no_ga", MUTED, "x", "v2-lean without GA variation"), ("global_ft", BLUE, "s", "global FT")):
                pts = sorted([v for k, v in S.items() if k[0] == les and k[2] == arm], key=lambda v: v["n_modified_mean"])
                ax.errorbar([p["n_modified_mean"] for p in pts], [p["acc_mean"] for p in pts], yerr=[[p["acc_mean"] - p["acc_lo"] for p in pts], [p["acc_hi"] - p["acc_mean"] for p in pts]],
                            color=col, marker=mk, lw=1.8, capsize=2, label=lab)
            ax.axhline(pts[0]["damaged_acc_mean"], color=MUTED, lw=1, ls=":")
            ax.set_xscale("log")
            ax.set_title(f"{TITLES[les]} {float(sev):.0%}", fontsize=10)
            ax.set_xlabel("modified parameters", fontsize=9)
        axes[0].set_ylabel("test accuracy", fontsize=9)
        axes[0].legend(frameon=False, fontsize=7.5)
    for ax, les in zip(axes[4:], ("random", "targeted_magnitude")):
        style(ax)
        for arm, col, mk, lab in (("v2_lean", AQUA, "o", "EMIR v2-lean"), ("global_ft_lr3e-4", BLUE, "s", "global FT (val-tuned lr 3e-4)"), ("global_ft", MUTED, "x", "global FT (lr 3e-3, too large)"), ("global_ft_kd", ORANGE, "^", "global FT + distillation (lr 3e-3)")):
            xs, ys, lo, hi = [], [], [], []
            for n, rows in sizes.items():
                sel = [float(r["acc"]) for r in rows if r["lesion"] == les and r["arm"] == arm]
                if sel:
                    m, l_, h_ = mean_ci(sel)
                    xs.append(n), ys.append(m), lo.append(m - l_), hi.append(h_ - m)
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, lw=1.8, capsize=2, label=lab)
        ax.set_xscale("log")
        ax.set_xticks([250, 1000, 4000], ["250", "1000", "4000"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(f"repair-set size, {TITLES[les]}", fontsize=10)
        ax.set_xlabel("repair images", fontsize=9)
    axes[4].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Left: tiny budgets (11-109 parameters). Right: effect of the repair-set size (budget 5%, 3k passes). 10 seeds.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig15_tiny_budget_repair_size.png", dpi=150)
    plt.close(fig)


def fig16() -> None:
    """Compute scaling of all families on seeds 0-9 (5% budget)."""
    old_scal = runs(Path("results/emir/scaling"))
    new_scal = runs(V2 / "scaling")
    if not old_scal or not new_scal:
        return
    seeds = {r["seed"] for r in new_scal}
    rows = []
    fam_map = {"emir@30k": ("EMIR v1", 30000), "global_ft@30k": ("global FT, lr 1e-3 (untuned)", 30000), "random_search@30k": ("random search", 30000),
               "emir_v2@30k": ("EMIR v2", 30000), "global_ft_tuned@30k": ("global FT, tuned lr", 30000)}
    for r in old_scal + new_scal:
        if r["arm"] in fam_map and r["seed"] in seeds:
            rows.append({**r, "family": fam_map[r["arm"]][0], "compute_k": fam_map[r["arm"]][1]})
    m300 = {"emir@300": "EMIR v1", "emir@3k": "EMIR v1", "global_ft@300": "global FT, lr 1e-3 (untuned)", "global_ft@3k": "global FT, lr 1e-3 (untuned)",
            "random_search@3k": "random search"}
    for r in runs(Path("results/emir/matched")):
        if r["arm"] in m300 and r["seed"] in seeds and r["budget"] == "0.05":
            rows.append({**r, "family": m300[r["arm"]], "compute_k": 300 if r["arm"].endswith("300") else 3000})
    m2 = {"emir_v2@300": "EMIR v2", "emir_v2@3k": "EMIR v2", "global_ft@300": "global FT, tuned lr"}
    for r in runs(V2 / "matched"):
        if r["arm"] in m2 and r["seed"] in seeds and r["budget"] == "0.05":
            rows.append({**r, "family": m2[r["arm"]], "compute_k": 300 if r["arm"].endswith("300") else 3000})
    vt3 = [r for r in runs(V2 / "ft3k_retuned") if r["seed"] in seeds and r["budget"] == "0.05"]
    vt30 = [r for r in runs(V2 / "ft30k_retuned") if r["seed"] in seeds]
    rows += [{**r, "family": "global FT, tuned lr", "compute_k": 3000} for r in vt3]
    if vt30:  # validation-chosen lr (3e-4) at 30k; else fall back to the 3e-3 runs
        rows = [r for r in rows if not (r["family"] == "global FT, tuned lr" and r["compute_k"] == 30000)]
        rows += [{**r, "family": "global FT, tuned lr", "compute_k": 30000} for r in vt30]
    S = summarize(rows, ["lesion", "severity", "family", "compute_k"], ["acc", "damaged_acc", "f0_acc"])
    conds = sorted({(r["lesion"], r["severity"]) for r in new_scal}, key=lambda t: (LESIONS.index(t[0]), float(t[1])))
    styles = {"EMIR v1": (GREEN, "o", ":"), "EMIR v2": (GREEN, "o", "-"), "global FT, lr 1e-3 (untuned)": (BLUE, "s", ":"),
              "global FT, tuned lr": (BLUE, "s", "-"), "random search": (YELLOW, "D", "-")}
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), sharex=True)
    for ax, (les, sev) in zip(axes.T.reshape(-1), conds):
        style(ax)
        sel = [r for r in S if r["lesion"] == les and r["severity"] == sev]
        if not sel:
            continue
        ax.axhline(sel[0]["f0_acc_mean"], color=INK, ls="--", lw=1.1, label="intact f0")
        ax.axhline(sel[0]["damaged_acc_mean"], color=MUTED, lw=1.3, label="damaged")
        for fam, (col, mk, ls) in styles.items():
            pts = sorted([r for r in sel if r["family"] == fam], key=lambda r: int(r["compute_k"]))
            if pts:
                ax.errorbar([int(p["compute_k"]) for p in pts], [p["acc_mean"] for p in pts], yerr=[[p["acc_mean"] - p["acc_lo"] for p in pts], [p["acc_hi"] - p["acc_mean"] for p in pts]],
                            color=col, marker=mk, ls=ls, lw=1.8, capsize=2, label=fam, markerfacecolor=col if ls == "-" else "white")
        ax.set_xscale("log")
        ax.set_title(f"{TITLES[les]} {float(sev):.0%}", fontsize=9.5)
    for ax in axes[1]:
        ax.set_xlabel("compute (repair-set passes)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("test accuracy (budget 5%)", fontsize=9)
    legend_below(fig, axes[0, 0], ncol=7)
    fig.suptitle(f"Compute scaling, all methods ({len(seeds)} seeds, 95% CI)", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(FIG / "fig16_scaling_all.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig7_and_8, fig9_and_10, fig11, fig12, fig13, fig14, fig15, fig16):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # keep going; report which figure failed
            print("FAILED", f.__name__, repr(e))


if __name__ == "__main__":
    main()
