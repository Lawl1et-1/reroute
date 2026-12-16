"""Hyper-parameter pilot for any repair method (EMIR or a baseline) on *held-out tuning seeds*, scored on the VALIDATION set.

The test set is never used here, and the tuning seeds (default 100-102) are
disjoint from the 30 evaluation seeds (0-29), so the chosen setting is not
fitted to the reported numbers.

Usage:
    python experiments/tune.py [--config configs/emir.yaml] [tune.method=global_ft] [key=value ...]
Writes ``<tune.out>/tune_runs.csv`` and ``tune_summary.csv``.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from pathlib import Path

from reroute.lesions import make_lesion
from reroute.metrics import Reference, summarize
from reroute.pipeline import get_f0, setup
from reroute.repair import build_repair, run_repair
from reroute.utils import config_hash, derive_seed, load_config, parse_overrides, save_config
from reroute.utils.data import sample_repair_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/emir.yaml")
    ap.add_argument("--grid", default=None, help="YAML mapping that REPLACES tune.grid (overrides deep-merge)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    if args.grid is not None:
        import yaml

        cfg["tune"]["grid"] = yaml.safe_load(args.grid)
    tc = cfg["tune"]
    device, data = setup(cfg)
    out = Path(tc["out"])
    save_config(cfg, out / "config.yaml")
    chash = config_hash(cfg)
    grid_keys = list(tc["grid"])
    combos = [dict(zip(grid_keys, vals)) for vals in itertools.product(*tc["grid"].values())]
    method_name = tc.get("method", "emir")
    rows = []
    for seed in tc["seeds"]:
        f0, _ = get_f0(cfg, seed, data, device)
        ref = Reference.build(f0, data.val)  # validation only
        repair_set = sample_repair_set(data.train, cfg["repair"]["n_samples"], derive_seed(seed, "repair_data"))
        sal = data.val.subset(slice(0, cfg["lesion"]["saliency_samples"]))
        for lspec in tc["lesions"]:
            spec = {**lspec, "layers": cfg["lesion"]["neuron_layers"]}
            damaged, _ = make_lesion(f0, spec, derive_seed(seed, "lesion", lspec["type"], lspec["severity"]), sal)
            for ci, hp in enumerate(combos):
                t0 = time.perf_counter()
                hp_full = {**cfg["repair"]["methods"].get(method_name, {}), **hp}
                r = run_repair(build_repair(method_name, **hp_full), damaged, repair_set, tc["budget"], tc["compute_budget"], derive_seed(seed, "tune", ci), ref)
                rows.append({"method_name": method_name, "seed": seed, "config_hash": chash, "lesion": lspec["type"], "severity": lspec["severity"], "combo": ci, **{f"hp_{k}": v for k, v in hp.items()}, **r})
                print(f"seed {seed} {lspec['type']}@{lspec['severity']} combo {ci} {hp}: val acc {r['acc']:.4f} L0 {r['n_modified']} gens {r.get('generations')} ({time.perf_counter() - t0:.1f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "tune_runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # rank combos by mean validation accuracy averaged over lesions
    per = summarize(rows, ["combo", "lesion"], ["acc"])
    combos_score = {}
    for r in per:
        combos_score.setdefault(r["combo"], []).append(r["acc_mean"])
    summary = [{"combo": c, **combos[c], "mean_val_acc_over_lesions": sum(v) / len(v)} for c, v in combos_score.items()]
    summary.sort(key=lambda r: -r["mean_val_acc_over_lesions"])
    with open(out / "tune_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
