"""Full sweep: lesions x severities x repair methods x budgets x seeds.

Writes one CSV per seed to ``<out>/runs/seed_XXX.csv`` (seeds already present
are skipped, so the sweep can be resumed) and the resolved config to
``<out>/config.yaml``. Aggregate with ``experiments/summarize.py``.

Usage:
    python experiments/run_sweep.py [--config configs/sweep.yaml] [key=value ...]
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

from reroute.lesions import make_lesion
from reroute.metrics import Reference
from reroute.pipeline import get_f0, setup
from reroute.repair import build_repair, run_repair
from reroute.repair.runner import damaged_row
from reroute.utils import config_hash, derive_seed, load_config, parse_overrides, save_config
from reroute.utils.data import MNISTData, sample_repair_set


def run_seed(cfg: dict[str, Any], seed: int, data: MNISTData, device, chash: str) -> list[dict[str, Any]]:
    """All lesion/repair runs for one seed."""
    sw = cfg["sweep"]
    f0, f0m = get_f0(cfg, seed, data, device)
    ref = Reference.build(f0, data.test)
    f0_acc = f0m["test"]["acc"]
    repair_set = sample_repair_set(data.train, cfg["repair"]["n_samples"], derive_seed(seed, "repair_data"))
    sal_data = data.val.subset(slice(0, cfg["lesion"]["saliency_samples"]))
    rows: list[dict[str, Any]] = []
    for lspec in sw["lesions"]:
        for sev in lspec["severities"]:
            spec = {"type": lspec["type"], "severity": sev, "layers": cfg["lesion"]["neuron_layers"]}
            damaged, linfo = make_lesion(f0, spec, derive_seed(seed, "lesion", lspec["type"], sev), sal_data)
            base = {"seed": seed, "config_hash": chash, "lesion": lspec["type"], "severity": sev, "f0_acc": f0_acc, "removed_param_frac": linfo["removed_param_frac"]}
            drow = damaged_row(damaged, ref)
            dam_acc = drow["acc"]
            rows.append({**base, "damaged_acc": dam_acc, "recovery": 0.0, **drow})
            jobs = [(m, b) for m in sw["methods"] for b in sw["budgets"]] + [(m, "all") for m in sw["budget_free_methods"]]
            for mname, b in jobs:
                method = build_repair(mname, **cfg["repair"]["methods"].get(mname, {}))
                r = run_repair(method, damaged, repair_set, b, cfg["repair"]["compute_budget"], derive_seed(seed, "repair", lspec["type"], sev, mname, b), ref)
                gap = f0_acc - dam_acc
                rec = (r["acc"] - dam_acc) / gap if gap > 1e-9 else float("nan")
                rows.append({**base, "damaged_acc": dam_acc, "recovery": rec, **r})
    return rows


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sweep.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    device, data = setup(cfg)
    out = Path(cfg["sweep"]["out"])
    save_config(cfg, out / "config.yaml")
    chash = config_hash(cfg)
    import json
    import platform

    import torch

    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "config_hash": chash}
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    lo, hi = cfg["sweep"]["seeds"]
    for seed in range(lo, hi):
        path = out / "runs" / f"seed_{seed:03d}.csv"
        if path.exists():
            print(f"seed {seed}: exists, skipping")
            continue
        t0 = time.perf_counter()
        rows = run_seed(cfg, seed, data, device, chash)
        write_rows(rows, path)
        print(f"seed {seed}: {len(rows)} rows in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
