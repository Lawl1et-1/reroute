"""Generic sweep over "arms" = (method, hyper-parameters, budgets, compute budget).

Used for the EMIR comparison: same seeds, lesions, repair sets and evaluation as
``run_sweep.py`` (lesion and repair-set seeds are derived identically, so the
damaged networks are bit-identical to the ones in ``results/sweep``), but each
arm can have its own compute budget. One CSV per (study, seed); resumable.

Usage:
    python experiments/run_arms.py --config configs/emir_sweep.yaml --study matched
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from reroute.lesions import make_lesion
from reroute.metrics import Reference
from reroute.pipeline import get_f0, setup
from reroute.repair import build_repair, run_repair
from reroute.repair.runner import damaged_row
from reroute.utils import config_hash, derive_seed, load_config, parse_overrides, save_config
from reroute.utils.data import sample_repair_set


def run_seed(cfg: dict[str, Any], study: dict[str, Any], seed: int, data, device, chash: str, info_sink: list | None = None) -> list[dict[str, Any]]:
    f0, f0m = get_f0(cfg, seed, data, device)
    ref = Reference.build(f0, data.test)
    f0_acc = f0m["test"]["acc"]
    repair_set = sample_repair_set(data.train, cfg["repair"]["n_samples"], derive_seed(seed, "repair_data"))
    sal = data.val.subset(slice(0, cfg["lesion"]["saliency_samples"]))
    rows: list[dict[str, Any]] = []
    for lspec in study["lesions"]:
        for sev in lspec["severities"]:
            spec = {"type": lspec["type"], "severity": sev, "layers": cfg["lesion"]["neuron_layers"]}
            damaged, linfo = make_lesion(f0, spec, derive_seed(seed, "lesion", lspec["type"], sev), sal)
            dam_acc = damaged_row(damaged, ref)["acc"]
            base = {"seed": seed, "config_hash": chash, "lesion": lspec["type"], "severity": sev, "f0_acc": f0_acc, "damaged_acc": dam_acc}
            for arm in study["arms"]:
                hp = {**cfg["repair"]["methods"].get(arm["method"], {}), **arm.get("hparams", {})}
                for b in arm["budgets"]:
                    method = build_repair(arm["method"], **hp)
                    r, res = run_repair(method, damaged, repair_set, b, arm["compute"], derive_seed(seed, "repair", lspec["type"], sev, arm["method"], b), ref,
                                        teacher=bool(arm.get("teacher", False)), give_w0=bool(arm.get("give_w0", False)), return_result=True)
                    if info_sink is not None and arm.get("save_info"):
                        keep = {k: res.info[k] for k in ("front", "history", "snapshots", "objectives") if k in res.info}
                        info_sink.append({"seed": seed, "lesion": lspec["type"], "severity": sev, "arm": arm["name"], "budget": b, **keep})
                    gap = f0_acc - dam_acc
                    rows.append({**base, "arm": arm["name"], "recovery": (r["acc"] - dam_acc) / gap if gap > 1e-9 else float("nan"), **r})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/emir_sweep.yaml")
    ap.add_argument("--study", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    study = cfg["studies"][args.study]
    device, data = setup(cfg)
    out = Path(study["out"])
    save_config(cfg, out / "config.yaml")
    chash = config_hash(cfg)
    lo, hi = study["seeds"]
    for seed in range(lo, hi):
        path = out / "runs" / f"seed_{seed:03d}.csv"
        if path.exists():
            print(f"seed {seed}: exists, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        infos: list = []
        rows = run_seed(cfg, study, seed, data, device, chash, infos)
        if infos:
            (out / "info").mkdir(parents=True, exist_ok=True)
            with open(out / "info" / f"seed_{seed:03d}.jsonl", "w", encoding="utf-8") as fh:
                for rec in infos:
                    fh.write(json.dumps(rec) + "\n")
        keys = list(dict.fromkeys(k for r in rows for k in r))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"seed {seed}: {len(rows)} rows in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
