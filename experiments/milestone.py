"""First milestone: f0 -> 30% random lesion -> limited fine-tuning.

Usage:
    python experiments/milestone.py [--config configs/milestone.yaml] [key=value ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reroute.lesions import make_lesion
from reroute.metrics import Reference
from reroute.pipeline import get_f0, setup
from reroute.repair import build_repair, run_repair
from reroute.repair.runner import damaged_row
from reroute.utils import config_hash, derive_seed, load_config, parse_overrides, save_config
from reroute.utils.data import sample_repair_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/milestone.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    device, data = setup(cfg)
    seed = int(cfg["seed"])
    f0, f0_metrics = get_f0(cfg, seed, data, device)
    ref = Reference.build(f0, data.test)

    spec = cfg["milestone"]["lesion"]
    damaged, linfo = make_lesion(f0, spec, derive_seed(seed, "lesion", spec["type"], spec["severity"]))
    repair_set = sample_repair_set(data.train, cfg["repair"]["n_samples"], derive_seed(seed, "repair_data"))

    rows = [dict(damaged_row(damaged, ref), stage="damaged")]
    mname = cfg["milestone"]["method"]
    for b in cfg["milestone"]["budgets"]:
        method = build_repair(mname, **cfg["repair"]["methods"][mname])
        row = run_repair(method, damaged, repair_set, b, cfg["repair"]["compute_budget"], derive_seed(seed, "repair", mname, b), ref)
        rows.append(dict(row, stage="repaired"))

    out = Path(cfg["paths"]["results"]) / "milestone"
    save_config(cfg, out / "config.yaml")
    (out / "milestone.json").write_text(json.dumps({"seed": seed, "config_hash": config_hash(cfg), "f0": f0_metrics, "lesion": linfo, "rows": rows}, indent=2, default=str))

    print(f"f0 (seed {seed}): val acc {f0_metrics['val']['acc']:.4f} | test acc {f0_metrics['test']['acc']:.4f}  ({f0.n_params} params)")
    print(f"lesion: {linfo}")
    print(f"repair set: {len(repair_set)} train examples, compute budget {cfg['repair']['compute_budget']} passes")
    print(f"{'stage':9s} {'budget':>6s} {'k':>7s} {'L0':>7s} {'steps':>5s} {'test acc':>8s} {'KL(f0||f)':>9s} {'disagree':>8s} {'cka_h1':>6s} {'cka_h2':>6s}")
    for r in rows:
        print(f"{r['stage']:9s} {str(r['budget']):>6s} {r['budget_k']:>7d} {r['n_modified']:>7d} {str(r.get('steps', '-')):>5s} {r['acc']:>8.4f} {r['kl_to_f0']:>9.4f} {r['disagree_f0']:>8.4f} {r['cka_h1']:>6.3f} {r['cka_h2']:>6.3f}")


if __name__ == "__main__":
    main()
