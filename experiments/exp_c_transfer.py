"""Experiment C (corrected): transfer of a repair to genuinely unseen lesions.

The first version of Experiment C (exp_bcd.py) drew the "unseen" lesion B with
a different lesion seed. For *targeted* lesions that is wrong: they are
deterministic, so B was identical to A. Here every (A → B) pair is listed
explicitly and B always differs from A:

    random 30% (seed A)      → random 30% (seed B)          same type, new mask
    random 30% (seed A)      → random 50% (seed B)          more damage
    targeted |w| 10%         → targeted saliency 10%        different ranking
    targeted saliency 10%    → targeted |w| 10%
    neuron 30% (seed A)      → neuron 30% (seed B)          other dead units

The intervention Δ_A (effective weights after repair − damaged A) is added to
B's surviving parameters; B unrepaired and B repaired directly are reported
alongside. The overlap of A's and B's lesion masks is logged.

Usage:
    python experiments/exp_c_transfer.py [--config configs/emir_v2.yaml]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from reroute.lesions import make_lesion
from reroute.metrics import Reference
from reroute.models import NetState, apply_masks
from reroute.pipeline import get_f0, setup
from reroute.repair import build_repair, run_repair
from reroute.utils import config_hash, derive_seed, load_config, parse_overrides, save_config
from reroute.utils.data import sample_repair_set

PAIRS = [
    ({"type": "random", "severity": 0.3}, "A", {"type": "random", "severity": 0.3}, "B"),
    ({"type": "random", "severity": 0.3}, "A", {"type": "random", "severity": 0.5}, "B"),
    ({"type": "targeted_magnitude", "severity": 0.1}, "A", {"type": "targeted_saliency", "severity": 0.1}, "B"),
    ({"type": "targeted_saliency", "severity": 0.1}, "A", {"type": "targeted_magnitude", "severity": 0.1}, "B"),
    ({"type": "neuron", "severity": 0.3}, "A", {"type": "neuron", "severity": 0.3}, "B"),
]


@torch.no_grad()
def acc_of(state: NetState, x, y) -> float:
    return (state(x).argmax(1) == y).float().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/emir_v2.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    ec = cfg["exp_bcd"]
    device, data = setup(cfg)
    out = Path("results/emir_v2/transfer")
    save_config(cfg, out / "config.yaml")
    chash = config_hash(cfg)
    x, y = data.test.x, data.test.y
    methods = {k: v for k, v in ec["methods"].items() if not k.startswith("random_subset")}
    lo, hi = ec["seeds"]
    for seed in range(lo, hi):
        path = out / "runs" / f"seed_{seed:03d}.csv"
        if path.exists():
            continue
        f0, _ = get_f0(cfg, seed, data, device)
        ref = Reference.build(f0, data.test)
        rs = sample_repair_set(data.train, cfg["repair"]["n_samples"], derive_seed(seed, "repair_data"))
        sal = data.val.subset(slice(0, cfg["lesion"]["saliency_samples"]))
        rows = []
        for spec_a, tag_a, spec_b, tag_b in PAIRS:
            dmg_a, _ = make_lesion(f0, {**spec_a, "layers": "fc1"}, derive_seed(seed, "lesion", spec_a["type"], spec_a["severity"], tag_a), sal)
            dmg_b, _ = make_lesion(f0, {**spec_b, "layers": "fc1"}, derive_seed(seed, "lesion", spec_b["type"], spec_b["severity"], tag_b), sal)
            dead_a = torch.cat([(~dmg_a.masks[k]).reshape(-1) for k in f0.params])
            dead_b = torch.cat([(~dmg_b.masks[k]).reshape(-1) for k in f0.params])
            overlap = ((dead_a & dead_b).sum() / (dead_a | dead_b).sum().clamp(min=1)).item()
            for mname, m in methods.items():
                row_a, res = run_repair(build_repair(m["method"], **m.get("hparams", {})), dmg_a, rs, m["budget"], m["compute"],
                                        derive_seed(seed, "transfer", spec_a["type"], mname), ref, return_result=True)
                masks = dmg_a.masks if res.masks is None else res.masks
                delta = {k: apply_masks(res.params, masks)[k] - dmg_a.effective()[k] for k in f0.params}
                transferred = NetState(f0.sizes, {k: (dmg_b.effective()[k] + delta[k]) * dmg_b.masks[k] for k in f0.params}, dmg_b.masks)
                row_b = run_repair(build_repair(m["method"], **m.get("hparams", {})), dmg_b, rs, m["budget"], m["compute"],
                                   derive_seed(seed, "transfer_direct", spec_b["type"], mname), ref)
                rows.append({"seed": seed, "config_hash": chash, "lesion_a": f"{spec_a['type']}@{spec_a['severity']}", "lesion_b": f"{spec_b['type']}@{spec_b['severity']}",
                             "dead_jaccard_ab": overlap, "method": mname, "acc_a_repaired": row_a["acc"], "acc_b_damaged": acc_of(dmg_b, x, y),
                             "acc_b_transferred": acc_of(transferred, x, y), "acc_b_direct": row_b["acc"]})
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"seed {seed}: done", flush=True)


if __name__ == "__main__":
    main()
