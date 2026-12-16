"""Experiments B, C, D on the same damaged networks (test set, evaluation seeds).

B – multiplicity: ``n_runs`` EMIR runs (different EMIR seeds, same damaged
    network, same repair set). Are the solutions structurally different
    (Jaccard overlap of modified-parameter sets) but functionally equivalent
    (pairwise prediction disagreement, linear CKA between repaired networks)?
    Reference levels: f0 vs repaired, and two independently trained f0s
    (results/sweep/f0_reference.json).
C – transfer: the intervention Δ_A found for lesion A (same type and severity,
    lesion seed A) is applied unchanged to an unseen lesion B (lesion seed B)
    of the same f0: θ_B + Δ_A on B's surviving parameters. Compared with B
    unrepaired and B repaired directly. For EMIR and global FT.
D – robustness: a second random lesion (``second_severity`` of the weights,
    ``n_second`` mask seeds) is applied to f0, to the damaged network and to
    each repaired network; we report the accuracy drop it causes.

Usage:
    python experiments/exp_bcd.py [--config configs/experiments.yaml] [key=value ...]
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path
from typing import Any

import torch

from reroute.lesions import make_lesion, random_weight_lesion
from reroute.metrics import Reference, disagreement, linear_cka, network_metrics
from reroute.models import NetState, apply_masks, forward
from reroute.pipeline import get_f0, setup
from reroute.repair import build_repair, run_repair
from reroute.utils import config_hash, derive_seed, load_config, parse_overrides, save_config
from reroute.utils.data import sample_repair_set


def repaired_state(damaged: NetState, res) -> NetState:
    masks = damaged.masks if res.masks is None else res.masks
    return NetState(damaged.sizes, apply_masks(res.params, masks), masks)


@torch.no_grad()
def acc_of(state: NetState, x: torch.Tensor, y: torch.Tensor) -> float:
    return (state(x).argmax(1) == y).float().mean().item()


def write(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    ec = cfg["exp_bcd"]
    device, data = setup(cfg)
    out = Path(ec["out"])
    save_config(cfg, out / "config.yaml")
    chash = config_hash(cfg)
    x, y = data.test.x, data.test.y
    methods = ec["methods"]  # name -> {method, hparams, budget}
    rows_b, rows_c, rows_d = [], [], []
    lo, hi = ec["seeds"]
    for seed in range(lo, hi):
        if (out / "runs" / f"b_seed_{seed:03d}.csv").exists():
            print(f"seed {seed}: exists, skipping", flush=True)
            continue
        f0, _ = get_f0(cfg, seed, data, device)
        ref = Reference.build(f0, data.test)
        rs = sample_repair_set(data.train, cfg["repair"]["n_samples"], derive_seed(seed, "repair_data"))
        sal = data.val.subset(slice(0, cfg["lesion"]["saliency_samples"]))
        sb, sc, sd = [], [], []
        for lspec in ec["lesions"]:
            spec = {**lspec, "layers": cfg["lesion"]["neuron_layers"]}
            dmg_a, _ = make_lesion(f0, spec, derive_seed(seed, "lesion", lspec["type"], lspec["severity"]), sal)
            dmg_b, _ = make_lesion(f0, spec, derive_seed(seed, "lesion_unseen", lspec["type"], lspec["severity"]), sal)
            base = {"seed": seed, "config_hash": chash, "lesion": lspec["type"], "severity": lspec["severity"]}
            states: dict[str, NetState] = {}
            # ---- B: several runs of each method on the same damaged network
            for mname, m in methods.items():
                runs = []
                for r_i in range(int(m.get("n_runs", 1))):
                    row, res = run_repair(build_repair(m["method"], **m.get("hparams", {})), dmg_a, rs, m["budget"], m["compute"],
                                          derive_seed(seed, "bcd", lspec["type"], mname, r_i), ref, return_result=True)
                    st = repaired_state(dmg_a, res)
                    changed = torch.cat([(st.effective()[k] != dmg_a.effective()[k]).reshape(-1) for k in st.params])
                    runs.append((row, st, changed))
                    sb.append({**base, "method": mname, "run": r_i, "kind": "single", "acc": row["acc"], "n_modified": row["n_modified"],
                               "disagree_f0": row["disagree_f0"], "cka_h1_f0": row["cka_h1"], "cka_h2_f0": row["cka_h2"]})
                states[mname] = runs[0][1]
                deltas = runs[0][1]
                for (ra, sa, ca), (rb, sb_, cb) in itertools.combinations(runs, 2):
                    la, aa = sa(x, return_activations=True)
                    lb, ab = sb_(x, return_activations=True)
                    inter = (ca & cb).sum().item()
                    union = (ca | cb).sum().item()
                    sb.append({**base, "method": mname, "kind": "pair", "jaccard": inter / union if union else 1.0,
                               "disagree_pair": disagreement(la, lb), "cka_h1_pair": linear_cka(aa[0], ab[0]), "cka_h2_pair": linear_cka(aa[1], ab[1]),
                               "acc_a": ra["acc"], "acc_b": rb["acc"]})
                # ---- C: transfer the first run's intervention to the unseen lesion B
                delta = {k: deltas.effective()[k] - dmg_a.effective()[k] for k in f0.params}
                transferred = NetState(f0.sizes, {k: (dmg_b.effective()[k] + delta[k]) * dmg_b.masks[k] for k in f0.params}, dmg_b.masks)
                direct_row = run_repair(build_repair(m["method"], **m.get("hparams", {})), dmg_b, rs, m["budget"], m["compute"],
                                        derive_seed(seed, "bcd_direct", lspec["type"], mname), ref)
                sc.append({**base, "method": mname, "acc_b_damaged": acc_of(dmg_b, x, y), "acc_b_transferred": acc_of(transferred, x, y),
                           "acc_b_direct": direct_row["acc"], "acc_a_repaired": runs[0][0]["acc"], "acc_a_damaged": acc_of(dmg_a, x, y)})
            # ---- D: second lesion on f0, damaged and repaired networks
            states = {"f0": f0, "damaged": dmg_a, **states}
            for j in range(int(ec["n_second"])):
                for name, st in states.items():
                    m2 = random_weight_lesion(NetState(st.sizes, st.params, st.masks), float(ec["second_severity"]), derive_seed(seed, "second", lspec["type"], j))
                    hit = NetState(st.sizes, st.params, m2)
                    sd.append({**base, "net": name, "second_seed": j, "acc_before": acc_of(st, x, y), "acc_after": acc_of(hit, x, y)})
        write(sb, out / "runs" / f"b_seed_{seed:03d}.csv")
        write(sc, out / "runs" / f"c_seed_{seed:03d}.csv")
        write(sd, out / "runs" / f"d_seed_{seed:03d}.csv")
        print(f"seed {seed}: done", flush=True)


if __name__ == "__main__":
    main()
