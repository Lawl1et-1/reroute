"""Reference levels for the distance metrics: two *independently trained* f0s.

Repair metrics such as CKA(h, f0) or KL(f0 || f) are only interpretable
relative to what an unrelated network that solves the same task scores.
This compares f0(seed i) with f0(seed i+1) for disjoint pairs and also
reports f0 accuracy over all seeds (the baseline table).

Writes ``<sweep>/f0_reference.json``.

Usage:
    python experiments/f0_reference.py [--config configs/sweep.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from reroute.metrics import disagreement, kl_to_reference, linear_cka, mean_ci
from reroute.pipeline import get_f0, setup
from reroute.utils import load_config, parse_overrides


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sweep.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    device, data = setup(cfg)
    lo, hi = cfg["sweep"]["seeds"]
    nets, accs = {}, {"train": [], "val": [], "test": []}
    for s in range(lo, hi):
        nets[s], m = get_f0(cfg, s, data, device)
        for k in accs:
            accs[k].append(m[k]["acc"])
    pairs = {"kl": [], "disagree": [], "cka_h1": [], "cka_h2": [], "w_cosine": []}
    seeds = list(nets)
    with torch.no_grad():
        for a, b in zip(seeds[0::2], seeds[1::2]):
            la, aa = nets[a](data.test.x, return_activations=True)
            lb, ab = nets[b](data.test.x, return_activations=True)
            pairs["kl"].append(kl_to_reference(la, lb))
            pairs["disagree"].append(disagreement(la, lb))
            pairs["cka_h1"].append(linear_cka(aa[0], ab[0]))
            pairs["cka_h2"].append(linear_cka(aa[1], ab[1]))
            fa = torch.cat([v.reshape(-1) for v in nets[a].params.values()])
            fb = torch.cat([v.reshape(-1) for v in nets[b].params.values()])
            pairs["w_cosine"].append(torch.nn.functional.cosine_similarity(fa, fb, dim=0).item())
    out = {
        "n_seeds": len(seeds),
        "n_pairs": len(pairs["kl"]),
        "f0_acc": {k: dict(zip(("mean", "lo", "hi"), mean_ci(v))) for k, v in accs.items()},
        "independent_f0_pairs": {k: dict(zip(("mean", "lo", "hi"), mean_ci(v))) for k, v in pairs.items()},
    }
    path = Path(cfg["sweep"]["out"]) / "f0_reference.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
