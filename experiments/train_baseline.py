"""Task 1: train (or load) the reference network f0 for one or more seeds.

Saves to ``checkpoints/f0/seed_XXX/``: ``f0.pt`` (weights, topology, metrics,
config), ``predictions.npz`` (test logits/predictions), ``activations.npz``
(hidden activations on the test set); and to ``results/baseline/seed_XXX/``:
``metrics.json`` (train/val/test metrics, curves) and ``topology.json``.

Usage:
    python experiments/train_baseline.py [--seeds 0 30] [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse

from reroute.pipeline import get_f0, setup
from reroute.utils import load_config, parse_overrides


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", nargs=2, type=int, default=None, help="range [lo, hi); default: config seed")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.overrides))
    device, data = setup(cfg)
    seeds = range(*args.seeds) if args.seeds else [int(cfg["seed"])]
    for s in seeds:
        _, m = get_f0(cfg, s, data, device)
        print(f"seed {s}: train {m['train']['acc']:.4f}  val {m['val']['acc']:.4f}  test {m['test']['acc']:.4f}")


if __name__ == "__main__":
    main()
