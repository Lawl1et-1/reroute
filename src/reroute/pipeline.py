"""High-level helpers shared by the experiment scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reroute.models.mlp import NetState
from reroute.models.train import evaluate, train_f0
from reroute.utils.data import MNISTData, load_mnist
from reroute.utils.seed import resolve_device, set_seed


def setup(cfg: dict[str, Any]) -> tuple[torch.device, MNISTData]:
    """Seed, pick the device and load MNIST onto it."""
    set_seed(int(cfg["seed"]), bool(cfg.get("deterministic", True)))
    device = resolve_device(cfg.get("device", "auto"))
    data = load_mnist(cfg["paths"]["data"], cfg["data"]["n_val"], cfg["data"]["split_seed"], cfg["data"].get("dataset", "mnist")).to(device)
    return device, data


def model_tag(cfg: dict[str, Any]) -> str:
    """'' for the default MNIST 784-128-64-10 setup (backwards compatible paths), else a tag."""
    ds = cfg["data"].get("dataset", "mnist")
    sizes = list(cfg["model"]["sizes"])
    if ds == "mnist" and sizes == [784, 128, 64, 10]:
        return ""
    return f"{ds}_{'-'.join(map(str, sizes))}"


def f0_dir(cfg: dict[str, Any], seed: int) -> Path:
    tag = model_tag(cfg)
    base = Path(cfg["paths"]["checkpoints"]) / "f0"
    return (base / tag if tag else base) / f"seed_{seed:03d}"


def get_f0(cfg: dict[str, Any], seed: int, data: MNISTData, device: torch.device, save_artifacts: bool = True) -> tuple[NetState, dict[str, Any]]:
    """Load f0 for ``seed`` from the checkpoint dir, or train and save it.

    Saved artifacts (``checkpoints/f0/seed_XXX/``): weights + topology
    (``f0.pt``), test predictions/logits (``predictions.npz``), hidden
    activations on the test set (``activations.npz``). Metrics and topology are
    additionally written as JSON to ``results/baseline/seed_XXX/``.
    """
    d = f0_dir(cfg, seed)
    ckpt = d / "f0.pt"
    if ckpt.exists():
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        return NetState.from_state_dict(blob["state"], device).frozen(), blob["metrics"]
    set_seed(seed, bool(cfg.get("deterministic", True)))
    tc = cfg["train"]
    f0, hist = train_f0(cfg["model"]["sizes"], data, seed, tc["epochs"], tc["batch_size"], tc["lr"], device)
    metrics = {
        "seed": seed,
        "train": evaluate(f0, data.train),
        "val": evaluate(f0, data.val),
        "test": evaluate(f0, data.test),
        "history": {"train_loss": hist.train_loss, "val_loss": hist.val_loss, "val_acc": hist.val_acc},
        "n_params": f0.n_params,
    }
    if save_artifacts:
        d.mkdir(parents=True, exist_ok=True)
        topology = {"sizes": f0.sizes, "activation": cfg["model"]["activation"], "param_shapes": {k: list(v.shape) for k, v in f0.params.items()}}
        torch.save({"state": f0.state_dict(), "metrics": metrics, "topology": topology, "config": cfg}, ckpt)
        with torch.no_grad():
            logits, acts = f0(data.test.x, return_activations=True)
        np.savez_compressed(d / "predictions.npz", logits=logits.cpu().numpy(), pred=logits.argmax(1).cpu().numpy(), y=data.test.y.cpu().numpy())
        np.savez_compressed(d / "activations.npz", **{f"h{i + 1}": a.cpu().numpy().astype(np.float16) for i, a in enumerate(acts)})
        tag = model_tag(cfg)
        rdir = Path(cfg["paths"]["results"]) / "baseline" / (tag or ".") / f"seed_{seed:03d}"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (rdir / "topology.json").write_text(json.dumps(topology, indent=2))
    return f0, metrics
