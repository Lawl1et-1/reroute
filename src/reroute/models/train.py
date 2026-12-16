"""Training and evaluation of the reference network f0."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from reroute.models.mlp import NetState, forward, init_params
from reroute.utils.data import MNISTData, Split
from reroute.utils.seed import make_generator


@dataclass
class TrainHistory:
    """Per-epoch training curves."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)


@torch.no_grad()
def evaluate(state: NetState, split: Split, batch_size: int = 10_000) -> dict[str, float]:
    """Accuracy and mean cross-entropy of ``state`` on ``split``."""
    correct, loss_sum = 0, 0.0
    for i in range(0, len(split), batch_size):
        x, y = split.x[i : i + batch_size], split.y[i : i + batch_size]
        logits = state(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
    return {"acc": correct / len(split), "loss": loss_sum / len(split)}


def train_f0(
    sizes: list[int],
    data: MNISTData,
    seed: int,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: torch.device | str = "cpu",
) -> tuple[NetState, TrainHistory]:
    """Train the reference MLP with Adam and return it (unmasked) plus history.

    Initialisation and mini-batch order are driven by dedicated generators
    seeded from ``seed`` so results are reproducible.
    """
    params = init_params(sizes, make_generator(seed), device)
    for p in params.values():
        p.requires_grad_(True)
    opt = torch.optim.Adam(params.values(), lr=lr)
    order_gen = make_generator(seed + 1)
    hist = TrainHistory()
    n = len(data.train)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=order_gen).to(data.train.x.device)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            loss = F.cross_entropy(forward(params, data.train.x[idx]), data.train.y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * idx.numel()
        hist.train_loss.append(total / n)
        state = NetState(sizes, {k: v.detach() for k, v in params.items()})
        ev = evaluate(state, data.val)
        hist.val_loss.append(ev["loss"])
        hist.val_acc.append(ev["acc"])
    return NetState(sizes, {k: v.detach().clone() for k, v in params.items()}).frozen(), hist
