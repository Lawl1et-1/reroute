"""Metrics logged for every repair run.

* task accuracy (test set)
* behaviour distance to f0 on the same inputs: mean KL(f0 || f) and
  top-1 disagreement rate
* number of modified parameters: L0 norm of the change of the *effective*
  weights relative to the damaged network
* weight distance to W0 (restoration vs reorganisation in weight space)
* linear CKA between hidden representations of f and f0 (restoration vs
  reorganisation in representation space)

Note on weight distances: on surviving parameters the damaged network equals
W0, so ``w0_l2_alive`` equals the distance moved by the repair. The full
distance additionally contains the constant lesion term ``||W0[removed]||``
which no mask-preserving repair can reduce.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from reroute.models.mlp import NetState, Params, apply_masks, forward
from reroute.utils.data import Split


@dataclass
class Reference:
    """Cached outputs of f0 on the evaluation split."""

    f0: NetState
    logits: torch.Tensor
    activations: list[torch.Tensor]
    split: Split

    @classmethod
    @torch.no_grad()
    def build(cls, f0: NetState, split: Split) -> "Reference":
        logits, acts = f0(split.x, return_activations=True)
        return cls(f0, logits, acts, split)


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Top-1 accuracy."""
    return (logits.argmax(1) == y).float().mean().item()


def kl_to_reference(ref_logits: torch.Tensor, logits: torch.Tensor) -> float:
    """Mean KL(p_ref || p) in nats over inputs."""
    return F.kl_div(F.log_softmax(logits, 1), F.log_softmax(ref_logits, 1), log_target=True, reduction="batchmean").item()


def disagreement(ref_logits: torch.Tensor, logits: torch.Tensor) -> float:
    """Fraction of inputs where the argmax prediction differs from the reference."""
    return (ref_logits.argmax(1) != logits.argmax(1)).float().mean().item()


def l0_change(a: Params, b: Params) -> int:
    """Number of scalar entries that differ between two parameter dicts."""
    return int(sum((a[k] != b[k]).sum().item() for k in a))


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA (Kornblith et al., 2019) between two activation matrices (N × d)."""
    x = x.double() - x.double().mean(0, keepdim=True)
    y = y.double() - y.double().mean(0, keepdim=True)
    hsic = (y.T @ x).norm() ** 2
    denom = (x.T @ x).norm() * (y.T @ y).norm()
    return float(hsic / denom) if denom > 0 else 0.0


def weight_distances(w0: Params, params: Params, alive: dict[str, torch.Tensor]) -> dict[str, float]:
    """Distances between repaired effective weights and the original W0."""
    eff = apply_masks(params, alive)
    sq_alive = sum(((eff[k] - w0[k]) * alive[k]).pow(2).sum().item() for k in w0)
    sq_removed = sum((w0[k] * ~alive[k]).pow(2).sum().item() for k in w0)
    norm_alive = sum((w0[k] * alive[k]).pow(2).sum().item() for k in w0) ** 0.5
    flat_e = torch.cat([eff[k].reshape(-1) for k in w0])
    flat_0 = torch.cat([w0[k].reshape(-1) for k in w0])
    return {
        "w0_l2_alive": sq_alive**0.5,
        "w0_l2_full": (sq_alive + sq_removed) ** 0.5,
        "w0_rel_alive": sq_alive**0.5 / norm_alive if norm_alive > 0 else 0.0,
        "w0_cosine": F.cosine_similarity(flat_e, flat_0, dim=0).item(),
    }


@torch.no_grad()
def network_metrics(ref: Reference, damaged: NetState, params: Params, masks: dict[str, torch.Tensor] | None = None) -> dict[str, float]:
    """All behaviour/weight/representation metrics for ``params``.

    Evaluated under ``masks`` (default: the damaged network's lesion mask; a
    topology-editing repair passes its own, larger mask).
    """
    masks = damaged.masks if masks is None else masks
    logits, acts = forward(params, ref.split.x, masks, return_activations=True)
    out = {
        "acc": accuracy(logits, ref.split.y),
        "kl_to_f0": kl_to_reference(ref.logits, logits),
        "disagree_f0": disagreement(ref.logits, logits),
        "n_modified": l0_change(apply_masks(params, masks), damaged.effective()),
    }
    out["frac_modified"] = out["n_modified"] / damaged.n_params
    out.update(weight_distances(ref.f0.params, params, masks))
    for i, (a, a0) in enumerate(zip(acts, ref.activations)):
        out[f"cka_h{i + 1}"] = linear_cka(a, a0)
    return out
