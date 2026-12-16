"""Lesions implemented as structural masks.

Every lesion function takes a (frozen) :class:`NetState` and returns a *new*
mask dict; the input state is never modified. Removed entries are permanently
dead: repairs keep the lesion mask fixed, so recovery has to come from the
surviving parameters (new pathways), not from reviving the damaged ones.

Severity semantics:
    * ``random``: fraction of all weight connections (biases excluded),
      chosen uniformly at random across layers.
    * ``neuron``: fraction of hidden units in the selected layer(s); each
      removed unit loses its incoming weights, its bias and its outgoing weights.
    * ``targeted``: fraction of all weight connections, removing those with
      the highest importance score (``magnitude`` = |w|, ``saliency`` =
      |w · dL/dw|, a first-order Taylor estimate of the loss change caused by
      removing w, computed on validation data).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from reroute.models.mlp import Masks, NetState, forward, layer_names
from reroute.utils.data import Split
from reroute.utils.seed import make_generator

LESION_TYPES = ("random", "neuron", "targeted_magnitude", "targeted_saliency")


def _copy_masks(masks: Masks) -> Masks:
    return {k: v.clone() for k, v in masks.items()}


def _weight_keys(state: NetState) -> list[str]:
    return [k for k in state.params if k.endswith(".weight")]


def _flat_weights(state: NetState, values: dict[str, torch.Tensor]) -> tuple[torch.Tensor, list[tuple[str, int]]]:
    """Concatenate weight tensors into one vector, returning per-key sizes."""
    keys = _weight_keys(state)
    flat = torch.cat([values[k].reshape(-1) for k in keys])
    return flat, [(k, values[k].numel()) for k in keys]


def _unflatten_into(masks: Masks, flat_remove: torch.Tensor, layout: list[tuple[str, int]]) -> Masks:
    """Clear mask entries where ``flat_remove`` is True."""
    out = _copy_masks(masks)
    offset = 0
    for k, n in layout:
        rem = flat_remove[offset : offset + n].reshape(out[k].shape)
        out[k] = out[k] & ~rem
        offset += n
    return out


def random_weight_lesion(state: NetState, fraction: float, seed: int) -> Masks:
    """Remove ``round(fraction * n_weights)`` currently-alive weight connections uniformly."""
    alive, layout = _flat_weights(state, state.masks)
    n_total = alive.numel()
    n_remove = int(round(fraction * n_total))
    alive_idx = torch.nonzero(alive, as_tuple=False).reshape(-1).cpu()
    if n_remove > alive_idx.numel():
        raise ValueError(f"cannot remove {n_remove} of {alive_idx.numel()} alive weights")
    perm = torch.randperm(alive_idx.numel(), generator=make_generator(seed))
    remove = torch.zeros(n_total, dtype=torch.bool)
    remove[alive_idx[perm[:n_remove]]] = True
    return _unflatten_into(state.masks, remove.to(alive.device), layout)


def hidden_layers(state: NetState) -> list[str]:
    """Layers whose outputs are hidden units (all but the output layer)."""
    return layer_names(state.sizes)[:-1]


def neuron_lesion(state: NetState, fraction: float, seed: int, layers: list[str] | str = "fc1") -> tuple[Masks, dict[str, list[int]]]:
    """Remove whole hidden units (incoming weights, bias, outgoing weights).

    Args:
        state: Network to lesion.
        fraction: Fraction of hidden units in ``layers`` to remove.
        seed: RNG seed for the choice of units.
        layers: Hidden layer name(s) (``'fc1'`` = first hidden layer) or ``'all'``.
            In an MLP unit indices carry no spatial meaning, so "localized"
            damage here means damage confined to one layer.

    Returns:
        The new masks and a dict ``layer -> removed unit indices``.
    """
    names = layer_names(state.sizes)
    if layers == "all":
        layers = hidden_layers(state)
    elif isinstance(layers, str):
        layers = [layers]
    for layer in layers:
        if layer not in hidden_layers(state):
            raise ValueError(f"{layer} is not a hidden layer (choose from {hidden_layers(state)})")
    units = [(layer, j) for layer in layers for j in range(state.params[f"{layer}.bias"].numel())]
    n_remove = int(round(fraction * len(units)))
    perm = torch.randperm(len(units), generator=make_generator(seed))[:n_remove].tolist()
    removed: dict[str, list[int]] = {layer: [] for layer in layers}
    for i in sorted(perm):
        removed[units[i][0]].append(units[i][1])
    out = _copy_masks(state.masks)
    for layer, idx in removed.items():
        if not idx:
            continue
        nxt = names[names.index(layer) + 1]
        t = torch.tensor(idx, dtype=torch.long, device=out[f"{layer}.bias"].device)
        out[f"{layer}.weight"][t, :] = False
        out[f"{layer}.bias"][t] = False
        out[f"{nxt}.weight"][:, t] = False
    return out, removed


def saliency_scores(state: NetState, data: Split) -> dict[str, torch.Tensor]:
    """First-order Taylor importance ``|w · dL/dw|`` of each weight on ``data``."""
    params = {k: v.detach().clone().requires_grad_(True) for k, v in state.params.items()}
    loss = F.cross_entropy(forward(params, data.x, state.masks), data.y)
    grads = torch.autograd.grad(loss, list(params.values()))
    return {k: (params[k].detach() * g).abs() for k, g in zip(params, grads)}


def targeted_lesion(state: NetState, fraction: float, score: str = "magnitude", data: Split | None = None) -> Masks:
    """Remove the ``fraction`` most important alive weights (ranked globally).

    Args:
        state: Network to lesion.
        fraction: Fraction of all weight connections to remove.
        score: ``'magnitude'`` (|w|) or ``'saliency'`` (|w·dL/dw| on ``data``).
        data: Required for saliency; use validation data, never test data.
    """
    if score == "magnitude":
        scores = {k: v.abs() for k, v in state.params.items()}
    elif score == "saliency":
        if data is None:
            raise ValueError("saliency lesion needs data")
        scores = saliency_scores(state, data)
    else:
        raise ValueError(f"unknown score {score!r}")
    flat_score, layout = _flat_weights(state, scores)
    alive, _ = _flat_weights(state, state.masks)
    n_remove = int(round(fraction * flat_score.numel()))
    flat_score = torch.where(alive, flat_score, torch.full_like(flat_score, -1.0))
    # stable sort => deterministic tie-breaking by position
    order = torch.sort(flat_score.cpu(), descending=True, stable=True).indices[:n_remove]
    remove = torch.zeros_like(alive, device="cpu")
    remove[order] = True
    return _unflatten_into(state.masks, remove.to(alive.device), layout)


def make_lesion(state: NetState, spec: dict[str, Any], seed: int, saliency_data: Split | None = None) -> tuple[NetState, dict[str, Any]]:
    """Build the damaged network described by ``spec`` from ``state``.

    Args:
        state: The intact reference network f0 (not modified).
        spec: ``{"type": ..., "severity": float, ...}``; see module docstring.
        seed: Seed for stochastic lesions.
        saliency_data: Validation data for saliency ranking.

    Returns:
        ``(damaged_state, info)`` where ``damaged_state`` shares f0's parameter
        values but carries the lesion mask, frozen.
    """
    kind, sev = spec["type"], float(spec["severity"])
    info: dict[str, Any] = {"lesion_type": kind, "severity": sev}
    if kind == "random":
        masks = random_weight_lesion(state, sev, seed)
    elif kind == "neuron":
        masks, removed = neuron_lesion(state, sev, seed, spec.get("layers", "fc1"))
        info["removed_units"] = {k: len(v) for k, v in removed.items()}
    elif kind == "targeted_magnitude":
        masks = targeted_lesion(state, sev, "magnitude")
    elif kind == "targeted_saliency":
        masks = targeted_lesion(state, sev, "saliency", saliency_data)
    else:
        raise ValueError(f"unknown lesion type {kind!r}; choose from {LESION_TYPES}")
    info.update(lesion_stats(state.masks, masks))
    return state.with_masks(masks).frozen(), info


def lesion_stats(before: Masks, after: Masks) -> dict[str, float]:
    """Counts of removed weights / parameters between two mask dicts."""
    w_keys = [k for k in before if k.endswith(".weight")]
    n_w = sum(before[k].numel() for k in w_keys)
    rem_w = sum((before[k] & ~after[k]).sum().item() for k in w_keys)
    n_p = sum(v.numel() for v in before.values())
    rem_p = sum((before[k] & ~after[k]).sum().item() for k in before)
    return {
        "removed_weights": int(rem_w),
        "removed_weight_frac": rem_w / n_w,
        "removed_params": int(rem_p),
        "removed_param_frac": rem_p / n_p,
    }
