"""Choosing *which* parameters a repair may modify (the L0 budget).

All functions return boolean "update masks" that are subsets of the alive
(surviving) parameters and contain at most ``k`` True entries.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from reroute.models.mlp import Masks, NetState, forward, layer_names
from reroute.utils.seed import make_generator


def _flat(d: dict[str, torch.Tensor], keys: list[str]) -> torch.Tensor:
    return torch.cat([d[k].reshape(-1) for k in keys])


def _unflat(flat: torch.Tensor, like: dict[str, torch.Tensor], keys: list[str]) -> dict[str, torch.Tensor]:
    out, off = {}, 0
    for k in keys:
        n = like[k].numel()
        out[k] = flat[off : off + n].reshape(like[k].shape)
        off += n
    return out


def mask_count(m: Masks) -> int:
    """Number of True entries in a mask dict."""
    return int(sum(v.sum().item() for v in m.values()))


def all_alive(alive: Masks) -> Masks:
    """Update mask = every surviving parameter."""
    return {k: v.clone() for k, v in alive.items()}


def topk_mask(scores: dict[str, torch.Tensor], allowed: Masks, k: int | None) -> Masks:
    """Select the ``k`` allowed entries with the highest score (global ranking)."""
    if k is None:
        return all_alive(allowed)
    keys = list(allowed)
    flat_allowed = _flat(allowed, keys)
    flat_s = torch.where(flat_allowed, _flat(scores, keys).float(), torch.full_like(flat_allowed, float("-inf"), dtype=torch.float))
    k = min(k, int(flat_allowed.sum().item()))
    sel = torch.zeros_like(flat_allowed)
    if k > 0:
        idx = torch.sort(flat_s.cpu(), descending=True, stable=True).indices[:k].to(sel.device)
        sel[idx] = True
    return _unflat(sel, allowed, keys)


def random_k_mask(allowed: Masks, k: int | None, seed: int) -> Masks:
    """Select ``k`` allowed entries uniformly at random."""
    if k is None:
        return all_alive(allowed)
    keys = list(allowed)
    flat_allowed = _flat(allowed, keys)
    idx = torch.nonzero(flat_allowed).reshape(-1).cpu()
    k = min(k, idx.numel())
    perm = torch.randperm(idx.numel(), generator=make_generator(seed))[:k]
    sel = torch.zeros(flat_allowed.numel(), dtype=torch.bool)
    sel[idx[perm]] = True
    return _unflat(sel.to(flat_allowed.device), allowed, keys)


def gradient_scores(damaged: NetState, x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """|dL/dθ| of the repair loss at the damaged state (masked entries get 0)."""
    params = {k: v.detach().clone().requires_grad_(True) for k, v in damaged.params.items()}
    loss = F.cross_entropy(forward(params, x, damaged.masks), y)
    grads = torch.autograd.grad(loss, list(params.values()))
    return {k: g.abs() * damaged.masks[k] for k, g in zip(params, grads)}


def damaged_units(damaged: NetState) -> list[tuple[str, int, float]]:
    """Units that lost incoming connections, as ``(layer, unit, lost_fraction)``.

    Units that are entirely dead (removed by a neuron lesion: bias and all
    incoming weights masked) are excluded: they have nothing left to tune.
    Assumes the pre-lesion network was fully connected.
    """
    out: list[tuple[str, int, float]] = []
    for layer in layer_names(damaged.sizes):
        w_m = damaged.masks[f"{layer}.weight"]
        b_m = damaged.masks[f"{layer}.bias"]
        lost = 1.0 - w_m.float().mean(1)
        dead = (~b_m) & (w_m.sum(1) == 0)
        for j in range(w_m.shape[0]):
            if not dead[j] and lost[j] > 0:
                out.append((layer, j, float(lost[j])))
    return out


def local_unit_mask(damaged: NetState, k: int | None, scores: dict[str, torch.Tensor], seed: int) -> tuple[Masks, dict]:
    """Local region: incoming weights + bias of the most-damaged units.

    Units are ranked by the fraction of incoming connections they lost (random
    tie-break). Whole units are added until the budget is filled; the last unit
    is filled partially by gradient score. If the damaged units together hold
    fewer than ``k`` parameters the region is exhausted and fewer than ``k``
    parameters are selected (reported in ``info['region_exhausted']``).
    """
    units = damaged_units(damaged)
    gen = make_generator(seed)
    jitter = torch.rand(len(units), generator=gen).tolist()
    units = [u for _, u in sorted(zip(jitter, units), key=lambda t: (-t[1][2], t[0]))]
    sel = {k_: torch.zeros_like(v) for k_, v in damaged.masks.items()}
    remaining = float("inf") if k is None else k
    n_units = 0
    for layer, j, _ in units:
        if remaining <= 0:
            break
        w_alive = damaged.masks[f"{layer}.weight"][j]
        b_alive = damaged.masks[f"{layer}.bias"][j]
        n_unit = int(w_alive.sum().item() + b_alive.item())
        if n_unit <= remaining:
            sel[f"{layer}.weight"][j] = w_alive
            sel[f"{layer}.bias"][j] = b_alive
            remaining -= n_unit
        else:
            take = int(remaining)
            s = torch.where(w_alive, scores[f"{layer}.weight"][j], torch.full_like(scores[f"{layer}.weight"][j], -1.0))
            idx = torch.sort(s.cpu(), descending=True, stable=True).indices[:take].to(s.device)
            sel[f"{layer}.weight"][j, idx] = True
            remaining = 0
        n_units += 1
    info = {
        "n_damaged_units": len(units),
        "n_units_selected": n_units,
        "region_exhausted": k is not None and remaining > 0,
    }
    return sel, info
