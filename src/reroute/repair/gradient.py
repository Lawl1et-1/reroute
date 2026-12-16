"""Gradient-based classical repairs.

All share :func:`masked_finetune`: Adam on the repair-set cross-entropy, with
gradients multiplied by an *update mask* so that only the selected parameters
move (lesion mask kept fixed). Each full-batch step costs 3 passes
(forward + backward); the number of steps is whatever the compute budget allows
after parameter selection has been paid for.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from reroute.models.mlp import Masks, Params, forward, init_params
from reroute.repair.base import RepairContext, RepairMethod, RepairResult, register_repair
from reroute.repair.selection import (
    all_alive,
    gradient_scores,
    local_unit_mask,
    mask_count,
    random_k_mask,
    topk_mask,
)
from reroute.utils.seed import make_generator

PASSES_PER_STEP = 3.0  # forward + backward on the full repair set


def masked_finetune(
    ctx: RepairContext,
    start: Params,
    update_mask: Masks,
    lr: float,
    batch_size: int | None = None,
    seed: int = 0,
) -> tuple[Params, dict[str, Any]]:
    """Adam fine-tuning of ``start`` restricted to ``update_mask``.

    Uses all remaining compute: ``floor(remaining / 3)`` full-batch-equivalent
    steps (mini-batches are charged proportionally to their size).

    Returns:
        Final parameters (non-selected entries bit-identical to ``start``) and
        an info dict with the loss curve.
    """
    params = {k: v.detach().clone().requires_grad_(True) for k, v in start.items()}
    opt = torch.optim.Adam(params.values(), lr=lr)
    n = len(ctx.data)
    bs = n if batch_size is None else min(batch_size, n)
    cost = PASSES_PER_STEP * bs / n
    n_steps = int(ctx.meter.remaining // cost)
    gen = make_generator(seed)
    losses: list[float] = []
    perm, pos = None, n
    for _ in range(n_steps):
        if bs == n:
            x, y = ctx.data.x, ctx.data.y
        else:
            if pos + bs > n:
                perm, pos = torch.randperm(n, generator=gen).to(ctx.device), 0
            idx = perm[pos : pos + bs]
            pos += bs
            x, y = ctx.data.x[idx], ctx.data.y[idx]
        ctx.meter.charge(cost)
        loss = F.cross_entropy(forward(params, x, ctx.damaged.masks), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for k, p in params.items():
            p.grad.mul_(update_mask[k])
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        out = {k: torch.where(update_mask[k], params[k].detach(), start[k]) for k in params}
    return out, {"steps": n_steps, "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None}


class _FineTuneBase(RepairMethod):
    """Shared logic: select an update mask, then fine-tune from the damaged weights."""

    uses_gradients = True
    allowed_hparams = frozenset({"lr", "batch_size"})

    def select(self, ctx: RepairContext) -> tuple[Masks, dict[str, Any]]:
        raise NotImplementedError

    def repair(self, ctx: RepairContext) -> RepairResult:
        update_mask, info = self.select(ctx)
        params, ft_info = masked_finetune(
            ctx,
            ctx.damaged.params,
            update_mask,
            lr=float(self.hparams.get("lr", 1e-3)),
            batch_size=self.hparams.get("batch_size"),
            seed=ctx.seed,
        )
        info.update(ft_info)
        info["n_selected"] = mask_count(update_mask)
        return RepairResult(params, update_mask, info)


@register_repair("global_ft")
class GlobalFineTune(_FineTuneBase):
    """Global fine-tuning. Under a budget k, the k surviving parameters with the
    largest |dL/dθ| on the repair set (anywhere in the network) are tuned;
    without a budget, all surviving parameters are tuned."""

    def select(self, ctx: RepairContext) -> tuple[Masks, dict[str, Any]]:
        if ctx.budget_k is None:
            return all_alive(ctx.alive), {"selection": "all_alive"}
        ctx.meter.charge(PASSES_PER_STEP)
        scores = gradient_scores(ctx.damaged, ctx.data.x, ctx.data.y)
        return topk_mask(scores, ctx.alive, ctx.budget_k), {"selection": "topk_grad"}


@register_repair("local_ft")
class LocalFineTune(_FineTuneBase):
    """Local fine-tuning restricted to the units most affected by the lesion
    (their incoming weights and bias); see :func:`local_unit_mask`."""

    def select(self, ctx: RepairContext) -> tuple[Masks, dict[str, Any]]:
        ctx.meter.charge(PASSES_PER_STEP)
        scores = gradient_scores(ctx.damaged, ctx.data.x, ctx.data.y)
        mask, info = local_unit_mask(ctx.damaged, ctx.budget_k, scores, ctx.seed)
        info["selection"] = "damaged_units"
        return mask, info


@register_repair("random_subset_ft")
class RandomSubsetFineTune(_FineTuneBase):
    """Control: gradient fine-tuning of k *randomly chosen* surviving parameters.
    Separates the effect of *which* parameters are chosen from *how* they are changed."""

    def select(self, ctx: RepairContext) -> tuple[Masks, dict[str, Any]]:
        return random_k_mask(ctx.alive, ctx.budget_k, ctx.seed), {"selection": "random"}


@register_repair("retrain")
class RetrainFromScratch(RepairMethod):
    """Full retraining: fresh random initialisation of every surviving parameter,
    trained on the repair set with the same compute budget. The lesion mask
    (the damaged topology) is kept. Necessarily modifies all surviving
    parameters, so it ignores ``budget_k`` (reported as such)."""

    uses_gradients = True
    allowed_hparams = frozenset({"lr", "batch_size"})

    def repair(self, ctx: RepairContext) -> RepairResult:
        fresh = init_params(ctx.damaged.sizes, make_generator(ctx.seed + 7919), ctx.device)
        update_mask = all_alive(ctx.alive)
        params, info = masked_finetune(
            ctx,
            fresh,
            update_mask,
            lr=float(self.hparams.get("lr", 3e-3)),
            batch_size=self.hparams.get("batch_size"),
            seed=ctx.seed,
        )
        info.update({"selection": "all_alive_reinit", "ignores_budget": ctx.budget_k is not None, "n_selected": mask_count(update_mask)})
        return RepairResult(params, update_mask, info)
