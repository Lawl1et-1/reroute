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

from reroute.models.mlp import Masks, NetState, Params, forward, full_masks, init_params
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
    masks: Masks | None = None,
    kd_weight: float = 0.0,
    holdout_frac: float = 0.0,
    eval_every: int = 10,
) -> tuple[Params, dict[str, Any]]:
    """Adam fine-tuning of ``start`` restricted to ``update_mask``.

    ``holdout_frac > 0`` enables early stopping: that fraction of the repair set
    is held out, training uses the rest, and the parameters with the lowest
    hold-out loss (checked every ``eval_every`` steps, each check charged) are
    returned. Only repair data is used.

    ``masks`` overrides the lesion mask (regrowth: selected lesioned connections
    are switched on). ``kd_weight > 0`` adds ``kd_weight * KL(f0 || f)`` on the
    repair images (behaviour-informed runs only; needs the teacher outputs).

    Uses all remaining compute: ``floor(remaining / 3)`` full-batch-equivalent
    steps (mini-batches are charged proportionally to their size).

    Returns:
        Final parameters (non-selected entries bit-identical to ``start``) and
        an info dict with the loss curve.
    """
    masks = ctx.damaged.masks if masks is None else masks
    if kd_weight and ctx.teacher_logits is None:
        raise PermissionError("kd_weight > 0 needs the teacher outputs (behaviour-informed run)")
    params = {k: v.detach().clone().requires_grad_(True) for k, v in start.items()}
    opt = torch.optim.Adam(params.values(), lr=lr)
    n_all = len(ctx.data)
    train_x, train_y, teacher = ctx.data.x, ctx.data.y, ctx.teacher_logits
    hold = None
    if holdout_frac > 0:
        perm_h = torch.randperm(n_all, generator=make_generator(seed + 31337)).to(ctx.device)
        n_hold = max(1, int(round(holdout_frac * n_all)))
        hold, tr = perm_h[:n_hold], perm_h[n_hold:]
        train_x, train_y = ctx.data.x[tr], ctx.data.y[tr]
        teacher = None if teacher is None else teacher[tr]
    n = int(train_y.shape[0])
    bs = n if batch_size is None else min(batch_size, n)
    cost = PASSES_PER_STEP * bs / n_all
    eval_cost = 0.0 if hold is None else hold.numel() / n_all
    per_step = cost + (eval_cost / eval_every if hold is not None else 0.0)
    n_steps = int(ctx.meter.remaining // per_step)
    best_params, best_hold, best_step = None, float("inf"), 0
    gen = make_generator(seed)
    losses: list[float] = []
    perm, pos = None, n
    for _ in range(n_steps):
        if bs == n:
            x, y = train_x, train_y
            t = teacher
        else:
            if pos + bs > n:
                perm, pos = torch.randperm(n, generator=gen).to(ctx.device), 0
            idx = perm[pos : pos + bs]
            pos += bs
            x, y = train_x[idx], train_y[idx]
            t = None if teacher is None else teacher[idx]
        ctx.meter.charge(cost)
        logits = forward(params, x, masks)
        loss = F.cross_entropy(logits, y)
        if kd_weight:
            loss = loss + kd_weight * F.kl_div(F.log_softmax(logits, 1), F.log_softmax(t, 1), log_target=True, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for k, p in params.items():
            p.grad.mul_(update_mask[k])
        opt.step()
        losses.append(loss.item())
        if hold is not None and (len(losses) % eval_every == 0 or len(losses) == n_steps) and ctx.meter.remaining >= eval_cost:
            ctx.meter.charge(eval_cost)
            with torch.no_grad():
                hl = F.cross_entropy(forward(params, ctx.data.x[hold], masks), ctx.data.y[hold]).item()
            if hl < best_hold:
                best_hold, best_step = hl, len(losses)
                best_params = {k: v.detach().clone() for k, v in params.items()}
    final = params if best_params is None else best_params
    with torch.no_grad():
        out = {k: torch.where(update_mask[k], final[k].detach(), start[k]) for k in params}
    return out, {"steps": n_steps, "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None, "best_step": best_step}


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
    without a budget, all surviving parameters are tuned.

    Options (fair counterparts of EMIR's options):
        ``kd_weight``  add distillation from f0's outputs (behaviour-informed runs);
        ``regrow``     select the top-k by |dL/dθ| among surviving *and* lesioned
                       connections (lesioned ones start at 0 = regrowth)."""

    allowed_hparams = frozenset({"lr", "batch_size", "kd_weight", "regrow", "holdout_frac", "eval_every"})
    edits_topology = True  # only when regrow=True

    def select(self, ctx: RepairContext) -> tuple[Masks, dict[str, Any]]:
        if ctx.budget_k is None:
            return all_alive(ctx.alive), {"selection": "all_alive"}
        ctx.meter.charge(PASSES_PER_STEP)
        if self.hparams.get("regrow"):
            open_net = NetState(ctx.damaged.sizes, ctx.damaged.params, full_masks(ctx.damaged.params))
            scores = gradient_scores(open_net, ctx.data.x, ctx.data.y)
            everything = {k: torch.ones_like(v, dtype=torch.bool) for k, v in ctx.alive.items()}
            return topk_mask(scores, everything, ctx.budget_k), {"selection": "topk_grad_regrow"}
        scores = gradient_scores(ctx.damaged, ctx.data.x, ctx.data.y)
        return topk_mask(scores, ctx.alive, ctx.budget_k), {"selection": "topk_grad"}

    def repair(self, ctx: RepairContext) -> RepairResult:
        update_mask, info = self.select(ctx)
        masks = None
        if self.hparams.get("regrow"):
            masks = {k: ctx.alive[k] | update_mask[k] for k in update_mask}
        params, ft_info = masked_finetune(
            ctx, ctx.damaged.params, update_mask, lr=float(self.hparams.get("lr", 1e-3)), batch_size=self.hparams.get("batch_size"),
            seed=ctx.seed, masks=masks, kd_weight=float(self.hparams.get("kd_weight", 0.0)),
            holdout_frac=float(self.hparams.get("holdout_frac", 0.0)), eval_every=int(self.hparams.get("eval_every", 10)),
        )
        info.update(ft_info)
        info["n_selected"] = mask_count(update_mask)
        if masks is not None:  # only connections that actually became non-zero are regrown
            masks = {k: ctx.alive[k] | (update_mask[k] & (params[k] != 0)) for k in masks}
        return RepairResult(params, update_mask, info, masks=masks)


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


@register_repair("iht_ft")
class IHTFineTune(RepairMethod):
    """Sparse fine-tuning by iterative hard thresholding (IHT).

    Each step: an Adam step on *all* surviving parameters, then a projection
    that keeps only the k largest changes |θ − θ_damaged| and resets the others
    to their damaged value (so L0 ≤ k at every step). Unlike ``global_ft``, the
    support is re-selected continuously – the gradient-based counterpart of
    EMIR v2's support refresh. Same compute accounting (3 passes per step).
    """

    uses_gradients = True
    allowed_hparams = frozenset({"lr"})

    def repair(self, ctx: RepairContext) -> RepairResult:
        lr = float(self.hparams.get("lr", 3e-3))
        alive = ctx.alive
        start = ctx.damaged.params
        if ctx.budget_k is None:
            params, info = masked_finetune(ctx, start, all_alive(alive), lr=lr, seed=ctx.seed)
            return RepairResult(params, all_alive(alive), info)
        keys = list(start)
        params = {k: v.detach().clone().requires_grad_(True) for k, v in start.items()}
        opt = torch.optim.Adam(params.values(), lr=lr)
        n_steps = int(ctx.meter.remaining // PASSES_PER_STEP)
        k = ctx.budget_k
        for _ in range(n_steps):
            ctx.meter.charge(PASSES_PER_STEP)
            loss = F.cross_entropy(forward(params, ctx.data.x, ctx.damaged.masks), ctx.data.y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for key, p in params.items():
                p.grad.mul_(alive[key])
            opt.step()
            with torch.no_grad():  # projection onto {L0(θ − θ_d) ≤ k}
                delta = torch.cat([((params[key] - start[key]) * alive[key]).reshape(-1) for key in keys])
                keep = torch.zeros_like(delta, dtype=torch.bool)
                keep[torch.topk(delta.abs(), min(k, delta.numel())).indices] = True
                keep &= delta != 0
                off = 0
                for key in keys:
                    n = params[key].numel()
                    m = keep[off : off + n].reshape(params[key].shape)
                    params[key].copy_(torch.where(m, params[key], start[key]))
                    off += n
        with torch.no_grad():
            out = {key: params[key].detach().clone() for key in keys}
            update = {key: (out[key] != start[key]) & alive[key] for key in keys}
        return RepairResult(out, update, {"steps": n_steps, "n_selected": int(sum(m.sum().item() for m in update.values())), "loss_last": loss.item() if n_steps else None})
