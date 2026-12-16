"""Gradient-free random repair (null baseline for black-box methods such as EMIR)."""

from __future__ import annotations

import torch

from reroute.repair.base import RepairContext, RepairMethod, RepairResult, register_repair
from reroute.repair.selection import mask_count, random_k_mask
from reroute.utils.seed import make_generator


@register_repair("random_search")
class RandomSearchRepair(RepairMethod):
    """Random repair: modify k randomly chosen surviving parameters.

    A random subset of size k is drawn once. Then, with the whole compute
    budget, independent Gaussian perturbations of that subset are sampled
    (σ = ``sigma`` × std of the layer's surviving weights) and the candidate
    with the lowest repair-set loss is kept. The unmodified damaged network is
    always a candidate, so if no perturbation helps the method returns the
    damaged network unchanged (L0 = 0) – it is reported, not hidden.

    Uses only the forward oracle (1 pass per candidate), i.e. the same access
    an evolutionary black-box method will have.
    """

    uses_gradients = False
    allowed_hparams = frozenset({"sigma", "batched", "chunk"})

    def repair(self, ctx: RepairContext) -> RepairResult:
        sigma = float(self.hparams.get("sigma", 0.5))
        update_mask = random_k_mask(ctx.alive, ctx.budget_k, ctx.seed)
        base = ctx.damaged.params
        std = {}
        for k, v in base.items():
            alive_vals = v[ctx.alive[k]]
            std[k] = alive_vals.std().item() if alive_vals.numel() > 1 else 0.0
        gen = make_generator(ctx.seed + 104729)
        best, best_loss = base, ctx.loss(base)
        n_candidates, n_improved = 0, 0
        if self.hparams.get("batched", False):
            # Same algorithm, candidates drawn on-device in chunks and scored with the
            # batched oracle. Different random stream from the sequential path (which
            # is kept as the default so results/sweep stays bit-reproducible).
            dev_gen = torch.Generator(device=ctx.device).manual_seed(ctx.seed + 104729)
            chunk = int(self.hparams.get("chunk", 64))
            while ctx.meter.remaining >= 1.0:
                c = int(min(chunk, ctx.meter.remaining // 1.0))
                pop = {
                    k: torch.where(update_mask[k], v + torch.randn((c, *v.shape), generator=dev_gen, device=v.device) * (sigma * std[k]), v)
                    for k, v in base.items()
                }
                losses = ctx.loss_batch(pop).tolist()
                for i, loss in enumerate(losses):
                    n_candidates += 1
                    if loss < best_loss:
                        best, best_loss = {k: v[i] for k, v in pop.items()}, loss
                        n_improved += 1
            changed = best is not base
            return RepairResult(
                {k: v.clone() for k, v in best.items()},
                update_mask,
                {"n_candidates": n_candidates, "n_improved": n_improved, "kept_damaged": not changed, "n_selected": mask_count(update_mask), "loss_last": best_loss},
            )
        while ctx.meter.remaining >= 1.0:
            cand = {}
            for k, v in base.items():
                noise = torch.randn(v.shape, generator=gen).to(v.device) * (sigma * std[k])
                cand[k] = torch.where(update_mask[k], v + noise, v)
            loss = ctx.loss(cand)
            n_candidates += 1
            if loss < best_loss:
                best, best_loss = cand, loss
                n_improved += 1
        changed = best is not base
        return RepairResult(
            {k: v.clone() for k, v in best.items()},
            update_mask,
            {"n_candidates": n_candidates, "n_improved": n_improved, "kept_damaged": not changed, "n_selected": mask_count(update_mask), "loss_last": best_loss},
        )
