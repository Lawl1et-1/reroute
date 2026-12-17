"""Restoration baseline: put back the original weights (restoration mode only).

At budget k, regrow the k lesioned connections with the largest |W0| using
their *original* values. This is what perfect knowledge of the lost weights
buys at the same L0 budget, and needs no forward passes at all. It is the
restoration-oriented reference for Experiment A ("does repair require
recovering W0?"); it requires ``give_w0=True`` in the runner.
"""

from __future__ import annotations

import torch

from reroute.repair.base import RepairContext, RepairMethod, RepairResult, register_repair


@register_repair("restore_w0")
class RestoreW0(RepairMethod):
    """Regrow the k largest-|W0| lesioned connections with their original values."""

    uses_gradients = False
    edits_topology = True
    allowed_hparams = frozenset()

    def repair(self, ctx: RepairContext) -> RepairResult:
        if ctx.w0 is None:
            raise PermissionError("restore_w0 needs restoration mode (W0 provided by the runner)")
        keys = list(ctx.damaged.params)
        dead = torch.cat([(~ctx.damaged.masks[k]).reshape(-1) for k in keys])
        w0 = torch.cat([ctx.w0[k].reshape(-1) for k in keys])
        k = int(dead.sum().item()) if ctx.budget_k is None else min(ctx.budget_k, int(dead.sum().item()))
        score = torch.where(dead & (w0 != 0), w0.abs(), torch.full_like(w0, -1.0))
        pick = torch.topk(score, k).indices if k > 0 else torch.empty(0, dtype=torch.long, device=w0.device)
        pick = pick[score[pick] > 0]
        base = torch.cat([ctx.damaged.params[k_].reshape(-1) for k_ in keys])
        full = base.clone()
        full[pick] = w0[pick]
        sel = torch.zeros_like(dead)
        sel[pick] = True
        params, masks, update, off = {}, {}, {}, 0
        for k_ in keys:
            n = ctx.damaged.params[k_].numel()
            shp = ctx.damaged.params[k_].shape
            params[k_] = full[off : off + n].reshape(shp).clone()
            update[k_] = sel[off : off + n].reshape(shp).clone()
            masks[k_] = ctx.damaged.masks[k_] | update[k_]
            off += n
        return RepairResult(params, update, {"n_selected": int(pick.numel())}, masks=masks)
