"""Black-box baseline: separable CMA-ES on a sensitivity-chosen sparse support.

1. Support (where): the k parameters with the largest |ĝ|, where ĝ is the
   forward-only finite-difference sensitivity of :mod:`reroute.repair.sensitivity`
   (charged), k = the L0 budget.
2. Start (seeding): a short line search along −ĝ on that support (charged).
3. Search (how much): separable (diagonal) CMA-ES (Ros & Hansen, 2008) over the
   deltas of the support, initial per-coordinate step = ``sigma0`` × the weight
   std of the coordinate's tensor; populations are evaluated with the batched
   forward oracle. Returns the best candidate ever evaluated.

No backpropagation; the lesion mask is fixed; same compute accounting as all
other methods. Used to ask whether EMIR's evolutionary machinery beats a
standard black-box optimiser given the same support and compute.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from reroute.repair.base import RepairContext, RepairMethod, RepairResult, register_repair
from reroute.repair.sensitivity import fd_sensitivity


@register_repair("cmaes")
class SepCMAES(RepairMethod):
    """Separable CMA-ES on the top-k forward-sensitivity support (see module docstring)."""

    uses_gradients = False
    allowed_hparams = frozenset({"popsize", "sigma0", "fd_batch", "line_lrs", "k_cap_frac"})

    def repair(self, ctx: RepairContext) -> RepairResult:
        hp = {"popsize": 32, "sigma0": 0.5, "fd_batch": 250, "line_lrs": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0], "k_cap_frac": 0.30, **self.hparams}
        dev = ctx.device
        dmg = ctx.damaged
        keys = list(dmg.params)
        shapes = {k: dmg.params[k].shape for k in keys}
        sizes = [dmg.params[k].numel() for k in keys]
        base = torch.cat([dmg.params[k].reshape(-1) for k in keys])
        alive = torch.cat([dmg.masks[k].reshape(-1) for k in keys])
        scale = torch.cat([torch.full((dmg.params[k].numel(),), max(dmg.params[k][dmg.masks[k]].std().item(), 1e-2) if dmg.masks[k].sum() > 1 else 1e-2, device=dev) for k in keys])
        gen = torch.Generator(device=dev).manual_seed(int(ctx.seed))
        n_data = len(ctx.data)
        sub = None if hp["fd_batch"] is None else torch.randperm(n_data, generator=gen, device=dev)[: int(hp["fd_batch"])]
        g = fd_sensitivity(ctx, dmg.params, idx=sub)
        gflat = torch.cat([g[k].reshape(-1) for k in keys]) * alive
        k = ctx.budget_k if ctx.budget_k is not None else int(round(hp["k_cap_frac"] * ctx.n_params))
        k = max(1, min(k, int(alive.sum().item())))
        support = torch.topk(gflat.abs(), k).indices
        n = support.numel()
        sc = scale[support]

        def evaluate(deltas: torch.Tensor) -> torch.Tensor:
            p = deltas.shape[0]
            full = base.expand(p, -1).clone()
            full[:, support] += deltas
            pop, off = {}, 0
            for key, sz in zip(keys, sizes):
                pop[key] = full[:, off : off + sz].reshape(p, *shapes[key])
                off += sz
            return ctx.loss_batch(pop)

        # seeding: line search along -g on the support (the zero step = damaged network)
        lrs = [0.0] + list(hp["line_lrs"])
        cand = torch.stack([-lr * gflat[support] for lr in lrs])
        losses = evaluate(cand)
        bi = int(torch.argmin(losses))
        m = cand[bi].clone()
        best_x, best_f = m.clone(), float(losses[bi])
        lam = int(hp["popsize"])
        mu = lam // 2
        w = torch.log(torch.tensor(mu + 0.5, device=dev)) - torch.log(torch.arange(1, mu + 1, device=dev, dtype=torch.float32))
        w = w / w.sum()
        mueff = float(1.0 / (w**2).sum())
        cs = (mueff + 2) / (n + mueff + 5)
        ds = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        c1 = 2 / ((n + 1.3) ** 2 + mueff) * (n + 2) / 3
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff) * (n + 2) / 3)
        chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        sigma = float(hp["sigma0"])
        d2 = sc**2  # diagonal covariance, starts at the per-coordinate weight scale
        ps = torch.zeros(n, device=dev)
        pc = torch.zeros(n, device=dev)
        gens = 0
        while ctx.meter.remaining >= lam:
            z = torch.randn(lam, n, generator=gen, device=dev)
            y = z * d2.sqrt()
            x = m + sigma * y
            f = evaluate(x)
            order = torch.argsort(f)
            if float(f[order[0]]) < best_f:
                best_f, best_x = float(f[order[0]]), x[order[0]].clone()
            ysel = y[order[:mu]]
            yw = (w[:, None] * ysel).sum(0)
            m = m + sigma * yw
            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (yw / d2.sqrt())
            gens += 1
            hsig = float(ps.norm() / math.sqrt(1 - (1 - cs) ** (2 * gens)) / chi < 1.4 + 2 / (n + 1))
            pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * yw
            d2 = (1 - c1 - cmu) * d2 + c1 * pc**2 + cmu * (w[:, None] * ysel**2).sum(0)
            d2 = d2.clamp(min=1e-20)
            sigma *= math.exp((cs / ds) * (float(ps.norm()) / chi - 1))
            sigma = float(np.clip(sigma, 1e-8, 1e3))
        full = base.clone()
        full[support] += best_x
        params, update_mask, off = {}, {}, 0
        changed = full != base
        for key, sz in zip(keys, sizes):
            params[key] = full[off : off + sz].reshape(shapes[key]).clone()
            update_mask[key] = changed[off : off + sz].reshape(shapes[key]).clone()
            off += sz
        return RepairResult(params, update_mask, {"generations": gens, "n_selected": int(changed.sum().item()), "loss_last": best_f, "kept_damaged": not bool(changed.any())})
