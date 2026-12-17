"""Zeroth-order baseline: SPSA / MeZO-style sparse repair (no backpropagation).

1. Support (where): the k parameters with the largest forward-only
   sensitivity |ĝ| (``support="fd"``, charged like in EMIR v2 / CMA-ES), or k
   random surviving parameters (``support="random"``).
2. Steps (how much): at each step, ``q`` random Gaussian directions z on the
   support (scaled per coordinate by the weight std of its tensor) are probed
   at θ ± ε·s⊙z (2q forward passes, batched); the SPSA estimate
   ĝ = mean_i [(L⁺ᵢ − L⁻ᵢ) / 2ε] zᵢ drives an SGD (or Adam) step θ ← θ − lr·s⊙ĝ.
   This is the classic simultaneous-perturbation estimator (Spall, 1992), as
   used for memory-efficient zeroth-order fine-tuning (MeZO).
3. The best iterate (lowest repair loss among the probed / current points) is
   returned, so the repair is never worse than the damaged network on the
   repair set.

It is the standard black-box control for EMIR: same oracle, same compute
accounting, same L0 budget.
"""

from __future__ import annotations

import torch

from reroute.repair.base import RepairContext, RepairMethod, RepairResult, register_repair
from reroute.repair.selection import random_k_mask
from reroute.repair.sensitivity import fd_sensitivity


@register_repair("spsa")
class SPSARepair(RepairMethod):
    """Zeroth-order SPSA/MeZO repair on a sparse support (see module docstring)."""

    uses_gradients = False
    allowed_hparams = frozenset({"lr", "eps", "q", "support", "fd_batch", "optimizer", "k_cap_frac"})

    def repair(self, ctx: RepairContext) -> RepairResult:
        hp = {"lr": 0.1, "eps": 0.05, "q": 8, "support": "fd", "fd_batch": 100, "optimizer": "sgd", "k_cap_frac": 0.30, **self.hparams}
        dev = ctx.device
        dmg = ctx.damaged
        keys = list(dmg.params)
        shapes = {k: dmg.params[k].shape for k in keys}
        sizes = [dmg.params[k].numel() for k in keys]
        base = torch.cat([dmg.params[k].reshape(-1) for k in keys])
        alive = torch.cat([dmg.masks[k].reshape(-1) for k in keys])
        scale = torch.cat([torch.full((dmg.params[k].numel(),), max(dmg.params[k][dmg.masks[k]].std().item(), 1e-2) if dmg.masks[k].sum() > 1 else 1e-2, device=dev) for k in keys])
        gen = torch.Generator(device=dev).manual_seed(int(ctx.seed))
        k = ctx.budget_k if ctx.budget_k is not None else int(round(hp["k_cap_frac"] * ctx.n_params))
        k = max(1, min(k, int(alive.sum().item())))
        if hp["support"] == "fd":
            n_data = len(ctx.data)
            sub = None if hp["fd_batch"] is None else torch.randperm(n_data, generator=gen, device=dev)[: int(hp["fd_batch"])]
            g = fd_sensitivity(ctx, dmg.params, idx=sub)
            gflat = torch.cat([g[key].reshape(-1) for key in keys]) * alive
            support = torch.topk(gflat.abs(), k).indices
        elif hp["support"] == "random":
            m = random_k_mask(dmg.masks, k, ctx.seed)
            support = torch.nonzero(torch.cat([m[key].reshape(-1) for key in keys])).reshape(-1)
        else:
            raise ValueError(f"unknown support {hp['support']!r}")
        n = support.numel()
        s = scale[support]

        def evaluate(deltas: torch.Tensor) -> torch.Tensor:
            p = deltas.shape[0]
            full = base.expand(p, -1).clone()
            full[:, support] += deltas
            pop, off = {}, 0
            for key, sz in zip(keys, sizes):
                pop[key] = full[:, off : off + sz].reshape(p, *shapes[key])
                off += sz
            return ctx.loss_batch(pop)

        q, eps, lr = int(hp["q"]), float(hp["eps"]), float(hp["lr"])
        x = torch.zeros(n, device=dev)
        best_x, best_f = x.clone(), float(evaluate(x[None])[0])
        m1 = torch.zeros(n, device=dev)
        m2 = torch.zeros(n, device=dev)
        steps = 0
        while ctx.meter.remaining >= 2 * q:
            z = torch.randn(q, n, generator=gen, device=dev)
            f = evaluate(torch.cat([x + eps * s * z, x - eps * s * z]))
            fp, fm = f[:q], f[q:]
            i = int(torch.argmin(f))
            if float(f[i]) < best_f:  # keep the best probed point
                best_f = float(f[i])
                best_x = (x + eps * s * z[i]) if i < q else (x - eps * s * z[i - q])
            ghat = (((fp - fm) / (2 * eps))[:, None] * z).mean(0)
            steps += 1
            if hp["optimizer"] == "adam":
                m1 = 0.9 * m1 + 0.1 * ghat
                m2 = 0.999 * m2 + 0.001 * ghat**2
                upd = (m1 / (1 - 0.9**steps)) / ((m2 / (1 - 0.999**steps)).sqrt() + 1e-8)
            else:
                upd = ghat
            x = x - lr * s * upd
        if ctx.meter.remaining >= 1:
            fx = float(evaluate(x[None])[0])
            if fx < best_f:
                best_f, best_x = fx, x
        full = base.clone()
        full[support] += best_x
        changed = full != base
        params, update, off = {}, {}, 0
        for key, sz in zip(keys, sizes):
            params[key] = full[off : off + sz].reshape(shapes[key]).clone()
            update[key] = changed[off : off + sz].reshape(shapes[key]).clone()
            off += sz
        return RepairResult(params, update, {"steps": steps, "n_selected": int(changed.sum().item()), "loss_last": best_f, "kept_damaged": not bool(changed.any())})
