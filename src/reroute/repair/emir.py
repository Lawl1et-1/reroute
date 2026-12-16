"""EMIR – Evolutionary Minimal-Intervention Repair.

Black-box repair: no gradients, only the forward oracle of the repair context.

Genome
    A sparse *intervention* on the damaged network: up to K genes, each a
    (surviving-parameter index, additive delta) pair, plus an on/off flag, and a
    per-individual mutation step size σ (log-normal self-adaptation). The lesion
    mask is never touched, so removed connections stay dead and any recovery
    has to come from new uses of the surviving parameters.

Objectives (NSGA-II, both minimised)
    1. repair-set cross-entropy of the intervened network;
    2. L0 = number of parameters actually changed.
    The budget k is a hard cap (K = k genes). The empty genome (= the damaged
    network) is seeded into the initial population and, being the L0 = 0
    extreme of the front, is never lost – EMIR therefore can never return a
    network with a higher repair loss than the damaged one.

Variation
    slot-wise uniform crossover; per-child expected numbers of gene
    perturbations / moves / insertions / deletions (``r_*``); new genes target
    a parameter of a *damaged unit* (a unit that lost inputs – structural
    information only, no gradients) with probability ``p_damaged``, otherwise a
    uniformly random surviving parameter. Deltas are scaled by the standard
    deviation of the surviving weights of the gene's tensor.

Output
    The lowest-repair-loss member of the final population (which respects
    L0 ≤ k by construction). The final non-dominated front (L0, loss) is
    returned in ``info['front']`` so one run also yields a cost/quality curve.

Compute
    Each candidate evaluation is charged by :meth:`RepairContext.loss_batch`
    (1 pass per candidate on the full repair set, proportionally less with
    ``eval_batch``); generations run until the budget is spent.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from reroute.models.mlp import Params
from reroute.repair.base import RepairContext, RepairMethod, RepairResult, register_repair
from reroute.repair.nsga2 import binary_tournament, crowding_distance, nondominated_sort, select_survivors
from reroute.repair.selection import local_unit_mask

DEFAULTS: dict[str, Any] = {
    "pop_size": 64,        # parents = offspring per generation
    "sigma0": 1.0,         # initial step, in units of the tensor's weight std
    "tau": 0.3,            # log-normal self-adaptation rate of sigma
    "sigma_min": 1e-3,
    "sigma_max": 10.0,
    "p_damaged": 0.5,      # prob. a new gene targets a damaged unit
    "p_crossover": 0.9,
    "r_perturb": 4.0,      # expected perturbed genes per child
    "r_move": 1.0,         # expected re-targeted genes per child
    "r_add": 2.0,          # expected inserted genes per child
    "r_del": 1.0,          # expected deleted genes per child
    "k_cap_frac": 0.30,    # genome length when the budget is unconstrained
    "eval_batch": None,    # None = full repair set; int = random mini-batch per generation
}


class _Space:
    """Flat view of the surviving parameters of the damaged network."""

    def __init__(self, ctx: RepairContext, seed: int) -> None:
        dmg = ctx.damaged
        self.keys = list(dmg.params)
        self.shapes = {k: dmg.params[k].shape for k in self.keys}
        self.sizes = [dmg.params[k].numel() for k in self.keys]
        self.base = torch.cat([dmg.params[k].reshape(-1) for k in self.keys])
        alive = torch.cat([dmg.masks[k].reshape(-1) for k in self.keys])
        self.alive_pos = torch.nonzero(alive).reshape(-1)
        self.n_alive = int(self.alive_pos.numel())
        scale = []
        for k in self.keys:
            v = dmg.params[k][dmg.masks[k]]
            s = v.std().item() if v.numel() > 1 else 0.0
            scale.append(torch.full((dmg.params[k].numel(),), s if s > 0 else 1e-2, device=self.base.device))
        self.scale = torch.cat(scale)[self.alive_pos]
        zeros = {k: torch.zeros_like(v) for k, v in dmg.params.items()}
        region, _ = local_unit_mask(dmg, None, zeros, seed)
        region_flat = torch.cat([region[k].reshape(-1) for k in self.keys])[self.alive_pos]
        self.damaged_pool = torch.nonzero(region_flat).reshape(-1)

    def materialize(self, idx: torch.Tensor, delta: torch.Tensor, active: torch.Tensor) -> tuple[Params, torch.Tensor, torch.Tensor]:
        """Population of genomes -> batched parameter dict, L0 per individual, flat params."""
        p = idx.shape[0]
        dense = torch.zeros(p, self.n_alive, device=self.base.device)
        dense.scatter_add_(1, idx, delta * active)
        full = self.base.expand(p, -1).clone()
        full[:, self.alive_pos] += dense
        l0 = (full != self.base).sum(1)
        out, off = {}, 0
        for k, n in zip(self.keys, self.sizes):
            out[k] = full[:, off : off + n].reshape(p, *self.shapes[k])
            off += n
        return out, l0, full

    def unflatten(self, flat: torch.Tensor) -> Params:
        out, off = {}, 0
        for k, n in zip(self.keys, self.sizes):
            out[k] = flat[off : off + n].reshape(self.shapes[k]).clone()
            off += n
        return out


@register_repair("emir")
class EMIR(RepairMethod):
    """Evolutionary Minimal-Intervention Repair (see module docstring)."""

    uses_gradients = False

    def __init__(self, **hparams: Any) -> None:
        unknown = set(hparams) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown EMIR hyper-parameters: {sorted(unknown)}")
        super().__init__(**{**DEFAULTS, **hparams})

    # -- genome helpers --------------------------------------------------
    def _sample_idx(self, space: _Space, shape: tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
        dev = space.base.device
        uni = torch.randint(0, space.n_alive, shape, generator=gen, device=dev)
        p = float(self.hparams["p_damaged"]) if space.damaged_pool.numel() else 0.0
        if p <= 0:
            return uni
        pick = torch.randint(0, space.damaged_pool.numel(), shape, generator=gen, device=dev)
        use_dmg = torch.rand(shape, generator=gen, device=dev) < p
        return torch.where(use_dmg, space.damaged_pool[pick], uni)

    def _new_delta(self, space: _Space, idx: torch.Tensor, sigma: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        return torch.randn(idx.shape, generator=gen, device=idx.device) * sigma[:, None] * space.scale[idx]

    def repair(self, ctx: RepairContext) -> RepairResult:
        hp = self.hparams
        dev = ctx.device
        space = _Space(ctx, ctx.seed)
        k_cap = ctx.budget_k if ctx.budget_k is not None else int(round(hp["k_cap_frac"] * ctx.n_params))
        K = max(1, min(k_cap, space.n_alive))
        P = int(hp["pop_size"])
        gen = torch.Generator(device=dev).manual_seed(int(ctx.seed))
        rng = np.random.default_rng(int(ctx.seed))
        n_data = len(ctx.data)
        bs = hp["eval_batch"]
        frac = 1.0 if bs is None else min(int(bs), n_data) / n_data
        final_cost = 0.0 if bs is None else float(P)  # full-set re-evaluation of the final population

        def evaluate(idx, delta, active):
            params, l0, _ = space.materialize(idx, delta, active)
            sub = None if bs is None else torch.randperm(n_data, generator=gen, device=dev)[: int(bs)]
            loss = ctx.loss_batch(params, sub)
            return np.stack([loss.cpu().numpy().astype(np.float64), l0.cpu().numpy().astype(np.float64)], 1)

        # -- initial population: empty genome + log-uniform sizes -----------
        sigma = torch.full((P,), float(hp["sigma0"]), device=dev)
        idx = self._sample_idx(space, (P, K), gen)
        delta = self._new_delta(space, idx, sigma, gen)
        u = torch.rand(P, generator=gen, device=dev)
        n_act = torch.exp(u * math.log(K + 1)).floor().clamp(1, K).long()
        n_act[0] = 0
        active = torch.arange(K, device=dev)[None, :] < n_act[:, None]
        if ctx.meter.remaining < P * frac + final_cost:
            raise ValueError(f"compute budget {ctx.compute_budget} too small for one EMIR population of {P}")
        f = evaluate(idx, delta, active)
        n_gen, n_evals = 0, P

        while ctx.meter.remaining >= P * frac + final_cost:
            ranks = nondominated_sort(f)
            crowd = crowding_distance(f, ranks)
            parents = torch.as_tensor(binary_tournament(ranks, crowd, 2 * P, rng), device=dev)
            a, b = parents[:P], parents[P:]
            # crossover (slot-wise uniform)
            take_b = (torch.rand(P, K, generator=gen, device=dev) < 0.5) & (torch.rand(P, 1, generator=gen, device=dev) < hp["p_crossover"])
            c_idx = torch.where(take_b, idx[b], idx[a])
            c_delta = torch.where(take_b, delta[b], delta[a])
            c_active = torch.where(take_b, active[b], active[a])
            c_sigma = torch.sqrt(sigma[a] * sigma[b])
            # self-adaptive step size
            c_sigma = (c_sigma * torch.exp(hp["tau"] * torch.randn(P, generator=gen, device=dev))).clamp(hp["sigma_min"], hp["sigma_max"])
            n_on = c_active.sum(1, keepdim=True).clamp(min=1).float()
            n_off = (K - c_active.sum(1, keepdim=True)).clamp(min=1).float()

            def coin(rate, pool):
                return torch.rand(P, K, generator=gen, device=dev) < (rate / pool)

            pert = c_active & coin(hp["r_perturb"], n_on)
            c_delta = c_delta + pert * self._new_delta(space, c_idx, c_sigma, gen)
            move = c_active & coin(hp["r_move"], n_on)
            new_idx = self._sample_idx(space, (P, K), gen)
            c_idx = torch.where(move, new_idx, c_idx)
            c_delta = torch.where(move, self._new_delta(space, c_idx, c_sigma, gen), c_delta)
            dele = c_active & coin(hp["r_del"], n_on)
            add = ~c_active & coin(hp["r_add"], n_off)
            new_idx = self._sample_idx(space, (P, K), gen)
            c_idx = torch.where(add, new_idx, c_idx)
            c_delta = torch.where(add, self._new_delta(space, c_idx, c_sigma, gen), c_delta)
            c_active = (c_active & ~dele) | add

            f_child = evaluate(c_idx, c_delta, c_active)
            n_evals += P
            # (mu + lambda) environmental selection
            idx, delta, active, sigma = (torch.cat([idx, c_idx]), torch.cat([delta, c_delta]), torch.cat([active, c_active]), torch.cat([sigma, c_sigma]))
            f_all = np.concatenate([f, f_child])
            keep = select_survivors(f_all, P)
            kt = torch.as_tensor(keep, device=dev)
            idx, delta, active, sigma, f = idx[kt], delta[kt], active[kt], sigma[kt], f_all[keep]
            n_gen += 1

        if bs is not None:  # noisy mini-batch fitness -> re-score on the full repair set
            params, l0, _ = space.materialize(idx, delta, active)
            f = np.stack([ctx.loss_batch(params).cpu().numpy(), l0.cpu().numpy()], 1).astype(np.float64)
        best = int(np.argmin(f[:, 0]))
        _, l0, full = space.materialize(idx[best : best + 1], delta[best : best + 1], active[best : best + 1])
        params = space.unflatten(full[0])
        changed = full[0] != space.base
        update_mask = {}
        off = 0
        for k, n in zip(space.keys, space.sizes):
            update_mask[k] = changed[off : off + n].reshape(space.shapes[k]).clone()
            off += n
        ranks = nondominated_sort(f)
        front = sorted({(int(f[i, 1]), float(f[i, 0])) for i in np.flatnonzero(ranks == 0)})
        info = {
            "generations": n_gen,
            "evaluations": n_evals,
            "genome_len": K,
            "n_selected": int(l0.item()),
            "loss_last": float(f[best, 0]),
            "kept_damaged": int(l0.item()) == 0,
            "front": front,
            "sigma_final_median": float(sigma.median().item()),
            "damaged_pool": int(space.damaged_pool.numel()),
        }
        return RepairResult(params, update_mask, info)
