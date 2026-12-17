"""EMIR – Evolutionary Minimal-Intervention Repair.

Black-box repair: no backpropagation, only forward passes through the repair
context, all charged to the same compute meter as every other method.

Genome
    A sparse *intervention* on the damaged network: up to K genes, each a
    (parameter index, additive delta) pair plus an on/off flag, and a
    per-individual mutation step size σ (log-normal self-adaptation). By
    default the search space is the surviving parameters only (the lesion mask
    is fixed). With ``regrow=True`` lesioned connections are also in the
    search space: a gene there *regrows* the connection with a new value
    (topology edit, charged in C_repair).

Objectives (NSGA-II, all minimised; ``objectives`` selects them)
    ``loss``      repair-set cross-entropy;
    ``cost``      C_repair = #modified parameters (L0)
                  + edge_cost · #regrown edges + neuron_cost · #regrown units;
    ``behavior``  mean KL(f0 ‖ f) on the repair images – only in
                  behaviour-informed runs (the context must provide f0's outputs);
    ``dist_w0``   ‖W_eff − W0‖₂ – only in *restoration* mode (the context must
                  provide W0). In the default *reorganisation* mode EMIR never
                  sees W0 (the context does not contain it, and lesioned values
                  are zeroed in its view of the damaged network).
    The budget k is a hard cap (K = k genes). The empty genome (= the damaged
    network) is in the initial population; as the cost = 0 extreme of the
    front it is never lost, so EMIR cannot return a network with a higher
    repair loss than the damaged one.

Variation (v1 operators)
    slot-wise uniform crossover; per-child expected numbers of gene
    perturbations / moves / insertions / deletions (``r_*``); deltas scaled by
    the standard deviation of the surviving weights of the gene's tensor; new
    genes target a parameter of a damaged unit with probability ``p_damaged``,
    else a uniformly random parameter of the search space.

Guidance (v2, ``guidance="fd"``)
    A forward-only sensitivity estimate ĝ (see :mod:`reroute.repair.sensitivity`,
    bias finite differences + activations, ~405 passes) replaces the
    damaged-unit prior: new genes are sampled ∝ |ĝ|^α (mixed with a uniform
    floor ``p_uniform``). The initial population is seeded with guided
    candidates (top-m parameters by |ĝ|, delta = −η ĝ for a grid of m and η).
    Every ``refresh_every`` generations ĝ is re-estimated at the current best
    individual, the prior is updated, and ``n_inject`` guided candidates
    (best + −η ĝ on its support ∪ new top-|ĝ| parameters) replace the worst
    members. Selection stays evolutionary (NSGA-II).

ES refinement (``es_every > 0``)
    Every ``es_every`` generations one random front member gets ``es_steps``
    antithetic ES steps on its active deltas (Lamarckian; kept only if the
    loss improves).

Restoration operator (restoration mode + regrow)
    ``r_restore`` expected genes per child that regrow a lesioned connection
    with its original value W0, and the initial population is also seeded with
    candidates restoring the top-m lost weights (largest |W0|) to W0. These are
    the only places that read W0.

Output
    By default the lowest-repair-loss member of the final population. With
    ``select="min_cost_within"`` the cheapest member whose repair loss is within
    ``select_tol`` (relative) of the best – a minimal-intervention choice made
    on the repair set only. The final front and a per-generation history are
    returned in ``info``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from reroute.models.mlp import Params, layer_names
from reroute.repair.base import RepairContext, RepairMethod, RepairResult, register_repair
from reroute.repair.nsga2 import binary_tournament, crowding_distance, nondominated_sort, select_survivors
from reroute.repair.selection import local_unit_mask
from reroute.repair.sensitivity import fd_cost, fd_sensitivity

DEFAULTS: dict[str, Any] = {
    # population / v1 operators
    "pop_size": 64,
    "sigma0": 1.0,         # initial step, in units of the tensor's weight std
    "tau": 0.3,            # log-normal self-adaptation rate of sigma (0 = off)
    "sigma_min": 1e-3,
    "sigma_max": 10.0,
    "p_damaged": 0.5,      # prob. a new gene targets a damaged unit (v1 prior)
    "p_crossover": 0.9,
    "r_perturb": 4.0,      # expected perturbed genes per child
    "r_move": 1.0,         # expected re-targeted genes per child
    "r_add": 2.0,          # expected inserted genes per child
    "r_del": 1.0,          # expected deleted genes per child
    "k_cap_frac": 0.30,    # genome length when the budget is unconstrained
    "eval_batch": None,    # None = full repair set; int = random mini-batch per generation
    # objectives / modes
    "objectives": ["loss", "cost"],
    "regrow": False,       # allow regrowing lesioned connections (topology edit)
    "edge_cost": 1.0,      # extra C_repair per regrown edge (on top of its L0 count)
    "neuron_cost": 10.0,   # extra C_repair per regrown (previously dead) unit
    "r_restore": 0.0,      # restoration mode: expected W0-restoring genes per child
    # v2 guidance
    "guidance": "none",    # "none" | "fd"
    "fd_eps": 1e-2,
    "fd_central": True,
    "fd_batch": None,      # None = full repair set; int = random mini-batch per estimate (cheaper, noisier)
    "prior_alpha": 1.0,
    "p_uniform": 0.1,
    "seed_guided": True,   # seed the initial population with guided candidates (when guidance is on)
    "seed_fracs": [0.0625, 0.25, 1.0],
    "seed_lrs": [0.03, 0.1, 0.3, 1.0, 3.0],
    "refresh_every": 0,    # 0 = estimate once
    "guided_beta": 0.0,    # momentum of the sensitivity estimate across refreshes (0 = off)
    "n_inject": 8,
    # ES refinement
    "es_every": 0,
    "es_pairs": 16,
    "es_sigma": 0.1,
    "es_lr": 0.5,
    "es_steps": 4,
    # final choice from the population
    "select": "min_loss",  # "min_loss" | "min_cost_within" (cheapest repair with loss <= (1 + select_tol) * best loss)
    "select_tol": 0.05,
    # logging
    "snapshot_every": 10,
}


def _centered_ranks(x: torch.Tensor) -> torch.Tensor:
    """Fitness shaping: map values to centered ranks in [-0.5, 0.5]."""
    r = torch.empty_like(x)
    r[torch.argsort(x)] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
    return r / max(x.numel() - 1, 1) - 0.5


class _Space:
    """Flat view of the searchable parameters (alive, plus dead ones if regrowing)."""

    def __init__(self, ctx: RepairContext, seed: int, regrow: bool) -> None:
        dmg = ctx.damaged  # lesioned values already zeroed by the context
        self.keys = list(dmg.params)
        self.shapes = {k: dmg.params[k].shape for k in self.keys}
        self.sizes = [dmg.params[k].numel() for k in self.keys]
        self.base = torch.cat([dmg.params[k].reshape(-1) for k in self.keys])
        alive = torch.cat([dmg.masks[k].reshape(-1) for k in self.keys])
        self.alive_flat = alive
        searchable = torch.ones_like(alive) if regrow else alive
        if regrow:  # biases of dead units count as regrowable too
            pass
        self.pos = torch.nonzero(searchable).reshape(-1)
        self.n = int(self.pos.numel())
        self.is_dead = ~alive[self.pos]
        scale = []
        for k in self.keys:
            v = dmg.params[k][dmg.masks[k]]
            s = v.std().item() if v.numel() > 1 else 0.0
            scale.append(torch.full((dmg.params[k].numel(),), s if s > 0 else 1e-2, device=self.base.device))
        self.scale = torch.cat(scale)[self.pos]
        zeros = {k: torch.zeros_like(v) for k, v in dmg.params.items()}
        region, _ = local_unit_mask(dmg, None, zeros, seed)
        region_flat = torch.cat([region[k].reshape(-1) for k in self.keys])[self.pos]
        self.damaged_pool = torch.nonzero(region_flat).reshape(-1)
        # unit id of every searchable position that belongs to a dead unit (for neuron cost)
        unit_of = torch.full((alive.numel(),), -1, dtype=torch.long, device=alive.device)
        off, uid = 0, 0
        for k, n in zip(self.keys, self.sizes):
            if k.endswith(".bias"):
                layer = k[: -len(".bias")]
                wk = f"{layer}.weight"
                w_off = sum(nn for kk, nn in zip(self.keys, self.sizes) if self.keys.index(kk) < self.keys.index(wk))
                dead_units = (~dmg.masks[k]) & (dmg.masks[wk].sum(1) == 0)
                for j in torch.nonzero(dead_units).reshape(-1).tolist():
                    n_in = dmg.params[wk].shape[1]
                    unit_of[w_off + j * n_in : w_off + (j + 1) * n_in] = uid
                    unit_of[off + j] = uid
                    uid += 1
            off += n
        self.unit_of = unit_of[self.pos]
        self.n_dead_units = uid

    def dense(self, idx: torch.Tensor, delta: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        d = torch.zeros(idx.shape[0], self.n, device=self.base.device)
        d.scatter_add_(1, idx, delta * active)
        return d

    def materialize(self, dense: torch.Tensor) -> tuple[Params, torch.Tensor]:
        p = dense.shape[0]
        full = self.base.expand(p, -1).clone()
        full[:, self.pos] += dense
        out, off = {}, 0
        for k, n in zip(self.keys, self.sizes):
            out[k] = full[:, off : off + n].reshape(p, *self.shapes[k])
            off += n
        return out, full

    def costs(self, full: torch.Tensor, dense: torch.Tensor, edge_cost: float, neuron_cost: float) -> tuple[torch.Tensor, torch.Tensor]:
        """(L0, C_repair) per individual."""
        l0 = (full != self.base).sum(1).double()
        cost = l0.clone()
        if bool(self.is_dead.any()):
            nz = dense != 0
            cost += edge_cost * (nz & self.is_dead).sum(1).double()
            if self.n_dead_units and neuron_cost:
                u = self.unit_of
                sel = u >= 0
                hit = torch.zeros(dense.shape[0], self.n_dead_units, device=dense.device)
                hit.scatter_add_(1, u[sel].expand(dense.shape[0], -1), nz[:, sel].float())
                cost += neuron_cost * (hit > 0).sum(1).double()
        return l0, cost

    def unflatten(self, flat: torch.Tensor) -> Params:
        out, off = {}, 0
        for k, n in zip(self.keys, self.sizes):
            out[k] = flat[off : off + n].reshape(self.shapes[k]).clone()
            off += n
        return out

    def flatten_params(self, params: Params) -> torch.Tensor:
        return torch.cat([params[k].reshape(-1) for k in self.keys])


@register_repair("emir")
class EMIR(RepairMethod):
    """Evolutionary Minimal-Intervention Repair (see module docstring)."""

    uses_gradients = False
    edits_topology = True  # only when hparam regrow=True

    def __init__(self, **hparams: Any) -> None:
        unknown = set(hparams) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown EMIR hyper-parameters: {sorted(unknown)}")
        hp = {**DEFAULTS, **hparams}
        bad = set(hp["objectives"]) - {"loss", "cost", "behavior", "dist_w0"}
        if bad or "loss" not in hp["objectives"] or "cost" not in hp["objectives"]:
            raise ValueError(f"objectives must include loss and cost, optional behavior / dist_w0; got {hp['objectives']}")
        super().__init__(**hp)

    # -- genome helpers --------------------------------------------------
    def _sample_idx(self, space: _Space, shape: tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
        dev = space.base.device
        if self._prior is not None:
            flat = torch.multinomial(self._prior, int(np.prod(shape)), replacement=True, generator=gen)
            return flat.reshape(shape)
        uni = torch.randint(0, space.n, shape, generator=gen, device=dev)
        p = float(self.hparams["p_damaged"]) if space.damaged_pool.numel() else 0.0
        if p <= 0:
            return uni
        pick = torch.randint(0, space.damaged_pool.numel(), shape, generator=gen, device=dev)
        use_dmg = torch.rand(shape, generator=gen, device=dev) < p
        return torch.where(use_dmg, space.damaged_pool[pick], uni)

    def _new_delta(self, space: _Space, idx: torch.Tensor, sigma: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        return torch.randn(idx.shape, generator=gen, device=idx.device) * sigma[:, None] * space.scale[idx]

    def _set_prior(self, space: _Space, g: torch.Tensor) -> None:
        a = g.abs().pow(float(self.hparams["prior_alpha"]))
        a = a / a.sum().clamp(min=1e-30)
        pu = float(self.hparams["p_uniform"])
        self._prior = (1 - pu) * a + pu / space.n

    def _guided(self, space: _Space, base_dense: torch.Tensor, g: torch.Tensor, sizes: list[int], lrs: list[float]) -> torch.Tensor:
        """Dense guided candidates: base + (−η ĝ) on base support ∪ top-m new positions."""
        cands = []
        support = base_dense != 0
        order = torch.argsort(g.abs(), descending=True)
        for m in sizes:
            sel = support.clone()
            free = max(0, m - int(support.sum().item()))
            if free:
                extra = order[~support[order]][:free]
                sel[extra] = True
            for lr in lrs:
                cands.append(torch.where(sel, base_dense - lr * g, base_dense))
        return torch.stack(cands)

    def _to_genomes(self, dense: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dense deltas -> (idx, delta, active) genomes (keeps the K largest |delta| entries)."""
        p = dense.shape[0]
        mag = dense.abs()
        top = torch.topk(mag, min(K, dense.shape[1]), dim=1)
        idx = top.indices
        delta = torch.gather(dense, 1, idx)
        active = top.values > 0
        if idx.shape[1] < K:
            pad = K - idx.shape[1]
            idx = torch.cat([idx, torch.zeros(p, pad, dtype=idx.dtype, device=idx.device)], 1)
            delta = torch.cat([delta, torch.zeros(p, pad, device=idx.device)], 1)
            active = torch.cat([active, torch.zeros(p, pad, dtype=torch.bool, device=idx.device)], 1)
        return idx, delta, active

    # -- main loop ---------------------------------------------------------
    def repair(self, ctx: RepairContext) -> RepairResult:
        hp = self.hparams
        dev = ctx.device
        objectives = list(hp["objectives"])
        if "dist_w0" in objectives and ctx.w0 is None:
            raise PermissionError("dist_w0 objective needs restoration mode (W0 provided by the runner)")
        if hp["r_restore"] and ctx.w0 is None:
            raise PermissionError("restore operator needs restoration mode (W0 provided by the runner)")
        regrow = bool(hp["regrow"])
        space = _Space(ctx, ctx.seed, regrow)
        self._prior = None
        k_cap = ctx.budget_k if ctx.budget_k is not None else int(round(hp["k_cap_frac"] * ctx.n_params))
        K = max(1, min(k_cap, space.n))
        P = int(hp["pop_size"])
        gen = torch.Generator(device=dev).manual_seed(int(ctx.seed))
        rng = np.random.default_rng(int(ctx.seed))
        n_data = len(ctx.data)
        bs = hp["eval_batch"]
        frac = 1.0 if bs is None else min(int(bs), n_data) / n_data
        final_cost = 0.0 if bs is None else float(P)
        w0_flat = None
        if ctx.w0 is not None:
            w0_flat = torch.cat([ctx.w0[k].reshape(-1) for k in space.keys])
            w0_space = w0_flat[space.pos]
        guided = hp["guidance"] == "fd"
        fd_bs = hp["fd_batch"]
        g_cost = fd_cost(ctx.damaged.sizes, bool(hp["fd_central"]), 1.0 if fd_bs is None else min(int(fd_bs), n_data) / n_data)

        def evaluate(idx, delta, active, full_set: bool = False):
            dense = space.dense(idx, delta, active)
            params, full = space.materialize(dense)
            sub = None if (bs is None or full_set) else torch.randperm(n_data, generator=gen, device=dev)[: int(bs)]
            res = ctx.eval_population(params, sub, teacher_kl="behavior" in objectives, topology=regrow)
            l0, cost = space.costs(full, dense, float(hp["edge_cost"]), float(hp["neuron_cost"]))
            cols = [res["loss"].double(), cost]
            if "behavior" in objectives:
                cols.append(res["kl"].double())
            if "dist_w0" in objectives:
                cols.append((full - w0_flat).norm(dim=1).double())
            return torch.stack(cols, 1).cpu().numpy(), l0.cpu().numpy()

        def estimate(dense_point: torch.Tensor) -> torch.Tensor:
            params, _ = space.materialize(dense_point[None])
            sub = None if fd_bs is None else torch.randperm(n_data, generator=gen, device=dev)[: int(fd_bs)]
            g = fd_sensitivity(ctx, {k: v[0] for k, v in params.items()}, eps=float(hp["fd_eps"]), central=bool(hp["fd_central"]), topology=regrow, idx=sub)
            return space.flatten_params(g)[space.pos]

        history: list[dict[str, Any]] = []
        snapshots: list[dict[str, Any]] = []
        n_es, n_es_accepted, n_refresh = 0, 0, 0

        # -- initial population ------------------------------------------
        sigma = torch.full((P,), float(hp["sigma0"]), device=dev)
        g = None
        if guided:
            if ctx.meter.remaining < g_cost + 2 * P * frac + final_cost:
                raise ValueError("compute budget too small for EMIR guidance")
            g = estimate(torch.zeros(space.n, device=dev))
            self._set_prior(space, g)
        idx = self._sample_idx(space, (P, K), gen)
        delta = self._new_delta(space, idx, sigma, gen)
        u = torch.rand(P, generator=gen, device=dev)
        n_act = torch.exp(u * math.log(K + 1)).floor().clamp(1, K).long()
        n_act[0] = 0
        active = torch.arange(K, device=dev)[None, :] < n_act[:, None]
        if guided and hp["seed_guided"]:
            sizes = sorted({max(1, int(round(f * K))) for f in hp["seed_fracs"]})
            seeds = self._guided(space, torch.zeros(space.n, device=dev), g, sizes, list(hp["seed_lrs"]))[: P // 2]
            s_idx, s_delta, s_act = self._to_genomes(seeds, K)
            n_s = s_idx.shape[0]
            idx[1 : 1 + n_s], delta[1 : 1 + n_s], active[1 : 1 + n_s] = s_idx, s_delta, s_act
        if hp["r_restore"] and regrow and w0_flat is not None:
            # restoration mode: also seed candidates that put back the top-m lost weights (largest |W0|) at their W0 value
            dead_pos = torch.nonzero(space.is_dead & (w0_space != 0)).reshape(-1)
            if dead_pos.numel():
                order = dead_pos[torch.argsort(w0_space[dead_pos].abs(), descending=True)]
                sizes = sorted({max(1, int(round(fr * K))) for fr in hp["seed_fracs"]})
                rest = torch.zeros(len(sizes), space.n, device=dev)
                for i, m in enumerate(sizes):
                    rest[i, order[:m]] = w0_space[order[:m]]
                r_idx, r_delta, r_act = self._to_genomes(rest, K)
                slot = P - len(sizes)
                idx[slot:], delta[slot:], active[slot:] = r_idx, r_delta, r_act
        if ctx.meter.remaining < P * frac + final_cost:
            raise ValueError(f"compute budget {ctx.compute_budget} too small for one EMIR population of {P}")
        f, l0 = evaluate(idx, delta, active)
        n_gen, n_evals = 0, P

        def log_gen() -> None:
            b = int(np.argmin(f[:, 0]))
            history.append({"gen": n_gen, "evals": n_evals, "compute": ctx.meter.used, "best_loss": float(f[b, 0]), "best_l0": int(l0[b]), "best_cost": float(f[b, 1])})
            if hp["snapshot_every"] and n_gen % int(hp["snapshot_every"]) == 0:
                r0 = np.flatnonzero(nondominated_sort(f) == 0)
                snapshots.append({"gen": n_gen, "compute": ctx.meter.used, "front": sorted((float(f[i, 1]), float(f[i, 0])) for i in r0)})

        log_gen()
        while ctx.meter.remaining >= P * frac + final_cost:
            ranks = nondominated_sort(f)
            crowd = crowding_distance(f, ranks)
            parents = torch.as_tensor(binary_tournament(ranks, crowd, 2 * P, rng), device=dev)
            a, b = parents[:P], parents[P:]
            take_b = (torch.rand(P, K, generator=gen, device=dev) < 0.5) & (torch.rand(P, 1, generator=gen, device=dev) < hp["p_crossover"])
            c_idx = torch.where(take_b, idx[b], idx[a])
            c_delta = torch.where(take_b, delta[b], delta[a])
            c_active = torch.where(take_b, active[b], active[a])
            c_sigma = torch.sqrt(sigma[a] * sigma[b])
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
            if hp["r_restore"] and regrow:
                dead_slots = torch.nonzero(space.is_dead).reshape(-1)
                if dead_slots.numel():
                    rest = ~c_active & coin(hp["r_restore"], n_off)
                    pick = dead_slots[torch.randint(0, dead_slots.numel(), (P, K), generator=gen, device=dev)]
                    c_idx = torch.where(rest, pick, c_idx)
                    c_delta = torch.where(rest, w0_space[pick], c_delta)
                    c_active = c_active | rest

            f_child, l0_child = evaluate(c_idx, c_delta, c_active)
            n_evals += P
            idx, delta, active, sigma = (torch.cat([idx, c_idx]), torch.cat([delta, c_delta]), torch.cat([active, c_active]), torch.cat([sigma, c_sigma]))
            f_all, l0_all = np.concatenate([f, f_child]), np.concatenate([l0, l0_child])
            keep = select_survivors(f_all, P)
            kt = torch.as_tensor(keep, device=dev)
            idx, delta, active, sigma, f, l0 = idx[kt], delta[kt], active[kt], sigma[kt], f_all[keep], l0_all[keep]
            n_gen += 1

            # guided refresh: re-estimate sensitivity at the best, inject guided candidates
            n_inj = min(int(hp["n_inject"]), P - 1)
            if guided and hp["refresh_every"] and n_gen % int(hp["refresh_every"]) == 0 and ctx.meter.remaining >= g_cost + n_inj * frac + P * frac + final_cost:
                bi = int(np.argmin(f[:, 0]))
                best_dense = space.dense(idx[bi : bi + 1], delta[bi : bi + 1], active[bi : bi + 1])[0]
                g_new = estimate(best_dense)
                beta = float(hp["guided_beta"])
                g = g_new if beta <= 0 else beta * g + (1 - beta) * g_new
                self._set_prior(space, g)
                n_sup = int((best_dense != 0).sum().item())
                sizes = sorted({min(K, max(n_sup, 1) + max(1, int(round(fr * (K - n_sup))))) for fr in hp["seed_fracs"]})
                inj = self._guided(space, best_dense, g, sizes, list(hp["seed_lrs"]))
                inj = inj[torch.randperm(inj.shape[0], generator=gen, device=dev)[:n_inj]]
                n_inj = inj.shape[0]
                i_idx, i_delta, i_act = self._to_genomes(inj, K)
                f_inj, l0_inj = evaluate(i_idx, i_delta, i_act)
                n_evals += n_inj
                worst = np.lexsort((crowding_distance(f, nondominated_sort(f)), -nondominated_sort(f)))[:n_inj]
                wt = torch.as_tensor(worst, device=dev)
                idx[wt], delta[wt], active[wt] = i_idx, i_delta, i_act
                f[worst], l0[worst] = f_inj, l0_inj
                n_refresh += 1

            # optional ES refinement of the deltas of one front member (Lamarckian)
            n_pairs, n_steps = int(hp["es_pairs"]), int(hp["es_steps"])
            es_cost = (n_steps * 2 * n_pairs + 1) * frac
            if hp["es_every"] and n_gen % int(hp["es_every"]) == 0 and ctx.meter.remaining >= es_cost + P * frac + final_cost:
                front = np.flatnonzero((nondominated_sort(f) == 0) & (l0 > 0))
                if front.size:
                    t = int(rng.choice(front))
                    on = torch.nonzero(active[t]).reshape(-1)
                    d = delta[t, on].clone()
                    sc = space.scale[idx[t, on]] * float(hp["es_sigma"])
                    for _ in range(n_steps):
                        eps = torch.randn(n_pairs, on.numel(), generator=gen, device=dev)
                        probes = torch.cat([d + sc * eps, d - sc * eps])
                        trial = delta[t].expand(2 * n_pairs, -1).clone()
                        trial[:, on] = probes
                        fl, _ = evaluate(idx[t].expand(2 * n_pairs, -1), trial, active[t].expand(2 * n_pairs, -1))
                        ur = _centered_ranks(torch.as_tensor(fl[:, 0], device=dev, dtype=torch.float32))
                        gr = ((ur[:n_pairs] - ur[n_pairs:])[:, None] * eps).mean(0)
                        d = d - float(hp["es_lr"]) * sc * gr
                        n_evals += 2 * n_pairs
                    new_delta = delta[t].clone()
                    new_delta[on] = d
                    f_new, l0_new = evaluate(idx[t : t + 1], new_delta[None], active[t : t + 1])
                    n_evals += 1
                    n_es += 1
                    if f_new[0, 0] < f[t, 0]:
                        delta[t] = new_delta
                        f[t], l0[t] = f_new[0], l0_new[0]
                        n_es_accepted += 1
            log_gen()

        if bs is not None:  # noisy mini-batch fitness -> re-score on the full repair set
            f, l0 = evaluate(idx, delta, active, full_set=True)
        best = int(np.argmin(f[:, 0]))
        if hp["select"] == "min_cost_within":  # minimal intervention: cheapest member that is nearly as good (repair set only)
            ok = np.flatnonzero(f[:, 0] <= f[best, 0] * (1.0 + float(hp["select_tol"])))
            best = int(ok[np.lexsort((f[ok, 0], f[ok, 1]))[0]])
        elif hp["select"] != "min_loss":
            raise ValueError(f"unknown select rule {hp['select']!r}")
        dense = space.dense(idx[best : best + 1], delta[best : best + 1], active[best : best + 1])
        _, full = space.materialize(dense)
        params = space.unflatten(full[0])
        changed = full[0] != space.base
        update_mask, masks, off = {}, None, 0
        for k, n in zip(space.keys, space.sizes):
            update_mask[k] = changed[off : off + n].reshape(space.shapes[k]).clone()
            off += n
        if regrow:
            masks = {k: ctx.damaged.masks[k] | (update_mask[k] & (params[k] != 0)) for k in space.keys}
            update_mask = {k: update_mask[k] & masks[k] for k in space.keys}
        ranks = nondominated_sort(f)
        front = sorted({(float(f[i, 1]), float(f[i, 0]), *(float(x) for x in f[i, 2:])) for i in np.flatnonzero(ranks == 0)})  # (cost, loss, extra objectives...)
        info = {
            "generations": n_gen,
            "evaluations": n_evals,
            "genome_len": K,
            "n_selected": int(l0[best]),
            "c_repair": float(f[best, 1]),
            "loss_last": float(f[best, 0]),
            "kept_damaged": int(l0[best]) == 0,
            "front": front,
            "objectives": objectives,
            "history": history,
            "snapshots": snapshots,
            "sigma_final_median": float(sigma.median().item()),
            "es_refinements": n_es,
            "es_accepted": n_es_accepted,
            "refreshes": n_refresh,
        }
        return RepairResult(params, update_mask, info, masks=masks)
