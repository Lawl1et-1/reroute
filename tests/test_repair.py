"""Repair contract: budgets, fixed masks, immutability, compute metering, plug-in interface."""

import pytest
import torch

from reroute.lesions import make_lesion
from reroute.metrics import Reference
from reroute.models import NetState
from reroute.repair import (
    REPAIR_REGISTRY,
    ComputeBudgetExceeded,
    RepairContext,
    RepairMethod,
    RepairResult,
    build_repair,
    register_repair,
    run_repair,
)
from reroute.repair.runner import ContractViolation, budget_to_k
from reroute.utils.data import MNISTData

BUDGETS = [0.01, 0.05, 0.10, 0.20, 0.30, "all"]
METHODS = ["global_ft", "local_ft", "random_subset_ft", "random_search"]


@pytest.fixture(scope="module", params=["random", "neuron", "targeted_magnitude"])
def damaged(request, f0: NetState) -> NetState:
    net, _ = make_lesion(f0, {"type": request.param, "severity": 0.3}, seed=3)
    return net


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("budget", BUDGETS)
def test_budget_and_mask_respected(method: str, budget, damaged: NetState, data: MNISTData, ref: Reference) -> None:
    before = damaged.checksum()
    row = run_repair(build_repair(method), damaged, data.train, budget, 30, seed=0, ref=ref)
    assert damaged.checksum() == before
    k = budget_to_k(budget, damaged.n_params)
    if k is not None:
        assert row["n_modified"] <= k
    assert row["n_modified"] <= damaged.n_alive
    assert row["compute_used"] <= 30 + 1e-9


def test_gradient_methods_modify_up_to_budget(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    row = run_repair(build_repair("global_ft", lr=1e-2), damaged, data.train, 0.10, 30, seed=0, ref=ref)
    k = budget_to_k(0.10, damaged.n_params)
    assert 0.9 * k <= row["n_modified"] <= k


def test_retrain_flags_budget(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    row = run_repair(build_repair("retrain"), damaged, data.train, 0.05, 30, seed=0, ref=ref)
    assert row["ignores_budget"] is True
    assert row["n_modified"] > budget_to_k(0.05, damaged.n_params)


def test_lesioned_entries_stay_dead(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    method = build_repair("global_ft", lr=1e-2)
    ctx = RepairContext(damaged, data.train, None, 30, seed=0)
    res = method.repair(ctx)
    for k in res.params:
        assert not (res.update_mask[k] & ~damaged.masks[k]).any()


def test_repair_reproducible(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    for name in ("global_ft", "random_search", "local_ft"):
        a = run_repair(build_repair(name), damaged, data.train, 0.05, 30, seed=11, ref=ref)
        b = run_repair(build_repair(name), damaged, data.train, 0.05, 30, seed=11, ref=ref)
        for key in ("acc", "kl_to_f0", "n_modified", "w0_l2_alive"):
            assert a[key] == b[key], (name, key)


def test_compute_meter_enforced(damaged: NetState, data: MNISTData) -> None:
    ctx = RepairContext(damaged, data.train, None, compute_budget=2, seed=0)
    ctx.loss(damaged.params)
    ctx.loss(damaged.params)
    with pytest.raises(ComputeBudgetExceeded):
        ctx.loss(damaged.params)


def test_blackbox_plugin_interface(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    """A gradient-free method only using the forward oracle plugs in like EMIR will."""

    name = "_test_hillclimb"
    if name not in REPAIR_REGISTRY:

        @register_repair(name)
        class HillClimb(RepairMethod):
            def repair(self, ctx: RepairContext) -> RepairResult:
                from reroute.repair.selection import random_k_mask

                mask = random_k_mask(ctx.alive, ctx.budget_k, ctx.seed)
                g = torch.Generator().manual_seed(ctx.seed)
                best, best_l = ctx.damaged.params, ctx.loss(ctx.damaged.params)
                while ctx.meter.remaining >= 1:
                    cand = {k: torch.where(mask[k], v + 0.05 * torch.randn(v.shape, generator=g), v) for k, v in best.items()}
                    loss = ctx.loss(cand)
                    if loss < best_l:
                        best, best_l = cand, loss
                return RepairResult(best, mask)

    row = run_repair(build_repair(name), damaged, data.train, 0.05, 20, seed=0, ref=ref)
    assert row["method"] == name and row["compute_used"] <= 20


def test_runner_catches_cheating(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    class Cheater(RepairMethod):
        name = "cheater"

        def repair(self, ctx: RepairContext) -> RepairResult:
            params = {k: v + 0.1 for k, v in ctx.damaged.params.items()}
            empty = {k: torch.zeros_like(v) for k, v in ctx.alive.items()}
            return RepairResult(params, empty)

    with pytest.raises(ContractViolation):
        run_repair(Cheater(), damaged, data.train, 0.05, 10, seed=0, ref=ref)


def test_random_search_batched_contract(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    row = run_repair(build_repair("random_search", batched=True, chunk=8), damaged, data.train, 0.05, 30, seed=0, ref=ref)
    assert row["n_modified"] <= budget_to_k(0.05, damaged.n_params)
    assert row["compute_used"] <= 30 + 1e-9 and row["n_candidates"] == 29


def test_global_ft_regrow_and_kd(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    row = run_repair(build_repair("global_ft", regrow=True, lr=1e-2), damaged, data.train, 0.05, 30, seed=0, ref=ref)
    assert row["n_modified"] <= budget_to_k(0.05, damaged.n_params)
    dead_unit_lesion = any((~damaged.masks["fc1.bias"]).tolist())
    if dead_unit_lesion:
        # a dead unit has zero activation and zero ReLU slope: every connection of it has
        # exactly zero gradient, so gradient-based regrowth cannot revive it
        assert row["n_regrown_neurons"] == 0
    else:
        assert row["n_regrown_edges"] > 0  # high-gradient lesioned connections get regrown
    with pytest.raises(PermissionError):
        run_repair(build_repair("global_ft", kd_weight=1.0), damaged, data.train, 0.05, 30, seed=0, ref=ref)
    row = run_repair(build_repair("global_ft", kd_weight=1.0), damaged, data.train, 0.05, 30, seed=0, ref=ref, teacher=True)
    assert row["teacher"] is True


def test_baselines_reject_unknown_hparams() -> None:
    for name in ("global_ft", "local_ft", "random_subset_ft", "retrain", "random_search"):
        with pytest.raises(KeyError):
            build_repair(name, sigma0=1.0)


def test_global_ft_early_stopping_contract(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    row = run_repair(build_repair("global_ft", lr=1e-2, holdout_frac=0.2, eval_every=2), damaged, data.train, 0.05, 30, seed=0, ref=ref)
    assert row["compute_used"] <= 30 + 1e-9
    assert row["n_modified"] <= budget_to_k(0.05, damaged.n_params)


def test_iht_ft_respects_budget_every_run(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    for b in (0.01, 0.05):
        row = run_repair(build_repair("iht_ft", lr=1e-2), damaged, data.train, b, 30, seed=0, ref=ref)
        assert row["n_modified"] <= budget_to_k(b, damaged.n_params)
        assert row["compute_used"] <= 30 + 1e-9
