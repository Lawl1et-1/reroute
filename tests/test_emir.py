"""Batched oracle and EMIR contract tests."""

import pytest
import torch

from reroute.lesions import make_lesion
from reroute.metrics import Reference
from reroute.models import NetState, forward, forward_batched
from reroute.repair import RepairContext, RepairMethod, RepairResult, build_repair, run_repair
from reroute.repair.runner import budget_to_k
from reroute.utils.data import MNISTData


@pytest.fixture(scope="module", params=["random", "neuron", "targeted_magnitude"])
def damaged(request, f0: NetState) -> NetState:
    net, _ = make_lesion(f0, {"type": request.param, "severity": 0.3}, seed=3)
    return net


def test_forward_batched_matches_loop(random_net: NetState) -> None:
    x = torch.randn(9, random_net.sizes[0])
    pop = {k: torch.stack([v + 0.1 * i for i in range(4)]) for k, v in random_net.params.items()}
    masks = {k: torch.rand(v.shape) > 0.3 for k, v in random_net.params.items()}
    out = forward_batched(pop, x, masks)
    for i in range(4):
        single = forward({k: v[i] for k, v in pop.items()}, x, masks)
        assert torch.allclose(out[i], single, atol=1e-5)


def test_loss_batch_matches_and_charges(damaged: NetState, data: MNISTData) -> None:
    ctx = RepairContext(damaged, data.train, None, compute_budget=100, seed=0)
    pop = {k: torch.stack([v, v * 0.9, v * 1.1]) for k, v in damaged.params.items()}
    lb = ctx.loss_batch(pop, chunk=2)
    assert ctx.meter.used == pytest.approx(3.0)
    for i in range(3):
        assert lb[i].item() == pytest.approx(ctx.loss({k: v[i] for k, v in pop.items()}), rel=1e-5)
    ctx.loss_batch(pop, idx=torch.arange(len(data.train) // 2))
    assert ctx.meter.used == pytest.approx(3.0 + 3 + 1.5)


SMALL = {"pop_size": 16}


@pytest.mark.parametrize("budget", [0.01, 0.05, 0.10, "all"])
def test_emir_contract(budget, damaged: NetState, data: MNISTData, ref: Reference) -> None:
    before = damaged.checksum()
    row = run_repair(build_repair("emir", **SMALL), damaged, data.train, budget, 200, seed=0, ref=ref)
    assert damaged.checksum() == before
    k = budget_to_k(budget, damaged.n_params)
    if k is not None:
        assert row["n_modified"] <= k
    assert row["compute_used"] <= 200 + 1e-9
    assert row["generations"] >= 1


def test_emir_is_gradient_free_and_not_worse(damaged: NetState, data: MNISTData) -> None:
    ctx = RepairContext(damaged, data.train, budget_to_k(0.05, damaged.n_params), compute_budget=400, seed=1)
    with torch.inference_mode():  # any autograd use would raise / be impossible here
        res = build_repair("emir", **SMALL).repair(ctx)
    probe = RepairContext(damaged, data.train, None, compute_budget=2, seed=0)
    assert probe.loss(res.params) <= probe.loss(damaged.params) + 1e-6
    assert res.info["front"][0][0] == 0  # the empty intervention stays on the front


def test_emir_improves_repair_loss(f0: NetState, data: MNISTData) -> None:
    damaged, _ = make_lesion(f0, {"type": "targeted_magnitude", "severity": 0.3}, seed=0)
    ctx = RepairContext(damaged, data.train, budget_to_k(0.10, damaged.n_params), compute_budget=3000, seed=0)
    res = build_repair("emir", pop_size=32).repair(ctx)
    probe = RepairContext(damaged, data.train, None, compute_budget=2, seed=0)
    assert probe.loss(res.params) < 0.9 * probe.loss(damaged.params)


def test_emir_reproducible(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    a = run_repair(build_repair("emir", **SMALL), damaged, data.train, 0.05, 150, seed=4, ref=ref)
    b = run_repair(build_repair("emir", **SMALL), damaged, data.train, 0.05, 150, seed=4, ref=ref)
    assert a["acc"] == b["acc"] and a["n_modified"] == b["n_modified"]


def test_emir_minibatch_fitness(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    row = run_repair(build_repair("emir", pop_size=16, eval_batch=100), damaged, data.train, 0.05, 100, seed=0, ref=ref)
    assert row["compute_used"] <= 100 + 1e-9
    assert row["evaluations"] > 100  # mini-batches buy more evaluations than full-set passes


def test_emir_rejects_unknown_hparam() -> None:
    with pytest.raises(KeyError):
        build_repair("emir", popsize=3)


def test_emir_es_variant_contract(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    hp = {"pop_size": 16, "es_every": 2, "es_pairs": 4, "es_steps": 2}
    row = run_repair(build_repair("emir", **hp), damaged, data.train, 0.05, 400, seed=0, ref=ref)
    assert row["n_modified"] <= budget_to_k(0.05, damaged.n_params)
    assert row["compute_used"] <= 400 + 1e-9
    ctx = RepairContext(damaged, data.train, budget_to_k(0.05, damaged.n_params), compute_budget=400, seed=0)
    with torch.inference_mode():
        res = build_repair("emir", **hp).repair(ctx)
    assert res.info["es_refinements"] >= 1


# ---- EMIR v2 components ---------------------------------------------------

def test_emir_guided_contract_and_improves(f0: NetState, data: MNISTData, ref: Reference) -> None:
    damaged, _ = make_lesion(f0, {"type": "targeted_magnitude", "severity": 0.3}, seed=0)
    hp = {"pop_size": 16, "guidance": "fd", "refresh_every": 3, "n_inject": 4}
    row = run_repair(build_repair("emir", **hp), damaged, data.train, 0.05, 600, seed=0, ref=ref)
    k = budget_to_k(0.05, damaged.n_params)
    assert row["n_modified"] <= k and row["compute_used"] <= 600 + 1e-9
    plain = run_repair(build_repair("emir", pop_size=16), damaged, data.train, 0.05, 600, seed=0, ref=ref)
    assert row["acc"] >= plain["acc"] - 0.02


def test_emir_regrow_changes_topology_within_contract(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    hp = {"pop_size": 16, "regrow": True, "guidance": "fd", "refresh_every": 2}
    row = run_repair(build_repair("emir", **hp), damaged, data.train, 0.05, 900, seed=0, ref=ref)
    assert row["n_modified"] <= budget_to_k(0.05, damaged.n_params)
    assert row["n_regrown_edges"] >= 0 and "n_regrown_neurons" in row


def test_emir_without_regrow_keeps_mask(damaged: NetState, data: MNISTData) -> None:
    ctx = RepairContext(damaged, data.train, budget_to_k(0.05, damaged.n_params), compute_budget=200, seed=0)
    res = build_repair("emir", pop_size=16).repair(ctx)
    assert res.masks is None


def test_behavior_and_restoration_need_their_information(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    with pytest.raises(PermissionError):
        run_repair(build_repair("emir", pop_size=8, objectives=["loss", "cost", "behavior"]), damaged, data.train, 0.05, 100, seed=0, ref=ref)
    with pytest.raises(PermissionError):
        run_repair(build_repair("emir", pop_size=8, objectives=["loss", "cost", "dist_w0"]), damaged, data.train, 0.05, 100, seed=0, ref=ref)
    row = run_repair(build_repair("emir", pop_size=8, objectives=["loss", "cost", "behavior"]), damaged, data.train, 0.05, 100, seed=0, ref=ref, teacher=True)
    assert row["teacher"] is True
    row = run_repair(build_repair("emir", pop_size=8, objectives=["loss", "cost", "dist_w0"], regrow=True, r_restore=4.0), damaged, data.train, 0.05, 100, seed=0, ref=ref, give_w0=True)
    assert row["give_w0"] is True


def test_reorganization_mode_never_receives_w0(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    seen = {}

    class Spy(RepairMethod):
        name = "spy"

        def repair(self, ctx: RepairContext) -> RepairResult:
            seen["w0"] = ctx.w0
            seen["dead_values"] = [ctx.damaged.params[k][~ctx.damaged.masks[k]] for k in ctx.damaged.params]
            return RepairResult(ctx.damaged.params, {k: torch.zeros_like(v) for k, v in ctx.alive.items()})

    run_repair(Spy(), damaged, data.train, 0.05, 1, seed=0, ref=ref)
    assert seen["w0"] is None
    assert all((v == 0).all() for v in seen["dead_values"])


def test_runner_rejects_undeclared_topology(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    from reroute.repair.runner import ContractViolation

    class Grower(RepairMethod):
        name = "grower"

        def repair(self, ctx: RepairContext) -> RepairResult:
            masks = {k: torch.ones_like(v) for k, v in ctx.alive.items()}
            return RepairResult(ctx.damaged.params, {k: torch.zeros_like(v) for k, v in ctx.alive.items()}, masks=masks)

    with pytest.raises(ContractViolation):
        run_repair(Grower(), damaged, data.train, 0.05, 1, seed=0, ref=ref)


def test_emir_history_logged(damaged: NetState, data: MNISTData) -> None:
    ctx = RepairContext(damaged, data.train, budget_to_k(0.05, damaged.n_params), compute_budget=200, seed=0)
    res = build_repair("emir", pop_size=16, snapshot_every=2).repair(ctx)
    hist = res.info["history"]
    assert len(hist) == res.info["generations"] + 1
    assert all(a["best_loss"] >= b["best_loss"] - 1e-9 for a, b in zip(hist, hist[1:]))  # elitist
    assert res.info["snapshots"]


def test_emir_min_cost_selection_is_cheaper(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    hp = {"pop_size": 16, "guidance": "fd", "refresh_every": 1, "fd_batch": 100}
    a = run_repair(build_repair("emir", **hp), damaged, data.train, 0.05, 600, seed=0, ref=ref)
    b = run_repair(build_repair("emir", **hp, select="min_cost_within", select_tol=0.2), damaged, data.train, 0.05, 600, seed=0, ref=ref)
    assert b["n_modified"] <= a["n_modified"]


def test_cmaes_baseline_contract_and_gradient_free(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    row = run_repair(build_repair("cmaes", popsize=8, fd_batch=100), damaged, data.train, 0.05, 300, seed=0, ref=ref)
    assert row["n_modified"] <= budget_to_k(0.05, damaged.n_params) and row["compute_used"] <= 300 + 1e-9
    ctx = RepairContext(damaged, data.train, budget_to_k(0.01, damaged.n_params), compute_budget=300, seed=0)
    with torch.inference_mode():
        res = build_repair("cmaes", popsize=8, fd_batch=100).repair(ctx)
    probe = RepairContext(damaged, data.train, None, compute_budget=2, seed=0)
    assert probe.loss(res.params) <= probe.loss(damaged.params) + 1e-6


def test_restore_w0_baseline(damaged: NetState, data: MNISTData, ref: Reference) -> None:
    with pytest.raises(PermissionError):
        run_repair(build_repair("restore_w0"), damaged, data.train, 0.05, 1, seed=0, ref=ref)
    row, res = run_repair(build_repair("restore_w0"), damaged, data.train, 0.05, 1, seed=0, ref=ref, give_w0=True, return_result=True)
    k = budget_to_k(0.05, damaged.n_params)
    assert row["n_modified"] <= k and row["compute_used"] == 0
    # restored entries equal the original weights
    for key in res.params:
        m = res.update_mask[key]
        assert torch.equal(res.params[key][m], ref.f0.params[key][m])


@pytest.mark.parametrize("support,opt", [("fd", "sgd"), ("random", "adam")])
def test_spsa_baseline_contract_and_gradient_free(support: str, opt: str, damaged: NetState, data: MNISTData, ref: Reference) -> None:
    hp = {"q": 4, "support": support, "optimizer": opt, "fd_batch": 100}
    row = run_repair(build_repair("spsa", **hp), damaged, data.train, 0.05, 300, seed=0, ref=ref)
    assert row["n_modified"] <= budget_to_k(0.05, damaged.n_params) and row["compute_used"] <= 300 + 1e-9
    ctx = RepairContext(damaged, data.train, budget_to_k(0.05, damaged.n_params), compute_budget=300, seed=1)
    with torch.inference_mode():
        res = build_repair("spsa", **hp).repair(ctx)
    probe = RepairContext(damaged, data.train, None, compute_budget=2, seed=0)
    assert probe.loss(res.params) <= probe.loss(damaged.params) + 1e-6
