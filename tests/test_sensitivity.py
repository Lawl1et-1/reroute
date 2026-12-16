"""Forward-only finite-difference sensitivities vs autograd, and the method's view of the damaged net."""

import torch
import torch.nn.functional as F

from reroute.lesions import make_lesion
from reroute.models import NetState, forward
from reroute.repair import RepairContext
from reroute.repair.sensitivity import fd_cost, fd_sensitivity
from reroute.utils.data import MNISTData


def autograd_grads(net: NetState, x, y, masks):
    p = {k: v.detach().clone().double().requires_grad_(True) for k, v in net.params.items()}
    loss = F.cross_entropy(forward(p, x.double(), {k: m for k, m in masks.items()} if masks else None), y)
    g = torch.autograd.grad(loss, list(p.values()))
    return dict(zip(p, g))


def test_fd_matches_autograd_on_alive_params(f0: NetState, data: MNISTData) -> None:
    damaged, _ = make_lesion(f0, {"type": "random", "severity": 0.3}, seed=0)
    ctx = RepairContext(damaged, data.train, None, compute_budget=fd_cost(damaged.sizes) + 1, seed=0)
    eff = damaged.effective()
    g_fd = fd_sensitivity(ctx, eff, eps=1e-3)
    g_ad = autograd_grads(NetState(damaged.sizes, eff), data.train.x, data.train.y, damaged.masks)
    for k in g_fd:
        a = (g_fd[k] * damaged.masks[k]).flatten().double()
        b = (g_ad[k] * damaged.masks[k]).flatten()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        assert cos > 0.99, (k, cos)
    assert ctx.meter.used == fd_cost(damaged.sizes)


def test_fd_gives_gradient_for_lesioned_connections(f0: NetState, data: MNISTData) -> None:
    damaged, _ = make_lesion(f0, {"type": "random", "severity": 0.3}, seed=0)
    ctx = RepairContext(damaged, data.train, None, compute_budget=1e4, seed=0)
    eff = damaged.effective()
    g_fd = fd_sensitivity(ctx, eff, eps=1e-3, topology=True)
    g_ad = autograd_grads(NetState(damaged.sizes, eff), data.train.x, data.train.y, None)  # unmasked: dead edges get grads
    dead = ~damaged.masks["fc1.weight"]
    cos = torch.nn.functional.cosine_similarity(g_fd["fc1.weight"][dead].double(), g_ad["fc1.weight"][dead], dim=0).item()
    assert cos > 0.99


def test_context_hides_w0_at_lesioned_positions(f0: NetState, data: MNISTData) -> None:
    damaged, _ = make_lesion(f0, {"type": "random", "severity": 0.5}, seed=1)
    ctx = RepairContext(damaged, data.train, None, compute_budget=1, seed=0)
    for k in damaged.params:
        assert torch.all(ctx.damaged.params[k][~damaged.masks[k]] == 0)
        assert torch.equal(ctx.damaged.effective()[k], damaged.effective()[k])
    assert ctx.w0 is None and ctx.teacher_logits is None
    # the caller's damaged network still holds the raw values (unchanged)
    assert any((damaged.params[k][~damaged.masks[k]] != 0).any() for k in damaged.params)


def test_fd_minibatch_charged_proportionally(f0: NetState, data: MNISTData) -> None:
    damaged, _ = make_lesion(f0, {"type": "random", "severity": 0.3}, seed=0)
    ctx = RepairContext(damaged, data.train, None, compute_budget=1e4, seed=0)
    idx = torch.arange(len(data.train) // 4)
    fd_sensitivity(ctx, damaged.effective(), idx=idx)
    assert abs(ctx.meter.used - fd_cost(damaged.sizes, frac=0.25)) < 1e-6
