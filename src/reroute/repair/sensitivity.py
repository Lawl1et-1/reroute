"""Forward-only sensitivity estimates (no backpropagation).

For a unit i of layer l with pre-activation z_i(n) = Σ_j w_ij a_j(n) + b_i, the
loss gradient factorises per example: ∂L_n/∂w_ij = δ_i(n) a_j(n) with
δ_i(n) = ∂L_n/∂b_i. The per-example δ_i(n) can be measured by *perturbing the
bias* of unit i and reading the change of each example's loss from a forward
pass (central finite difference). With one batched forward pass per bias
perturbation (2 × #units candidates, each charged as one repair-set pass) plus
one pass for the activations a_j(n), this yields an estimate of the full
gradient

    ĝ_ij = mean_n δ_i(n) a_j(n),   ĝ_b_i = mean_n δ_i(n)

for *every* weight – including lesioned ones (useful for regrowth) – using
forward passes only. It is used by EMIR v2 to decide *where* to intervene and
to propose guided candidates; selection remains evolutionary.

Cost for the 784-128-64-10 MLP: 2 × 202 + 1 = 405 passes (203 one-sided).
"""

from __future__ import annotations

import torch

from reroute.models.mlp import Params, layer_names
from reroute.repair.base import RepairContext


@torch.no_grad()
def fd_sensitivity(ctx: RepairContext, params: Params, eps: float = 1e-2, central: bool = True, chunk: int = 64, topology: bool = False,
                   idx: torch.Tensor | None = None) -> Params:
    """Estimate dL/dθ for all parameters of ``params`` from forward passes only.

    Args:
        ctx: Repair context (all evaluations are charged to its meter).
        params: Parameters at which to estimate the sensitivity (effective values).
        eps: Bias perturbation size.
        central: Central (2 evaluations per unit) or forward difference (1 + base).
        chunk: Candidates per batched forward call.
        topology: Evaluate without the lesion mask (params already effective).
        idx: Optional mini-batch of repair-set indices (cost scales with its size).

    Returns:
        Dict of the same shapes as ``params`` with gradient estimates. Lesioned
        entries contain the estimate for the corresponding (dead) connection.
    """
    layers = layer_names(ctx.damaged.sizes)
    units = [(l, i) for l in layers for i in range(params[f"{l}.bias"].numel())]
    u = len(units)

    def perturbed(sign: float) -> Params:
        pop = {k: v.unsqueeze(0).expand(u, *v.shape).clone() for k, v in params.items()}
        for row, (l, i) in enumerate(units):
            pop[f"{l}.bias"][row, i] += sign * eps
        return pop

    ce_plus = ctx.eval_population(perturbed(+1.0), idx, per_sample=True, chunk=chunk, topology=topology)["ce"]
    if central:
        ce_minus = ctx.eval_population(perturbed(-1.0), idx, per_sample=True, chunk=chunk, topology=topology)["ce"]
        delta = (ce_plus - ce_minus) / (2 * eps)
    else:
        base = ctx.eval_population({k: v.unsqueeze(0) for k, v in params.items()}, idx, per_sample=True, topology=topology)["ce"]
        delta = (ce_plus - base) / eps
    # presynaptic activations (1 pass, proportionally less on a mini-batch)
    x = ctx.data.x if idx is None else ctx.data.x[idx]
    ctx.meter.charge(x.shape[0] / len(ctx.data))
    from reroute.models.mlp import forward

    masks = None if topology else ctx.damaged.masks
    _, acts = forward(params, x, masks, return_activations=True)
    pre = [x] + acts
    n = x.shape[0]
    grads: Params = {}
    row = 0
    for li, l in enumerate(layers):
        n_u = params[f"{l}.bias"].numel()
        d = delta[row : row + n_u]  # (units, N)
        row += n_u
        grads[f"{l}.weight"] = d @ pre[li] / n
        grads[f"{l}.bias"] = d.mean(1)
    return grads


def fd_cost(sizes: list[int], central: bool = True, frac: float = 1.0) -> float:
    """Passes charged by one call of :func:`fd_sensitivity` (``frac`` = mini-batch fraction)."""
    u = sum(sizes[1:])
    return ((2 * u if central else u + 1) + 1.0) * frac
