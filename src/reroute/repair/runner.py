"""Run one repair method under the shared protocol and verify its contract."""

from __future__ import annotations

import time
from typing import Any

import torch

from reroute.metrics.metrics import Reference, network_metrics
from reroute.models.mlp import NetState, apply_masks
from reroute.repair.base import RepairContext, RepairMethod
from reroute.utils.data import Split


class ContractViolation(AssertionError):
    """A repair method broke the shared protocol (budget, mask or immutability)."""


def budget_to_k(budget: float | str | None, n_params: int) -> int | None:
    """Convert a budget fraction (of *all* architecture parameters) into k.

    ``None`` / ``'all'`` / ``1.0`` mean unconstrained.
    """
    if budget is None or budget == "all" or float(budget) >= 1.0:
        return None
    return int(round(float(budget) * n_params))


def run_repair(
    method: RepairMethod,
    damaged: NetState,
    repair_data: Split,
    budget: float | str | None,
    compute_budget: float,
    seed: int,
    ref: Reference,
) -> dict[str, Any]:
    """Execute ``method`` from the damaged state and return a metrics row.

    Checks (raise :class:`ContractViolation`):
        * the damaged network (params + masks) is bit-identical afterwards;
        * no parameter outside the update mask / outside the surviving set changed;
        * the L0 of the change does not exceed k (except for ``retrain``, which by
          definition re-initialises everything and is flagged ``ignores_budget``);
        * the compute budget was respected (enforced by the meter).
    """
    before = damaged.checksum()
    k = budget_to_k(budget, damaged.n_params)
    ctx = RepairContext(damaged=damaged, data=repair_data, budget_k=k, compute_budget=compute_budget, seed=seed)
    t0 = time.perf_counter()
    result = method.repair(ctx)
    elapsed = time.perf_counter() - t0
    if damaged.checksum() != before:
        raise ContractViolation(f"{method.name} modified the damaged reference network")
    eff_new = apply_masks(result.params, damaged.masks)
    eff_dam = damaged.effective()
    for key in eff_new:
        changed = eff_new[key] != eff_dam[key]
        if (changed & ~(result.update_mask[key] & damaged.masks[key])).any():
            raise ContractViolation(f"{method.name} changed parameters outside its update mask in {key}")
    metrics = network_metrics(ref, damaged, result.params)
    ignores_budget = bool(result.info.get("ignores_budget", False))
    if k is not None and not ignores_budget and metrics["n_modified"] > k:
        raise ContractViolation(f"{method.name} modified {metrics['n_modified']} > k={k} parameters")
    row: dict[str, Any] = {
        "method": method.name,
        "budget": "all" if k is None else float(budget),
        "budget_k": k if k is not None else damaged.n_alive,
        "compute_used": ctx.meter.used,
        "compute_budget": compute_budget,
        "time_s": elapsed,
    }
    row.update(metrics)
    for key in ("steps", "n_selected", "region_exhausted", "kept_damaged", "n_candidates", "n_improved", "ignores_budget", "generations", "evaluations", "genome_len"):
        if key in result.info:
            row[key] = result.info[key]
    return row


@torch.no_grad()
def damaged_row(damaged: NetState, ref: Reference) -> dict[str, Any]:
    """Metrics of the unrepaired damaged network (method='none')."""
    row: dict[str, Any] = {"method": "none", "budget": 0.0, "budget_k": 0, "compute_used": 0.0, "compute_budget": 0.0, "time_s": 0.0}
    row.update(network_metrics(ref, damaged, damaged.params))
    return row
