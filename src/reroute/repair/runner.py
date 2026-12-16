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
    teacher: bool = False,
    give_w0: bool = False,
    return_result: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], Any]:
    """Execute ``method`` from the damaged state and return a metrics row.

    Checks (raise :class:`ContractViolation`):
        * the damaged network (params + masks) is bit-identical afterwards;
        * no parameter outside the update mask / outside the surviving set changed;
        * the L0 of the change does not exceed k (except for ``retrain``, which by
          definition re-initialises everything and is flagged ``ignores_budget``);
        * the compute budget was respected (enforced by the meter);
        * a new topology (regrown connections) is only accepted from methods that
          declare ``edits_topology`` and must be a superset of the lesion mask.

    ``return_result=True`` also returns the :class:`RepairResult` (params, masks, info).

    ``teacher=True`` gives the method f0's outputs on the repair images
    (behaviour-informed setting); ``give_w0=True`` gives it W0 (restoration
    mode). By default the method sees neither (reorganisation mode).
    """
    before = damaged.checksum()
    k = budget_to_k(budget, damaged.n_params)
    teacher_logits = None
    if teacher:
        with torch.no_grad():
            teacher_logits = ref.f0(repair_data.x)
    w0 = {k_: v.clone() for k_, v in ref.f0.params.items()} if give_w0 else None
    ctx = RepairContext(damaged=damaged, data=repair_data, budget_k=k, compute_budget=compute_budget, seed=seed, teacher_logits=teacher_logits, w0=w0)
    t0 = time.perf_counter()
    result = method.repair(ctx)
    elapsed = time.perf_counter() - t0
    if damaged.checksum() != before:
        raise ContractViolation(f"{method.name} modified the damaged reference network")
    masks = damaged.masks
    if result.masks is not None:
        if not method.edits_topology:
            raise ContractViolation(f"{method.name} returned a new topology but does not declare edits_topology")
        for key in damaged.masks:
            if (damaged.masks[key] & ~result.masks[key]).any():
                raise ContractViolation(f"{method.name} removed connections in {key} (topology must be a superset of the lesion mask)")
        masks = result.masks
    eff_new = apply_masks(result.params, masks)
    eff_dam = damaged.effective()
    for key in eff_new:
        changed = eff_new[key] != eff_dam[key]
        if (changed & ~(result.update_mask[key] & masks[key])).any():
            raise ContractViolation(f"{method.name} changed parameters outside its update mask in {key}")
    metrics = network_metrics(ref, damaged, result.params, masks)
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
        "teacher": teacher,
        "give_w0": give_w0,
    }
    row.update(metrics)
    row.update(topology_stats(damaged, masks))
    for key in ("steps", "n_selected", "region_exhausted", "kept_damaged", "n_candidates", "n_improved", "ignores_budget", "generations", "evaluations", "genome_len", "c_repair"):
        if key in result.info:
            row[key] = result.info[key]
    if return_result:
        return row, result
    return row


def topology_stats(damaged: NetState, masks: dict[str, torch.Tensor]) -> dict[str, int]:
    """Regrown connections and regrown (previously dead) units relative to the lesion."""
    edges = sum(int((masks[k] & ~damaged.masks[k]).sum().item()) for k in masks if k.endswith(".weight"))
    neurons = 0
    for k in masks:
        if k.endswith(".bias"):
            layer = k[: -len(".bias")]
            dead = (~damaged.masks[k]) & (damaged.masks[f"{layer}.weight"].sum(1) == 0)
            alive_now = masks[k] | (masks[f"{layer}.weight"].sum(1) > 0)
            neurons += int((dead & alive_now).sum().item())
    return {"n_regrown_edges": edges, "n_regrown_neurons": neurons}


@torch.no_grad()
def damaged_row(damaged: NetState, ref: Reference) -> dict[str, Any]:
    """Metrics of the unrepaired damaged network (method='none')."""
    row: dict[str, Any] = {"method": "none", "budget": 0.0, "budget_k": 0, "compute_used": 0.0, "compute_budget": 0.0, "time_s": 0.0}
    row.update(network_metrics(ref, damaged, damaged.params))
    return row
