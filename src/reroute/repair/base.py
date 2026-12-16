"""Common interface for all repair methods (classical baselines and, later, EMIR).

A repair method receives a :class:`RepairContext` and returns a
:class:`RepairResult`. The contract:

* The method sees the **damaged** network and the **repair set** only. It does
  *not* get f0: a damaged system has no access to its original weights, and
  surviving weights already equal W0, so nothing else would be "restored".
* The lesion mask is fixed. The method returns raw parameters; they are always
  evaluated under the damaged network's mask, so removed connections cannot be
  revived.
* At most ``budget_k`` scalar parameters may differ from the damaged state
  (L0 norm of the change on effective weights). ``None`` = unconstrained.
* Compute is metered in *repair-set forward-pass equivalents* ("passes"): one
  forward pass over the whole repair set costs 1, a forward+backward costs 3.
  Methods must not exceed ``compute_budget`` passes. Gradient methods charge
  themselves via :meth:`ComputeMeter.charge`; black-box methods should use
  :meth:`RepairContext.loss` / :meth:`RepairContext.loss_many`, which charge
  automatically.

EMIR (black-box, no backprop, NSGA-II) plugs in by subclassing
:class:`RepairMethod`, decorating with ``@register_repair("emir")`` and only
using the forward oracle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

import torch
import torch.nn.functional as F

from reroute.models.mlp import Masks, NetState, Params, forward, forward_batched
from reroute.utils.data import Split


class ComputeBudgetExceeded(RuntimeError):
    """Raised when a method tries to spend more passes than allowed."""


@dataclass
class ComputeMeter:
    """Counts compute in repair-set forward-pass equivalents."""

    budget: float
    used: float = 0.0
    strict: bool = True

    def charge(self, passes: float) -> None:
        """Record ``passes`` of compute; raise if the budget would be exceeded."""
        if self.strict and self.used + passes > self.budget + 1e-9:
            raise ComputeBudgetExceeded(f"budget {self.budget} passes, tried to reach {self.used + passes}")
        self.used += passes

    @property
    def remaining(self) -> float:
        return self.budget - self.used


@dataclass
class RepairContext:
    """Everything a repair method is allowed to see."""

    damaged: NetState
    data: Split
    budget_k: int | None
    compute_budget: float
    seed: int
    teacher_logits: torch.Tensor | None = None  # f0's outputs on the repair set (behaviour-informed runs only)
    w0: Params | None = None                     # original weights (restoration mode only)
    meter: ComputeMeter = field(init=False)

    def __post_init__(self) -> None:
        self.meter = ComputeMeter(self.compute_budget)
        # The method's view of the damaged network: raw values at lesioned
        # positions are zeroed, so W0 cannot leak through masked entries.
        self.damaged = NetState(list(self.damaged.sizes), {k: (v * self.damaged.masks[k]).detach().clone() for k, v in self.damaged.params.items()},
                                {k: m.clone() for k, m in self.damaged.masks.items()})

    # -- convenience views ---------------------------------------------
    @property
    def device(self) -> torch.device:
        return self.data.x.device

    @property
    def alive(self) -> Masks:
        """Parameters that survived the lesion (the only ones a repair may touch)."""
        return self.damaged.masks

    @property
    def n_params(self) -> int:
        return self.damaged.n_params

    # -- forward-only oracle (black-box access) ---------------------------
    @torch.no_grad()
    def loss(self, params: Params) -> float:
        """Mean cross-entropy on the repair set under the lesion mask (costs 1 pass)."""
        self.meter.charge(1.0)
        return F.cross_entropy(forward(params, self.data.x, self.damaged.masks), self.data.y).item()

    @torch.no_grad()
    def loss_many(self, candidates: list[Params]) -> list[float]:
        """Evaluate several candidates (costs ``len(candidates)`` passes)."""
        return [self.loss(p) for p in candidates]

    @torch.no_grad()
    def eval_population(
        self,
        population: Params,
        idx: torch.Tensor | None = None,
        chunk: int = 64,
        per_sample: bool = False,
        teacher_kl: bool = False,
        topology: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Batched forward-only evaluation of a population (charged like :meth:`loss_batch`).

        Args:
            population: Batched parameter dict (leading dimension P).
            idx: Optional repair-set subset (charged proportionally).
            chunk: Candidates per forward call.
            per_sample: Also return per-example cross-entropies ``ce`` (P, n).
            teacher_kl: Also return ``kl`` = mean KL(f0 || candidate) on the repair
                images; requires ``teacher_logits`` (behaviour-informed runs only).
            topology: Evaluate *without* the lesion mask: parameters are taken as
                effective values, so non-zero entries at lesioned positions are
                regrown connections. Only for methods that declare topology edits.

        Returns:
            Dict with ``loss`` (P,) and optionally ``ce`` and ``kl``.
        """
        if teacher_kl and self.teacher_logits is None:
            raise PermissionError("behaviour objective requested but no teacher outputs were provided to this run")
        p = next(iter(population.values())).shape[0]
        x, y = (self.data.x, self.data.y) if idx is None else (self.data.x[idx], self.data.y[idx])
        self.meter.charge(p * y.shape[0] / len(self.data))
        masks = None if topology else self.damaged.masks
        out: dict[str, list[torch.Tensor]] = {"loss": [], "ce": [], "kl": []}
        t = None
        if teacher_kl:
            t = self.teacher_logits if idx is None else self.teacher_logits[idx]
            t = F.log_softmax(t, 1)
        for s in range(0, p, chunk):
            part = {k: v[s : s + chunk] for k, v in population.items()}
            logits = forward_batched(part, x, masks)
            n_c, n, c = logits.shape
            ce = F.cross_entropy(logits.reshape(-1, c), y.repeat(n_c), reduction="none").view(n_c, n)
            out["loss"].append(ce.mean(1))
            if per_sample:
                out["ce"].append(ce)
            if teacher_kl:
                lp = F.log_softmax(logits, -1)
                out["kl"].append((t.exp().unsqueeze(0) * (t.unsqueeze(0) - lp)).sum(-1).mean(1))
        return {k: torch.cat(v) for k, v in out.items() if v}

    @torch.no_grad()
    def activations(self, params: Params) -> list[torch.Tensor]:
        """Hidden activations of one candidate on the repair set (costs 1 pass)."""
        self.meter.charge(1.0)
        _, acts = forward(params, self.data.x, self.damaged.masks, return_activations=True)
        return acts

    @torch.no_grad()
    def loss_batch(self, population: Params, idx: torch.Tensor | None = None, chunk: int = 64) -> torch.Tensor:
        """Mean repair-set cross-entropy of each candidate of a population, shape ``(P,)``.

        Charged ``P`` passes (``P * len(idx) / N`` with a mini-batch ``idx``).
        """
        return self.eval_population(population, idx, chunk)["loss"]

    @torch.no_grad()
    def accuracy(self, params: Params) -> float:
        """Repair-set accuracy under the lesion mask (costs 1 pass)."""
        self.meter.charge(1.0)
        return (forward(params, self.data.x, self.damaged.masks).argmax(1) == self.data.y).float().mean().item()


@dataclass
class RepairResult:
    """Output of a repair method."""

    params: Params
    update_mask: Masks
    info: dict[str, Any] = field(default_factory=dict)
    masks: Masks | None = None  # new topology (superset of the lesion mask); only for topology-editing methods


class RepairMethod(ABC):
    """Base class. Subclasses set ``name`` and implement :meth:`repair`."""

    name: ClassVar[str] = "base"
    uses_gradients: ClassVar[bool] = False
    edits_topology: ClassVar[bool] = False  # True if the method may regrow lesioned connections
    allowed_hparams: ClassVar[frozenset[str] | None] = None  # None = no check

    def __init__(self, **hparams: Any) -> None:
        if self.allowed_hparams is not None:
            unknown = set(hparams) - set(self.allowed_hparams)
            if unknown:
                raise KeyError(f"{type(self).__name__}: unknown hyper-parameters {sorted(unknown)}")
        self.hparams = hparams

    @abstractmethod
    def repair(self, ctx: RepairContext) -> RepairResult:
        """Return repaired parameters; must respect ``ctx.budget_k`` and the compute budget."""


REPAIR_REGISTRY: dict[str, type[RepairMethod]] = {}


def register_repair(name: str) -> Callable[[type[RepairMethod]], type[RepairMethod]]:
    """Class decorator adding a repair method to the registry under ``name``."""

    def deco(cls: type[RepairMethod]) -> type[RepairMethod]:
        if name in REPAIR_REGISTRY:
            raise KeyError(f"repair method {name!r} already registered")
        cls.name = name
        REPAIR_REGISTRY[name] = cls
        return cls

    return deco


def build_repair(name: str, **hparams: Any) -> RepairMethod:
    """Instantiate a registered repair method."""
    if name not in REPAIR_REGISTRY:
        raise KeyError(f"unknown repair method {name!r}; registered: {sorted(REPAIR_REGISTRY)}")
    return REPAIR_REGISTRY[name](**hparams)
