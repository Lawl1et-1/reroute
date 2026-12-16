"""Functional masked MLP.

A network is represented as a :class:`NetState`: a dict of parameter tensors
plus a dict of boolean masks of the same shapes. The function computed is
``f(x; W ⊙ M)``. Lesions only ever change the masks, and repairs only ever
return new parameter dicts, so the reference network f0 is never modified in
place. Keeping the model functional (no ``nn.Module`` state) also means a
black-box optimiser such as EMIR can evaluate arbitrary candidate parameter
dicts without touching any shared object.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

Params = dict[str, torch.Tensor]
Masks = dict[str, torch.Tensor]


def layer_names(sizes: list[int]) -> list[str]:
    """Names of the linear layers for a size list, e.g. ``['fc1', 'fc2', 'fc3']``."""
    return [f"fc{i + 1}" for i in range(len(sizes) - 1)]


def param_keys(sizes: list[int]) -> list[str]:
    """Ordered parameter keys: ``fc1.weight, fc1.bias, fc2.weight, ...``."""
    keys: list[str] = []
    for name in layer_names(sizes):
        keys += [f"{name}.weight", f"{name}.bias"]
    return keys


def init_params(sizes: list[int], generator: torch.Generator, device: torch.device | str = "cpu") -> Params:
    """Initialise parameters exactly like ``nn.Linear`` (Kaiming-uniform, a=sqrt(5)).

    Weights ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)), biases likewise.
    """
    params: Params = {}
    for name, fan_in, fan_out in zip(layer_names(sizes), sizes[:-1], sizes[1:]):
        bound = 1.0 / math.sqrt(fan_in)
        w = (torch.rand(fan_out, fan_in, generator=generator) * 2 - 1) * bound
        b = (torch.rand(fan_out, generator=generator) * 2 - 1) * bound
        params[f"{name}.weight"] = w.to(device)
        params[f"{name}.bias"] = b.to(device)
    return params


def full_masks(params: Params) -> Masks:
    """All-ones (intact) masks matching ``params``."""
    return {k: torch.ones_like(v, dtype=torch.bool) for k, v in params.items()}


def apply_masks(params: Params, masks: Masks | None) -> Params:
    """Effective parameters ``W ⊙ M``."""
    if masks is None:
        return params
    return {k: v * masks[k] for k, v in params.items()}


def forward(
    params: Params,
    x: torch.Tensor,
    masks: Masks | None = None,
    return_activations: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Run the MLP: ReLU on hidden layers, raw logits at the output.

    Args:
        params: Parameter dict (see :func:`param_keys`).
        x: Inputs of shape ``(N, sizes[0])``.
        masks: Optional boolean masks; masked entries contribute zero.
        return_activations: If True, also return the post-ReLU hidden activations.

    Returns:
        Logits ``(N, sizes[-1])`` and optionally the list of hidden activations.
    """
    eff = apply_masks(params, masks)
    n_layers = len(eff) // 2
    h = x
    acts: list[torch.Tensor] = []
    for i in range(n_layers):
        name = f"fc{i + 1}"
        h = F.linear(h, eff[f"{name}.weight"], eff[f"{name}.bias"])
        if i < n_layers - 1:
            h = F.relu(h)
            acts.append(h)
    return (h, acts) if return_activations else h


def forward_batched(params: Params, x: torch.Tensor, masks: Masks | None = None) -> torch.Tensor:
    """Evaluate a population of networks on the same inputs.

    Args:
        params: Dict of tensors with a leading population dimension P
            (weights ``(P, out, in)``, biases ``(P, out)``).
        x: Inputs ``(N, in)`` shared by all candidates.
        masks: Unbatched masks applied to every candidate.

    Returns:
        Logits of shape ``(P, N, out)``.
    """
    n_layers = len(params) // 2
    h = x.unsqueeze(0)
    for i in range(n_layers):
        name = f"fc{i + 1}"
        w, b = params[f"{name}.weight"], params[f"{name}.bias"]
        if masks is not None:
            w, b = w * masks[f"{name}.weight"], b * masks[f"{name}.bias"]
        h = torch.matmul(h, w.transpose(1, 2)) + b.unsqueeze(1)
        if i < n_layers - 1:
            h = F.relu(h)
    return h


def count_params(params: Params) -> int:
    """Total number of scalar parameters."""
    return int(sum(v.numel() for v in params.values()))


def clone_params(params: Params) -> Params:
    """Detached deep copy of a parameter dict."""
    return {k: v.detach().clone() for k, v in params.items()}


def tensors_checksum(tensors: dict[str, torch.Tensor]) -> str:
    """SHA-256 of the raw bytes of a tensor dict (used to prove immutability)."""
    h = hashlib.sha256()
    for k in sorted(tensors):
        h.update(k.encode())
        h.update(tensors[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@dataclass
class NetState:
    """A network = architecture + parameters + structural masks.

    Treat instances as immutable values: use :meth:`with_params` /
    :meth:`with_masks` to derive new states. :meth:`frozen` returns a
    detached copy that is safe to hand to repair methods.
    """

    sizes: list[int]
    params: Params
    masks: Masks = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.masks:
            self.masks = full_masks(self.params)

    # -- derived views -------------------------------------------------
    def effective(self) -> Params:
        """Effective weights ``W ⊙ M``."""
        return apply_masks(self.params, self.masks)

    def __call__(self, x: torch.Tensor, return_activations: bool = False):
        return forward(self.params, x, self.masks, return_activations)

    @property
    def n_params(self) -> int:
        return count_params(self.params)

    @property
    def n_alive(self) -> int:
        """Number of parameters not removed by a lesion."""
        return int(sum(m.sum().item() for m in self.masks.values()))

    # -- functional updates -------------------------------------------
    def frozen(self) -> "NetState":
        """Detached copy with ``requires_grad=False`` everywhere."""
        return NetState(
            list(self.sizes),
            {k: v.detach().clone().requires_grad_(False) for k, v in self.params.items()},
            {k: v.detach().clone() for k, v in self.masks.items()},
        )

    def with_params(self, params: Params) -> "NetState":
        return NetState(list(self.sizes), clone_params(params), {k: v.clone() for k, v in self.masks.items()})

    def with_masks(self, masks: Masks) -> "NetState":
        return NetState(list(self.sizes), clone_params(self.params), {k: v.clone() for k, v in masks.items()})

    def to(self, device: torch.device | str) -> "NetState":
        return NetState(
            list(self.sizes),
            {k: v.to(device) for k, v in self.params.items()},
            {k: v.to(device) for k, v in self.masks.items()},
        )

    def checksum(self) -> str:
        """Hash of parameters and masks."""
        return tensors_checksum({**{f"p:{k}": v for k, v in self.params.items()}, **{f"m:{k}": v for k, v in self.masks.items()}})

    # -- persistence ---------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "sizes": list(self.sizes),
            "params": {k: v.detach().cpu() for k, v in self.params.items()},
            "masks": {k: v.detach().cpu() for k, v in self.masks.items()},
        }

    @classmethod
    def from_state_dict(cls, d: dict, device: torch.device | str = "cpu") -> "NetState":
        return cls(list(d["sizes"]), {k: v.to(device) for k, v in d["params"].items()}, {k: v.to(device) for k, v in d["masks"].items()})
