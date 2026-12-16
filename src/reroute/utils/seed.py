"""Seeding and device helpers for reproducible runs."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA).

    Args:
        seed: The global seed.
        deterministic: If True, request deterministic cuBLAS/cuDNN kernels.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """Return a dedicated ``torch.Generator`` so components do not share RNG state."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def derive_seed(*parts: int | str) -> int:
    """Derive a stable 31-bit sub-seed from a tuple of ints/strings.

    Used so that e.g. the lesion of run (seed=3, type='random', severity=0.3)
    is identical no matter in which order runs are executed.
    """
    import hashlib

    blob = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "little") & 0x7FFFFFFF


def resolve_device(name: str = "auto") -> torch.device:
    """Map ``'auto'`` to CUDA when available, else CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
