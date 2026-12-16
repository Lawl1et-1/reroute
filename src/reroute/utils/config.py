"""YAML configuration loading with single-parent inheritance.

A config may contain ``base: other.yaml`` (path relative to the config file);
the base is loaded first and the child is deep-merged on top of it.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` recursively merged into ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config, resolving ``base:`` inheritance and applying overrides.

    Args:
        path: Path to the YAML file.
        overrides: Optional nested dict merged on top (e.g. from the command line).

    Returns:
        The fully resolved configuration dict.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base_name = cfg.pop("base", None)
    if base_name is not None:
        base_cfg = load_config(path.parent / base_name)
        cfg = deep_merge(base_cfg, cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse ``a.b.c=value`` strings into a nested dict (values parsed as YAML)."""
    out: dict[str, Any] = {}
    for item in items:
        key, _, raw = item.partition("=")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def config_hash(cfg: dict[str, Any]) -> str:
    """Short stable hash of a config, stored with every result."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    """Write a resolved config next to results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
