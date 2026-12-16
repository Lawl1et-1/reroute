"""Repair methods behind a common interface.

Importing this package registers the classical baselines. EMIR will be added
as ``reroute.repair.emir`` with ``@register_repair("emir")``.
"""

from reroute.repair.base import (
    REPAIR_REGISTRY,
    ComputeBudgetExceeded,
    ComputeMeter,
    RepairContext,
    RepairMethod,
    RepairResult,
    build_repair,
    register_repair,
)
from reroute.repair import gradient as _gradient  # noqa: F401  (registers methods)
from reroute.repair import random_search as _random_search  # noqa: F401
from reroute.repair.runner import run_repair

__all__ = [
    "REPAIR_REGISTRY",
    "ComputeBudgetExceeded",
    "ComputeMeter",
    "RepairContext",
    "RepairMethod",
    "RepairResult",
    "build_repair",
    "register_repair",
    "run_repair",
]
