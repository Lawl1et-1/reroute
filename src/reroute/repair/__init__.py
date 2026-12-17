"""Repair methods behind a common interface.

Importing this package registers the classical baselines and EMIR
(``reroute.repair.emir``, registered as ``"emir"``).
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
from reroute.repair import emir as _emir  # noqa: F401
from reroute.repair import cmaes as _cmaes  # noqa: F401
from reroute.repair import restore as _restore  # noqa: F401
from reroute.repair import spsa as _spsa  # noqa: F401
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
