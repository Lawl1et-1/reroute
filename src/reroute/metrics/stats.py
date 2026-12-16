"""Aggregation over seeds: means and Student-t 95% confidence intervals."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np
from scipy import stats


def mean_ci(values: Iterable[float], confidence: float = 0.95) -> tuple[float, float, float]:
    """Return ``(mean, lower, upper)`` of a Student-t confidence interval.

    With fewer than two finite values the interval collapses to the mean.
    """
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    if v.size < 2:
        return m, m, m
    half = float(stats.t.ppf(0.5 + confidence / 2, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return m, m - half, m + half


def summarize(rows: list[dict[str, Any]], group_keys: list[str], metric_keys: list[str], confidence: float = 0.95) -> list[dict[str, Any]]:
    """Group rows by ``group_keys`` and report n, mean and CI bounds per metric."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in group_keys)].append(r)
    out = []
    for key, rs in groups.items():
        rec: dict[str, Any] = dict(zip(group_keys, key))
        rec["n"] = len(rs)
        for m in metric_keys:
            mean, lo, hi = mean_ci([float(r[m]) for r in rs if r.get(m) not in (None, "")], confidence)
            rec[f"{m}_mean"], rec[f"{m}_lo"], rec[f"{m}_hi"] = mean, lo, hi
        out.append(rec)
    return out
