"""Minimal NSGA-II selection machinery (Deb et al., 2002), all objectives minimised.

Kept dependency-free (NumPy only) and small enough to verify exhaustively in
tests; populations here are ~10^2 individuals so the O(M·N²) non-dominated sort
is negligible next to network evaluation.
"""

from __future__ import annotations

import numpy as np


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if ``a`` Pareto-dominates ``b`` (≤ in all objectives, < in at least one)."""
    return bool(np.all(a <= b) and np.any(a < b))


def nondominated_sort(f: np.ndarray) -> np.ndarray:
    """Front index (0 = Pareto front) of each row of ``f`` (shape N × M)."""
    n = f.shape[0]
    le = (f[:, None, :] <= f[None, :, :]).all(-1)
    lt = (f[:, None, :] < f[None, :, :]).any(-1)
    dom = le & lt  # dom[i, j]: i dominates j
    n_dominators = dom.sum(0)
    ranks = np.full(n, -1, dtype=int)
    current = np.flatnonzero(n_dominators == 0)
    r = 0
    while current.size:
        ranks[current] = r
        n_dominators = n_dominators - dom[current].sum(0)
        n_dominators[ranks >= 0] = -1
        current = np.flatnonzero(n_dominators == 0)
        r += 1
    return ranks


def crowding_distance(f: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """Crowding distance within each front (boundary points get +inf)."""
    n, m = f.shape
    dist = np.zeros(n)
    for r in np.unique(ranks):
        idx = np.flatnonzero(ranks == r)
        if idx.size <= 2:
            dist[idx] = np.inf
            continue
        for j in range(m):
            order = idx[np.argsort(f[idx, j], kind="stable")]
            lo, hi = f[order[0], j], f[order[-1], j]
            dist[order[0]] = dist[order[-1]] = np.inf
            if hi > lo:
                dist[order[1:-1]] += (f[order[2:], j] - f[order[:-2], j]) / (hi - lo)
    return dist


def select_survivors(f: np.ndarray, n: int) -> np.ndarray:
    """Indices of the ``n`` best rows by (rank ascending, crowding descending)."""
    ranks = nondominated_sort(f)
    crowd = crowding_distance(f, ranks)
    order = np.lexsort((-crowd, ranks))
    return order[:n]


def binary_tournament(ranks: np.ndarray, crowd: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Crowded-comparison binary tournament; returns ``n`` parent indices."""
    a = rng.integers(0, ranks.size, n)
    b = rng.integers(0, ranks.size, n)
    a_wins = (ranks[a] < ranks[b]) | ((ranks[a] == ranks[b]) & (crowd[a] >= crowd[b]))
    return np.where(a_wins, a, b)
