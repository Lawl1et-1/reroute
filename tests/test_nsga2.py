"""NSGA-II core against brute-force definitions."""

import numpy as np

from reroute.repair.nsga2 import binary_tournament, crowding_distance, dominates, nondominated_sort, select_survivors


def brute_ranks(f: np.ndarray) -> np.ndarray:
    remaining = set(range(len(f)))
    ranks = np.full(len(f), -1)
    r = 0
    while remaining:
        front = [i for i in remaining if not any(dominates(f[j], f[i]) for j in remaining if j != i)]
        for i in front:
            ranks[i] = r
        remaining -= set(front)
        r += 1
    return ranks


def test_sort_matches_bruteforce() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        f = rng.integers(0, 6, size=(40, 2)).astype(float)  # many ties / duplicates
        assert np.array_equal(nondominated_sort(f), brute_ranks(f))
    f3 = rng.random((50, 3))
    assert np.array_equal(nondominated_sort(f3), brute_ranks(f3))


def test_crowding_boundaries_infinite() -> None:
    f = np.array([[0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0]])
    ranks = nondominated_sort(f)
    assert (ranks == 0).all()
    d = crowding_distance(f, ranks)
    assert np.isinf(d[0]) and np.isinf(d[3]) and np.isfinite(d[1:3]).all()
    assert d[1] == d[2] == 4.0 / 3.0


def test_survivors_keep_front_and_extremes() -> None:
    f = np.array([[0.0, 9.0], [9.0, 0.0], [5.0, 5.0], [6.0, 6.0], [7.0, 7.0]])
    keep = set(select_survivors(f, 3).tolist())
    assert keep == {0, 1, 2}


def test_tournament_prefers_better_rank() -> None:
    ranks = np.array([0, 1])
    crowd = np.array([0.0, np.inf])
    picks = binary_tournament(ranks, crowd, 1000, np.random.default_rng(1))
    # index 0 wins every mixed pairing; ties are self-pairings
    assert (picks == 0).mean() > 0.7
