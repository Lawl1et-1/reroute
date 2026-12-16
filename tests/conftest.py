"""Small synthetic fixtures so the test-suite runs on CPU in seconds, without MNIST."""

from __future__ import annotations

import pytest
import torch

from reroute.metrics import Reference
from reroute.models import NetState, init_params
from reroute.models.train import train_f0
from reroute.utils.data import MNISTData, Split
from reroute.utils.seed import make_generator, set_seed

SIZES = [20, 16, 8, 3]


def synthetic_split(n: int, seed: int) -> Split:
    """Linearly-separable-ish 3-class problem in 20 dimensions."""
    g = make_generator(seed)
    centers = torch.randn(3, SIZES[0], generator=make_generator(999)) * 2.0
    y = torch.randint(0, 3, (n,), generator=g)
    x = centers[y] + torch.randn(n, SIZES[0], generator=g)
    return Split(x, y)


@pytest.fixture(scope="session")
def data() -> MNISTData:
    return MNISTData(synthetic_split(600, 1), synthetic_split(200, 2), synthetic_split(300, 3))


@pytest.fixture(scope="session")
def f0(data: MNISTData) -> NetState:
    set_seed(0)
    net, _ = train_f0(SIZES, data, seed=0, epochs=5, batch_size=32, lr=1e-2)
    return net


@pytest.fixture()
def random_net() -> NetState:
    return NetState(SIZES, init_params(SIZES, make_generator(0))).frozen()


@pytest.fixture(scope="session")
def ref(f0: NetState, data: MNISTData) -> Reference:
    return Reference.build(f0, data.test)
