"""Reproducibility of training, metric sanity checks, config inheritance."""

from pathlib import Path

import numpy as np
import pytest
import torch

from reroute.metrics import disagreement, kl_to_reference, l0_change, linear_cka, mean_ci, summarize
from reroute.models import NetState
from reroute.models.train import train_f0
from reroute.utils import config_hash, derive_seed, load_config
from reroute.utils.data import MNISTData

from conftest import SIZES


def test_training_is_reproducible(data: MNISTData) -> None:
    a, ha = train_f0(SIZES, data, seed=4, epochs=2, batch_size=32, lr=1e-2)
    b, hb = train_f0(SIZES, data, seed=4, epochs=2, batch_size=32, lr=1e-2)
    c, _ = train_f0(SIZES, data, seed=5, epochs=2, batch_size=32, lr=1e-2)
    assert a.checksum() == b.checksum()
    assert ha.val_acc == hb.val_acc
    assert a.checksum() != c.checksum()


def test_f0_learns(f0: NetState, data: MNISTData) -> None:
    from reroute.models import evaluate

    assert evaluate(f0, data.test)["acc"] > 0.9


def test_derive_seed_stable() -> None:
    assert derive_seed(3, "lesion", "random", 0.3) == derive_seed(3, "lesion", "random", 0.3)
    assert derive_seed(3, "lesion") != derive_seed(4, "lesion")


def test_cka_properties() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 10, generator=g)
    q, _ = torch.linalg.qr(torch.randn(10, 10, generator=g))
    assert linear_cka(x, x) == pytest.approx(1.0)
    assert linear_cka(x, 3.0 * x @ q) == pytest.approx(1.0, abs=1e-6)  # invariant to rotation + scale
    assert linear_cka(x, torch.randn(200, 10, generator=g)) < 0.3


def test_behaviour_distances() -> None:
    logits = torch.randn(50, 10)
    assert kl_to_reference(logits, logits) == pytest.approx(0.0, abs=1e-6)
    assert disagreement(logits, logits) == 0.0
    assert kl_to_reference(logits, torch.randn(50, 10)) > 0


def test_l0_change() -> None:
    a = {"w": torch.zeros(3, 3)}
    b = {"w": torch.zeros(3, 3)}
    b["w"][0, 1] = 1.0
    b["w"][2, 2] = -1e-8
    assert l0_change(a, b) == 2


def test_mean_ci() -> None:
    m, lo, hi = mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0
    # t_{0.975,4} = 2.7764, sd = 1.5811, se = 0.7071
    assert hi - m == pytest.approx(2.7764 * 0.7071, rel=1e-3)
    assert mean_ci([2.0]) == (2.0, 2.0, 2.0)
    rows = [{"g": "a", "x": v} for v in (1, 2, 3)] + [{"g": "b", "x": 5}]
    s = {r["g"]: r for r in summarize(rows, ["g"], ["x"])}
    assert s["a"]["x_mean"] == 2.0 and s["b"]["n"] == 1


def test_config_inheritance(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text("a: 1\nnested: {x: 1, y: 2}\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\nnested: {y: 3}\nb: 2\n")
    cfg = load_config(tmp_path / "child.yaml", {"nested": {"x": 9}})
    assert cfg == {"a": 1, "b": 2, "nested": {"x": 9, "y": 3}}
    assert config_hash(cfg) == config_hash(dict(cfg))


def test_repo_configs_load() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    for p in root.glob("*.yaml"):
        cfg = load_config(p)
        sizes = cfg["model"]["sizes"]
        assert sizes[0] == 784 and sizes[-1] == 10 and len(sizes) >= 3
        assert np.isfinite(cfg["repair"]["compute_budget"])
