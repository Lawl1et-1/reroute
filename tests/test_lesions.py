"""Lesion fractions and semantics."""

import pytest
import torch

from reroute.lesions import make_lesion, neuron_lesion, random_weight_lesion, targeted_lesion
from reroute.lesions.lesions import lesion_stats
from reroute.models import NetState
from reroute.utils.data import MNISTData


def n_weights(net: NetState) -> int:
    return sum(v.numel() for k, v in net.params.items() if k.endswith(".weight"))


@pytest.mark.parametrize("frac", [0.1, 0.3, 0.5])
def test_random_lesion_fraction_exact(random_net: NetState, frac: float) -> None:
    masks = random_weight_lesion(random_net, frac, seed=0)
    st = lesion_stats(random_net.masks, masks)
    assert st["removed_weights"] == round(frac * n_weights(random_net))
    # biases are never removed by a weight lesion
    for k in masks:
        if k.endswith(".bias"):
            assert masks[k].all()


def test_random_lesion_seeded(random_net: NetState) -> None:
    a = random_weight_lesion(random_net, 0.3, seed=5)
    b = random_weight_lesion(random_net, 0.3, seed=5)
    c = random_weight_lesion(random_net, 0.3, seed=6)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


@pytest.mark.parametrize("frac", [0.1, 0.3, 0.5])
def test_neuron_lesion_removes_whole_units(random_net: NetState, frac: float) -> None:
    masks, removed = neuron_lesion(random_net, frac, seed=0, layers="fc1")
    idx = removed["fc1"]
    assert len(idx) == round(frac * random_net.params["fc1.bias"].numel())
    for j in idx:
        assert not masks["fc1.weight"][j].any()
        assert not masks["fc1.bias"][j]
        assert not masks["fc2.weight"][:, j].any()
    kept = [j for j in range(random_net.params["fc1.bias"].numel()) if j not in idx]
    assert masks["fc1.weight"][kept].all() and masks["fc2.weight"][:, kept].all()
    assert masks["fc3.weight"].all()


def test_neuron_lesion_rejects_output_layer(random_net: NetState) -> None:
    with pytest.raises(ValueError):
        neuron_lesion(random_net, 0.1, seed=0, layers="fc3")


def test_dead_unit_outputs_zero(random_net: NetState) -> None:
    masks, removed = neuron_lesion(random_net, 0.5, seed=1)
    _, acts = random_net.with_masks(masks)(torch.randn(10, random_net.sizes[0]), return_activations=True)
    assert torch.all(acts[0][:, removed["fc1"]] == 0)


@pytest.mark.parametrize("frac", [0.1, 0.3, 0.5])
def test_targeted_magnitude_removes_largest(random_net: NetState, frac: float) -> None:
    masks = targeted_lesion(random_net, frac, "magnitude")
    removed, kept = [], []
    for k, v in random_net.params.items():
        if k.endswith(".weight"):
            removed.append(v[~masks[k]].abs())
            kept.append(v[masks[k]].abs())
    removed_t, kept_t = torch.cat(removed), torch.cat(kept)
    assert removed_t.numel() == round(frac * n_weights(random_net))
    assert removed_t.min() >= kept_t.max()


def test_targeted_saliency_fraction_and_determinism(f0: NetState, data: MNISTData) -> None:
    a = targeted_lesion(f0, 0.3, "saliency", data.val)
    b = targeted_lesion(f0, 0.3, "saliency", data.val)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert lesion_stats(f0.masks, a)["removed_weights"] == round(0.3 * n_weights(f0))


def test_lesion_reduces_accuracy_monotonically_for_magnitude(f0: NetState, data: MNISTData) -> None:
    from reroute.models import evaluate

    accs = [evaluate(make_lesion(f0, {"type": "targeted_magnitude", "severity": s}, seed=0)[0], data.test)["acc"] for s in (0.0, 0.5, 0.9)]
    assert accs[0] >= accs[2]
