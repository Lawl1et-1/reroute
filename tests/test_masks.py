"""Mask correctness and immutability of reference networks."""

import torch

from reroute.lesions import make_lesion
from reroute.models import NetState, apply_masks, forward


def test_masked_forward_equals_zeroed_weights(random_net: NetState) -> None:
    x = torch.randn(7, random_net.sizes[0])
    masks = {k: torch.rand(v.shape) > 0.4 for k, v in random_net.params.items()}
    zeroed = {k: torch.where(masks[k], v, torch.zeros_like(v)) for k, v in random_net.params.items()}
    assert torch.allclose(forward(random_net.params, x, masks), forward(zeroed, x))


def test_masked_entries_do_not_influence_output(random_net: NetState) -> None:
    """Changing the raw value of a masked parameter must not change the output."""
    x = torch.randn(5, random_net.sizes[0])
    masks = {k: torch.ones_like(v, dtype=torch.bool) for k, v in random_net.params.items()}
    masks["fc1.weight"][0, :] = False
    p2 = {k: v.clone() for k, v in random_net.params.items()}
    p2["fc1.weight"][0, :] += 100.0
    assert torch.equal(forward(random_net.params, x, masks), forward(p2, x, masks))


def test_full_mask_is_identity(random_net: NetState) -> None:
    eff = random_net.effective()
    for k in eff:
        assert torch.equal(eff[k], random_net.params[k])


def test_lesion_does_not_modify_f0(f0: NetState) -> None:
    before = f0.checksum()
    for spec in ({"type": "random", "severity": 0.5}, {"type": "neuron", "severity": 0.5}, {"type": "targeted_magnitude", "severity": 0.3}):
        damaged, _ = make_lesion(f0, spec, seed=1)
        assert f0.checksum() == before
        # damaged shares values with f0 but is a separate copy
        for k in f0.params:
            assert torch.equal(damaged.params[k], f0.params[k])
            assert damaged.params[k].data_ptr() != f0.params[k].data_ptr()


def test_lesion_masks_are_subsets(f0: NetState) -> None:
    damaged, _ = make_lesion(f0, {"type": "random", "severity": 0.3}, seed=2)
    for k in f0.masks:
        assert not (damaged.masks[k] & ~f0.masks[k]).any()


def test_apply_masks_returns_new_tensors(random_net: NetState) -> None:
    eff = apply_masks(random_net.params, random_net.masks)
    eff["fc1.weight"].zero_()
    assert random_net.params["fc1.weight"].abs().sum() > 0
