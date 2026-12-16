"""MNIST loading as in-memory tensors with a fixed, seeded train/val split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
# per-dataset normalisation (training-set pixel mean / std)
DATASET_STATS = {"mnist": (0.1307, 0.3081), "fashion_mnist": (0.2860, 0.3530)}


@dataclass
class Split:
    """A labelled set of flattened, normalised images."""

    x: torch.Tensor  # (N, 784) float32
    y: torch.Tensor  # (N,) int64

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def to(self, device: torch.device | str) -> "Split":
        return Split(self.x.to(device), self.y.to(device))

    def subset(self, idx: torch.Tensor) -> "Split":
        return Split(self.x[idx], self.y[idx])


@dataclass
class MNISTData:
    """Train / validation / test splits."""

    train: Split
    val: Split
    test: Split

    def to(self, device: torch.device | str) -> "MNISTData":
        return MNISTData(self.train.to(device), self.val.to(device), self.test.to(device))


def _to_split(ds, mean: float = MNIST_MEAN, std: float = MNIST_STD) -> Split:
    x = ds.data.float().div_(255.0).sub_(mean).div_(std).reshape(len(ds), -1)
    y = ds.targets.long().clone()
    return Split(x, y)


def load_mnist(root: str | Path = "data", n_val: int = 10_000, split_seed: int = 1234, dataset: str = "mnist") -> MNISTData:
    """Load MNIST (or Fashion-MNIST, same format) and split the official 60k training set into train/val.

    The split depends only on ``split_seed`` so it is identical across all
    experiment seeds; the official 10k test set is never used for training,
    lesion ranking or repair.
    """
    from torchvision import datasets

    root = Path(root)
    cls = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST}[dataset]
    mean, std = DATASET_STATS[dataset]
    train_full = _to_split(cls(root, train=True, download=True), mean, std)
    test = _to_split(cls(root, train=False, download=True), mean, std)
    gen = torch.Generator().manual_seed(int(split_seed))
    perm = torch.randperm(len(train_full), generator=gen)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return MNISTData(train_full.subset(train_idx), train_full.subset(val_idx), test)


def sample_repair_set(train: Split, n: int, seed: int) -> Split:
    """Draw the repair dataset: ``n`` training examples chosen by ``seed``.

    Every repair method of a given run receives exactly this set.
    """
    gen = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(len(train), generator=gen)[:n].to(train.x.device)
    return train.subset(idx)
