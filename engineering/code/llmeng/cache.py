"""Keep trained weights on disk, so that each model is trained only once."""

import os
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor


def load_or_train(
    path: Path, train: Callable[[], dict[str, Tensor]]
) -> dict[str, Tensor]:
    """The weights in this file. If it does not exist, `train` makes them first."""
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")  # a killed run leaves this
        torch.save({k: v.detach().cpu() for k, v in train().items()}, partial)
        partial.replace(path)
    return torch.load(path, weights_only=True)
