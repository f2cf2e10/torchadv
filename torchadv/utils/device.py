from __future__ import annotations

from torchadv.core.interfaces import Config
import torch
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def temporary_model_state(
    model: torch.nn.Module,
    device: torch.device,
    dtype: torch.dtype,
) -> Iterator[Config]:
    """
    Temporarily move a model to the given device/dtype and set eval mode.
    Restores the original device, dtype, and training mode on exit.
    """

    original_training = model.training
    param = next(model.parameters(), None)
    if param is not None:
        original_device = param.device
        original_dtype = param.dtype
    else:
        original_device = device
        original_dtype = dtype

    model.to(device=device, dtype=dtype)
    model.eval()

    try:
        yield Config(device=original_device, dtype=original_dtype)
    finally:
        model.to(device=original_device, dtype=original_dtype)
        model.train(original_training)
