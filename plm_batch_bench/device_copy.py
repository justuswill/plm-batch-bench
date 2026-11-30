"""Small host values to the device without a stream sync."""

from __future__ import annotations

import numpy as np
import torch


def on_device(values, device: torch.device, dtype: torch.dtype = torch.int64) -> torch.Tensor:
    """A small host list or array on the device without a stream sync.

    A copy from pageable memory makes the host wait for the whole queue to drain; a step that made a
    dozen of them ran its host and device work one after the other instead of overlapping them.
    """
    host = torch.from_numpy(values) if isinstance(values, np.ndarray) else torch.tensor(values, dtype=dtype)
    if torch.device(device).type != "cuda":
        return host.to(device)
    return host.pin_memory().to(device, non_blocking=True)


__all__ = ["on_device"]
