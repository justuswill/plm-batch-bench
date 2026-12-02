"""Small host arrays to the device through one persistent pinned ring, instead of pinning each array.

``Tensor.pin_memory()`` costs 20-60 us a call on GH200 (a pointer-attribute query, a caching-allocator block and an event), and
vLLM's runner makes three such copies every step. A copy here takes the next slice of one pinned buffer. A slice is rewritten
only after the copy that read it has run: the ring is split into segments, and entering a segment again first waits for the
event recorded when the ring last left it, which in practice completed long before.
"""

from __future__ import annotations

import numpy as np
import torch

ALIGNMENT = 64


class PinnedRing:
    def __init__(self, num_bytes: int = 1 << 22, num_segments: int = 8) -> None:
        self.buffer = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True)
        self.bytes = self.buffer.numpy()
        self.segment_bytes = num_bytes // num_segments
        self.left_events: list[torch.cuda.Event | None] = [None] * num_segments
        self.offset = 0

    def to_device(self, values: np.ndarray, out: torch.Tensor | None = None, device: torch.device | None = None) -> torch.Tensor:
        """``values`` copied (non-blocking) into ``out``, or into a new tensor on ``device``."""
        start = self._reserve(values.nbytes)
        staged = self.bytes[start : start + values.nbytes].view(values.dtype).reshape(values.shape)
        np.copyto(staged, values)
        source = torch.from_numpy(staged)
        if out is None:
            out = torch.empty_like(source, device=device)
        return out.copy_(source, non_blocking=True)

    def _reserve(self, num_bytes: int) -> int:
        start = self.offset if self.offset + num_bytes <= self.buffer.numel() else 0
        self._enter_segments(start, start + max(num_bytes, 1))
        self.offset = start + -(-num_bytes // ALIGNMENT) * ALIGNMENT
        return start

    def _enter_segments(self, start: int, end: int) -> None:
        current = (self.offset - 1) // self.segment_bytes if self.offset else -1
        for segment in range(start // self.segment_bytes, (end - 1) // self.segment_bytes + 1):
            if segment == current:
                continue
            if 0 <= current:
                self._leave(current)
            if self.left_events[segment] is not None:
                self.left_events[segment].synchronize()
            current = segment

    def _leave(self, segment: int) -> None:
        event = torch.cuda.Event()
        event.record()
        self.left_events[segment] = event


_RING: PinnedRing | None = None


def ring() -> PinnedRing:
    global _RING
    if _RING is None:
        _RING = PinnedRing()
    return _RING


def async_copy_to_gpu(x: torch.Tensor | np.ndarray, out: torch.Tensor | None = None, device: torch.device | None = None) -> torch.Tensor:
    """Drop-in for ``vllm.v1.worker.gpu.buffer_utils.async_copy_to_gpu``."""
    values = x.numpy() if isinstance(x, torch.Tensor) else x
    return ring().to_device(values, out, device)


__all__ = ["PinnedRing", "ring", "async_copy_to_gpu"]
