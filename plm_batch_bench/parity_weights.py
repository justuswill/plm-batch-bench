"""Seeded N(0, 0.02) weights in place of vLLM's dummy ones, for parity runs (``PLM_PARITY_WEIGHTS=<seed>``).

vLLM's dummy weights are uniform in +-1e-3, so every logit sits within a hair of every other and any change of
kernel flips argmaxes. These give each row a clear winner, so two implementations of the same round agree
token for token unless one of them is wrong. Each tensor is seeded by its name: load order does not matter.
"""

from __future__ import annotations

import os
import zlib

import torch

ENV = "PLM_PARITY_WEIGHTS"


def install() -> None:
    if not os.environ.get(ENV):
        return
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    original = DummyModelLoader.load_weights
    if getattr(original, "_ptp_patched", False):
        return

    def load_weights(self, model, *args, **kwargs):
        result = original(self, model, *args, **kwargs)
        reinitialize(model, int(os.environ[ENV]))
        return result

    load_weights._ptp_patched = True  # type: ignore[attr-defined]
    DummyModelLoader.load_weights = load_weights


@torch.no_grad()
def reinitialize(model: torch.nn.Module, seed: int) -> None:
    for name, parameter in model.named_parameters():
        if "norm" in name:
            parameter.fill_(1.0)
            continue
        generator = torch.Generator(device=parameter.device).manual_seed(seed ^ zlib.crc32(name.encode()))
        parameter.normal_(0.0, 0.02, generator=generator)
