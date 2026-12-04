"""The acceptance override: each round's ``num_correct`` is drawn from a tokens/call distribution.

A round with ``n_hyp`` verify rows emits ``num_correct + 1`` tokens, at most ``n_hyp``. The distribution is
given over tokens/call ``1, 2, ...``; mass beyond ``k`` is lumped into ``k``, the most a round can emit.
With ``PLM_REAL_OUTCOME=1`` (bench.py's real mode) the round keeps the model's own count instead.
"""

from __future__ import annotations

import json
import os
import zlib
from pathlib import Path

import numpy as np
import torch

ENV = "PLM_TOKENS_PER_CALL"
REAL_OUTCOME_ENV = "PLM_REAL_OUTCOME"


def real_outcome() -> bool:
    return os.environ.get(REAL_OUTCOME_ENV) == "1"


def load_tokens_per_call(spec: str) -> list[float]:
    """A histogram file (``{"tokens_per_call": {"1": count, ...}}``) or comma-separated weights for 1, 2, ... tokens/call."""
    path = Path(spec)
    if path.exists():
        histogram = json.loads(path.read_text())["tokens_per_call"]
        return [float(histogram.get(str(tokens), 0)) for tokens in range(1, max(map(int, histogram)) + 1)]
    return [float(weight) for weight in spec.split(",")]


def truncated_probabilities(weights: list[float], k: int) -> list[float]:
    """Probability of 1..k tokens/call, with every weight past k moved onto k."""
    clipped = weights[: k - 1] + [sum(weights[k - 1 :])]
    clipped += [0.0] * (k - len(clipped))
    total = sum(clipped)
    if total <= 0:
        raise ValueError("the tokens/call distribution has no mass")
    return [weight / total for weight in clipped]


def expected_tokens_per_call(weights: list[float], k: int) -> float:
    return sum((tokens + 1) * probability for tokens, probability in enumerate(truncated_probabilities(weights, k)))


DRAW_TABLE_SIZE = 1 << 16


class AcceptanceOverride:
    """Draws keyed by (request, output position), not by call order: batching, grouping or reordering the
    rounds of a step leaves every user's draws, and so its tokens, unchanged."""

    def __init__(self, k: int, device: torch.device) -> None:
        weights = load_tokens_per_call(os.environ[ENV])
        self.probabilities = torch.tensor(truncated_probabilities(weights, k), dtype=torch.float32, device=device)
        generator = torch.Generator(device="cpu").manual_seed(0)
        self.uniforms = torch.rand(DRAW_TABLE_SIZE, generator=generator).to(device)
        self.cdfs = {n_hyp: (self.probabilities[:n_hyp] / self.probabilities[:n_hyp].sum()).cumsum(0) for n_hyp in range(1, k + 1)}
        self.real_outcome = real_outcome()

    def num_correct(self, draw_seeds: torch.Tensor, base_t: torch.Tensor, n_hyp: int, model_num_correct: torch.Tensor) -> torch.Tensor:
        """``[count]`` draws on the device, or the model's own counts in real mode; a one-hypothesis round can only ever emit one token."""
        if self.real_outcome:
            return model_num_correct
        if n_hyp == 1:
            return torch.zeros_like(base_t)
        uniforms = self.uniforms[(draw_seeds * 40503 + base_t * 7919) % DRAW_TABLE_SIZE]
        return torch.searchsorted(self.cdfs[n_hyp], uniforms, right=True).clamp_(max=n_hyp - 1)


def draw_seed(prompt_token_ids: list[int] | None) -> int:
    """A request's key into the draw table, from its prompt: the same user draws the same outcomes in every run. With the real outcome
    nothing is drawn, and the whole checksum keeps the teacher's records of a thousand prompts apart (the table's 16 bits would not)."""
    checksum = zlib.crc32(np.asarray(prompt_token_ids or [], dtype=np.int64).tobytes())
    return checksum if real_outcome() else checksum % DRAW_TABLE_SIZE
