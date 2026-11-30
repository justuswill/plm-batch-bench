"""The acceptance override: each round's ``num_correct`` is drawn from a tokens/call distribution.

A round with ``n_hyp`` verify rows emits ``num_correct + 1`` tokens, at most ``n_hyp``. The distribution is
given over tokens/call ``1, 2, ...``; mass beyond ``k`` is lumped into ``k``, the most a round can emit.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

ENV = "PLM_TOKENS_PER_CALL"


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


class AcceptanceOverride:
    def __init__(self, k: int, device: torch.device) -> None:
        weights = load_tokens_per_call(os.environ[ENV])
        self.probabilities = torch.tensor(truncated_probabilities(weights, k), dtype=torch.float32, device=device)
        self.generator = torch.Generator(device=device).manual_seed(0)

    def num_correct(self, count: int, n_hyp: int) -> torch.Tensor:
        """``[count]`` draws on the device; a one-hypothesis round can only ever emit one token."""
        if n_hyp == 1:
            return torch.zeros(count, dtype=torch.int64, device=self.probabilities.device)
        return torch.multinomial(self.probabilities[:n_hyp], count, replacement=True, generator=self.generator)
