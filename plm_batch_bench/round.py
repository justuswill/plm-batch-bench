"""One request's PTP round state, fixed k x k layout only.

A round is ``n_hyp`` verify rows followed by one hypothesis block per possible verify outcome. The first
round after a prompt has a single verify row and one block of ``width - 1`` rows; every round after it has
``k`` verify rows and ``k`` blocks of ``k`` rows, so the width is ``k * k + k`` throughout. vLLM schedules
``1 + num_speculative_tokens`` query positions per step, so with ``num_speculative_tokens = width - 1`` one
vLLM step is one PTP round, and vLLM's ``num_rejected = width - (num_correct + 1)`` is PTP's rollback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .mask import UNREACHABLE

AUX_STREAM_LENGTH = 8192


def k_for_width(width: int) -> int:
    k = (math.isqrt(1 + 4 * width) - 1) // 2
    if k < 2 or k * k + k != width:
        raise ValueError(f"num_speculative_tokens + 1 = {width} is not k*k + k for any k >= 2")
    return k


@dataclass(frozen=True)
class Layout:
    """A round's rows relative to its offset: shared by every request with the same block sizes."""

    key: tuple[int, ...]
    rel_positions: torch.Tensor
    rel_aux: torch.Tensor
    depth: torch.Tensor
    own_start: torch.Tensor


_LAYOUTS: dict[tuple[int, ...], Layout] = {}


def build_layout(n_hyp: int, block_sizes: list[int], device: torch.device) -> Layout:
    """Block ``d`` row ``j`` sits at position ``d + j`` (it predicts token ``d + j + 1``) and sees the prefix up to verify row ``d``."""
    key = tuple(block_sizes)
    if key in _LAYOUTS:
        return _LAYOUTS[key]
    widths = torch.tensor(block_sizes, dtype=torch.int64, device=device)
    block_starts = n_hyp + torch.cumsum(widths, 0) - widths
    total = n_hyp + sum(block_sizes)
    depths = torch.arange(n_hyp, device=device)
    tail = total - n_hyp
    depth_of_row = torch.repeat_interleave(depths, widths, output_size=tail)
    start_of_row = torch.repeat_interleave(block_starts, widths, output_size=tail)
    local = torch.arange(n_hyp, total, device=device) - start_of_row
    _LAYOUTS[key] = Layout(
        key=key,
        rel_positions=torch.cat([depths, depth_of_row + local]),
        rel_aux=torch.cat([torch.full((n_hyp,), -1, dtype=torch.int64, device=device), depth_of_row + local]),
        depth=torch.cat([depths, depth_of_row]),
        own_start=torch.cat([torch.full((n_hyp,), UNREACHABLE, dtype=torch.int64, device=device), start_of_row]),
    )
    return _LAYOUTS[key]


class RoundState:
    def __init__(self, k: int, device: torch.device) -> None:
        self.k = k
        self.width = k * k + k
        self.device = device
        self.pending_buf = torch.zeros(k - 1, dtype=torch.long, device=device)
        # Position in the auxiliary stream of the next token to emit: a hypothesis row reads its own.
        self.base_t = torch.zeros((), dtype=torch.int64, device=device)
        self.reset()

    def reset(self) -> None:
        self.n_pending = 0
        self.block_sizes: list[int] = []
        self.base_t.zero_()
        # Set by a real add_request, cleared by the prompt's first decoded token.
        self.awaiting_prefill = False

    @property
    def pending(self) -> torch.Tensor:
        return self.pending_buf[: self.n_pending]

    @property
    def n_hyp(self) -> int:
        return self.n_pending + 1

    def allocate(self) -> None:
        self.block_sizes = [self.width - 1] if self.n_hyp == 1 else [self.k] * self.k

    def layout(self) -> Layout:
        return build_layout(self.n_hyp, self.block_sizes, self.device)

    def drop_chain(self) -> None:
        self.n_pending = 0
        self.block_sizes = []


def record_rounds(states: list[RoundState], hyp_tokens: torch.Tensor, num_correct: torch.Tensor) -> None:
    """Carry each request's winning block -- the one that assumed ``num_correct`` accepted -- into its next chain."""
    state = states[0]
    k = state.k
    if state.n_pending == 0:
        blocks = hyp_tokens[:, : state.width - 1]
    else:
        blocks = hyp_tokens[:, : k * k].reshape(len(states), k, k)[torch.arange(len(states), device=hyp_tokens.device), num_correct]
    torch._foreach_copy_([other.pending_buf for other in states], list(blocks[:, 1:k].unbind(0)))
    torch._foreach_add_([other.base_t for other in states], list((num_correct + 1).unbind(0)))
    for other in states:
        other.n_pending = k - 1
