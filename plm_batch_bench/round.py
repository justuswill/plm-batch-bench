"""PTP round state, fixed k x k layout only: every request slot's in one ``RoundStates``, one slot's as a ``RoundState`` view.

A round is ``n_hyp`` verify rows followed by one hypothesis block per possible verify outcome. The first
round after a prompt has a single verify row and one block of ``width - 1`` rows; every round after it has
``k`` verify rows and ``k`` blocks of ``k`` rows, so the width is ``k * k + k`` throughout. vLLM schedules
``1 + num_speculative_tokens`` query positions per step, so with ``num_speculative_tokens = width - 1`` one
vLLM step is one PTP round, and vLLM's ``num_rejected = width - (num_correct + 1)`` is PTP's rollback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .device_copy import on_device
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


class RoundStates:
    """Every request slot's round state, indexed by vLLM's request index: device tensors for what the round reads,
    host arrays for what the plan reads. One gather or scatter serves a whole step instead of one op per request."""

    def __init__(self, k: int, max_num_reqs: int, device: torch.device) -> None:
        self.k = k
        self.width = k * k + k
        self.device = device
        self.pending = torch.zeros(max_num_reqs, k - 1, dtype=torch.long, device=device)
        # Position in the auxiliary stream of the next token to emit: a hypothesis row reads its own.
        self.base_t = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.draw_seed = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.n_pending = np.zeros(max_num_reqs, dtype=np.int64)
        # The n_hyp the next round's blocks were allocated for, 0 while none are.
        self.allocated_n_hyp = np.zeros(max_num_reqs, dtype=np.int64)
        # Set by a real add_request, cleared by the prompt's first decoded token.
        self.awaiting_prefill = np.zeros(max_num_reqs, dtype=bool)
        self.in_use = np.zeros(max_num_reqs, dtype=bool)
        self.views = [RoundState(self, slot) for slot in range(max_num_reqs)]

    def activate(self, slot: int, seed: int, num_output_tokens: int = 0) -> "RoundState":
        """``num_output_tokens`` is nonzero for a request resumed after preemption: it continues at that auxiliary position."""
        state = self.views[slot]
        state.reset()
        state.base_t.fill_(num_output_tokens)
        state.draw_seed.fill_(seed)
        self.awaiting_prefill[slot] = True
        self.in_use[slot] = True
        return state

    def release(self, slot: int) -> None:
        self.in_use[slot] = False

    def allocate(self, slots: np.ndarray) -> None:
        self.allocated_n_hyp[slots] = self.n_pending[slots] + 1


class RoundState:
    """One request slot's view of ``RoundStates``, for code that handles a request at a time."""

    def __init__(self, store: RoundStates, slot: int) -> None:
        self.store = store
        self.slot = slot
        self.k = store.k
        self.width = store.width
        self.device = store.device
        self.pending_buf = store.pending[slot]
        self.base_t = store.base_t[slot]
        self.draw_seed = store.draw_seed[slot]

    def reset(self) -> None:
        self.drop_chain()
        self.base_t.zero_()
        self.awaiting_prefill = False

    @property
    def n_pending(self) -> int:
        return int(self.store.n_pending[self.slot])

    @n_pending.setter
    def n_pending(self, value: int) -> None:
        self.store.n_pending[self.slot] = value

    @property
    def awaiting_prefill(self) -> bool:
        return bool(self.store.awaiting_prefill[self.slot])

    @awaiting_prefill.setter
    def awaiting_prefill(self, value: bool) -> None:
        self.store.awaiting_prefill[self.slot] = value

    @property
    def block_sizes(self) -> list[int]:
        return block_sizes_for(int(self.store.allocated_n_hyp[self.slot]), self.k)

    @property
    def pending(self) -> torch.Tensor:
        return self.pending_buf[: self.n_pending]

    @property
    def n_hyp(self) -> int:
        return self.n_pending + 1

    def allocate(self) -> None:
        self.store.allocated_n_hyp[self.slot] = self.n_hyp

    def layout(self) -> Layout:
        return build_layout(self.n_hyp, self.block_sizes, self.device)

    def drop_chain(self) -> None:
        self.n_pending = 0
        self.store.allocated_n_hyp[self.slot] = 0


def block_sizes_for(n_hyp: int, k: int) -> list[int]:
    """The blocks a round with ``n_hyp`` verify rows allocates: one of ``width - 1`` rows after a prompt, else ``k`` of ``k``."""
    if n_hyp == 0:
        return []
    return [k * k + k - 1] if n_hyp == 1 else [k] * k


def record_rounds(states: list[RoundState], hyp_tokens: torch.Tensor, num_correct: torch.Tensor) -> None:
    """Carry each request's winning block -- the one that assumed ``num_correct`` accepted -- into its next chain."""
    state = states[0]
    store, k = state.store, state.k
    if state.n_pending == 0:
        blocks = hyp_tokens[:, : state.width - 1]
    else:
        blocks = hyp_tokens[:, : k * k].reshape(len(states), k, k)[torch.arange(len(states), device=hyp_tokens.device), num_correct]
    host_slots = np.fromiter((other.slot for other in states), dtype=np.int64, count=len(states))
    slots = on_device(host_slots, hyp_tokens.device)
    store.pending[slots] = blocks[:, 1:k]
    store.base_t.index_add_(0, slots, num_correct + 1)
    store.n_pending[host_slots] = k - 1
