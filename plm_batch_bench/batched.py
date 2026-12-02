"""What each request does in a vLLM step, planned once in ``prepare_inputs``.

The sampler and the speculator read the same plan later in the step, so the three cannot disagree about a
request. vLLM's scheduler pages each request's KV, schedules ``1 + num_speculative_tokens`` query positions
for every decoding request -- one full PTP round -- and rolls the KV back by ``num_rejected``. It does not keep
a round whole: the token budget or ``max_model_len`` can cut a request's drafts short. Such a request emits
the one token its first row decodes and starts its next chain from a one-hypothesis round.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .round import RoundState as PTPRoundState
from .round import RoundStates


class StepKind(Enum):
    ROUND = "round"          # a whole round: verify the chain, propose the next
    FIRST_ROW = "first_row"  # emit the first row's decode only: a finished prefill, or a round cut short
    CHUNK = "chunk"          # a prefill chunk that does not reach the end of the prompt: nothing is sampled
    NOT_PTP = "not_ptp"      # no round state: dummy and profile batches


KINDS = (StepKind.NOT_PTP, StepKind.ROUND, StepKind.FIRST_ROW, StepKind.CHUNK)
NOT_PTP, ROUND, FIRST_ROW, CHUNK = range(len(KINDS))


@dataclass
class RequestStep:
    row: int
    state: PTPRoundState | None
    kind: StepKind
    token_start: int
    num_tokens: int
    offset: int


def step_kinds(input_batch, store: RoundStates) -> np.ndarray:
    """``[num_reqs]`` codes into ``KINDS``, from vLLM's host arrays and the round states, without a loop over requests.

    A prompt over the token budget is prefilled in several chunks; only the one that reaches its end samples.
    """
    num_reqs = input_batch.num_reqs
    slots = input_batch.idx_mapping_np[:num_reqs]
    scheduled = input_batch.num_scheduled_tokens[:num_reqs]
    ends_prompt = input_batch.num_computed_tokens_np[:num_reqs] + scheduled >= input_batch.prefill_len_np[:num_reqs]
    chunk = store.awaiting_prefill[slots] & ~ends_prompt
    kinds = np.where(store.allocated_n_hyp[slots] > 0, np.where(scheduled == store.width, ROUND, FIRST_ROW), np.where(chunk, CHUNK, FIRST_ROW))
    return np.where(store.in_use[slots], kinds, NOT_PTP)


def plan_step(input_batch, store: RoundStates, kinds: np.ndarray) -> list[RequestStep]:
    num_reqs = input_batch.num_reqs
    columns = zip(input_batch.idx_mapping_np[:num_reqs].tolist(), kinds.tolist(), input_batch.query_start_loc_np[:num_reqs].tolist(),
                  input_batch.num_scheduled_tokens[:num_reqs].tolist(), input_batch.num_computed_tokens_np[:num_reqs].tolist())
    views = store.views
    return [RequestStep(row, views[slot] if kind else None, KINDS[kind], start, num_tokens, offset)
            for row, (slot, kind, start, num_tokens, offset) in enumerate(columns)]


class BatchPlan:
    """This step's plan, or ``None`` when no request in it has a round state (dummy and profile batches).

    ``kinds`` holds the plan as codes into ``KINDS``, one per batch row, for code that works on whole steps, and
    ``store`` every request slot's round state. ``steps``, one ``RequestStep`` per row, is built only when read:
    a step of full rounds never needs it, and at 820 requests it costs half a millisecond of host time.
    """

    def __init__(self) -> None:
        self.kinds: np.ndarray | None = None
        self.store: RoundStates | None = None
        self._input_batch = None
        self._steps: list[RequestStep] | None = None

    def set(self, input_batch, kinds: np.ndarray | None) -> None:
        self.kinds = kinds
        self._input_batch = input_batch
        self._steps = None

    @property
    def steps(self) -> list[RequestStep] | None:
        if self.kinds is None:
            return None
        if self._steps is None:
            self._steps = plan_step(self._input_batch, self.store, self.kinds)
        return self._steps


_PLAN = BatchPlan()


def active_plan() -> BatchPlan:
    """One per process, like ``round.active()``: the speculator has no other way to reach the model state."""
    return _PLAN


__all__ = ["StepKind", "KINDS", "RequestStep", "BatchPlan", "step_kinds", "plan_step", "active_plan"]
