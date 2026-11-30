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

from .round import RoundState as PTPRoundState


class StepKind(Enum):
    ROUND = "round"          # a whole round: verify the chain, propose the next
    FIRST_ROW = "first_row"  # emit the first row's decode only: a finished prefill, or a round cut short
    CHUNK = "chunk"          # a prefill chunk that does not reach the end of the prompt: nothing is sampled
    NOT_PTP = "not_ptp"      # no round state: dummy and profile batches


@dataclass
class RequestStep:
    row: int
    state: PTPRoundState | None
    kind: StepKind
    token_start: int
    num_tokens: int
    offset: int


def step_kind(state: PTPRoundState | None, num_tokens: int, ends_prompt: bool) -> StepKind:
    if state is None:
        return StepKind.NOT_PTP
    if state.block_sizes:
        return StepKind.ROUND if num_tokens == state.width else StepKind.FIRST_ROW
    if state.awaiting_prefill and not ends_prompt:
        return StepKind.CHUNK
    return StepKind.FIRST_ROW


def reaches_prompt_end(input_batch, row: int) -> bool:
    """Does this step's chunk end the prompt? A prompt over the token budget is prefilled in several."""
    computed = int(input_batch.num_computed_tokens_np[row]) + int(input_batch.num_scheduled_tokens[row])
    return computed >= int(input_batch.prefill_len_np[row])


def plan_step(input_batch, states: dict[int, PTPRoundState]) -> list[RequestStep]:
    steps = []
    for row in range(input_batch.num_reqs):
        state = states.get(int(input_batch.idx_mapping_np[row]))
        num_tokens = int(input_batch.num_scheduled_tokens[row])
        steps.append(RequestStep(row, state, step_kind(state, num_tokens, reaches_prompt_end(input_batch, row)),
                                 int(input_batch.query_start_loc_np[row]), num_tokens, int(input_batch.num_computed_tokens_np[row])))
    return steps


class BatchPlan:
    """This step's plan, or ``None`` when no request in it has a round state (dummy and profile batches)."""

    def __init__(self) -> None:
        self.steps: list[RequestStep] | None = None


_PLAN = BatchPlan()


def active_plan() -> BatchPlan:
    """One per process, like ``round.active()``: the speculator has no other way to reach the model state."""
    return _PLAN


__all__ = ["StepKind", "RequestStep", "BatchPlan", "plan_step", "reaches_prompt_end", "active_plan"]
