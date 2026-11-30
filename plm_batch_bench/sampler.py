"""PTP's round end in place of vLLM's rejection sampler, with acceptance drawn instead of decided.

The real model reads its verify rows through the auxiliary decode and accepts a proposal that matches it.
Here every row is read with a plain argmax and ``num_correct`` comes from ``AcceptanceOverride``: the round's
shape, KV rollback and emitted-token count are the real ones, while the tokens themselves are meaningless.
"""

from __future__ import annotations

import numpy as np
import torch
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from .acceptance import AcceptanceOverride
from .batched import BatchPlan, RequestStep, StepKind
from .device_copy import on_device
from .round import record_rounds


class RoundSampler:
    def __init__(self, sampler, plan: BatchPlan, acceptance: AcceptanceOverride, text_vocab_size: int) -> None:
        self.sampler = sampler
        self.plan = plan
        self.acceptance = acceptance
        self.text_vocab_size = text_vocab_size

    def __call__(self, logits: torch.Tensor, input_batch, draft_logits=None) -> SamplerOutput:
        if self.plan.steps is None:
            return self.sampler(logits, input_batch)
        return self.sample_batch(logits, input_batch, self.plan.steps)

    def sample_batch(self, logits: torch.Tensor, input_batch, steps: list[RequestStep]) -> SamplerOutput:
        argmax = logits[:, : self.text_vocab_size].argmax(dim=-1)
        bounds = input_batch.cu_num_logits_np
        output = _BatchOutput(len(steps), int(np.diff(bounds).max()), logits.device)
        rounds: dict[int, list[RequestStep]] = {}
        first_rows = []
        for step in steps:
            if step.kind is StepKind.ROUND:
                rounds.setdefault(step.state.n_hyp, []).append(step)
            elif step.kind is StepKind.FIRST_ROW:
                first_rows.append(step)
            elif step.kind is StepKind.NOT_PTP:
                start = int(bounds[step.row])
                output.emit(step.row, argmax[start : start + 1], int(bounds[step.row + 1]) - start)
        for group in rounds.values():
            self._rounds(group, argmax, bounds, output)
        if first_rows:
            self._first_rows(first_rows, argmax, bounds, output)
        return output.sampler_output()

    def _rounds(self, group: list[RequestStep], argmax: torch.Tensor, bounds, output: "_BatchOutput") -> None:
        states = [step.state for step in group]
        n_hyp, width, device = states[0].n_hyp, states[0].width, argmax.device
        starts = on_device([int(bounds[step.row]) for step in group], device)
        verify_tokens = argmax[starts[:, None] + torch.arange(n_hyp, device=device)]
        hyp_tokens = argmax[starts[:, None] + torch.arange(n_hyp, width, device=device)]
        pending = torch.stack([state.pending for state in states])
        num_correct = self.acceptance.num_correct(len(group), n_hyp)
        # Emitted before recording: ``pending`` views the buffers record_rounds overwrites.
        output.emit_rounds([step.row for step in group], pending, verify_tokens, num_correct, width)
        record_rounds(states, hyp_tokens, num_correct)

    def _first_rows(self, group: list[RequestStep], argmax: torch.Tensor, bounds, output: "_BatchOutput") -> None:
        """A finished prefill, or a round vLLM cut short: one token from the first row, and a fresh chain."""
        first = on_device([int(bounds[step.row]) for step in group], argmax.device)
        output.emit_first([step.row for step in group], argmax[first], [int(bounds[step.row + 1] - bounds[step.row]) for step in group])
        torch._foreach_add_([step.state.base_t for step in group], 1)
        for step in group:
            step.state.drop_chain()
            step.state.awaiting_prefill = False


class PrefillSampler:
    """vLLM's ordinary sampler slot: a prefill carries no drafts, so the rejection sampler never sees it.

    Attribute access is delegated, because the runner reaches into this object for sampling state.
    """

    def __init__(self, sampler, round_sampler: RoundSampler) -> None:
        self._sampler = sampler
        self._round_sampler = round_sampler

    def __call__(self, logits: torch.Tensor, input_batch, *args, **kwargs) -> SamplerOutput:
        steps = self._round_sampler.plan.steps
        if steps is not None:
            return self._round_sampler.sample_batch(logits, input_batch, steps)
        return self._sampler(logits, input_batch, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._sampler, name)


class _BatchOutput:
    """A step's ``SamplerOutput``: counts known on the host, overridden by those that stay on the device."""

    def __init__(self, num_requests: int, width: int, device: torch.device) -> None:
        self.sampled = torch.full((num_requests, max(width, 1)), -1, dtype=torch.long, device=device)
        # A prefill chunk short of the prompt's end emits nothing and keeps 0 and 0.
        self.num_sampled = np.zeros(num_requests, dtype=np.int32)
        self.num_rejected = np.zeros(num_requests, dtype=np.int32)
        self.device_counts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def emit(self, row: int, tokens: torch.Tensor, num_logits: int) -> None:
        self.sampled[row, : tokens.numel()] = tokens
        self.num_sampled[row] = tokens.numel()
        self.num_rejected[row] = num_logits - tokens.numel()

    def emit_first(self, rows: list[int], tokens: torch.Tensor, num_logits: list[int]) -> None:
        self.sampled[on_device(rows, self.sampled.device), 0] = tokens
        self.num_sampled[rows] = 1
        self.num_rejected[rows] = np.asarray(num_logits) - 1

    def emit_rounds(self, rows: list[int], pending: torch.Tensor, verify_tokens: torch.Tensor, num_correct: torch.Tensor, width: int) -> None:
        """Each round's accepted pending tokens, then the verify token after them."""
        row_index = on_device(rows, self.sampled.device)
        if pending.shape[1]:
            columns = torch.arange(pending.shape[1], device=pending.device)
            self.sampled[row_index[:, None], columns] = torch.where(columns < num_correct[:, None], pending, -1)
        self.sampled[row_index, num_correct] = verify_tokens.gather(1, num_correct[:, None]).squeeze(1)
        self.device_counts.append((row_index, num_correct + 1, width - num_correct - 1))

    def sampler_output(self) -> SamplerOutput:
        device = self.sampled.device
        num_sampled = on_device(self.num_sampled, device)
        num_rejected = on_device(self.num_rejected, device)
        for rows, sampled, rejected in self.device_counts:
            num_sampled[rows] = sampled.to(torch.int32)
            num_rejected[rows] = rejected.to(torch.int32)
        return SamplerOutput(sampled_token_ids=self.sampled, logprobs_tensors=None, num_nans=None, num_sampled=num_sampled, num_rejected=num_rejected)
