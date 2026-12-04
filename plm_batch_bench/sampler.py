"""PTP's round end in place of vLLM's rejection sampler, with the accept count drawn instead of decided.

Every round runs the real round end: the auxiliary decode of each user's verify rows, the acceptance test
against its pending chain (exact match, or the relaxed nucleus test), and the argmax of every hypothesis row.
Only its outcome, ``num_correct``, is then replaced by a draw from ``AcceptanceOverride``. So the round's
shape, compute, KV rollback and emitted-token count are the real ones, while the tokens mean nothing.
In real mode (``acceptance.REAL_OUTCOME_ENV``) the round keeps its own ``num_correct``.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from .acceptance import AcceptanceOverride
from .batched import ROUND, BatchPlan, RequestStep, StepKind
from .device_copy import on_device
from .round import AUX_STREAM_LENGTH, record_rounds
from .round_end import SteadyRoundEnd, use_round_engine
from .teacher import active_teacher

NUCLEUS_ENV = "PLM_NUCLEUS_THRESHOLD"


class RoundSampler:
    def __init__(self, sampler, model, plan: BatchPlan, acceptance: AcceptanceOverride, aux_stream: torch.Tensor, max_rounds: int) -> None:
        self.sampler = sampler
        self.model = model
        self.plan = plan
        self.acceptance = acceptance
        self.aux_stream = aux_stream
        self.text_vocab_size = int(model.config.text_vocab_size)
        threshold = os.environ.get(NUCLEUS_ENV)
        self.nucleus_threshold = float(threshold) if threshold else None
        self.teacher = active_teacher()
        self.k = max(acceptance.cdfs)
        self.steady = self._steady_round_end(max_rounds)

    def _steady_round_end(self, max_rounds: int) -> SteadyRoundEnd | None:
        if getattr(self.model.auxiliary_scheme, "backend", None) != "iterate":
            return None
        use_round_engine(self.model.auxiliary_scheme, self._output_weight())
        return SteadyRoundEnd(self.k, max_rounds, self.text_vocab_size, self._decode_from_logits, self.acceptance, self.nucleus_threshold, self.aux_stream,
                              self.plan.store, self.teacher)

    def _output_weight(self) -> torch.Tensor:
        return self.model.lm_head.weight[: self.text_vocab_size]

    def _decode_from_logits(self, logits: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """The iterate decode reads the logits alone, so a graphed round end needs no hidden states."""
        return self.model.auxiliary_scheme.decode_unmasked(logits, None, self._output_weight(), values)

    def __call__(self, logits: torch.Tensor, input_batch, draft_logits=None) -> SamplerOutput:
        if self.plan.kinds is None:
            return self.sampler(logits, input_batch)
        return self.sample_batch(logits, input_batch)

    def sample_batch(self, logits: torch.Tensor, input_batch) -> SamplerOutput:
        hidden = self.model.take_hidden_states()
        logits = logits[:, : self.text_vocab_size]
        bounds = input_batch.cu_num_logits_np
        if self._all_full_rounds(input_batch, bounds):
            return self._full_rounds_output(logits, input_batch.idx_mapping[: len(self.plan.kinds)])
        steps = self.plan.steps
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
                output.emit(step.row, logits[start : start + 1].argmax(dim=-1), int(bounds[step.row + 1]) - start)
        for group in rounds.values():
            self._rounds(group, logits, hidden, bounds, output)
        if first_rows:
            self._first_rows(first_rows, logits, hidden, bounds, output)
        return output.sampler_output()

    def _rounds(self, group: list[RequestStep], logits: torch.Tensor, hidden: torch.Tensor, bounds, output: "_BatchOutput") -> None:
        states = [step.state for step in group]
        if self.steady is not None and states[0].n_hyp == self.k:
            self._steady_rounds(group, states, logits, bounds, output)
            return
        n_hyp, width, device = states[0].n_hyp, states[0].width, logits.device
        starts = on_device([int(bounds[step.row]) for step in group], device)
        verify_index = (starts[:, None] + torch.arange(n_hyp, device=device)).flatten()
        hyp_tokens = logits[starts[:, None] + torch.arange(n_hyp, width, device=device)].argmax(dim=-1)
        verify_logits = logits[verify_index]
        verify_tokens = self._decode(verify_logits, hidden[verify_index], self._verify_aux(states, n_hyp)).view(len(group), n_hyp)
        pending = torch.stack([state.pending for state in states])
        accepted = self._accepted(verify_logits.view(len(group), n_hyp, -1), verify_tokens, pending)
        if self.teacher is not None:
            hyp_tokens, verify_tokens, accepted = self._lockstep(states, logits, starts[:, None] + torch.arange(width, device=device), n_hyp, verify_tokens, accepted)
        # The model's own decision, computed exactly as the real round computes it; the draw replaces it unless the outcome is real.
        model_num_correct = accepted.to(torch.int64).cumprod(dim=1).sum(dim=1)
        num_correct = self.acceptance.num_correct(torch.stack([state.draw_seed for state in states]), torch.stack([state.base_t for state in states]), n_hyp,
                                                  model_num_correct)
        # Emitted before recording: ``pending`` views the buffers record_rounds overwrites.
        output.emit_rounds([step.row for step in group], pending, verify_tokens, num_correct, width)
        record_rounds(states, hyp_tokens, num_correct)

    def _all_full_rounds(self, input_batch, bounds) -> bool:
        """Every request in a full round, in row order with ``width`` logits each: the steady state of a step."""
        kinds = self.plan.kinds
        num_reqs = len(kinds)
        if self.steady is None or int(bounds[num_reqs]) != num_reqs * self.steady.width or not (kinds == ROUND).all():
            return False
        return bool((self.plan.store.n_pending[input_batch.idx_mapping_np[:num_reqs]] == self.k - 1).all())

    def _full_rounds_output(self, logits: torch.Tensor, slots: torch.Tensor) -> SamplerOutput:
        result = self.steady.run(logits, None, slots)
        # Copies: with asynchronous scheduling this step's output copy may still be reading when the next round end rewrites the buffers.
        return SamplerOutput(sampled_token_ids=result["sampled"].clone(), logprobs_tensors=None, num_nans=None,
                             num_sampled=result["num_sampled"].clone(), num_rejected=result["num_rejected"].clone())

    def _steady_rounds(self, group: list[RequestStep], states: list, logits: torch.Tensor, bounds, output: "_BatchOutput") -> None:
        slots = on_device([state.slot for state in states], logits.device)
        result = self.steady.run(logits, [int(bounds[step.row]) for step in group], slots)
        output.emit_counts([step.row for step in group], result["sampled"], result["num_sampled"], result["num_rejected"])

    def _lockstep(self, states: list, logits: torch.Tensor, rows: torch.Tensor, n_hyp: int, verify_tokens: torch.Tensor,
                  accepted: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Hand this round's rows to the teacher (``teacher.py``) and go on with the tokens and acceptance it returns."""
        seeds = torch.stack([state.draw_seed for state in states])
        bases = torch.stack([state.base_t for state in states])
        round_logits = logits[rows]
        row_argmax, verify_tokens, accepted = self.teacher.exchange(seeds, bases, round_logits.argmax(dim=-1), round_logits.amax(dim=-1), verify_tokens, accepted)
        return row_argmax[:, n_hyp:], verify_tokens, accepted

    def _verify_aux(self, states: list, n_hyp: int) -> torch.Tensor:
        """Verify row ``i`` of a request reads the auxiliary of the output position it decodes."""
        bases = torch.stack([state.base_t for state in states])
        return self.aux_stream[(bases[:, None] + torch.arange(n_hyp, device=bases.device)).flatten() % AUX_STREAM_LENGTH]

    def _decode(self, logits: torch.Tensor, hidden: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """The auxiliary decode: the token each row's auxiliary was drawn for, under the checkpoint's scheme."""
        return self.model.auxiliary_scheme.decode_unmasked(logits, hidden, self._output_weight(), values)

    def _accepted(self, verify_logits: torch.Tensor, verify_tokens: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
        """``[requests, n_hyp - 1]``: the pending token matches the verify decode, or (relaxed) lies inside its nucleus."""
        accepted = verify_tokens[:, :-1] == pending
        if self.nucleus_threshold is not None:
            probs = torch.softmax(verify_logits[:, :-1].float(), dim=-1)
            own = probs.gather(2, pending[..., None])
            mass_ahead = (probs * (probs > own)).sum(dim=-1)
            accepted = accepted | (mass_ahead < self.nucleus_threshold) | (own.squeeze(-1) >= probs.amax(dim=-1))
        return accepted

    def _first_rows(self, group: list[RequestStep], logits: torch.Tensor, hidden: torch.Tensor, bounds, output: "_BatchOutput") -> None:
        """A finished prefill, or a round vLLM cut short: the first row's decode, and a fresh chain."""
        states = [step.state for step in group]
        first = on_device([int(bounds[step.row]) for step in group], logits.device)
        tokens = self._decode(logits[first], hidden[first], self._verify_aux(states, 1))
        if self.teacher is not None:
            tokens = self._lockstep(states, logits, first[:, None], 1, tokens[:, None])[1].view(-1)
        output.emit_first([step.row for step in group], tokens, [int(bounds[step.row + 1] - bounds[step.row]) for step in group])
        torch._foreach_add_([state.base_t for state in states], 1)
        for state in states:
            state.drop_chain()
            state.awaiting_prefill = False


class PrefillSampler:
    """vLLM's ordinary sampler slot: a prefill carries no drafts, so the rejection sampler never sees it.

    Attribute access is delegated, because the runner reaches into this object for sampling state.
    """

    def __init__(self, sampler, round_sampler: RoundSampler) -> None:
        self._sampler = sampler
        self._round_sampler = round_sampler
        self._writes_staged = True

    def add_request(self, *args, **kwargs) -> None:
        self._writes_staged = True
        self._sampler.add_request(*args, **kwargs)

    def apply_staged_writes(self) -> None:
        """vLLM calls this every step, and each call copies every slot's sampling parameters (~80 us); only an added request stages any."""
        if self._writes_staged:
            self._sampler.apply_staged_writes()
            self._writes_staged = False

    def __call__(self, logits: torch.Tensor, input_batch, *args, **kwargs) -> SamplerOutput:
        if self._round_sampler.plan.kinds is not None:
            return self._round_sampler.sample_batch(logits, input_batch)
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

    def emit_counts(self, rows: list[int], sampled: torch.Tensor, num_sampled: torch.Tensor, num_rejected: torch.Tensor) -> None:
        """Rounds whose emitted tokens and counts the round end already wrote out."""
        row_index = on_device(rows, self.sampled.device)
        self.sampled[row_index, : sampled.shape[1]] = sampled
        self.device_counts.append((row_index, num_sampled, num_rejected))

    def sampler_output(self) -> SamplerOutput:
        device = self.sampled.device
        num_sampled = on_device(self.num_sampled, device)
        num_rejected = on_device(self.num_rejected, device)
        for rows, sampled, rejected in self.device_counts:
            num_sampled[rows] = sampled.to(torch.int32)
            num_rejected[rows] = rejected.to(torch.int32)
        return SamplerOutput(sampled_token_ids=self.sampled, logprobs_tensors=None, num_nans=None, num_sampled=num_sampled, num_rejected=num_rejected)
