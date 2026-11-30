"""Per-step inputs for PTP rounds: auxiliary embeddings, logical positions and the round mask.

vLLM has no channel for a per-position side input, so the auxiliary substitution is done before the
forward and handed over as ``inputs_embeds``. Every step is planned (``batched.plan_step``), whether it
carries one request or many.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState

from . import patches
from .acceptance import AcceptanceOverride
from .batched import RequestStep, StepKind, active_plan, plan_step
from .device_copy import on_device
from .mask import BatchedRoundMask
from .round import AUX_STREAM_LENGTH, Layout, RoundState, k_for_width
from .sampler import PrefillSampler, RoundSampler

# Below this many confirmed tokens, moving the prefix pages out of the mask saves less than the split costs.
FULL_PREFIX_MIN_TOKENS = 4096


class PTPModelState(DefaultModelState):
    def __init__(self, vllm_config: Any, model: torch.nn.Module, encoder_cache: Any, device: torch.device) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        config = model.config
        self.text_vocab_size = int(config.text_vocab_size)
        self.num_aux_tokens = int(config.num_aux_tokens)
        self.scheme = model.auxiliary_scheme
        self._inputs_embeds = torch.zeros(self.max_num_tokens, int(config.hidden_size), dtype=self.dtype, device=device)
        self._positions = torch.zeros(self.max_num_tokens, dtype=torch.int64, device=device)
        # Every request draws the same auxiliary stream, indexed by its own output position, as the real runtime does.
        generator = torch.Generator(device=device).manual_seed(int(getattr(config, "auxiliary_seed", 0)))
        self.aux_stream = self.scheme.sample_prior((AUX_STREAM_LENGTH,), device=device, generator=generator)
        self.k: int | None = None
        self.request_states: dict[int, RoundState] = {}
        self.request_index_of: dict[str, int] = {}
        self._spare_states: list[RoundState] = []
        self.batched_mask: BatchedRoundMask | None = None
        self.full_prefix = False

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        """Runs once after model load; ``None`` (no speculative config) leaves plain autoregression."""
        speculative = getattr(self.vllm_config, "speculative_config", None)
        if speculative is None or speculative.method != "custom_class":
            return None
        width = int(speculative.num_speculative_tokens) + 1
        self.k = k_for_width(width)
        self.batched_mask = BatchedRoundMask(self.max_num_reqs, width, self.device)
        # Before cudagraph capture, which bakes the mask mod into every FULL graph it records.
        patches.pass_request_index_to_mask_mod()
        self.full_prefix = os.environ.get("PTP_FULL_PREFIX", "1") != "0"
        if self.full_prefix:
            patches.mark_full_prefix_blocks()
        self._attach_mask(self.batched_mask.set_rows([0], {}))
        round_sampler = RoundSampler(sampler, self.model, active_plan(), AcceptanceOverride(self.k, self.device), self.aux_stream)
        return PrefillSampler(sampler, round_sampler), round_sampler

    def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        num_tokens, padded = input_batch.num_tokens, input_batch.num_tokens_after_padding
        self._prepare_plain_tokens(input_batch, num_tokens, padded)
        if self.batched_mask is not None:
            self._prepare_rounds(input_batch, self._plan(input_batch))
        # Both buffers are the ones bound at capture, so every replay reads what is written here.
        model_inputs["inputs_embeds"] = self._inputs_embeds[:padded]
        model_inputs["positions"] = self._positions[:padded]
        return model_inputs

    def _plan(self, input_batch: InputBatch) -> list[RequestStep] | None:
        plan = active_plan()
        plan.steps = None
        if not self.request_states:
            return None
        steps = plan_step(input_batch, self.request_states)
        if all(step.state is None for step in steps):
            return None
        plan.steps = steps
        return steps

    def _prepare_plain_tokens(self, input_batch: InputBatch, num_tokens: int, padded: int) -> None:
        self._inputs_embeds[:num_tokens].copy_(self._embed(input_batch.input_ids[:num_tokens], torch.zeros(num_tokens, dtype=torch.long, device=self.device)))
        self._positions[:padded].copy_(input_batch.positions[:padded])

    def _prepare_rounds(self, input_batch: InputBatch, steps: list[RequestStep] | None) -> None:
        """Each round's rows laid over the plain tokens, grouped by layout: one gather per group, not per request."""
        if steps is None:
            self._attach_mask(self.batched_mask.set_rows(input_batch.num_computed_tokens_np[: input_batch.num_reqs].tolist(), {}))
            return
        rounds = [step for step in steps if step.kind is StepKind.ROUND]
        layouts = {step.row: step.state.layout() for step in rounds}
        self._attach_mask(self.batched_mask.set_rows([step.offset for step in steps], layouts))
        groups: dict[tuple, list[RequestStep]] = {}
        for step in rounds:
            groups.setdefault(layouts[step.row].key, []).append(step)
        for group in groups.values():
            self._lay_out_rounds(input_batch, group, layouts[group[0].row])

    def _lay_out_rounds(self, input_batch: InputBatch, group: list[RequestStep], layout: Layout) -> None:
        width, count = layout.rel_positions.numel(), len(group)
        arange = torch.arange(width, device=self.device)
        tokens = (on_device([step.token_start for step in group], self.device)[:, None] + arange).flatten()
        rows = on_device([step.row for step in group], self.device)
        bases = torch.stack([step.state.base_t for step in group]).repeat_interleave(width)
        rel_aux = layout.rel_aux.repeat(count)
        values = torch.where(rel_aux < 0, self.scheme.masked_value, self.aux_stream[(bases + rel_aux) % AUX_STREAM_LENGTH])
        self._inputs_embeds.index_copy_(0, tokens, self._embed(input_batch.input_ids[tokens], values))
        self._positions.index_copy_(0, tokens, layout.rel_positions.repeat(count) + self.batched_mask.offset[rows].repeat_interleave(width))

    def _embed(self, input_ids: torch.Tensor, aux_values: torch.Tensor) -> torch.Tensor:
        """Token embeddings, with the scheme's auxiliary vector at placeholder ids.

        Clamped rather than branched on: capture must bind this path, and dummy runs reach it with garbage ids.
        """
        aux_mask = (input_ids >= self.text_vocab_size) & (input_ids < self.text_vocab_size + self.num_aux_tokens)
        token_embeds = self.model.embed_input_ids(input_ids.masked_fill(aux_mask, 0).clamp(0, self.text_vocab_size - 1))
        aux_embeds = self.scheme.embed(input_ids, aux_values.clamp(min=0), aux_mask)
        return torch.where(aux_mask[:, None], aux_embeds.to(token_embeds.dtype), token_embeds)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        """Capture must bind the same persistent buffers and mask that ``prepare_inputs`` refills before each replay."""
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        model_inputs["inputs_embeds"] = self._inputs_embeds[:num_tokens]
        model_inputs["positions"] = self._positions[:num_tokens]
        if self.batched_mask is not None:
            self._attach_mask(self.batched_mask.set_rows([0] * num_reqs, {}))
        return model_inputs

    def prepare_attn(self, input_batch: InputBatch, *args: Any, for_capture: bool = False, **kwargs: Any) -> dict[str, Any]:
        attn_metadata = super().prepare_attn(input_batch, *args, for_capture=for_capture, **kwargs)
        if self.batched_mask is not None:
            long_prefix = for_capture or int(input_batch.num_computed_tokens_np.max(initial=0)) >= FULL_PREFIX_MIN_TOKENS
            self._prepare_round_attention(attn_metadata, for_capture, self.full_prefix and long_prefix)
        return attn_metadata

    def _prepare_round_attention(self, attn_metadata: dict[str, Any], for_capture: bool, full_prefix: bool) -> None:
        """Split the confirmed prefix into full KV blocks outside any graph; a FULL cudagraph replays only the page lists.

        A capture is also handed the batched mask explicitly: the backend builds capture metadata around the
        mask the layers held at startup, and a rebuild inside the capture would bake its inputs into every replay.
        """
        for metadata in {id(metadata): metadata for metadata in attn_metadata.values()}.values():
            setattr(metadata, patches.FULL_PREFIX_FLAG, full_prefix)
            if self.full_prefix and not full_prefix:
                patches.clear_full_prefix(metadata)
            if for_capture:
                metadata.logical_mask_mod = self.batched_mask.view
                metadata.mask_mod = metadata.get_mask_mod()
                metadata.block_mask = metadata._build_block_mask_direct() if metadata.direct_build else metadata.build_block_mask()
            elif full_prefix and metadata.direct_build and metadata.block_mask is not None:
                metadata.block_mask = patches.split_full_prefix(metadata, metadata.block_mask)

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        """A fresh round state per request: an inherited chain would verify another sequence's proposals."""
        super().add_request(req_index, new_req_data)
        if self.k is None:
            return
        state = self._spare_states.pop() if self._spare_states else RoundState(self.k, self.device)
        state.reset()
        state.awaiting_prefill = True
        self.request_states[req_index] = state
        self.request_index_of[new_req_data.req_id] = req_index

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        state = self.request_states.pop(self.request_index_of.pop(req_id, -1), None)
        if state is not None:
            self._spare_states.append(state)

    def _attach_mask(self, view) -> None:
        # One object across every layer: the backend raises if the layers hold more than one mask mod.
        for layer in self.model.model.layers:
            attention = getattr(getattr(layer, "self_attn", None), "attn", None)
            if attention is not None:
                attention.logical_mask_mod = view
