"""Per-step inputs for PTP rounds: auxiliary embeddings, logical positions and the round mask.

vLLM has no channel for a per-position side input, so each row's round layout is staged here and the auxiliary
substitution is done at the top of the model's forward (``round_inputs.RoundInputs``), where FULL cudagraphs
capture it. Every step is planned (``batched.step_kinds``), whether it carries one request or many.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState

from . import patches, split_attention
from .acceptance import AcceptanceOverride, draw_seed
from .batched import ROUND, active_plan, step_kinds
from .mask import BatchedRoundMask
from .round import AUX_STREAM_LENGTH, RoundStates, k_for_width
from .round_inputs import RoundInputs
from .round_inputs_kernels import EmbeddingTables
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
        self.round_states: RoundStates | None = None
        self.round_inputs: RoundInputs | None = None
        self.request_index_of: dict[str, int] = {}
        self.batched_mask: BatchedRoundMask | None = None
        self.full_prefix = False
        self.split_attention = False

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        """Runs once after model load; ``None`` (no speculative config) leaves plain autoregression."""
        speculative = getattr(self.vllm_config, "speculative_config", None)
        if speculative is None or speculative.method != "custom_class":
            return None
        width = int(speculative.num_speculative_tokens) + 1
        self.k = k_for_width(width)
        self.round_states = RoundStates(self.k, self.max_num_reqs, self.device)
        active_plan().store = self.round_states
        self.round_inputs = RoundInputs(self.round_states, self._embed, self.aux_stream, int(self.scheme.masked_value), self.max_num_reqs,
                                        self._inputs_embeds, self._positions, self._embedding_tables())
        self.model.round_inputs = self.round_inputs
        self.batched_mask = BatchedRoundMask(self.max_num_reqs, width, self.device, offset=self.round_inputs.row_offset[: self.max_num_reqs])
        self.round_inputs.row_is_round = self.batched_mask.is_round
        patches.stage_runner_copies_in_pinned_ring()
        self._install_attention()
        self._attach_mask(self.batched_mask.view)
        max_rounds = min(self.max_num_reqs, self.max_num_tokens // width)
        round_sampler = RoundSampler(sampler, self.model, active_plan(), AcceptanceOverride(self.k, self.device), self.aux_stream, max_rounds)
        return PrefillSampler(sampler, round_sampler), round_sampler

    def _embedding_tables(self) -> EmbeddingTables | None:
        """The tables ``_embed`` reads, for the fused round inputs; ``None`` for a scheme whose embedding is not a table lookup."""
        if not hasattr(self.scheme, "embedding_vocabulary"):
            return None
        token_weight = self.model.model.embed_tokens.weight.detach()
        to_tokens = dict(device=token_weight.device, dtype=token_weight.dtype)
        return EmbeddingTables(token_weight.contiguous(), self.scheme.embedding_vocabulary.detach().to(**to_tokens).contiguous(),
                               self.scheme.mask_auxiliary.detach().to(**to_tokens).contiguous(), self.text_vocab_size, self.num_aux_tokens)

    def _install_attention(self) -> None:
        """Before cudagraph capture, which bakes the attention path into every FULL graph it records."""
        self.split_attention = split_attention.enabled() and self.dtype in (torch.float16, torch.bfloat16)
        if self.split_attention:
            split_attention.install()
            split_attention.bind_round_tables(split_attention.RoundTables(self.batched_mask.is_round, self.batched_mask.depth, self.batched_mask.own_start))
            if split_attention.checking():
                patches.pass_request_index_to_mask_mod()
            return
        patches.pass_request_index_to_mask_mod()
        self.full_prefix = os.environ.get("PTP_FULL_PREFIX", "1") != "0"
        if self.full_prefix:
            patches.mark_full_prefix_blocks()

    def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, Any]:
        """Rounds are laid out inside the model's forward (``PTPForCausalLM.forward``), from what is staged here."""
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self.round_inputs is not None:
            self._prepare_rounds(input_batch, req_states)
            return model_inputs
        padded = input_batch.num_tokens_after_padding
        self._prepare_plain_tokens(input_batch, input_batch.num_tokens, padded)
        # Both buffers are the ones bound at capture, so every replay reads what is written here.
        model_inputs["inputs_embeds"] = self._inputs_embeds[:padded]
        model_inputs["positions"] = self._positions[:padded]
        return model_inputs

    def _plan(self, input_batch: InputBatch) -> np.ndarray | None:
        """``[num_reqs]`` codes into ``batched.KINDS``, or ``None`` when no request of the step has a round state."""
        plan = active_plan()
        plan.set(input_batch, None)
        if not self.round_states.in_use.any():
            return None
        kinds = step_kinds(input_batch, self.round_states)
        if not kinds.any():
            return None
        plan.set(input_batch, kinds)
        return kinds

    def _prepare_plain_tokens(self, input_batch: InputBatch, num_tokens: int, padded: int) -> None:
        self._inputs_embeds[:num_tokens].copy_(self._embed(input_batch.input_ids[:num_tokens], torch.zeros(num_tokens, dtype=torch.long, device=self.device)))
        self._positions[:padded].copy_(input_batch.positions[:padded])

    def _prepare_rounds(self, input_batch: InputBatch, req_states: RequestState) -> None:
        """Each row's round layout, for the forward's embedding and for the round mask, for every request at once.

        Offsets come from the device's token counts, which already carry the previous round's rollback even when
        the host's counts are still optimistic (async scheduling).
        """
        kinds = self._plan(input_batch)
        num_reqs = input_batch.num_reqs
        layout_ids = np.zeros(num_reqs, dtype=np.int64)
        if kinds is not None:
            slots = input_batch.idx_mapping_np[:num_reqs]
            layout_ids = np.where(kinds == ROUND, self.round_states.allocated_n_hyp[slots], 0)
        self.round_inputs.stage(input_batch, layout_ids, req_states.num_computed_tokens.gpu)
        self.batched_mask.set_rows(layout_ids, self.round_inputs.layouts)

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
        if self.round_inputs is None:
            model_inputs["inputs_embeds"] = self._inputs_embeds[:num_tokens]
            model_inputs["positions"] = self._positions[:num_tokens]
        if self.batched_mask is not None:
            self.batched_mask.offset[:num_reqs].zero_()
            self.batched_mask.set_rows(np.zeros(num_reqs, dtype=np.int64), self.round_inputs.layouts)
        return model_inputs

    def prepare_attn(self, input_batch: InputBatch, *args: Any, for_capture: bool = False, **kwargs: Any) -> dict[str, Any]:
        attn_metadata = super().prepare_attn(input_batch, *args, for_capture=for_capture, **kwargs)
        if self.split_attention:
            self._prepare_split_attention(attn_metadata, for_capture or args[0] == CUDAGraphMode.FULL)
        elif self.batched_mask is not None:
            long_prefix = for_capture or int(input_batch.num_computed_tokens_np.max(initial=0)) >= FULL_PREFIX_MIN_TOKENS
            self._prepare_round_attention(attn_metadata, for_capture, self.full_prefix and long_prefix)
        return attn_metadata

    def _prepare_split_attention(self, attn_metadata: dict[str, Any], under_graph: bool) -> None:
        if under_graph:
            for metadata in {id(metadata): metadata for metadata in attn_metadata.values()}.values():
                split_attention.prepare_for_graph(metadata)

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
        """A fresh round state per request: an inherited chain would verify another sequence's proposals.

        vLLM re-adds a preempted request as a new one whose prefill holds its outputs so far.
        """
        super().add_request(req_index, new_req_data)
        if self.round_states is None:
            return
        num_output_tokens = len(new_req_data.prefill_token_ids) - len(new_req_data.prompt_token_ids)
        self.round_states.activate(req_index, draw_seed(new_req_data.prompt_token_ids), num_output_tokens)
        self.request_index_of[new_req_data.req_id] = req_index

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        req_index = self.request_index_of.pop(req_id, None)
        if req_index is not None:
            self.round_states.release(req_index)

    def _attach_mask(self, view) -> None:
        # One object across every layer: the backend raises if the layers hold more than one mask mod.
        for layer in self.model.model.layers:
            attention = getattr(getattr(layer, "self_attn", None), "attn", None)
            if attention is not None:
                attention.logical_mask_mod = view
