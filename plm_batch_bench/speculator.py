"""The PTP speculator, as vLLM's V2 model runner sees it.

PTP is not a draft model: its round is the target forward, so ``propose`` runs no forward. By the time it
runs the sampler has picked each request's next chain; what is left is to hand vLLM each request's drafts,
``[pending chain..., auxiliary placeholders...]``, which is the round's input layout.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .batched import CHUNK, NOT_PTP, active_plan
from .device_copy import on_device
from .round import RoundStates, k_for_width


class PTPSpeculator:
    def __init__(self, vllm_config: Any, device: torch.device) -> None:
        self.num_speculative_tokens: int = vllm_config.speculative_config.num_speculative_tokens
        self.placeholder_token_id = int(vllm_config.model_config.hf_config.text_vocab_size)
        self.device = device
        chain_length = k_for_width(self.num_speculative_tokens + 1) - 1
        self.placeholder_block = torch.full((vllm_config.scheduler_config.max_num_seqs, self.num_speculative_tokens - chain_length), self.placeholder_token_id,
                                            dtype=torch.long, device=device)
        self.supports_mm_inputs = False
        self.draft_logits: torch.Tensor | None = None
        # The runner prepares communication buffers for this before load_model, so it must already be a Module.
        self.model: torch.nn.Module = torch.nn.Module()

    def load_model(self, target_model: torch.nn.Module) -> None:
        self.model = target_model

    def set_attn(self, *args: Any, **kwargs: Any) -> None:
        pass

    def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
        pass

    def capture(self) -> None:
        pass

    def propose(self, input_batch: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        """One row per active request; vLLM drops the drafts of a request still prefilling.

        A request with a pending chain drafts ``[chain..., placeholders...]``, one starting a chain only placeholders.
        Built for the whole batch from one host array of draft kinds, so it neither loops over requests nor syncs; in the
        steady state, where every request carries a chain, without even that array.
        """
        num_reqs = input_batch.idx_mapping.shape[0]
        plan = active_plan()
        if plan.kinds is None:
            return torch.full((num_reqs, self.num_speculative_tokens), -1, dtype=torch.long, device=self.device)
        store = plan.store
        drafting = (plan.kinds != NOT_PTP) & (plan.kinds != CHUNK)
        slots = input_batch.idx_mapping_np[:num_reqs]
        store.allocate(slots[drafting])
        chained = drafting & (store.n_pending[slots] > 0)
        if chained.all():
            return torch.cat([store.pending[input_batch.idx_mapping], self.placeholder_block[:num_reqs]], dim=1)
        return self._drafts(store, input_batch.idx_mapping, on_device(drafting.astype(np.int64) + chained, self.device))

    def _drafts(self, store: RoundStates, idx_mapping: torch.Tensor, draft_kinds: torch.Tensor) -> torch.Tensor:
        """``draft_kinds`` per batch row: 0 no drafts, 1 placeholders only, 2 the pending chain then placeholders."""
        drafts = torch.where(draft_kinds[:, None] > 0, self.placeholder_token_id, -1).expand(-1, self.num_speculative_tokens).contiguous()
        chain = drafts[:, : store.k - 1]
        torch.where(draft_kinds[:, None] == 2, store.pending[idx_mapping], chain, out=chain)
        return drafts
