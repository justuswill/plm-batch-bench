"""The PTP speculator, as vLLM's V2 model runner sees it.

PTP is not a draft model: its round is the target forward, so ``propose`` runs no forward. By the time it
runs the sampler has picked each request's next chain; what is left is to hand vLLM each request's drafts,
``[pending chain..., auxiliary placeholders...]``, which is the round's input layout.
"""

from __future__ import annotations

from typing import Any

import torch

from .batched import RequestStep, StepKind, active_plan
from .device_copy import on_device


class PTPSpeculator:
    def __init__(self, vllm_config: Any, device: torch.device) -> None:
        self.num_speculative_tokens: int = vllm_config.speculative_config.num_speculative_tokens
        self.placeholder_token_id = int(vllm_config.model_config.hf_config.text_vocab_size)
        self.device = device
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
        """One row per active request; vLLM drops the drafts of a request still prefilling."""
        drafts = torch.full((input_batch.idx_mapping.shape[0], self.num_speculative_tokens), -1, dtype=torch.long, device=self.device)
        steps = active_plan().steps
        if steps is None:
            return drafts
        chained, fresh = [], []
        for step in steps:
            if step.state is None or step.kind is StepKind.CHUNK:
                continue
            step.state.allocate()
            (chained if step.state.n_pending else fresh).append(step)
        for group in (chained, fresh):
            if group:
                self._write_drafts(drafts, group)
        return drafts

    def _write_drafts(self, drafts: torch.Tensor, group: list[RequestStep]) -> None:
        rows = on_device([step.row for step in group], drafts.device)
        drafts[rows] = self.placeholder_token_id
        n_pending = group[0].state.n_pending
        if n_pending:
            drafts[rows, :n_pending] = torch.stack([step.state.pending for step in group])
