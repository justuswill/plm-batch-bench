"""A PTP model under vLLM: Llama plus the checkpoint's auxiliary scheme. Weights are random (``load_format="dummy"``)."""

import torch
from vllm.model_executor.models.llama import LlamaForCausalLM

from .auxiliary_ptp import build_auxiliary_scheme
from .state import PTPModelState


class PTPForCausalLM(LlamaForCausalLM):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.auxiliary_scheme = build_auxiliary_scheme(vllm_config.model_config.hf_config, dtype=vllm_config.model_config.dtype)
        self._hidden_states: torch.Tensor | None = None

    @staticmethod
    def get_model_state_cls() -> type[PTPModelState]:
        return PTPModelState

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Stash the hidden states: the verify decode needs them, and a sampler is handed logits only."""
        self._hidden_states = hidden_states
        return super().compute_logits(hidden_states)

    def take_hidden_states(self) -> torch.Tensor:
        hidden_states, self._hidden_states = self._hidden_states, None
        assert hidden_states is not None, "compute_logits must run before the sampler"
        return hidden_states
