"""A PTP model under vLLM: Llama plus the checkpoint's auxiliary scheme. Weights are random (``load_format="dummy"``), or a PTP export's."""

from collections.abc import Iterable
from typing import Any

import torch
from vllm.model_executor.models.llama import LlamaForCausalLM

from . import nano_batch
from .auxiliary_ptp import build_auxiliary_scheme
from .fused_swiglu import fuse_swiglu
from .pdl import enable_inductor_pdl
from .rope_kv import fuse_rope_and_kv_write
from .round_inputs import RoundInputs
from .state import PTPModelState

AUXILIARY_PREFIX = "auxiliary_scheme."


class PTPBackboneForCausalLM(LlamaForCausalLM):
    """A PTP export run as the plain Llama it is under autoregression: its auxiliary tensors, which only rounds read, are dropped at load."""

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights((name, weight) for name, weight in weights if not name.startswith(AUXILIARY_PREFIX))


class PTPForCausalLM(LlamaForCausalLM):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        fuse_rope_and_kv_write(self.model, vllm_config.model_config.dtype)
        fuse_swiglu(self.model)
        enable_inductor_pdl(vllm_config.compilation_config)
        self.auxiliary_scheme = build_auxiliary_scheme(vllm_config.model_config.hf_config, dtype=vllm_config.model_config.dtype)
        self._hidden_states: torch.Tensor | None = None
        # Set by the model state once rounds exist; until then the forward is plain Llama on the given inputs.
        self.round_inputs: RoundInputs | None = None

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor, intermediate_tensors: Any = None, inputs_embeds: torch.Tensor | None = None) -> Any:
        """Lays out the step's rounds first, inside the forward, so that a FULL cudagraph replays the layout too."""
        if self.round_inputs is not None:
            inputs_embeds, positions = self.round_inputs.fill(input_ids, positions)
            halves = nano_batch.nano_batches(self.model, inputs_embeds.shape[0])
            if halves is not None:
                return nano_batch.forward(self.model, positions, inputs_embeds, halves)
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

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
