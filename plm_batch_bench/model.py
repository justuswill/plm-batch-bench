"""A PTP model under vLLM: Llama, plus one embedding per auxiliary value for the hypothesis rows.

The real checkpoints build that embedding from a logit-Voronoi scheme; its lookup costs the same as a
table, so a table stands in for it. Weights are random (``load_format="dummy"``).
"""

import torch
from vllm.model_executor.models.llama import LlamaForCausalLM

from .state import PTPModelState


class PTPForCausalLM(LlamaForCausalLM):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        num_aux_values = int(config.auxiliary_scheme["auxiliary_vocab_size"]) + 1
        self.auxiliary_embedding = torch.nn.Embedding(num_aux_values, config.hidden_size)

    @staticmethod
    def get_model_state_cls() -> type[PTPModelState]:
        return PTPModelState
