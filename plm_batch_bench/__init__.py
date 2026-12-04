"""vLLM plugin: a PTP model whose round acceptance is drawn from a tokens/call distribution.

Nothing may import torch or vLLM at module scope: vLLM loads plugins in every process it spawns,
and initialising CUDA before the fork breaks the workers.
"""


def register() -> None:
    from transformers import AutoConfig
    from vllm import ModelRegistry

    from . import parity_weights, patches
    from .config import PTPConfig

    AutoConfig.register("ptp", PTPConfig, exist_ok=True)
    for architecture in ("PTPForCausalLM", "PTPBackboneForCausalLM"):
        if architecture not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(architecture, f"plm_batch_bench.model:{architecture}")
    patches.install()
    parity_weights.install()
