from transformers.models.llama.configuration_llama import LlamaConfig


class PTPConfig(LlamaConfig):
    model_type = "ptp"
