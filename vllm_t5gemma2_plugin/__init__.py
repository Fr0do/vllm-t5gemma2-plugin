"""vLLM plugin for T5Gemma2 encoder-decoder model."""


def register_t5gemma2_model() -> None:
    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model(
        "T5Gemma2ForConditionalGeneration",
        "vllm_t5gemma2_plugin.t5gemma2:T5Gemma2ForConditionalGeneration",
    )
