"""Basic tests for the T5Gemma2 plugin."""

import pytest


def test_plugin_registration():
    """Test that the model can be registered with vLLM."""
    from vllm_t5gemma2_plugin import register_t5gemma2_model
    register_t5gemma2_model()


def test_model_class_importable():
    """Test that the model class can be imported."""
    from vllm_t5gemma2_plugin.t5gemma2 import T5Gemma2ForConditionalGeneration
    assert T5Gemma2ForConditionalGeneration is not None


@pytest.mark.skipif(
    not pytest.importorskip("torch").cuda.is_available(),
    reason="CUDA not available",
)
def test_model_generation():
    """Test basic generation with the 270m model."""
    from vllm import LLM

    # Register plugin
    from vllm_t5gemma2_plugin import register_t5gemma2_model
    register_t5gemma2_model()

    llm = LLM(
        model="google/t5gemma-2-270m-270m",
        enforce_eager=True,
        max_model_len=512,
        gpu_memory_utilization=0.3,
    )

    outputs = llm.generate(
        [{
            "encoder_prompt": {
                "prompt": "",
                "multi_modal_data": {
                    "text": "Translate English to French: Hello, how are you?",
                },
            },
            "decoder_prompt": "<s>",
        }],
        sampling_params={"max_tokens": 50, "temperature": 0.0},
    )
    assert len(outputs) > 0
    assert len(outputs[0].outputs[0].text) > 0
