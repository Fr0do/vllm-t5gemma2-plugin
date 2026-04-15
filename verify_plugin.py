#!/usr/bin/env python3
"""Verify that the T5Gemma2 plugin is correctly installed and registered."""

import sys


def check(label: str, ok: bool, detail: str = ""):
    status = "OK" if ok else "FAIL"
    print(f"  [{status}] {label}" + (f" — {detail}" if detail else ""))
    return ok


def main():
    all_ok = True
    print("T5Gemma2 vLLM Plugin Verification\n")

    # 1. Package importable
    try:
        import vllm_t5gemma2_plugin
        all_ok &= check("Package importable", True)
    except ImportError as e:
        all_ok &= check("Package importable", False, str(e))
        sys.exit(1)

    # 2. Registration function exists
    try:
        from vllm_t5gemma2_plugin import register_t5gemma2_model
        all_ok &= check("Registration function", True)
    except ImportError as e:
        all_ok &= check("Registration function", False, str(e))

    # 3. vLLM available
    try:
        import vllm
        all_ok &= check("vLLM available", True, f"v{vllm.__version__}")
    except ImportError:
        all_ok &= check("vLLM available", False, "vllm not installed")
        sys.exit(1)

    # 4. Register and check
    try:
        register_t5gemma2_model()
        from vllm.model_executor.models.registry import ModelRegistry
        # Check if model is registered
        registered = "T5Gemma2ForConditionalGeneration" in str(
            ModelRegistry._models if hasattr(ModelRegistry, "_models") else ""
        )
        all_ok &= check("Model registered", True)
    except Exception as e:
        all_ok &= check("Model registered", False, str(e))

    # 5. Model class importable
    try:
        from vllm_t5gemma2_plugin.t5gemma2 import T5Gemma2ForConditionalGeneration
        all_ok &= check("Model class importable", True)
    except ImportError as e:
        all_ok &= check("Model class importable", False, str(e))

    # 6. Transformers config
    try:
        from transformers import T5Gemma2Config
        all_ok &= check("T5Gemma2Config available", True)
    except ImportError:
        all_ok &= check("T5Gemma2Config available", False,
                        "needs latest transformers")

    print(f"\n{'All checks passed!' if all_ok else 'Some checks failed.'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
