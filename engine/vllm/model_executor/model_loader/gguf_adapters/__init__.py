# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Architecture adapters, independent of Transformers model construction."""

from __future__ import annotations

from typing import Any


class GGUFAdapter:
    """Base interface for native GGUF architecture adapters."""

    architectures: tuple[str, ...] = ()
    architecture_label: str = ""
    language_model_prefix: str = ""
    packed_embeddings: bool = False
    supports_qweight_type: bool = True
    native_expert_storage: bool = False

    def __init__(self, config: Any, tp_size: int = 1) -> None:
        self.config = config
        self.tp_size = tp_size
        self.fallback_reasons: dict[str, str] = {}

    def unquantized_modules(self) -> list[str]:
        return []

    def linear_layouts(self, name_map: dict[str, str]) -> dict[str, Any]:
        return {}

    def needs_dense_fallback(self, name: str, tensor: Any) -> bool:
        return False


def get_gguf_adapter(config, tp_size=1):
    text = config.get_text_config()
    if text.model_type in ("muse_glimmer_text", "muse_glimmer"):
        from .muse_glimmer import MuseGlimmerAdapter

        return MuseGlimmerAdapter(text, tp_size=tp_size)
    if text.model_type == "qwen4_exp_text":
        from .qwen4exp import Qwen4ExpAdapter

        adapter = Qwen4ExpAdapter(text, tp_size=tp_size)
        adapter.language_model_prefix = (
            "language_model" if config.model_type == "qwen4_exp" else ""
        )
        return adapter
    if text.model_type == "qwen3_5_moe_text":
        from .qwen35_moe import Qwen35MoeAdapter

        return Qwen35MoeAdapter(text, tp_size=tp_size)
    if text.model_type == "qwen3_5_text":
        from .qwen35 import Qwen35Adapter

        return Qwen35Adapter(text, tp_size=tp_size)
    return None


__all__ = ["GGUFAdapter", "get_gguf_adapter"]
