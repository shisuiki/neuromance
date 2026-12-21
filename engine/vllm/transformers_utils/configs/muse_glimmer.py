# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fallback configuration classes for Muse-Glimmer / Muse-Glimmer 1.5 models."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from transformers import AutoConfig, PreTrainedConfig


def _build_layer_types(
    num_hidden_layers: int,
    sliding_window_pattern: int | list[Any] | tuple[Any, ...] | None,
) -> list[str]:
    """Derive per-layer attention types from an integer stride or bool mask."""
    if sliding_window_pattern is None:
        sliding_window_pattern = 4
    if isinstance(sliding_window_pattern, (list, tuple)):
        if len(sliding_window_pattern) < num_hidden_layers:
            raise ValueError(
                "MuseGlimmer sliding_window_pattern length "
                f"({len(sliding_window_pattern)}) is smaller than "
                f"num_hidden_layers ({num_hidden_layers})"
            )
        layer_types: list[str] = []
        for entry in sliding_window_pattern[:num_hidden_layers]:
            if isinstance(entry, str):
                layer_types.append(entry)
            else:
                layer_types.append(
                    "sliding_attention" if bool(entry) else "full_attention"
                )
        return layer_types
    if (
        isinstance(sliding_window_pattern, bool)
        or not isinstance(sliding_window_pattern, int)
        or sliding_window_pattern <= 0
    ):
        raise ValueError(
            f"MuseGlimmer sliding_window_pattern must be a positive integer or "
            f"sequence, got {sliding_window_pattern!r}"
        )
    return [
        "full_attention"
        if (idx + 1) % sliding_window_pattern == 0
        else "sliding_attention"
        for idx in range(num_hidden_layers)
    ]


class MuseGlimmerTextConfig(PreTrainedConfig):
    """Fallback text decoder configuration for Muse-Glimmer 1.x checkpoints."""

    model_type = "muse_glimmer_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 202048,
        hidden_size: int = 6656,
        intermediate_size: int = 19968,
        num_hidden_layers: int = 52,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 4,
        head_dim: int = 256,
        max_position_embeddings: int = 131072,
        rms_norm_eps: float = 1e-5,
        post_norm_eps: float = 1e-8,
        qk_scale_factor: float = 3.87,
        output_multiplier: float = 0.1961161345243454,
        final_logit_softcapping: float | None = 20.0,
        sliding_window: int | None = 2048,
        sliding_window_pattern: int | list[Any] | tuple[Any, ...] | None = 4,
        layer_types: list[str] | None = None,
        layer_rope_theta: list[float] | None = None,
        rope_theta: float = 500000.0,
        rope_parameters: dict[str, Any] | None = None,
        hidden_activation: str | None = None,
        hidden_act: str | None = None,
        attention_bias: bool = False,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> None:
        if hidden_activation is None and hidden_act is None:
            hidden_activation = "silu"
            hidden_act = "silu"
        elif hidden_activation is None:
            hidden_activation = hidden_act
        elif hidden_act is None:
            hidden_act = hidden_activation

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.post_norm_eps = post_norm_eps
        self.qk_scale_factor = qk_scale_factor
        self.output_multiplier = output_multiplier
        self.final_logit_softcapping = final_logit_softcapping
        self.sliding_window = sliding_window
        self.sliding_window_pattern = sliding_window_pattern
        self.hidden_activation = hidden_activation
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.use_cache = use_cache

        if rope_parameters is None:
            rope_parameters = {
                "rope_type": "default",
                "rope_theta": float(rope_theta),
            }
        else:
            rope_parameters = deepcopy(rope_parameters)
            rope_parameters.setdefault("rope_type", "default")
            if "rope_theta" in rope_parameters:
                rope_theta = float(rope_parameters["rope_theta"])
            else:
                rope_parameters["rope_theta"] = float(rope_theta)
        self.rope_theta = float(rope_theta)
        self.rope_parameters = rope_parameters

        if layer_types is None:
            self.layer_types = _build_layer_types(
                num_hidden_layers, sliding_window_pattern
            )
        else:
            self.layer_types = list(layer_types)

        if layer_rope_theta is None:
            self.layer_rope_theta = [
                self.rope_theta if lt == "sliding_attention" else 0.0
                for lt in self.layer_types
            ]
        else:
            self.layer_rope_theta = [float(t) for t in layer_rope_theta]

        if not getattr(self, "architectures", None):
            self.architectures = ["MuseGlimmerForCausalLM"]


class MuseGlimmerVisionConfig(PreTrainedConfig):
    """Fallback vision encoder configuration for Muse-Glimmer 1.5 checkpoints."""

    model_type = "muse_glimmer_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size: int = 1536,
        intermediate_size: int = 6144,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 16,
        patch_size: int = 16,
        patch_temporal: int = 2,
        merge_size: int = 2,
        pos_emb_height: int = 32,
        pos_emb_width: int = 32,
        layer_types: list[str] | None = None,
        hidden_act: str = "gelu",
        use_ij_pos_encoding: bool = True,
        video_compression_ratio: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.patch_size = patch_size
        self.patch_temporal = patch_temporal
        self.merge_size = merge_size
        self.pos_emb_height = pos_emb_height
        self.pos_emb_width = pos_emb_width
        self.layer_types = (
            list(layer_types)
            if layer_types is not None
            else ["full_attention"] * num_hidden_layers
        )
        self.hidden_act = hidden_act
        self.use_ij_pos_encoding = use_ij_pos_encoding
        self.video_compression_ratio = video_compression_ratio


class MuseGlimmerConfig(PreTrainedConfig):
    """Fallback multimodal configuration for Muse-Glimmer 1.5 checkpoints."""

    model_type = "muse_glimmer"
    sub_configs = {
        "text_config": MuseGlimmerTextConfig,
        "vision_config": MuseGlimmerVisionConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | MuseGlimmerTextConfig | None = None,
        vision_config: dict[str, Any] | MuseGlimmerVisionConfig | None = None,
        image_token_id: int = 200092,
        video_token_id: int = 200091,
        out_hidden_size: int = 6144,
        projector_hidden_size: int = 4096,
        use_ij_pos_encoding: bool = True,
        video_compression_ratio: int = 4,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        if isinstance(text_config, dict):
            self.text_config = MuseGlimmerTextConfig(**deepcopy(text_config))
        elif isinstance(text_config, PreTrainedConfig):
            self.text_config = text_config
        else:
            self.text_config = MuseGlimmerTextConfig()

        if isinstance(vision_config, dict):
            vc = deepcopy(vision_config)
            vc.setdefault("use_ij_pos_encoding", use_ij_pos_encoding)
            vc.setdefault("video_compression_ratio", video_compression_ratio)
            self.vision_config = MuseGlimmerVisionConfig(**vc)
        elif isinstance(vision_config, PreTrainedConfig):
            self.vision_config = vision_config
        else:
            self.vision_config = MuseGlimmerVisionConfig(
                use_ij_pos_encoding=use_ij_pos_encoding,
                video_compression_ratio=video_compression_ratio,
            )

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.out_hidden_size = out_hidden_size
        self.projector_hidden_size = projector_hidden_size
        self.use_ij_pos_encoding = getattr(
            self.vision_config, "use_ij_pos_encoding", use_ij_pos_encoding
        )
        self.video_compression_ratio = getattr(
            self.vision_config, "video_compression_ratio", video_compression_ratio
        )
        if not getattr(self, "architectures", None):
            self.architectures = ["MuseGlimmerForCausalLM"]


def register_muse_glimmer_configs() -> None:
    """Register fallback Muse-Glimmer configs with AutoConfig when absent."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    for model_type, config_cls in (
        ("muse_glimmer", MuseGlimmerConfig),
        ("muse_glimmer_text", MuseGlimmerTextConfig),
        ("muse_glimmer_vision", MuseGlimmerVisionConfig),
    ):
        if (
            model_type not in CONFIG_MAPPING
            and model_type not in CONFIG_MAPPING._extra_content
        ):
            AutoConfig.register(model_type, config_cls, exist_ok=True)


__all__ = [
    "MuseGlimmerConfig",
    "MuseGlimmerTextConfig",
    "MuseGlimmerVisionConfig",
    "register_muse_glimmer_configs",
]
