# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read model configuration from GGUF, without Transformers' GGUF parser.

Metadata names follow ggml-org/llama.cpp's GGUF specification and converters.
This module constructs configuration objects only; tensor conversion belongs
to the model loader's architecture adapters.
"""

from pathlib import Path
from typing import Any

from transformers import AutoConfig, PretrainedConfig

from vllm.transformers_utils.gguf_fast_fields import FastFieldsReader

# GGUF architecture, HF configuration type, vLLM model implementation.
_ARCHITECTURES = {
    "llama": ("llama", "LlamaForCausalLM"),
    "qwen2": ("qwen2", "Qwen2ForCausalLM"),
    "qwen3": ("qwen3", "Qwen3ForCausalLM"),
    "qwen35": ("qwen3_5_text", "Qwen3_5ForCausalLM"),
    "qwen35moe": ("qwen3_5_moe_text", "Qwen3_5MoeForCausalLM"),
    "qwen4exp": ("qwen4_exp_text", "Qwen4ExpForCausalLM"),
    "muse-glimmer": ("muse_glimmer_text", "MuseGlimmerForCausalLM"),
}


def _muse_glimmer_config(metadata: dict[str, Any]) -> dict[str, Any]:
    """Build a MuseGlimmerTextConfig dict from GGUF header metadata."""
    arch = "muse-glimmer"

    def required(key: str):
        full_key = f"{arch}.{key}"
        if full_key not in metadata:
            raise ValueError(f"Missing required GGUF metadata: {full_key}")
        return metadata[full_key]

    def positive(key: str) -> int:
        value = required(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"GGUF {arch}.{key} must be a positive integer")
        return value

    def optional(key: str, default=None):
        return metadata.get(f"{arch}.{key}", default)

    hidden = positive("embedding_length")
    heads = positive("attention.head_count")
    head_dim = optional("attention.key_length")
    if head_dim is None:
        head_dim, remainder = divmod(hidden, heads)
        if remainder:
            raise ValueError("GGUF embedding_length is not divisible by head_count")
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
        raise ValueError("GGUF attention.key_length must be a positive integer")

    nextn = optional("nextn_predict_layers", 0)
    layers = positive("block_count") - nextn
    if layers <= 0:
        raise ValueError("GGUF contains no backbone layers (MTP-only checkpoint)")

    tokens = metadata.get("tokenizer.ggml.tokens")
    vocab_size = optional("vocab_size", len(tokens) if tokens is not None else None)
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("GGUF requires vocab_size or tokenizer.ggml.tokens")

    rope: dict[str, Any] = {
        "rope_type": "default",
        "rope_theta": float(optional("rope.freq_base", 500000.0)),
    }
    scaling = optional("rope.scaling.type", "none")
    if scaling not in ("none", "linear", "yarn"):
        raise ValueError(
            f"GGUF RoPE scaling {scaling!r} needs an explicit --hf-config-path"
        )
    if scaling != "none":
        rope.update(rope_type=scaling, factor=required("rope.scaling.factor"))
        if (original := optional("rope.scaling.original_context_length")) is not None:
            rope["original_max_position_embeddings"] = original
    rotary_dim = optional("rope.dimension_count", head_dim)
    rope["partial_rotary_factor"] = rotary_dim / head_dim

    sliding_window = optional(
        "attention.sliding_window", optional("sliding_window", 2048)
    )
    pattern = optional(
        "attention.sliding_window_pattern", optional("sliding_window_pattern", 4)
    )
    if isinstance(pattern, (list, tuple)):
        if len(pattern) not in (layers, layers + nextn):
            raise ValueError(
                "GGUF sliding_window_pattern length does not match block_count"
            )
        layer_types = [
            entry
            if isinstance(entry, str)
            else ("sliding_attention" if bool(entry) else "full_attention")
            for entry in pattern[:layers]
        ]
    elif isinstance(pattern, int) and not isinstance(pattern, bool) and pattern > 0:
        layer_types = [
            "full_attention" if (i + 1) % pattern == 0 else "sliding_attention"
            for i in range(layers)
        ]
    else:
        raise ValueError(f"Invalid Muse-Glimmer sliding_window_pattern: {pattern!r}")

    rope_theta = float(rope["rope_theta"])
    layer_rope_theta = [
        rope_theta if lt == "sliding_attention" else 0.0 for lt in layer_types
    ]

    output_multiplier = float(
        optional(
            "logit_scale",
            optional("output_multiplier", 0.1961161345243454),
        )
    )
    softcap_raw = optional(
        "final_logit_softcapping", optional("final_logit_softcap", 20.0)
    )
    final_logit_softcapping = (
        float(softcap_raw)
        if softcap_raw is not None and float(softcap_raw) > 0.0
        else None
    )

    config: dict[str, Any] = {
        "model_type": "muse_glimmer_text",
        "architectures": ["MuseGlimmerForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": positive("feed_forward_length"),
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": optional("attention.head_count_kv", heads),
        "head_dim": head_dim,
        "max_position_embeddings": positive("context_length"),
        "vocab_size": vocab_size,
        "rms_norm_eps": float(required("attention.layer_norm_rms_epsilon")),
        "post_norm_eps": float(
            optional("attention.post_norm_eps", optional("post_norm_eps", 1e-8))
        ),
        "qk_scale_factor": float(
            optional("attention.qk_scale_factor", optional("qk_scale_factor", 3.87))
        ),
        "output_multiplier": output_multiplier,
        "final_logit_softcapping": final_logit_softcapping,
        "sliding_window": sliding_window,
        "layer_types": layer_types,
        "layer_rope_theta": layer_rope_theta,
        "rope_theta": rope_theta,
        "rope_parameters": rope,
        "partial_rotary_factor": rotary_dim / head_dim,
        "hidden_activation": "silu",
        "hidden_act": "silu",
        "torch_dtype": "float16",
        "tie_word_embeddings": False,
        "gguf_architecture": arch,
        "num_nextn_predict_layers": nextn,
    }
    for key in ("bos", "eos", "padding"):
        token_id = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if token_id is not None:
            config[f"{'pad' if key == 'padding' else key}_token_id"] = token_id
    return config


_CUSTOM_CONFIG_BUILDERS = {
    "muse-glimmer": _muse_glimmer_config,
}


def _register_fallback_configs() -> None:
    try:
        from vllm.transformers_utils.configs.muse_glimmer import (
            register_muse_glimmer_configs,
        )
    except ImportError:
        return

    register_muse_glimmer_configs()


_register_fallback_configs()


class _MetadataReader(FastFieldsReader):
    def _build_tensors(self, _offset, _fields):
        # The config/tokenizer stage must work even when a checkpoint contains
        # a newer GGML type unknown to the installed gguf package. Tensor
        # payload validation belongs to the architecture/kernel loading stage.
        pass


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Read the header and tensor directory; never materialize weight data."""
    reader = _MetadataReader(path)
    return {
        name: field.contents()
        for name, field in reader.fields.items()
        if not name.startswith("GGUF.")
    }


def gguf_config_dict(metadata: dict[str, Any]) -> dict[str, Any]:
    arch = metadata.get("general.architecture")
    if arch not in _ARCHITECTURES:
        raise ValueError(
            f"No native GGUF config adapter for architecture {arch!r}. "
            "Provide --hf-config-path with an explicit model config."
        )
    if arch in _CUSTOM_CONFIG_BUILDERS:
        return _CUSTOM_CONFIG_BUILDERS[arch](metadata)
    model_type, implementation = _ARCHITECTURES[arch]

    def required(key: str):
        full_key = f"{arch}.{key}"
        if full_key not in metadata:
            raise ValueError(f"Missing required GGUF metadata: {full_key}")
        return metadata[full_key]

    def positive(key: str) -> int:
        value = required(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"GGUF {arch}.{key} must be a positive integer")
        return value

    def optional(key: str, default=None):
        return metadata.get(f"{arch}.{key}", default)

    hidden = positive("embedding_length")
    heads = positive("attention.head_count")
    head_dim = optional("attention.key_length")
    if head_dim is None:
        head_dim, remainder = divmod(hidden, heads)
        if remainder:
            raise ValueError("GGUF embedding_length is not divisible by head_count")
    if not isinstance(head_dim, int) or head_dim <= 0:
        raise ValueError("GGUF attention.key_length must be a positive integer")
    nextn = optional("nextn_predict_layers", 0)
    layers = positive("block_count") - nextn
    if layers <= 0:
        raise ValueError("GGUF contains no backbone layers (MTP-only checkpoint)")
    tokens = metadata.get("tokenizer.ggml.tokens")
    vocab_size = optional("vocab_size", len(tokens) if tokens is not None else None)
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("GGUF requires vocab_size or tokenizer.ggml.tokens")
    config: dict[str, Any] = {
        "model_type": model_type,
        "architectures": [implementation],
        "hidden_size": hidden,
        "intermediate_size": (
            positive("expert_feed_forward_length")
            if arch in ("qwen35moe", "qwen4exp")
            else positive("feed_forward_length")
        ),
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": optional("attention.head_count_kv", heads),
        "head_dim": head_dim,
        "max_position_embeddings": positive("context_length"),
        "vocab_size": vocab_size,
        "rms_norm_eps": required("attention.layer_norm_rms_epsilon"),
        "hidden_act": "silu",
        "torch_dtype": "float16",
        "tie_word_embeddings": False,
        "gguf_architecture": arch,
        "num_nextn_predict_layers": nextn,
    }
    for key in ("bos", "eos", "padding"):
        token_id = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if token_id is not None:
            config[f"{'pad' if key == 'padding' else key}_token_id"] = token_id

    rope: dict[str, Any] = {
        "rope_type": "default",
        "rope_theta": optional("rope.freq_base", 10000.0),
    }
    scaling = optional("rope.scaling.type", "none")
    if scaling not in ("none", "linear", "yarn"):
        raise ValueError(
            f"GGUF RoPE scaling {scaling!r} needs an explicit --hf-config-path"
        )
    if scaling != "none":
        rope.update(rope_type=scaling, factor=required("rope.scaling.factor"))
        if (original := optional("rope.scaling.original_context_length")) is not None:
            rope["original_max_position_embeddings"] = original
    rotary_dim = optional("rope.dimension_count", head_dim)
    rope["partial_rotary_factor"] = rotary_dim / head_dim
    config["partial_rotary_factor"] = rotary_dim / head_dim
    config["rope_parameters"] = rope

    if arch.startswith("qwen35") or arch == "qwen4exp":
        for key, target in {
            "ssm.conv_kernel": "linear_conv_kernel_dim",
            "ssm.state_size": "linear_key_head_dim",
            "ssm.group_count": "linear_num_key_heads",
            "ssm.time_step_rank": "linear_num_value_heads",
        }.items():
            config[target] = positive(key)
        inner = positive("ssm.inner_size")
        value_dim, remainder = divmod(inner, config["linear_num_value_heads"])
        if remainder:
            raise ValueError("GGUF ssm.inner_size is not divisible by time_step_rank")
        config["linear_value_head_dim"] = value_dim
        recurrent = optional("attention.recurrent_layers")
        if recurrent is None:
            interval = optional("full_attention_interval", 4)
            if not isinstance(interval, int) or interval <= 0:
                raise ValueError("GGUF full_attention_interval must be positive")
            recurrent = [(i + 1) % interval != 0 for i in range(layers)]
        if len(recurrent) not in (layers, layers + nextn):
            raise ValueError("GGUF recurrent_layers length does not match block_count")
        full_attn_label = "indexed_attention" if arch == "qwen4exp" else "full_attention"
        config["layer_types"] = [
            "linear_attention" if r else full_attn_label for r in recurrent[:layers]
        ]
        sections = required("rope.dimension_sections")
        if len(sections) != 4 or sections[-1] != 0:
            raise ValueError("Qwen3.5 GGUF requires three MRoPE sections and zero tail")
        rope.update(mrope_section=sections[:3], mrope_interleaved=True)

    if arch in ("qwen35moe", "qwen4exp"):
        config.update(
            num_experts=positive("expert_count"),
            num_experts_per_tok=positive("expert_used_count"),
            moe_intermediate_size=positive("expert_feed_forward_length"),
            shared_expert_intermediate_size=positive(
                "expert_shared_feed_forward_length"
            ),
            norm_topk_prob=optional("expert_weights_norm", True),
            decoder_sparse_step=1,
        )

    if arch == "qwen4exp":
        config.update(
            hc_count=positive("hyper_connection.count"),
            hc_lowrank=positive("hyper_connection.low_rank"),
            indexer_n_heads=positive("attention.indexer.head_count"),
            indexer_kv_heads=1,
            indexer_head_dim=positive("attention.indexer.key_length"),
            indexer_budget=positive("attention.indexer.top_k"),
        )
        ratios = required("attention.compress_ratios")
        if len(ratios) != layers + nextn:
            raise ValueError("GGUF compress_ratios length does not match block_count")
        active_ratios = {
            int(ratios[i])
            for i, layer_type in enumerate(config["layer_types"])
            if layer_type in ("full_attention", "indexed_attention")
        }
        if len(active_ratios) != 1 or min(active_ratios) <= 0:
            raise ValueError("GGUF QSA requires one positive full-attention ratio")
        config["indexer_compress_ratio"] = active_ratios.pop()
        ple_layers = optional("ple.layers", [])
        if any(not 0 <= i < layers for i in ple_layers):
            raise ValueError("GGUF PLE layer index is outside backbone")
        config["ple_layer_ids"] = [i + 1 for i in ple_layers]
        if ple_layers:
            if len(ple_layers) != 1:
                raise ValueError("GGUF qwen4exp currently requires one PLE table")
            ngram_size = positive("ple.ngram_size")
            heads_per_ngram = positive("ple.heads_per_ngram")
            ngram_heads = (ngram_size - 1) * heads_per_ngram
            constants = {
                "layer_multipliers": required("ple.layer_multipliers"),
                "ngram_heads_offsets": required("ple.head_offsets"),
                "ngram_heads_vocab_sizes": required("ple.head_vocab_sizes"),
            }
            expected_lengths = {
                "layer_multipliers": ngram_size,
                "ngram_heads_offsets": ngram_heads,
                "ngram_heads_vocab_sizes": ngram_heads,
            }
            for key, values in constants.items():
                if len(values) != expected_lengths[key] or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value < 1 << 63
                    for value in values
                ):
                    raise ValueError(f"Invalid GGUF PLE integer constants: {key}")
            offset = 0
            for start, size in zip(
                constants["ngram_heads_offsets"], constants["ngram_heads_vocab_sizes"]
            ):
                if start != offset or size <= 0:
                    raise ValueError(
                        "GGUF PLE offsets must cover contiguous head tables"
                    )
                offset += size
            config.update(
                ngram_size=ngram_size,
                heads_per_ngram=heads_per_ngram,
                ple_conv_kernel_size=positive("ple.conv_kernel"),
                ple_embed_dim=positive("embedding_length_per_layer_input") * ngram_heads,
                gguf_ple_constants=constants,
                gguf_ple_eos_token_id=required("ple.eos_token_id"),
                split_ngram_parts=1,
            )
    return config


def gguf_config_from_metadata(metadata: dict[str, Any]) -> PretrainedConfig:
    config_dict = gguf_config_dict(metadata)
    model_type = config_dict.pop("model_type")
    if model_type == "qwen3_5_text":
        from transformers import Qwen3_5TextConfig

        return Qwen3_5TextConfig(**config_dict)
    if model_type == "qwen3_5_moe_text":
        from transformers import Qwen3_5MoeTextConfig

        return Qwen3_5MoeTextConfig(**config_dict)
    if model_type == "qwen4_exp_text":
        from transformers import Qwen4ExpTextConfig

        return Qwen4ExpTextConfig(**config_dict)
    if model_type == "muse_glimmer_text":
        try:
            from transformers import MuseGlimmerTextConfig
        except ImportError:
            from vllm.transformers_utils.configs.muse_glimmer import (
                MuseGlimmerTextConfig,
            )

        return MuseGlimmerTextConfig(**config_dict)
    return AutoConfig.for_model(model_type, **config_dict)


def load_gguf_config(path: str | Path) -> PretrainedConfig:
    return gguf_config_from_metadata(read_gguf_metadata(path))
