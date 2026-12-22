# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
)


def with_draft_dtype(vllm_config: VllmConfig, dtype: torch.dtype) -> VllmConfig:
    """A shallow copy of `vllm_config` whose model_config reports `dtype`.

    The draft also reads target facts (layer count, vocab size) from this
    model_config, so only its dtype is swapped."""
    if vllm_config.model_config.dtype == dtype:
        return vllm_config
    model_config = copy.copy(vllm_config.model_config)
    model_config.dtype = dtype
    vllm_config = copy.copy(vllm_config)
    vllm_config.model_config = model_config
    return vllm_config


def resolve_dflash_kv_cache_dtype(
    vllm_config: VllmConfig, use_non_causal: bool
) -> str | None:
    """Resolve draft KV cache dtype, auto-defaulting non-causal SM70 drafts to FP16
    when the target uses FP8 KV (FlashAttnV100 planar FP8 KV is causal-only)."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None and speculative_config.kv_cache_dtype is not None:
        return speculative_config.kv_cache_dtype
    if use_non_causal and vllm_config.cache_config.cache_dtype in (
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ):
        from vllm.platforms.volta import is_volta_gpu

        if is_volta_gpu():
            import os

            from vllm.logger import init_logger
            from vllm.platforms.sm70_muse import is_sm70_muse_enabled

            draft_head_dim = int(
                getattr(
                    speculative_config.draft_model_config.hf_config,
                    "head_dim",
                    0,
                )
                or 0
            )
            if (
                draft_head_dim == 128
                and vllm_config.cache_config.cache_dtype in ("fp8", "fp8_e4m3")
                and is_sm70_muse_enabled()
                and os.environ.get("NEUROMANCE_DFLASH_FP8_KV", "1") != "0"
            ):
                init_logger(__name__).info_once(
                    "Enabling native SM70 Split-K non-causal FP8 KV cache for DFlash/DFlash2 "
                    "(head_dim=128, kv_cache_dtype=%s).",
                    vllm_config.cache_config.cache_dtype,
                )
                return None

            init_logger(__name__).info_once(
                "Auto-defaulting non-causal DFlash/DFlash2 draft KV cache dtype "
                "to 'auto' (FP16) on Volta SM70 while target uses %s KV.",
                vllm_config.cache_config.cache_dtype,
            )
            return "auto"
    return None


def load_dflash_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    use_non_causal = dflash_has_any_non_causal(draft_model_config.hf_config)
    draft_kv_dtype = resolve_dflash_kv_cache_dtype(vllm_config, use_non_causal)
    # Select an attention backend that supports the drafter's attention: mixing
    # a non-causal layer onto a causal-only backend would fail.
    draft_vllm_config = replace(
        vllm_config,
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=use_non_causal,
            backend=speculative_config.attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=draft_kv_dtype,
            )
            if draft_kv_dtype is not None
            else vllm_config.cache_config
        ),
        load_config=get_draft_load_config(vllm_config),
    )
    draft_vllm_config = speculative_config.apply_draft_eplb_overrides(draft_vllm_config)
    # Build the draft's weights and KV cache in its own dtype (see
    # DFlashSpeculatorConfig.resolve_draft_dtype); a no-op when it matches the
    # target's.
    draft_vllm_config = with_draft_dtype(draft_vllm_config, draft_model_config.dtype)
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    # MuseGlimmerForCausalLM marks its inner MuseGlimmerModel as the language
    # model, so get_language_model() already returns the inner module and has
    # no .model of its own.
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head
        # The shared head keeps the target's head dtype when the draft runs in
        # its own dtype; DFlashSpeculator.to_head_dtype casts its input.
        for module in dflash_model.modules():
            if isinstance(module, LogitsProcessor):
                module.head_dtype = vllm_config.model_config.head_dtype

    # Pre-initialize SM70 H=6656 1-bit Hadamard draftscreen against the final
    # (possibly shared) lm_head BEFORE warmup / CUDA graph capture.
    if hasattr(dflash_model, "_maybe_get_sm70_draftscreen"):
        dflash_model._maybe_get_sm70_draftscreen()

    return dflash_model
