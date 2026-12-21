# SPDX-License-Identifier: Apache-2.0
"""NEUROMANCE native Volta (sm_70) Flash-V100 attention backend.

Subclasses `TritonAttentionBackend` to share vLLM 0.35.0's unified KV-cache
layout `(num_blocks, num_kv_heads, block_size, 2 * head_size)`, metadata
builder, and CUDA graph support while routing FP16 decode and prefill hot
paths to native `HMMA.884` `flash_attn_v100` kernels (`flash_attn_decode_paged`,
`flash_attn_func`, `flash_attn_prefill_paged`).
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

import torch

from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionLayer, AttentionType
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

logger = init_logger(__name__)

_SUPPORTED_HEAD_SIZES = (64, 128, 256)
_FLASH_V100_MOD: Any = None
_FLASH_V100_FAILED = False


def _get_flash_v100():
    global _FLASH_V100_MOD, _FLASH_V100_FAILED
    if _FLASH_V100_MOD is not None:
        return _FLASH_V100_MOD
    if _FLASH_V100_FAILED:
        return None
    if (os.environ.get("NEUROMANCE_DISABLE_FLASH_V100") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        _FLASH_V100_FAILED = True
        return None
    try:
        import flash_attn_v100

        _FLASH_V100_MOD = flash_attn_v100
        return _FLASH_V100_MOD
    except Exception:
        logger.exception(
            "Failed to load native sm_70 flash_attn_v100 extension; "
            "falling back to TritonAttentionImpl."
        )
        _FLASH_V100_FAILED = True
        return None


class FlashAttnV100Impl(TritonAttentionImpl):
    """Native Volta (sm_70) Flash-V100 attention with Triton fallback."""

    _allow_sm70_fp8_kv: ClassVar[bool] = True

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return output.fill_(0)

        fa = _get_flash_v100()
        if (
            fa is not None
            and self.attn_type == AttentionType.DECODER
            and query.is_cuda
            and query.dtype == torch.float16
            and kv_cache.dtype == torch.float16
            and not self._is_per_token_head_quant
            and not is_quantized_kv_cache(self.kv_cache_dtype)
            and self.head_size in _SUPPORTED_HEAD_SIZES
            and self.alibi_slopes is None
            and self.sinks is None
            and not self.logits_soft_cap
            and output_scale is None
            and output_block_scale is None
            and attn_metadata.mm_prefix_range_tensor is None
            and attn_metadata.rswa_prefix_lens is None
            and isinstance(attn_metadata.causal, bool)
            and attn_metadata.causal
            and output is not None
        ):
            num_actual_tokens = attn_metadata.num_actual_tokens
            num_reqs = attn_metadata.query_start_loc.shape[0] - 1

            # Zero-copy strided K/V views matching vLLM 0.35.0's unified layout:
            # [num_blocks, num_kv_heads, block_size, 2 * hs] ->
            # [num_blocks, block_size, num_kv_heads, hs] with stride(-1) == 1.
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )

            # 1. Pure decode batch (1 query token per sequence): native split-KV paged decode.
            if attn_metadata.max_query_len == 1 and num_actual_tokens == num_reqs:
                capturing = torch.cuda.is_current_stream_capturing()
                fa.flash_attn_decode_paged(
                    q=query[:num_actual_tokens],
                    k_cache=key_cache,
                    v_cache=value_cache,
                    block_table=attn_metadata.block_table[:num_reqs],
                    seq_lens=attn_metadata.seq_lens[:num_reqs],
                    softmax_scale=self.scale,
                    out=output[:num_actual_tokens],
                    window_size=self.sliding_window,
                    max_seq_len_hint=None if capturing else attn_metadata.max_seq_len,
                )
                return output

            # 2. Single-sequence prefill (contiguous cold prefill or paged prefix/chunked prefill).
            if num_reqs == 1 and num_actual_tokens > 1:
                q_4d = query[:num_actual_tokens].unsqueeze(0)
                o_4d = output[:num_actual_tokens].unsqueeze(0)
                if (
                    attn_metadata.max_seq_len == num_actual_tokens
                    and key is not None
                    and value is not None
                    and key.dtype == torch.float16
                    and value.dtype == torch.float16
                ):
                    fa.flash_attn_func(
                        q=q_4d,
                        k=key[:num_actual_tokens].unsqueeze(0),
                        v=value[:num_actual_tokens].unsqueeze(0),
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.sliding_window,
                        out=o_4d,
                    )
                    return output
                fa.flash_attn_prefill_paged(
                    q=q_4d,
                    k_cache=key_cache,
                    v_cache=value_cache,
                    block_table=attn_metadata.block_table[:1],
                    seq_lens=attn_metadata.seq_lens[:1],
                    softmax_scale=self.scale,
                    out=o_4d,
                    causal=True,
                    window_size=self.sliding_window,
                )
                return output

        return super().forward(
            layer=layer,
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            output=output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )


class FlashAttnV100Backend(TritonAttentionBackend):
    """Native Volta (sm_70) Flash-V100 attention backend."""

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN_V100"

    @staticmethod
    def get_impl_cls() -> type[FlashAttnV100Impl]:
        return FlashAttnV100Impl

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128, 256, 512]
