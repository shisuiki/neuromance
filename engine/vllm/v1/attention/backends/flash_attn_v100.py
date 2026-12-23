# SPDX-License-Identifier: Apache-2.0
"""NEUROMANCE native Volta (sm_70) Flash-V100 attention backend.

Subclasses `TritonAttentionBackend` to share vLLM 0.35.0's unified KV-cache
layout `(num_blocks, num_kv_heads, block_size, 2 * head_size)`, metadata
builder, and CUDA graph support while routing FP16 and FP8 E4M3 decode,
multi-query verify, and prefill hot paths to native `HMMA.884` `flash_attn_v100`
kernels (`flash_attn_decode_paged`, `flash_attn_grouped_e4m3_fp32_paged`,
`fp8_e4m3_paged_kv_to_fp16`, `flash_attn_func`, `flash_attn_prefill_paged`),
plus C++ software FP8 `reshape_and_cache_flash`.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionLayer, AttentionType
from vllm.v1.attention.backends.flash_v100.kv_layout import split_paged_kv_cache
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
_FP8_BRIDGE_WS: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_LOGGED_SM70_FP8_KV = False
_Q27_ATTNV_MOD: Any = False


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


def _get_q27_attnv():
    global _Q27_ATTNV_MOD
    if _Q27_ATTNV_MOD is not False:
        return _Q27_ATTNV_MOD
    if (os.environ.get("Q27_FUSE", "") or "").strip() in ("", "0", "false", "no", "off"):
        _Q27_ATTNV_MOD = None
        return None
    if (os.environ.get("Q27_ATTNV", "") or "1").strip() == "0":
        _Q27_ATTNV_MOD = None
        return None
    try:
        from q27fuse import attnv

        _Q27_ATTNV_MOD = attnv
        return attnv
    except Exception:
        _Q27_ATTNV_MOD = None
        return None


def _get_fp8_bridge_workspace(
    device: torch.device, num_blocks: int, block_size: int, num_kv_heads: int, head_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reusable per-device FP16 paged workspace for FP8 E4M3 warm/chunked prefill."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, num_kv_heads, head_size)
    needed = num_blocks * block_size
    buf = _FP8_BRIDGE_WS.get(key)
    if buf is not None and buf[0].shape[0] * buf[0].shape[1] >= needed and buf[0].shape[1] == block_size:
        return buf[0][:num_blocks], buf[1][:num_blocks]
    # Allocate with a modest growth headroom to avoid churn during ramp-up.
    alloc_blocks = max(num_blocks, 4)
    k_ws = torch.empty(
        (alloc_blocks, block_size, num_kv_heads, head_size),
        dtype=torch.float16,
        device=device,
    )
    v_ws = torch.empty(
        (alloc_blocks, block_size, num_kv_heads, head_size),
        dtype=torch.float16,
        device=device,
    )
    _FP8_BRIDGE_WS[key] = (k_ws, v_ws)
    return k_ws[:num_blocks], v_ws[:num_blocks]


class FlashAttnV100Impl(TritonAttentionImpl):
    """Native Volta (sm_70) Flash-V100 attention with FP16 & FP8 E4M3 KV support."""

    _allow_sm70_fp8_kv: ClassVar[bool] = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Volta Flash-V100 consumes FP16 queries directly against FP16 or FP8 E4M3 KV;
        # never let Attention.forward quantize query to FP8 E4M3FN on SM70.
        self.supports_quant_query_input = False

    def fused_output_quant_supported(self, quant_key) -> bool:
        return False

    def _is_sm70_fp8_kv(self) -> bool:
        return (
            self.kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2")
            and not self._is_per_token_head_quant
        )

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        global _LOGGED_SM70_FP8_KV
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            return
        if self._is_sm70_fp8_kv() and key.is_cuda:
            if not _LOGGED_SM70_FP8_KV:
                logger.info(
                    "NEUROMANCE SM70 FP8 KV cache C++ reshape_and_cache_flash enabled "
                    "(kv_cache_dtype=%s).",
                    self.kv_cache_dtype,
                )
                _LOGGED_SM70_FP8_KV = True
            key_cache, value_cache = split_paged_kv_cache(kv_cache)
            ops.reshape_and_cache_flash(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )
            return
        super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

    def _forward_fp8_e4m3(
        self,
        fa: Any,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        num_actual_tokens = attn_metadata.num_actual_tokens
        if num_actual_tokens <= 0:
            return output
        num_reqs = attn_metadata.query_start_loc.shape[0] - 1
        key_cache, value_cache = split_paged_kv_cache(kv_cache)
        k_u8 = key_cache.view(torch.uint8)
        v_u8 = value_cache.view(torch.uint8)
        k_scale = float(getattr(layer, "_k_scale_float", 1.0))
        v_scale = float(getattr(layer, "_v_scale_float", 1.0))
        bt = attn_metadata.block_table[:num_reqs]
        seq_lens = attn_metadata.seq_lens[:num_reqs]
        q_act = query[:num_actual_tokens]
        o_act = output[:num_actual_tokens]
        capturing = torch.cuda.is_current_stream_capturing()

        # 1. Pure decode (1 query token per sequence).
        if attn_metadata.max_query_len == 1 and num_actual_tokens == num_reqs:
            if (
                self.head_size == 128
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
                and num_reqs >= 1
            ):
                from vllm.platforms.sm70_muse import sm70_grouped_attn_d128

                if sm70_grouped_attn_d128(
                    q_act,
                    k_u8,
                    v_u8,
                    bt,
                    seq_lens,
                    o_act,
                    q_per_req=1,
                    window_left=self.sliding_window[0],
                    causal=True,
                    softmax_scale=self.scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    max_seq_len_hint=None if capturing else attn_metadata.max_seq_len,
                ):
                    return output
            attnv = _get_q27_attnv()
            if (
                attnv is not None
                and num_reqs >= 2
                and self.sliding_window == (-1, -1)
            ):
                if not capturing:
                    try:
                        attnv.workspace(query.device, self.num_kv_heads)
                    except Exception:
                        pass
                if attnv.run_mq(
                    q_act, k_u8, v_u8, o_act, bt, seq_lens, self.scale, k_scale, v_scale
                ):
                    return output
            _part_hint = (
                256
                if (
                    self.sliding_window != (-1, -1)
                    and 0 < self.sliding_window[0] <= 4096
                    and q_act.shape[0] <= 16
                )
                else None
            )
            fa.flash_attn_decode_paged(
                q=q_act,
                k_cache=k_u8,
                v_cache=v_u8,
                block_table=bt,
                seq_lens=seq_lens,
                softmax_scale=self.scale,
                out=o_act,
                kv_cache_dtype=self.kv_cache_dtype,
                k_scale=k_scale,
                v_scale=v_scale,
                window_size=self.sliding_window,
                max_seq_len_hint=None if capturing else attn_metadata.max_seq_len,
                partition_size_hint=_part_hint,
            )
            return output

        # 2. Uniform small-Q speculative verify / multi-query decode (Q in 2..16).
        #    Let cold single-sequence prefills (max_seq_len == num_actual_tokens,
        #    non-capturing) fall through to path 3 (direct FP16 flash_attn_func).
        _max_small_q = 16
        if hasattr(fa, "flash_attn_grouped_verify_max_query_tokens"):
            try:
                _max_small_q = max(_max_small_q, int(fa.flash_attn_grouped_verify_max_query_tokens()))
            except Exception:
                pass
        _is_cold_single_prefill = (
            not capturing
            and num_reqs == 1
            and attn_metadata.max_seq_len == num_actual_tokens
            and key is not None
            and value is not None
            and key.dtype == torch.float16
            and value.dtype == torch.float16
        )
        if (
            1 < attn_metadata.max_query_len <= _max_small_q
            and num_reqs > 0
            and num_actual_tokens == num_reqs * attn_metadata.max_query_len
            and not _is_cold_single_prefill
        ):
            q_per_req = attn_metadata.max_query_len
            # Per-row causal lengths: seq_lens[r] - (q_per_req - 1 - j).
            offsets = torch.arange(
                -(q_per_req - 1), 1, dtype=torch.int32, device=seq_lens.device
            )
            row_lengths = (seq_lens.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1).clamp_(min=0)
            if (
                self.head_size == 128
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
                and num_reqs >= 1
            ):
                from vllm.platforms.sm70_muse import sm70_grouped_attn_d128

                if sm70_grouped_attn_d128(
                    q_act,
                    k_u8,
                    v_u8,
                    bt,
                    seq_lens,
                    o_act,
                    q_per_req=q_per_req,
                    window_left=self.sliding_window[0],
                    causal=True,
                    softmax_scale=self.scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    max_seq_len_hint=None if capturing else attn_metadata.max_seq_len,
                ):
                    return output
            if (
                self.sliding_window == (-1, -1)
                and self.head_size == 256
                and self.num_heads == 6 * self.num_kv_heads
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            ):
                attnv = _get_q27_attnv()
                if attnv is not None and num_reqs >= 1:
                    if not capturing:
                        try:
                            attnv.workspace(query.device, self.num_kv_heads)
                        except Exception:
                            pass
                    if attnv.run_mq(
                        q_act, k_u8, v_u8, o_act, bt, row_lengths, self.scale, k_scale, v_scale
                    ):
                        return output
                if (
                    ((num_reqs == 1 and 2 <= q_per_req <= 8) or (q_per_req == 8 and num_reqs <= 16))
                    and fa.flash_attn_grouped_e4m3_fp32_available()
                ):
                    fa.flash_attn_grouped_e4m3_fp32_paged(
                        q=q_act,
                        k_cache=k_u8,
                        v_cache=v_u8,
                        block_table=bt,
                        row_lengths=row_lengths,
                        out=o_act,
                        softmax_scale=self.scale,
                        k_scale=k_scale,
                        v_scale=v_scale,
                    )
                    return output
            # General CUDA-graph-safe fallback for any head_size / GQA / sliding_window:
            # treat each (req, q_offset) row as an independent causal decode query.
            bt_rep = bt.repeat_interleave(q_per_req, dim=0)
            _part_hint = (
                256
                if (
                    self.sliding_window != (-1, -1)
                    and 0 < self.sliding_window[0] <= 4096
                    and q_act.shape[0] <= 16
                )
                else None
            )
            fa.flash_attn_decode_paged(
                q=q_act,
                k_cache=k_u8,
                v_cache=v_u8,
                block_table=bt_rep,
                seq_lens=row_lengths,
                softmax_scale=self.scale,
                out=o_act,
                kv_cache_dtype=self.kv_cache_dtype,
                k_scale=k_scale,
                v_scale=v_scale,
                window_size=self.sliding_window,
                max_seq_len_hint=None if capturing else attn_metadata.max_seq_len,
                partition_size_hint=_part_hint,
            )
            return output

        # 3. Single-sequence cold prefill: attend directly over FP16 K/V (zero dequant).
        if (
            num_reqs == 1
            and attn_metadata.max_seq_len == num_actual_tokens
            and key is not None
            and value is not None
            and key.dtype == torch.float16
            and value.dtype == torch.float16
        ):
            if (
                self.head_size == 256
                and self.sliding_window == (-1, -1)
                and num_actual_tokens >= 128
            ):
                from vllm.v1.attention.backends.flash_v100.dense_prefill import (
                    try_sm70_fa2_d256_prefill,
                )

                if (
                    try_sm70_fa2_d256_prefill(
                        q_act,
                        key[:num_actual_tokens],
                        value[:num_actual_tokens],
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.sliding_window,
                        out=o_act,
                    )
                    is not None
                ):
                    return output
            fa.flash_attn_func(
                q=q_act.unsqueeze(0),
                k=key[:num_actual_tokens].unsqueeze(0),
                v=value[:num_actual_tokens].unsqueeze(0),
                softmax_scale=self.scale,
                causal=True,
                window_size=self.sliding_window,
                out=o_act.unsqueeze(0),
            )
            return output

        # 4. General eager prefill / mixed / ragged multi-query on FP8 KV:
        #    per-sequence cold fast-path or E4M3->FP16 paged bridge + HMMA paged prefill.
        qsl_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
        if qsl_cpu is None:
            qsl_cpu = attn_metadata.query_start_loc[: num_reqs + 1].cpu()
        seq_lens_cpu = getattr(attn_metadata, "seq_lens_cpu", None)
        if seq_lens_cpu is None or seq_lens_cpu.numel() < num_reqs:
            seq_lens_cpu = seq_lens.cpu()
        block_size = int(k_u8.shape[1])
        bridge_fn = (
            fa.fp8_e5m2_paged_kv_to_fp16
            if self.kv_cache_dtype == "fp8_e5m2"
            else fa.fp8_e4m3_paged_kv_to_fp16
        )
        for i in range(num_reqs):
            qs = int(qsl_cpu[i].item())
            qe = min(int(qsl_cpu[i + 1].item()), num_actual_tokens)
            ql = qe - qs
            sl = int(seq_lens_cpu[i].item())
            if ql <= 0 or sl <= 0:
                continue
            q_i = q_act[qs:qe]
            o_i = o_act[qs:qe]
            if (
                ql == sl
                and key is not None
                and value is not None
                and key.dtype == torch.float16
                and value.dtype == torch.float16
            ):
                if (
                    self.head_size == 256
                    and self.sliding_window == (-1, -1)
                    and ql >= 128
                ):
                    from vllm.v1.attention.backends.flash_v100.dense_prefill import (
                        try_sm70_fa2_d256_prefill,
                    )

                    if (
                        try_sm70_fa2_d256_prefill(
                            q_i,
                            key[qs:qe],
                            value[qs:qe],
                            softmax_scale=self.scale,
                            causal=True,
                            window_size=self.sliding_window,
                            out=o_i,
                        )
                        is not None
                    ):
                        continue
                fa.flash_attn_func(
                    q=q_i.unsqueeze(0),
                    k=key[qs:qe].unsqueeze(0),
                    v=value[qs:qe].unsqueeze(0),
                    softmax_scale=self.scale,
                    causal=True,
                    window_size=self.sliding_window,
                    out=o_i.unsqueeze(0),
                )
                continue
            if ql == 1:
                if (
                    self.head_size == 128
                    and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
                ):
                    from vllm.platforms.sm70_muse import sm70_grouped_attn_d128

                    if sm70_grouped_attn_d128(
                        q_i,
                        k_u8,
                        v_u8,
                        bt[i : i + 1],
                        seq_lens[i : i + 1],
                        o_i,
                        q_per_req=1,
                        window_left=self.sliding_window[0],
                        causal=True,
                        softmax_scale=self.scale,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        max_seq_len_hint=sl,
                    ):
                        continue
                fa.flash_attn_decode_paged(
                    q=q_i,
                    k_cache=k_u8,
                    v_cache=v_u8,
                    block_table=bt[i : i + 1],
                    seq_lens=seq_lens[i : i + 1],
                    softmax_scale=self.scale,
                    out=o_i,
                    kv_cache_dtype=self.kv_cache_dtype,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    window_size=self.sliding_window,
                    max_seq_len_hint=sl,
                )
                continue
            if (
                2 <= ql <= 16
                and self.head_size == 128
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            ):
                from vllm.platforms.sm70_muse import sm70_grouped_attn_d128

                if sm70_grouped_attn_d128(
                    q_i,
                    k_u8,
                    v_u8,
                    bt[i : i + 1],
                    seq_lens[i : i + 1],
                    o_i,
                    q_per_req=ql,
                    window_left=self.sliding_window[0],
                    causal=True,
                    softmax_scale=self.scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    max_seq_len_hint=sl,
                ):
                    continue
            if (
                2 <= ql <= 8
                and self.sliding_window == (-1, -1)
                and self.head_size == 256
                and self.num_heads == 6 * self.num_kv_heads
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
                and fa.flash_attn_grouped_e4m3_fp32_available()
            ):
                row_lens = torch.arange(
                    sl - ql + 1, sl + 1, dtype=torch.int32, device=seq_lens.device
                )
                fa.flash_attn_grouped_e4m3_fp32_paged(
                    q=q_i,
                    k_cache=k_u8,
                    v_cache=v_u8,
                    block_table=bt[i : i + 1],
                    row_lengths=row_lens,
                    out=o_i,
                    softmax_scale=self.scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                )
                continue
            num_blks = (sl + block_size - 1) // block_size
            k_fp16, v_fp16 = _get_fp8_bridge_workspace(
                query.device, num_blks, block_size, self.num_kv_heads, self.head_size
            )
            bridge_fn(
                k_u8,
                v_u8,
                bt[i : i + 1, :num_blks],
                seq_lens[i : i + 1],
                k_fp16,
                v_fp16,
                k_scale,
                v_scale,
            )
            if (
                self.head_size == 256
                and self.sliding_window == (-1, -1)
                and ql >= 128
            ):
                from vllm.v1.attention.backends.flash_v100.dense_prefill import (
                    try_sm70_fa2_d256_prefill,
                )

                k_lin = k_fp16.view(-1, self.num_kv_heads, self.head_size)[:sl]
                v_lin = v_fp16.view(-1, self.num_kv_heads, self.head_size)[:sl]
                if (
                    try_sm70_fa2_d256_prefill(
                        q_i,
                        k_lin,
                        v_lin,
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.sliding_window,
                        out=o_i,
                    )
                    is not None
                ):
                    continue
            lin_bt = torch.arange(
                num_blks, dtype=torch.int32, device=query.device
            ).unsqueeze(0)
            fa.flash_attn_prefill_paged(
                q=q_i.unsqueeze(0),
                k_cache=k_fp16,
                v_cache=v_fp16,
                block_table=lin_bt,
                seq_lens=seq_lens[i : i + 1],
                softmax_scale=self.scale,
                out=o_i.unsqueeze(0),
                causal=True,
                window_size=self.sliding_window,
            )
        return output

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
        common_ok = (
            fa is not None
            and self.attn_type == AttentionType.DECODER
            and query.is_cuda
            and query.dtype == torch.float16
            and not self._is_per_token_head_quant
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
        )
        if common_ok and self._is_sm70_fp8_kv():
            return self._forward_fp8_e4m3(
                fa=fa,
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
                output=output,
            )

        if (
            common_ok
            and kv_cache.dtype == torch.float16
            and not is_quantized_kv_cache(self.kv_cache_dtype)
        ):
            num_actual_tokens = attn_metadata.num_actual_tokens
            num_reqs = attn_metadata.query_start_loc.shape[0] - 1

            # Zero-copy strided K/V views matching vLLM 0.35.0's unified layout:
            # [num_blocks, num_kv_heads, block_size, 2 * head_size] ->
            # [num_blocks, block_size, num_kv_heads, head_size] with stride(-1) == 1.
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )

            # 1. Pure decode batch (1 query token per sequence): native split-KV paged decode.
            if attn_metadata.max_query_len == 1 and num_actual_tokens == num_reqs:
                capturing = torch.cuda.is_current_stream_capturing()
                _part_hint = (
                    256
                    if (
                        self.sliding_window != (-1, -1)
                        and 0 < self.sliding_window[0] <= 4096
                        and num_actual_tokens <= 16
                    )
                    else None
                )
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
                    partition_size_hint=_part_hint,
                )
                return output

            # 1b. Uniform small-Q speculative verify (Q in 2..16): CUDA-graph-safe
            #     split-KV paged decode per (req, q_offset) row.
            capturing = torch.cuda.is_current_stream_capturing()
            _is_cold_single_fp16_prefill = (
                not capturing
                and num_reqs == 1
                and attn_metadata.max_seq_len == num_actual_tokens
                and key is not None
                and value is not None
                and key.dtype == torch.float16
                and value.dtype == torch.float16
            )
            if (
                1 < attn_metadata.max_query_len <= 16
                and num_reqs > 0
                and num_actual_tokens == num_reqs * attn_metadata.max_query_len
                and not _is_cold_single_fp16_prefill
            ):
                q_per_req = attn_metadata.max_query_len
                seq_lens_req = attn_metadata.seq_lens[:num_reqs]
                offsets = torch.arange(
                    -(q_per_req - 1), 1, dtype=torch.int32, device=seq_lens_req.device
                )
                row_lengths = (
                    (seq_lens_req.unsqueeze(1) + offsets.unsqueeze(0))
                    .reshape(-1)
                    .clamp_(min=0)
                )
                bt_rep = attn_metadata.block_table[:num_reqs].repeat_interleave(
                    q_per_req, dim=0
                )
                fa.flash_attn_decode_paged(
                    q=query[:num_actual_tokens],
                    k_cache=key_cache,
                    v_cache=value_cache,
                    block_table=bt_rep,
                    seq_lens=row_lengths,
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

        # Native SM70 Split-K non-causal paged attention (D=128, FP8 E4M3 or FP16 KV)
        # for DFlash/DFlash2 draft layers: saturates all 80 V100 SMs and supports FP8 draft KV.
        if (
            self.attn_type == AttentionType.DECODER
            and query.is_cuda
            and query.dtype == torch.float16
            and not self._is_per_token_head_quant
            and self.head_size == 128
            and self.alibi_slopes is None
            and self.sinks is None
            and not self.logits_soft_cap
            and output_scale is None
            and output_block_scale is None
            and attn_metadata.mm_prefix_range_tensor is None
            and attn_metadata.rswa_prefix_lens is None
            and isinstance(attn_metadata.causal, bool)
            and not attn_metadata.causal
            and output is not None
            and (
                self.kv_cache_dtype in ("fp8", "fp8_e4m3")
                or (
                    kv_cache.dtype == torch.float16
                    and not is_quantized_kv_cache(self.kv_cache_dtype)
                )
            )
        ):
            from vllm.platforms.sm70_muse import sm70_grouped_attn_d128

            num_actual_tokens = attn_metadata.num_actual_tokens
            if num_actual_tokens <= 0:
                return output
            num_reqs = attn_metadata.query_start_loc.shape[0] - 1
            key_cache, value_cache = split_paged_kv_cache(kv_cache)
            is_fp8_kv = self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            k_c = key_cache.view(torch.uint8) if is_fp8_kv else key_cache
            v_c = value_cache.view(torch.uint8) if is_fp8_kv else value_cache
            k_scale = float(getattr(layer, "_k_scale_float", 1.0)) if is_fp8_kv else 1.0
            v_scale = float(getattr(layer, "_v_scale_float", 1.0)) if is_fp8_kv else 1.0
            bt = attn_metadata.block_table[:num_reqs]
            seq_lens = attn_metadata.seq_lens[:num_reqs]
            q_act = query[:num_actual_tokens]
            o_act = output[:num_actual_tokens]
            capturing = torch.cuda.is_current_stream_capturing()

            if (
                num_reqs > 0
                and 1 <= attn_metadata.max_query_len <= 32
                and num_actual_tokens == num_reqs * attn_metadata.max_query_len
            ):
                if sm70_grouped_attn_d128(
                    q_act,
                    k_c,
                    v_c,
                    bt,
                    seq_lens,
                    o_act,
                    q_per_req=attn_metadata.max_query_len,
                    window_left=self.sliding_window[0],
                    causal=False,
                    softmax_scale=self.scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    max_seq_len_hint=None if capturing else attn_metadata.max_seq_len,
                ):
                    return output
            elif num_reqs > 0 and not capturing:
                qsl_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
                if qsl_cpu is None:
                    qsl_cpu = attn_metadata.query_start_loc[: num_reqs + 1].cpu()
                seq_lens_cpu = getattr(attn_metadata, "seq_lens_cpu", None)
                if seq_lens_cpu is None or seq_lens_cpu.numel() < num_reqs:
                    seq_lens_cpu = seq_lens.cpu()
                all_ok = True
                for i in range(num_reqs):
                    qs = int(qsl_cpu[i].item())
                    qe = min(int(qsl_cpu[i + 1].item()), num_actual_tokens)
                    ql = qe - qs
                    sl = int(seq_lens_cpu[i].item())
                    if ql <= 0 or sl <= 0:
                        continue
                    if not sm70_grouped_attn_d128(
                        q_act[qs:qe],
                        k_c,
                        v_c,
                        bt[i : i + 1],
                        seq_lens[i : i + 1],
                        o_act[qs:qe],
                        q_per_req=ql,
                        window_left=self.sliding_window[0],
                        causal=False,
                        softmax_scale=self.scale,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        max_seq_len_hint=sl,
                    ):
                        all_ok = False
                        break
                if all_ok:
                    return output

        if self._is_sm70_fp8_kv():
            raise RuntimeError(
                "FlashAttnV100Impl cannot fall back to interleaved TritonAttentionImpl "
                "with planar SM70 FP8 KV cache (unsupported attention feature active: "
                f"causal={attn_metadata.causal}, sinks={self.sinks is not None}, "
                f"soft_cap={self.logits_soft_cap}, alibi={self.alibi_slopes is not None})."
            )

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

    @classmethod
    def supported_kv_cache_layouts(cls):
        from vllm.v1.kv_cache_interface import KVCacheLayout

        # split_paged_kv_cache requires block-compact layouts (not LHBNC/BHLNC).
        return (
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
            KVCacheLayout.BLNHC,
            KVCacheLayout.BLHNC,
        )
