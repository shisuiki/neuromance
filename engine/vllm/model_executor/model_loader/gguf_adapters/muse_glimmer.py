# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Restore llama.cpp Muse-Glimmer GGUF weights to vLLM checkpoint layout."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from typing import Any

import warnings

import numpy as np
import regex as re
import torch

from vllm.logger import init_logger

from . import GGUFAdapter

try:
    import gguf
    from gguf import GGMLQuantizationType as WeightType
except ImportError:  # pragma: no cover - CPU test environments without gguf
    gguf = None  # type: ignore[assignment]
    WeightType = None  # type: ignore[assignment]

logger = init_logger(__name__)

_GLOBALS: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}

_LAYERS: dict[str, str] = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "post_ffn_norm.weight": "post_feedforward_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_gate.weight": "self_attn.output_gate_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}

_DROPPED_QK_NORMS = frozenset({"attn_q_norm.weight", "attn_k_norm.weight"})

_SANDWICH_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".pre_feedforward_layernorm.weight",
    ".post_feedforward_layernorm.weight",
)

_Q8_0_BLOCK_SIZE = 32
_Q8_0_TYPE_SIZE = 34
_QK_NORM_TOL = 1e-2


_FALLBACK_QUANT_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    8: (32, 34),    # Q8_0
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    30: (1, 2),     # BF16
}


def _quant_size(qtype: Any) -> tuple[int, int]:
    if gguf is None:
        return _FALLBACK_QUANT_SIZES[int(qtype)]
    from vllm.transformers_utils.gguf_tensor_reader import quant_size

    return quant_size(int(qtype))


def _is_floating_ggml_type(qtype: Any) -> bool:
    if WeightType is None:
        return int(qtype) in (0, 1, 30)  # F32, F16, BF16
    return qtype in (WeightType.F32, WeightType.F16, WeightType.BF16)


def _torch_dtype_to_ggml_type(dtype: torch.dtype) -> int:
    if WeightType is not None:
        return int(
            {
                torch.float16: WeightType.F16,
                torch.float32: WeightType.F32,
                torch.bfloat16: WeightType.BF16,
            }[dtype]
        )
    return {torch.float32: 0, torch.float16: 1, torch.bfloat16: 30}[dtype]


def _squeeze_leading_ones(arr: np.ndarray, target_ndim: int) -> np.ndarray:
    """Strip leading singleton axes from GGML 4D-padded tensor arrays."""
    while arr.ndim > target_ndim and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _read_float_tensor(tensor: Any, target_ndim: int | None = None) -> torch.Tensor:
    """Decode a GGUF tensor to contiguous float32 CPU storage."""
    data = tensor.data
    if target_ndim is not None:
        data = _squeeze_leading_ones(data, target_ndim)
    qtype = tensor.tensor_type
    is_bf16 = (
        qtype == WeightType.BF16 if WeightType is not None else int(qtype) == 30
    )
    if is_bf16:
        raw = torch.from_numpy(data.view(np.uint16).copy())
        return raw.view(torch.bfloat16).float()
    if _is_floating_ggml_type(qtype):
        return torch.from_numpy(data.copy()).float()
    from vllm.transformers_utils.gguf_tensor_reader import dequantize

    return torch.from_numpy(dequantize(data, qtype)).float()


def _neox_permute_rows(
    weight: torch.Tensor, n_heads: int, head_dim: int, name: str
) -> torch.Tensor:
    """Lossless NEOX row re-permutation along dim=0 reversing llama.cpp's
    GGML-interleaved unpermute without dequantizing packed row blocks."""
    expected_rows = n_heads * head_dim
    if weight.ndim != 2 or weight.shape[0] != expected_rows or head_dim % 2 != 0:
        raise ValueError(
            f"GGUF {name}: expected 2D shape ({expected_rows}, *) with even "
            f"head_dim={head_dim}, got {tuple(weight.shape)}"
        )
    return (
        weight.view(n_heads, head_dim // 2, 2, -1)
        .transpose(1, 2)
        .reshape(expected_rows, -1)
        .contiguous()
    )


def _pack_q8_0_torch(w: torch.Tensor) -> torch.Tensor:
    """Pack a 2D float tensor `(rows, cols)` into GGML Q8_0 uint8 bytes."""
    rows, cols = w.shape
    num_blocks = cols // _Q8_0_BLOCK_SIZE
    xb = w.float().view(rows, num_blocks, _Q8_0_BLOCK_SIZE)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d_f32 = amax / 127.0
    inv_d = torch.where(d_f32 > 0, 1.0 / d_f32, torch.zeros_like(d_f32))
    qs = torch.round(xb * inv_d).clamp(-127.0, 127.0).to(torch.int8)
    d_u8 = d_f32.to(torch.float16).view(torch.uint8).view(rows, num_blocks, 2)
    qs_u8 = qs.view(torch.uint8)
    return torch.cat([d_u8, qs_u8], dim=-1).reshape(
        rows, num_blocks * _Q8_0_TYPE_SIZE
    )


def _requantize_to_q8_0(tensor: Any, rows_per_chunk: int = 2048) -> torch.Tensor:
    """Dequantize a 2D GGUF weight and re-quantize to Q8_0 in bounded row chunks.

    Uses SM70/CUDA `ggml_dequantize` + vectorized Q8_0 packing on the active
    GPU when available (~50 ms/layer instead of ~30 s/layer in pure NumPy),
    falling back to `gguf.quants` on CPU-only environments.
    """
    raw_data = _squeeze_leading_ones(tensor.data, 2)
    rows = int(raw_data.shape[0])
    cols = int(tensor.shape[0])
    if cols % _Q8_0_BLOCK_SIZE != 0:
        raise ValueError(
            f"Cannot requantize {tensor.name} with K={cols} to Q8_0 (block_size=32)"
        )
    out = torch.empty(
        (rows, (cols // _Q8_0_BLOCK_SIZE) * _Q8_0_TYPE_SIZE), dtype=torch.uint8
    )

    use_gpu = torch.cuda.is_available()
    if use_gpu:
        try:
            from vllm.model_executor.layers.quantization.gguf import (
                _ensure_gguf_cuda_ops,
            )

            _ensure_gguf_cuda_ops()
            if not hasattr(torch.ops._C, "ggml_dequantize"):
                use_gpu = False
        except Exception:
            use_gpu = False

    if use_gpu:
        device = torch.device("cuda", torch.cuda.current_device())
        qtype_int = int(tensor.tensor_type)
        with torch.no_grad():
            for start in range(0, rows, rows_per_chunk):
                stop = min(start + rows_per_chunk, rows)
                chunk_np = np.ascontiguousarray(raw_data[start:stop])
                q_gpu = torch.from_numpy(chunk_np).to(device=device)
                w_gpu = torch.ops._C.ggml_dequantize(
                    q_gpu, qtype_int, stop - start, cols, torch.float16
                )
                packed = _pack_q8_0_torch(w_gpu)
                out[start:stop].copy_(packed.cpu())
                del q_gpu, w_gpu, packed
        return out

    if gguf is None or WeightType is None:
        raise RuntimeError("gguf package is required to requantize GGUF tensors")
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        deq = np.ascontiguousarray(
            gguf.quants.dequantize(raw_data[start:stop], tensor.tensor_type),
            dtype=np.float32,
        )
        out[start:stop].copy_(_pack_q8_0_torch(torch.from_numpy(deq)))
    return out


class MuseGlimmerAdapter(GGUFAdapter):
    """Native GGUF adapter for Muse-Glimmer / Muse-Glimmer 1.5 dense checkpoints."""

    architectures = ("muse-glimmer",)
    architecture_label = "Muse-Glimmer"
    language_model_prefix = ""
    packed_embeddings = True
    supports_qweight_type = True
    native_expert_storage = False
    global_names = _GLOBALS
    layer_names = _LAYERS

    def unquantized_modules(self) -> list[str]:
        return ["vision_encoder", "vision_adapter", "vision_projection"]

    @staticmethod
    def is_linear(name: str) -> bool:
        return name.endswith(".weight") and not name.endswith("norm.weight")

    def _validate_dropped_qk_norm(self, raw_name: str, suffix: str, tensor: Any) -> None:
        expected = (
            float(getattr(self.config, "qk_scale_factor", 3.87))
            if suffix == "attn_q_norm.weight"
            else 1.0
        )
        values = _read_float_tensor(tensor, target_ndim=1)
        max_diff = float((values - expected).abs().max().item()) if values.numel() else 0.0
        if max_diff > _QK_NORM_TOL:
            logger.warning(
                "GGUF %s deviates from uniform expected value %.4f "
                "(max_abs_diff=%.6f, min=%.4f, max=%.4f); dropping tensor because "
                "MuseGlimmerAttention uses weightless QK RMSNorm + qk_scale_factor.",
                raw_name,
                expected,
                max_diff,
                float(values.min().item()),
                float(values.max().item()),
            )

    def build_name_map(self, tensors: Mapping[str, Any]) -> dict[str, str]:
        result: dict[str, str] = {}
        num_layers = self.config.num_hidden_layers
        nextn = getattr(self.config, "num_nextn_predict_layers", 0)
        for name in tensors:
            if name in self.global_names:
                result[name] = self.global_names[name]
                continue
            match = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
            if match:
                block, suffix = int(match[1]), match[2]
                if block >= num_layers:
                    if block < num_layers + nextn:
                        continue
                elif suffix in _DROPPED_QK_NORMS:
                    self._validate_dropped_qk_norm(name, suffix, tensors[name])
                    continue
                elif suffix in self.layer_names:
                    result[name] = f"model.layers.{block}.{self.layer_names[suffix]}"
                    continue
            raise ValueError(f"Unmapped {self.architecture_label} GGUF tensor: {name}")
        return result

    def _row_parallel_k_status(
        self, name: str, tensor: Any
    ) -> tuple[bool, bool, int, int]:
        """Return `(needs_q8_requant, needs_dense_fallback, local_k, block_size)`."""
        if not name.endswith((".down_proj.weight", ".o_proj.weight")):
            return False, False, 0, 1
        if _is_floating_ggml_type(tensor.tensor_type):
            return False, False, 0, 1
        block_size, _ = _quant_size(tensor.tensor_type)
        total_k = int(tensor.shape[0])
        local_k, remainder = divmod(total_k, self.tp_size)
        if remainder == 0 and local_k % block_size == 0:
            return False, False, local_k, block_size
        if remainder == 0 and local_k % _Q8_0_BLOCK_SIZE == 0:
            return True, False, local_k, block_size
        return False, True, local_k, block_size

    def needs_q8_requant(self, name: str, tensor: Any) -> bool:
        need_q8, _, local_k, block_size = self._row_parallel_k_status(name, tensor)
        if need_q8:
            self.fallback_reasons[name.removesuffix(".weight")] = (
                f"requantize_to_q8_0_before_tp:local_K={local_k}, "
                f"GGML_block={block_size}"
            )
        return need_q8

    def needs_dense_fallback(self, name: str, tensor: Any) -> bool:
        need_q8, need_dense, local_k, block_size = self._row_parallel_k_status(
            name, tensor
        )
        if need_q8:
            self.fallback_reasons[name.removesuffix(".weight")] = (
                f"requantize_to_q8_0_before_tp:local_K={local_k}, "
                f"GGML_block={block_size}"
            )
            return False
        if need_dense:
            self.fallback_reasons[name.removesuffix(".weight")] = (
                f"dequantize_to_fp16_before_tp:local_K={local_k}, "
                f"GGML_block={block_size}"
            )
            return True
        return False

    def weights(
        self,
        tensors: Mapping[str, Any],
        name_map: Mapping[str, str],
        dtype: torch.dtype,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        # Pass 1: emit all .qweight_type metadata first so RowParallelLinear
        # weight_loader knows block_size before receiving .qweight.
        for raw, name in name_map.items():
            if not self.is_linear(name):
                continue
            tensor = tensors[raw]
            if self.needs_q8_requant(name, tensor):
                qtype_id = (
                    int(WeightType.Q8_0) if WeightType is not None else 8
                )
            elif self.needs_dense_fallback(name, tensor) or _is_floating_ggml_type(
                tensor.tensor_type
            ):
                qtype_id = _torch_dtype_to_ggml_type(dtype)
            else:
                qtype_id = int(tensor.tensor_type)
            yield (
                name.removesuffix(".weight") + ".qweight_type",
                torch.tensor(qtype_id, dtype=torch.uint8),
            )

        # Pass 2: emit weights with architecture-specific transforms.
        head_dim = self.config.head_dim
        num_q_heads = self.config.num_attention_heads
        num_kv_heads = self.config.num_key_value_heads
        requant_count = 0

        for raw, name in name_map.items():
            tensor = tensors[raw]

            # Final RMSNorm: UNSHIFTED, keep torch.float32.
            if name == "model.norm.weight":
                yield name, _read_float_tensor(tensor, target_ndim=1)
                continue

            # Per-layer sandwich GemmaRMSNorms: subtract 1.0 in F32, cast to dtype.
            if name.endswith(_SANDWICH_NORM_SUFFIXES):
                weight_f32 = _read_float_tensor(tensor, target_ndim=1) - 1.0
                converted = weight_f32.to(dtype)
                if torch.any(torch.isfinite(weight_f32) & ~torch.isfinite(converted)):
                    raise ValueError(
                        f"GGUF {raw}: norm values overflow {dtype}; use --dtype float32"
                    )
                yield name, converted
                continue

            # Linear projections & packed token embeddings.
            is_floating = _is_floating_ggml_type(tensor.tensor_type)
            if self.needs_q8_requant(name, tensor):
                weight = _requantize_to_q8_0(tensor)
                requant_count += 1
            elif self.needs_dense_fallback(name, tensor) or is_floating:
                weight_f32 = _read_float_tensor(tensor, target_ndim=2)
                converted = weight_f32.to(dtype)
                if torch.any(torch.isfinite(weight_f32) & ~torch.isfinite(converted)):
                    raise ValueError(
                        f"GGUF {raw}: values overflow {dtype}; use --dtype float32"
                    )
                weight = converted
            else:
                arr = _squeeze_leading_ones(tensor.data, 2)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    weight = torch.from_numpy(arr)

            # Lossless NEOX row re-permutation on Q and K projections.
            if name.endswith(".self_attn.q_proj.weight"):
                weight = _neox_permute_rows(weight, num_q_heads, head_dim, raw)
            elif name.endswith(".self_attn.k_proj.weight"):
                weight = _neox_permute_rows(weight, num_kv_heads, head_dim, raw)

            yield name.removesuffix(".weight") + ".qweight", weight

        if requant_count:
            logger.info(
                "MuseGlimmerAdapter requantized %d RowParallel GGUF tensors to Q8_0 for TP=%d",
                requant_count,
                self.tp_size,
            )
