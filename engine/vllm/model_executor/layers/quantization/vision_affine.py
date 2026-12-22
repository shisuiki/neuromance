# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native group-32 INT4-affine and INT8-symmetric vision linear layers."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.model_executor.utils import copy_weight_, set_weight_attrs
from vllm.triton_utils import HAS_TRITON, tl, triton

_VISION_DEQUANT_SCRATCH: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def clear_vision_dequant_scratch() -> None:
    """Release transient vision dequant scratch after startup profiling."""
    _VISION_DEQUANT_SCRATCH.clear()


def _get_vision_dequant_scratch(
    device: torch.device,
    numel: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a shared per-(device, dtype) scratch buffer for vision dequant."""
    key = (torch.device(device), dtype)
    buf = _VISION_DEQUANT_SCRATCH.get(key)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=dtype, device=device)
        _VISION_DEQUANT_SCRATCH[key] = buf
    return buf[:numel]


@triton.jit
def _dequant_int4_affine_g32_kernel(
    packed_ptr,
    scale_ptr,
    min_ptr,
    out_ptr,
    n_rows,
    k_cols,
    stride_pn,
    stride_pk,
    stride_sn,
    stride_sk,
    stride_mn,
    stride_mk,
    stride_on,
    stride_ok,
    GROUP_SIZE: tl.constexpr,
    LO_HI: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (n_offs[:, None] < n_rows) & (k_offs[None, :] < k_cols)

    n64 = n_offs.to(tl.int64)
    k64 = k_offs.to(tl.int64)
    byte_offs = k64 // 2
    grp_offs = k64 // GROUP_SIZE

    packed = tl.load(
        packed_ptr + n64[:, None] * stride_pn + byte_offs[None, :] * stride_pk,
        mask=mask,
        other=0,
    ).to(tl.int32)

    is_odd = (k_offs & 1).to(tl.int32)
    if LO_HI:
        shift = is_odd * 4
    else:
        shift = (1 - is_odd) * 4
    q = ((packed >> shift[None, :]) & 0xF).to(tl.float32)

    scale = tl.load(
        scale_ptr + n64[:, None] * stride_sn + grp_offs[None, :] * stride_sk,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    wmin = tl.load(
        min_ptr + n64[:, None] * stride_mn + grp_offs[None, :] * stride_mk,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    val = q * scale + wmin
    tl.store(
        out_ptr + n64[:, None] * stride_on + k64[None, :] * stride_ok,
        val.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _dequant_int8_sym_g32_kernel(
    w_ptr,
    scale_ptr,
    out_ptr,
    n_rows,
    k_cols,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sk,
    stride_on,
    stride_ok,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (n_offs[:, None] < n_rows) & (k_offs[None, :] < k_cols)

    n64 = n_offs.to(tl.int64)
    k64 = k_offs.to(tl.int64)
    grp_offs = k64 // GROUP_SIZE

    w_i8 = tl.load(
        w_ptr + n64[:, None] * stride_wn + k64[None, :] * stride_wk,
        mask=mask,
        other=0,
    ).to(tl.float32)
    scale = tl.load(
        scale_ptr + n64[:, None] * stride_sn + grp_offs[None, :] * stride_sk,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    val = w_i8 * scale
    tl.store(
        out_ptr + n64[:, None] * stride_on + k64[None, :] * stride_ok,
        val.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def dequant_int4_affine_g32(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_min: torch.Tensor,
    out: torch.Tensor | None = None,
    nibble_order: str = "lo_hi",
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize packed uint8 INT4 affine weights `[N, K//2]` into `[N, K]`."""
    if nibble_order not in ("lo_hi", "hi_lo"):
        raise ValueError(
            f"nibble_order must be 'lo_hi' or 'hi_lo', got {nibble_order!r}"
        )
    if weight_packed.ndim != 2 or weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"weight_packed must be 2D uint8, got shape={tuple(weight_packed.shape)} "
            f"dtype={weight_packed.dtype}"
        )
    n_rows, half_k = weight_packed.shape
    k_cols = half_k * 2
    if k_cols % group_size != 0:
        raise ValueError(
            f"Unpacked K={k_cols} must be divisible by group_size={group_size}"
        )
    expected_scale_shape = (n_rows, k_cols // group_size)
    if tuple(weight_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"weight_scale shape {tuple(weight_scale.shape)} != {expected_scale_shape}"
        )
    if tuple(weight_min.shape) != expected_scale_shape:
        raise ValueError(
            f"weight_min shape {tuple(weight_min.shape)} != {expected_scale_shape}"
        )

    if out is None:
        out = torch.empty(
            (n_rows, k_cols),
            dtype=weight_scale.dtype,
            device=weight_packed.device,
        )
    elif tuple(out.shape) != (n_rows, k_cols):
        raise ValueError(f"out shape {tuple(out.shape)} != {(n_rows, k_cols)}")

    if n_rows == 0 or k_cols == 0:
        return out

    if HAS_TRITON and weight_packed.is_cuda:
        block_n = 16
        block_k = 128
        grid = (triton.cdiv(n_rows, block_n), triton.cdiv(k_cols, block_k))
        _dequant_int4_affine_g32_kernel[grid](
            weight_packed,
            weight_scale,
            weight_min,
            out,
            n_rows,
            k_cols,
            weight_packed.stride(0),
            weight_packed.stride(1),
            weight_scale.stride(0),
            weight_scale.stride(1),
            weight_min.stride(0),
            weight_min.stride(1),
            out.stride(0),
            out.stride(1),
            GROUP_SIZE=group_size,
            LO_HI=(nibble_order == "lo_hi"),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

    # Pure-PyTorch CPU / non-Triton fallback.
    lo = (weight_packed & 0x0F).to(torch.float32)
    hi = ((weight_packed >> 4) & 0x0F).to(torch.float32)
    if nibble_order == "lo_hi":
        unpacked = torch.stack((lo, hi), dim=-1).reshape(n_rows, k_cols)
    else:
        unpacked = torch.stack((hi, lo), dim=-1).reshape(n_rows, k_cols)
    scale = weight_scale.to(torch.float32).repeat_interleave(group_size, dim=1)
    wmin = weight_min.to(torch.float32).repeat_interleave(group_size, dim=1)
    out.copy_((unpacked * scale + wmin).to(out.dtype))
    return out


def dequant_int8_sym_g32(
    weight_i8: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor | None = None,
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize signed INT8 symmetric weights `[N, K]` into `[N, K]`."""
    if weight_i8.ndim != 2 or weight_i8.dtype != torch.int8:
        raise ValueError(
            f"weight_i8 must be 2D int8, got shape={tuple(weight_i8.shape)} "
            f"dtype={weight_i8.dtype}"
        )
    n_rows, k_cols = weight_i8.shape
    if k_cols % group_size != 0:
        raise ValueError(f"K={k_cols} must be divisible by group_size={group_size}")
    expected_scale_shape = (n_rows, k_cols // group_size)
    if tuple(weight_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"weight_scale shape {tuple(weight_scale.shape)} != {expected_scale_shape}"
        )

    if out is None:
        out = torch.empty(
            (n_rows, k_cols),
            dtype=weight_scale.dtype,
            device=weight_i8.device,
        )
    elif tuple(out.shape) != (n_rows, k_cols):
        raise ValueError(f"out shape {tuple(out.shape)} != {(n_rows, k_cols)}")

    if n_rows == 0 or k_cols == 0:
        return out

    if HAS_TRITON and weight_i8.is_cuda:
        block_n = 16
        block_k = 128
        grid = (triton.cdiv(n_rows, block_n), triton.cdiv(k_cols, block_k))
        _dequant_int8_sym_g32_kernel[grid](
            weight_i8,
            weight_scale,
            out,
            n_rows,
            k_cols,
            weight_i8.stride(0),
            weight_i8.stride(1),
            weight_scale.stride(0),
            weight_scale.stride(1),
            out.stride(0),
            out.stride(1),
            GROUP_SIZE=group_size,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

    # Pure-PyTorch CPU / non-Triton fallback.
    scale = weight_scale.to(torch.float32).repeat_interleave(group_size, dim=1)
    out.copy_((weight_i8.to(torch.float32) * scale).to(out.dtype))
    return out


class VisionAffineLinear(nn.Module):
    """Memory-resident INT4-affine / INT8-symmetric linear layer for vision towers.

    Dequantizes weights on the fly into a shared per-device FP16 scratch buffer
    so no full-precision duplicate weight memory is held in VRAM.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        quant_scheme: Literal["int4_affine", "int8_symmetric"],
        *,
        bias: bool = True,
        group_size: int = 32,
        tp_dim: int | None = None,
        nibble_order: str = "lo_hi",
        params_dtype: torch.dtype | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()
        if quant_scheme not in ("int4_affine", "int8_symmetric"):
            raise ValueError(f"Unsupported vision quant_scheme: {quant_scheme!r}")
        if tp_dim not in (None, 0, 1):
            raise ValueError(f"tp_dim must be None, 0, or 1, got {tp_dim!r}")
        if group_size <= 0 or (quant_scheme == "int4_affine" and group_size % 2 != 0):
            raise ValueError(f"Invalid group_size={group_size} for {quant_scheme}")

        self.input_size = input_size
        self.output_size = output_size
        self.quant_scheme = quant_scheme
        self.group_size = group_size
        self.tp_dim = tp_dim
        self.nibble_order = nibble_order
        self.reduce_results = reduce_results
        self.prefix = prefix

        if tp_dim is None:
            self.tp_rank = 0
            self.tp_size = 1
        elif tp_rank is not None and tp_size is not None:
            self.tp_rank = tp_rank
            self.tp_size = tp_size
        elif model_parallel_is_initialized():
            self.tp_rank = get_tensor_model_parallel_rank()
            self.tp_size = get_tensor_model_parallel_world_size()
        else:
            self.tp_rank = 0
            self.tp_size = 1

        if tp_dim == 0:
            self.local_out = divide(output_size, self.tp_size)
            self.local_in = input_size
        elif tp_dim == 1:
            self.local_out = output_size
            self.local_in = divide(input_size, self.tp_size)
        else:
            self.local_out = output_size
            self.local_in = input_size

        if self.local_in % group_size != 0:
            raise ValueError(
                f"VisionAffineLinear {prefix}: local_in={self.local_in} must be "
                f"divisible by group_size={group_size}"
            )

        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype
        num_groups = self.local_in // group_size

        if quant_scheme == "int4_affine":
            self.weight_packed = nn.Parameter(
                torch.empty(self.local_out, self.local_in // 2, dtype=torch.uint8),
                requires_grad=False,
            )
            self.weight_scale = nn.Parameter(
                torch.empty(self.local_out, num_groups, dtype=params_dtype),
                requires_grad=False,
            )
            self.weight_min = nn.Parameter(
                torch.empty(self.local_out, num_groups, dtype=params_dtype),
                requires_grad=False,
            )
            set_weight_attrs(self.weight_packed, {"weight_loader": self.weight_loader})
            set_weight_attrs(self.weight_scale, {"weight_loader": self.weight_loader})
            set_weight_attrs(self.weight_min, {"weight_loader": self.weight_loader})
        else:
            self.weight = nn.Parameter(
                torch.empty(self.local_out, self.local_in, dtype=torch.int8),
                requires_grad=False,
            )
            self.weight_scale = nn.Parameter(
                torch.empty(self.local_out, num_groups, dtype=params_dtype),
                requires_grad=False,
            )
            set_weight_attrs(self.weight, {"weight_loader": self.weight_loader})
            set_weight_attrs(self.weight_scale, {"weight_loader": self.weight_loader})

        if bias:
            self.bias = nn.Parameter(
                torch.empty(self.local_out, dtype=params_dtype),
                requires_grad=False,
            )
            set_weight_attrs(self.bias, {"weight_loader": self.bias_loader})
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        if loaded_weight.ndim == 3 and loaded_weight.shape[-1] == 1:
            loaded_weight = loaded_weight.squeeze(-1)
        if self.tp_dim is not None and self.tp_size > 1:
            shard_size = param.shape[self.tp_dim]
            expected_full = shard_size * self.tp_size
            if loaded_weight.shape[self.tp_dim] == expected_full:
                start = self.tp_rank * shard_size
                loaded_weight = loaded_weight.narrow(self.tp_dim, start, shard_size)
        if tuple(param.shape) != tuple(loaded_weight.shape):
            raise ValueError(
                f"VisionAffineLinear {self.prefix}: expected shape "
                f"{tuple(param.shape)}, got {tuple(loaded_weight.shape)}"
            )
        if param.is_floating_point() and loaded_weight.dtype != param.dtype:
            loaded_weight = loaded_weight.to(param.dtype)
        copy_weight_(param.data, loaded_weight)

    def bias_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        if self.tp_dim == 0 and self.tp_size > 1:
            shard_size = param.shape[0]
            if loaded_weight.shape[0] == shard_size * self.tp_size:
                start = self.tp_rank * shard_size
                loaded_weight = loaded_weight.narrow(0, start, shard_size)
        if tuple(param.shape) != tuple(loaded_weight.shape):
            raise ValueError(
                f"VisionAffineLinear {self.prefix} bias: expected shape "
                f"{tuple(param.shape)}, got {tuple(loaded_weight.shape)}"
            )
        if loaded_weight.dtype != param.dtype:
            loaded_weight = loaded_weight.to(param.dtype)
        copy_weight_(param.data, loaded_weight)

    def _dequant_weight(
        self, compute_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        w_dtype = compute_dtype or self.weight_scale.dtype
        scratch = _get_vision_dequant_scratch(
            self.weight_scale.device, self.local_out * self.local_in, w_dtype
        ).view(self.local_out, self.local_in)
        if self.quant_scheme == "int4_affine":
            return dequant_int4_affine_g32(
                self.weight_packed,
                self.weight_scale,
                self.weight_min,
                out=scratch,
                nibble_order=self.nibble_order,
                group_size=self.group_size,
            )
        return dequant_int8_sym_g32(
            self.weight,
            self.weight_scale,
            out=scratch,
            group_size=self.group_size,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        compute_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        weight = self._dequant_weight(compute_dtype=compute_dtype)
        if x.dtype != weight.dtype:
            x = x.to(weight.dtype)
        bias = (
            self.bias.to(weight.dtype)
            if self.bias is not None and self.bias.dtype != weight.dtype
            else self.bias
        )

        if self.tp_dim == 1 and self.tp_size > 1 and self.reduce_results:
            out = F.linear(x, weight, bias=None)
            out = tensor_model_parallel_all_reduce(out)
            if bias is not None:
                out = out + bias
            return out
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.local_in}, out_features={self.local_out}, "
            f"quant_scheme={self.quant_scheme!r}, group_size={self.group_size}, "
            f"tp_dim={self.tp_dim}, tp_size={self.tp_size}, "
            f"bias={self.bias is not None}"
        )


__all__ = [
    "VisionAffineLinear",
    "_get_vision_dequant_scratch",
    "dequant_int4_affine_g32",
    "dequant_int8_sym_g32",
]
