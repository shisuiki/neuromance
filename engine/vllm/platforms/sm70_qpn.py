# SPDX-License-Identifier: Apache-2.0
"""Volta (`sm_70`) QPN8 (FP8) and QPN2/QPN4 (NVFP4) AOT kernel loader & dispatch.

Provides single-layout weight-only FP8 and NVFP4 linear execution on Volta:
  - Decode (`M <= 64`): native `sm_70` QPN8 / QPN2 GEMV & skinny-GEMM kernels
    (~10x faster than `sm_70` Marlin at `M=1`).
  - Prefill (`M > 64`): vectorized dequantization into a single shared per-device
    FP16 workspace + cuBLAS `HMMA.884` FP32-accumulated GEMM (~67 TFLOPS, zero
    extra resident weight VRAM).
  - Unaligned shapes fall back cleanly to `sm_70` Marlin.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.utils import replace_parameter
from vllm.platforms.volta import find_csrc_root, is_volta_gpu, load_sm70_ext
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_EXT_NAME = "_neuromance_sm70_qpn_C"
_LOAD_LOCK = threading.Lock()
_LOADED = False
_OPS_REGISTERED = False

# Single bounded FP16 dense-prefill scratch buffer per CUDA device, shared across
# all FP8 QPN8 and NVFP4 QPN2/QPN4 linear layers on that device.
_PREFILL_WORKSPACES: dict[int, torch.Tensor] = {}
_RETAINED_WORKSPACES: list[torch.Tensor] = []

# NVFP4 QPN4 FP16 2**14 bias safe ceiling (matches 1Cat v1.6.1).
_NVFP4_GLOBAL_SCALE_MAX = 65504.0 / (448.0 * 16384.0)

# Tuned (split_k, accumulator_chains) table for common Volta NVFP4 shapes.
_QPN2_LAUNCH_TABLE: dict[tuple[int, int], tuple[int, int]] = {
    (1536, 5120): (16, 2),
    (4352, 5120): (16, 2),
    (5120, 8704): (8, 2),
    (5120, 8256): (16, 2),
    (5120, 4128): (16, 2),
    (5120, 4096): (16, 2),
    (5120, 2048): (32, 2),
    (5120, 62080): (8, 1),
    (5120, 3584): (16, 2),
    (4096, 4096): (16, 2),
    (2048, 4096): (16, 2),
    (4096, 1536): (16, 2),
    (4096, 1024): (16, 2),
}


def is_sm70_qpn_enabled() -> bool:
    """True when native Volta QPN8/QPN2/QPN4 linear kernels should be used."""
    flag = os.environ.get("NEUROMANCE_SM70_QPN", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_volta_gpu()


def _csrc_root() -> Path:
    return find_csrc_root()


def _sm70_qpn_sources() -> tuple[list[Path], list[Path], list[Path]]:
    csrc = _csrc_root()
    qpn = csrc / "sm70_qpn"
    sources = [
        qpn / "sm70_qpn_bindings.cpp",
        qpn / "fp8_qpn8_sm70.cu",
        qpn / "nvfp4_qpn2_sm70.cu",
        qpn / "nvfp4_qpn4_sm70.cu",
    ]
    includes = [qpn, csrc]
    watch_headers = [
        qpn / "activation_pack_sm70.cuh",
        qpn / "qpn_pair_sm70.cuh",
        qpn / "nvfp4_qpn2_layout.cuh",
        qpn / "sm70_tp4_mailbox.cuh",
        csrc / "sm70_policy.h",
        csrc / "sm70_policy_fields.inc",
        csrc / "sm70_runtime_state.h",
    ]
    return sources, includes, watch_headers


def _get_prefill_workspace(
    device: torch.device,
    min_elements: int,
    *,
    allow_alloc: bool = True,
) -> torch.Tensor | None:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _PREFILL_WORKSPACES.get(idx)
    if ws is not None and ws.numel() >= min_elements:
        return ws
    if not allow_alloc:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        return None
    if ws is not None:
        del _PREFILL_WORKSPACES[idx]
    ws = torch.empty(min_elements, dtype=torch.float16, device=device)
    _PREFILL_WORKSPACES[idx] = ws
    return ws


def clear_sm70_qpn_workspaces() -> None:
    _PREFILL_WORKSPACES.clear()
    _RETAINED_WORKSPACES.clear()


def qpn2_launch_config(k: int, n: int) -> tuple[int, int] | None:
    """Return `(split_k, accumulator_chains)` for NVFP4 QPN2 `[n, k]`, or None."""
    if k <= 0 or k % 128 != 0 or n <= 0 or n % 32 != 0:
        return None
    groups = k // 16
    cfg = _QPN2_LAUNCH_TABLE.get((k, n))
    if cfg is not None and groups % cfg[0] == 0:
        return cfg
    for split_k in (8, 16, 32):
        if groups % split_k == 0 and (n // 32) * split_k >= 640:
            return split_k, 2 if split_k >= 16 else 1
    for split_k in (16, 8):
        if groups % split_k == 0:
            return split_k, 2 if split_k >= 16 else 1
    return None


def fp8_qpn8_launch_config(k: int, n: int, *, block_quant: bool) -> tuple[int, int, bool] | None:
    """Return `(split_k, accumulator_chains, prefetch_codes)` for FP8 QPN8.

    Always chooses `nacc=2, prefetch_codes=False` with `split_k in (16, 12, 8)`
    so `fp8_qpn8_dispatch_sm70_out` stays on the native SM70 kernels for all
    `M = 1..64` (including during CUDA graph capture without a prefill scratch
    allocation).
    """
    if k <= 0 or n <= 0:
        return None
    if block_quant:
        if k % 128 != 0 or n % 128 != 0:
            return None
        groups = k // 16
        for split_k in (16, 12):
            if groups % split_k == 0:
                return split_k, 2, False
        for split_k in (8,):
            if groups % split_k == 0:
                return split_k, 2, False
        return None
    if k % 16 != 0 or n % 32 != 0:
        return None
    groups = k // 16
    for split_k in (16, 12, 8):
        if groups % split_k == 0:
            return split_k, 2, False
    return None


def _sm70_nvfp4_qpn2_linear_impl(
    out: torch.Tensor,
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    global_scale: float,
    split_k: int,
    accumulator_chains: int,
    gated_silu: bool,
) -> None:
    m = x.shape[0]
    if m == 0:
        return
    qpn_ops = ensure_sm70_qpn_loaded()
    max_rows = int(qpn_ops.nvfp4_qpn2_max_rows_sm70())
    if m <= max_rows:
        if gated_silu:
            qpn_ops.nvfp4_qpn2_gated_sm70_out(
                out, x, codes, scales, global_scale, split_k, accumulator_chains
            )
        else:
            qpn_ops.nvfp4_qpn2_gemm_sm70_out(
                out, x, codes, scales, global_scale, split_k, accumulator_chains
            )
        return
    k = x.shape[1]
    n_pad = out.shape[1] * (2 if gated_silu else 1)
    ws = _get_prefill_workspace(x.device, k * n_pad, allow_alloc=True)
    ws_ptr = ws.data_ptr() if ws is not None else 0
    qpn_ops.nvfp4_qpn4_prefill_sm70_out(
        out,
        ws_ptr,
        x,
        codes.view(k, n_pad // 2),
        scales.view(torch.float8_e4m3fn).view(k // 16, n_pad),
        global_scale,
        False,
        gated_silu,
    )


def _sm70_nvfp4_qpn2_linear_fake(
    out: torch.Tensor,
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    global_scale: float,
    split_k: int,
    accumulator_chains: int,
    gated_silu: bool,
) -> None:
    return None


def _sm70_fp8_qpn8_linear_impl(
    out: torch.Tensor,
    x: torch.Tensor,
    codes: torch.Tensor,
    group_scales: torch.Tensor,
    split_k: int,
    accumulator_chains: int,
    prefetch_codes: bool,
    gated_silu: bool,
) -> None:
    m = x.shape[0]
    if m == 0:
        return
    if group_scales.dtype == torch.float16:
        from vllm.model_executor.kernels.linear.qpn import fp8 as qpn_fp8

        qpn_fp8.dispatch_channel_rows(
            out,
            x,
            codes,
            group_scales,
            split_k,
            accumulator_chains,
            prefetch_codes,
            gated_silu,
        )
        return
    qpn_ops = ensure_sm70_qpn_loaded()
    k = x.shape[1]
    n_pad = codes.shape[1]
    # For M <= 64, fp8_qpn8_dispatch_sm70_out stays on native SM70 decode/batch
    # kernels (given split_k in {8,12,16}, nacc=2, prefetch=False) and never
    # dereferences dense_weight_ptr. For M > 64 (or eager fallback), supply the
    # shared per-device FP16 dequant workspace.
    if m <= 8:
        ws_ptr = 0
    else:
        ws = _get_prefill_workspace(x.device, k * n_pad, allow_alloc=True)
        ws_ptr = ws.data_ptr() if ws is not None else 0
    qpn_ops.fp8_qpn8_dispatch_sm70_out(
        out,
        ws_ptr,
        x,
        codes,
        group_scales,
        split_k,
        accumulator_chains,
        prefetch_codes,
        gated_silu,
    )


def _sm70_fp8_qpn8_linear_fake(
    out: torch.Tensor,
    x: torch.Tensor,
    codes: torch.Tensor,
    group_scales: torch.Tensor,
    split_k: int,
    accumulator_chains: int,
    prefetch_codes: bool,
    gated_silu: bool,
) -> None:
    return None


def _register_custom_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    direct_register_custom_op(
        op_name="sm70_nvfp4_qpn2_linear",
        op_func=_sm70_nvfp4_qpn2_linear_impl,
        mutates_args=["out"],
        fake_impl=_sm70_nvfp4_qpn2_linear_fake,
    )
    direct_register_custom_op(
        op_name="sm70_fp8_qpn8_linear",
        op_func=_sm70_fp8_qpn8_linear_impl,
        mutates_args=["out"],
        fake_impl=_sm70_fp8_qpn8_linear_fake,
    )
    _OPS_REGISTERED = True


def ensure_sm70_qpn_loaded() -> Any:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_qpn_C`."""
    global _LOADED
    if _LOADED and hasattr(torch.ops, _EXT_NAME):
        _register_custom_ops()
        return getattr(torch.ops, _EXT_NAME)

    with _LOAD_LOCK:
        if _LOADED and hasattr(torch.ops, _EXT_NAME):
            _register_custom_ops()
            return getattr(torch.ops, _EXT_NAME)

        sources, includes, watch_headers = _sm70_qpn_sources()
        missing = [str(s) for s in sources if not s.is_file()]
        if missing:
            raise RuntimeError(
                f"Missing vendored SM70 QPN sources: {missing}"
            )

        logger.info_once(
            "Loading NEUROMANCE native sm_70 QPN8/QPN2/QPN4 extension (%s)",
            _EXT_NAME,
        )
        load_sm70_ext(
            name=_EXT_NAME,
            sources=sources,
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_70,code=sm_70",
                "-lineinfo",
                "--use_fast_math",
                "-DVLLM_NVFP4_QPN2_STANDALONE",
                "-DVLLM_QPN4_STANDALONE",
                "-DNEUROMANCE_SM70_QPN_NO_SELF_REGISTER",
            ],
            extra_cflags=[
                "-O3",
                "-DVLLM_NVFP4_QPN2_STANDALONE",
                "-DVLLM_QPN4_STANDALONE",
                "-DNEUROMANCE_SM70_QPN_NO_SELF_REGISTER",
            ],
            extra_include_paths=includes,
            extra_ldflags=["-lcublas"],
            watch_headers=watch_headers,
            is_python_module=False,
        )
        _register_custom_ops()
        _LOADED = True
        return getattr(torch.ops, _EXT_NAME)


def prepare_nvfp4_layer_for_sm70_qpn2(layer: torch.nn.Module) -> bool:
    """Attempt to pack a W4A16 NVFP4 linear layer into SM70 QPN2 layout.

    Returns True if QPN2 was installed on `layer` (and checkpoint weights were
    replaced), or False if the layer should fall back to SM70 Marlin.
    """
    if not is_sm70_qpn_enabled():
        return False
    if not hasattr(layer, "weight_global_scale"):
        return False
    if getattr(layer, "params_dtype", torch.float16) != torch.float16:
        return False
    if not layer.weight.is_cuda:
        return False

    part_size_n = int(layer.output_size_per_partition)
    part_size_k = int(layer.input_size_per_partition)
    if layer.weight.shape != (part_size_n, part_size_k // 2):
        return False
    if layer.weight_scale.shape != (part_size_n, part_size_k // 16):
        return False
    if layer.weight_scale.dtype != torch.float8_e4m3fn:
        return False

    padded_n = (part_size_n + 31) // 32 * 32
    cfg = qpn2_launch_config(part_size_k, padded_n)
    if cfg is None:
        return False

    global_scale = float(layer.weight_global_scale.float().max().item())
    if not (0.0 < global_scale < _NVFP4_GLOBAL_SCALE_MAX):
        logger.warning_once(
            "SM70 NVFP4 QPN2 skipped for global_scale=%.6g (outside FP16 "
            "2**14 bias safe range); falling back to SM70 Marlin.",
            global_scale,
        )
        return False

    qpn_ops = ensure_sm70_qpn_loaded()
    weight = layer.weight.data.contiguous()
    scales = layer.weight_scale.data.contiguous()
    if padded_n != part_size_n:
        w_pad = weight.new_zeros((padded_n, weight.shape[1]))
        s_pad = scales.new_zeros((padded_n, scales.shape[1]))
        w_pad[:part_size_n].copy_(weight)
        s_pad[:part_size_n].copy_(scales)
        weight, scales = w_pad, s_pad

    codes, qpn2_scales = qpn_ops.nvfp4_qpn2_prepare_sm70(weight, scales)
    replace_parameter(layer, "weight", codes)
    replace_parameter(layer, "weight_scale", qpn2_scales)
    layer._sm70_nvfp4_qpn2 = True
    layer._sm70_nvfp4_qpn2_padded_n = padded_n
    layer._sm70_nvfp4_qpn2_global_scale = global_scale
    layer._sm70_nvfp4_qpn2_split_k = int(cfg[0])
    layer._sm70_nvfp4_qpn2_nacc = int(cfg[1])
    logger.info_once(
        "SM70 NVFP4 QPN2/QPN4 native Volta kernels active (single weight "
        "layout: QPN2 decode M<=64, shared-workspace cuBLAS prefill M>64)."
    )
    return True


def apply_nvfp4_sm70_qpn2_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    size_n = int(layer.output_size_per_partition)
    padded_n = int(layer._sm70_nvfp4_qpn2_padded_n)
    out_shape = x.shape[:-1] + (size_n,)
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype != torch.float16:
        x_2d = x_2d.to(torch.float16)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    out = torch.empty((x_2d.shape[0], padded_n), dtype=torch.float16, device=x_2d.device)
    torch.ops.vllm.sm70_nvfp4_qpn2_linear(
        out,
        x_2d,
        layer.weight,
        layer.weight_scale,
        float(layer._sm70_nvfp4_qpn2_global_scale),
        int(layer._sm70_nvfp4_qpn2_split_k),
        int(layer._sm70_nvfp4_qpn2_nacc),
        False,
    )
    if padded_n != size_n:
        out = out[:, :size_n]
    if bias is not None:
        out = out + bias
    return out.reshape(out_shape)


def prepare_fp8_layer_for_sm70_qpn8(
    layer: torch.nn.Module,
    *,
    size_k_first: bool,
    block_quant: bool,
) -> bool:
    """Attempt to pack a W8A16 FP8 linear layer into SM70 QPN8 layout.

    Supports per-tensor, per-channel, and 128x128 block-FP8 weights.
    Returns True if QPN8 was installed on `layer`, or False to fall back to
    SM70 Marlin.
    """
    if not is_sm70_qpn_enabled():
        return False
    orig_dtype = getattr(layer, "orig_dtype", getattr(layer, "params_dtype", torch.float16))
    if orig_dtype != torch.float16:
        return False
    if not layer.weight.is_cuda:
        return False
    if layer.weight.dtype != torch.float8_e4m3fn:
        return False

    part_size_n = int(layer.output_size_per_partition)
    part_size_k = int(layer.input_size_per_partition)

    if block_quant:
        weight_block_size = getattr(layer, "weight_block_size", None)
        if weight_block_size is None or tuple(weight_block_size) != (128, 128):
            return False
        if part_size_n % 128 != 0 or part_size_k % 128 != 0:
            return False
        cfg = fp8_qpn8_launch_config(part_size_k, part_size_n, block_quant=True)
        if cfg is None:
            return False
        scale_name = (
            "weight_scale_inv"
            if getattr(layer, "weight_scale_inv", None) is not None
            else "weight_scale"
        )
        raw_scales = getattr(layer, scale_name)
        qweight = (
            layer.weight.data.t().contiguous()
            if size_k_first
            else layer.weight.data.contiguous()
        )
        if qweight.shape != (part_size_n, part_size_k):
            return False
        scales = raw_scales.data.to(torch.float32)
        if size_k_first:
            scales = scales.t()
        scales = scales.contiguous()
        if scales.shape != (part_size_n // 128, part_size_k // 128):
            return False
        padded_n = part_size_n
    else:
        padded_n = (part_size_n + 31) // 32 * 32
        cfg = fp8_qpn8_launch_config(part_size_k, padded_n, block_quant=False)
        if cfg is None:
            return False
        scale_name = (
            "weight_scale"
            if hasattr(layer, "weight_scale") and layer.weight_scale is not None
            else "weight_scale_inv"
        )
        raw_scales = getattr(layer, scale_name).data.to(torch.float32)
        logical_widths = getattr(layer, "logical_widths", [])
        if raw_scales.numel() == 1:
            ch_scales = raw_scales.reshape(1, 1).expand(part_size_n, 1).contiguous()
        elif logical_widths and raw_scales.numel() == len(logical_widths):
            if sum(logical_widths) != part_size_n:
                return False
            lw = raw_scales.new_tensor(logical_widths, dtype=torch.int64)
            ch_scales = raw_scales.reshape(-1).repeat_interleave(lw).reshape(part_size_n, 1)
        elif raw_scales.numel() == part_size_n:
            ch_scales = raw_scales.reshape(part_size_n, 1).contiguous()
        elif raw_scales.numel() > 1 and part_size_n % raw_scales.numel() == 0:
            ch_scales = (
                raw_scales.reshape(-1)
                .repeat_interleave(part_size_n // raw_scales.numel())
                .reshape(part_size_n, 1)
            )
        else:
            return False

        qweight = (
            layer.weight.data.t().contiguous()
            if size_k_first
            else layer.weight.data.contiguous()
        )
        if qweight.shape != (part_size_n, part_size_k):
            return False
        scales = ch_scales.contiguous()
        if padded_n != part_size_n:
            w_pad = qweight.new_zeros((padded_n, part_size_k))
            s_pad = scales.new_zeros((padded_n, 1))
            w_pad[:part_size_n].copy_(qweight)
            s_pad[:part_size_n].copy_(scales)
            qweight, scales = w_pad, s_pad

    qpn_ops = ensure_sm70_qpn_loaded()
    codes, group_scales = qpn_ops.fp8_qpn8_prepare_sm70(qweight, scales)
    replace_parameter(layer, "weight", codes)
    replace_parameter(layer, scale_name, group_scales)
    layer._sm70_fp8_qpn8 = True
    layer._sm70_fp8_qpn8_scale_name = scale_name
    layer._sm70_fp8_qpn8_padded_n = padded_n
    layer._sm70_fp8_qpn8_split_k = int(cfg[0])
    layer._sm70_fp8_qpn8_nacc = int(cfg[1])
    layer._sm70_fp8_qpn8_prefetch = bool(cfg[2])
    if not block_quant:
        # Expose 1Cat-compatible QPN8 metadata so Volta plugins (q27fuse) can
        # reuse the exact same packed codes and fp16 group scales with 0 extra bytes.
        layer.sm70_fp8_qpn8 = True
        layer.sm70_fp8_turbomind = True
        layer.sm70_fp8_batch_tm = False
        if scale_name != "weight_scale_inv":
            layer.weight_scale_inv = getattr(layer, scale_name)
        layer.sm70_fp8_qpn8_split_k = int(cfg[0])
        layer.sm70_fp8_qpn8_nacc = int(cfg[1])
        layer.sm70_fp8_qpn8_prefetch = bool(cfg[2])
    logger.info_once(
        "SM70 FP8 QPN8 native Volta kernels active (single weight layout: "
        "QPN8 decode M<=64, shared-workspace cuBLAS prefill M>64)."
    )
    return True


def apply_fp8_sm70_qpn8_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    size_n = int(layer.output_size_per_partition)
    padded_n = int(layer._sm70_fp8_qpn8_padded_n)
    out_shape = x.shape[:-1] + (size_n,)
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype != torch.float16:
        x_2d = x_2d.to(torch.float16)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    group_scales = getattr(layer, layer._sm70_fp8_qpn8_scale_name)
    out = torch.empty((x_2d.shape[0], padded_n), dtype=torch.float16, device=x_2d.device)
    torch.ops.vllm.sm70_fp8_qpn8_linear(
        out,
        x_2d,
        layer.weight,
        group_scales,
        int(layer._sm70_fp8_qpn8_split_k),
        int(layer._sm70_fp8_qpn8_nacc),
        bool(layer._sm70_fp8_qpn8_prefetch),
        False,
    )
    if padded_n != size_n:
        out = out[:, :size_n]
    if bias is not None:
        out = out + bias
    return out.reshape(out_shape)
