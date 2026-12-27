"""Ada Lovelace (SM89, RTX 4090-48G) disaggregated prefill engine plugin for Qwen4-35B-A3B GGUF.

Zero edits to vLLM site-packages. Activates automatically on SM >= 8.0 GPUs (RTX 4090-48G
prefill node) when serving `AD-Q6_K-Repair` / `UD-Q6_K_XL` / `Q8_0` GGUFs on `neuromance_cu13`
(`vLLM 0.35.0`), replacing slow SM70 GGML / CUBLAS_COMPUTE_32F paths with native SM89 kernels:

  1. **vLLM 0.35.0 GGUF MoE Weight Loader Fix**: adds `is_gguf_weight_type` & `is_gguf_weight`
     support to `RoutedExperts.weight_loader` cleanly from plugin space.
  2. **Native SM89 GGUF Dequant / W8A8 Converter (`csrc/q4s_sm89_gguf.cu`)**:
     - Registers SM89 `ggml_dequantize` / `ggml_dequantize_out` (never tries to build `sm70_gguf`).
     - Single-pass load-time conversion of `Q8_0` & `Q6_K` dense + MoE weights into per-row
       `W8A8 INT8` (`cos=0.99990-0.99994` vs exact GGUF, `33.6 GiB` total VRAM on 4090-48G)
       or `W8A8 FP8`, freeing raw GGUF storage immediately per layer.
     - Keeps `embed_tokens`, `lm_head` (`M=1`), and tiny layers (`N < 256` or `K < 256`) in
       exact `FP16`/`Q8_0` for lossless accuracy.
  3. **SM89 Compute Fastpaths (`Q4S_SM89_MODE=int8|fp8|fp16|fp16_acc32`, default `int8`)**:
     - Dense projections: `ops.scaled_int8_quant` + `ops.cutlass_scaled_mm` with `M<=2048`
       tiling for wide projections (`N > 8192`) to stay at `235-292 TOPS` (`1.6-2.0x` over
       `torch.mm`'s `150 TF`), or `CUBLAS_COMPUTE_16F` (`254 TF`) in `fp16` mode.
     - MoE routed experts (`E=256, I=512, K=2048`): tuned SM89 Triton `W8A8 INT8` (`fused_experts`,
       `BLOCK_SIZE_M=128, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128, num_warps=4, num_stages=3`).
  4. **Bit-Exact FP16 QSA -> V100 `q4sfuse` NVFP4 + Host-UVA `int8/int8` Packer**:
     Exposes `pack_qsa_block_to_v100(...)` for chunk-pipelined `/dev/shm` KV handoff to `PP2-D`.

Environment variables:
  - `Q4S_SM89_PREFILL=1|0` (default auto-enabled on SM >= 8.0)
  - `Q4S_SM89_MODE=int8|fp8|fp16|fp16_acc32` (default `int8`)
  - `Q4S_SM89_MOE_MODE=same|int8|fp8|fp16` (default `same`, follows `Q4S_SM89_MODE`)
  - `Q4S_SM89_DENSE_MIN_DIM=256` (keep tiny layers < min_dim in exact FP16)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

import torch
from torch.nn.parameter import Parameter, UninitializedParameter

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.sm89_prefill")
except Exception:
    log = logging.getLogger("q4sfuse.sm89_prefill")

_INSTALLED = False
_EXT: Any = None
_LOGGED_DENSE = False
_LOGGED_MOE = False
_DENSE_COUNTS = {"int8": 0, "fp8": 0, "fp16_tiny": 0, "skipped_shard": 0, "skipped_other": 0}
_DEQUANT_SCRATCH: dict[int, torch.Tensor] = {}

_QTYPE_Q8_0 = 8
_QTYPE_Q6_K = 14
_QTYPE_SUPPORTED = (_QTYPE_Q8_0, _QTYPE_Q6_K)

# Tuned SM89 (RTX 4090) Triton MoE config for Qwen4-35B-A3B (E=256, I=512, K=2048).
_SM89_MOE_CONFIG_INT8 = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 8,
    "num_warps": 4,
    "num_stages": 3,
}
_SM89_MOE_CONFIG_FP8 = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 8,
    "num_warps": 4,
    "num_stages": 3,
}
_SM89_MOE_CONFIG_FP16 = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 8,
    "num_warps": 4,
    "num_stages": 3,
}


def sm89_mode() -> str:
    raw = (os.environ.get("Q4S_SM89_MODE", "int8") or "int8").strip().lower()
    if raw not in ("int8", "fp8", "fp16", "fp16_acc32"):
        raise ValueError(f"q4sfuse.sm89_prefill: invalid Q4S_SM89_MODE={raw!r}")
    return raw


def sm89_moe_mode() -> str:
    raw = (os.environ.get("Q4S_SM89_MOE_MODE", "same") or "same").strip().lower()
    if raw in ("", "same", "auto"):
        m = sm89_mode()
        return "fp16" if m.startswith("fp16") else m
    if raw not in ("int8", "fp8", "fp16"):
        raise ValueError(f"q4sfuse.sm89_prefill: invalid Q4S_SM89_MOE_MODE={raw!r}")
    return raw


def _dense_min_dim() -> int:
    try:
        return max(32, int(os.environ.get("Q4S_SM89_DENSE_MIN_DIM", "256")))
    except ValueError:
        return 256


def _default_build_dir(tag: str) -> str:
    base = os.environ.get("Q4S_FUSE_BUILD", "").strip()
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache", "q4sfuse", "build")
    return f"{base}_{tag}"


def sm89_ext() -> Any:
    """JIT-compile once and load `csrc/q4s_sm89_gguf.cu` for SM89 (RTX 4090)."""
    global _EXT
    if _EXT is not None:
        return _EXT

    here = os.path.dirname(os.path.abspath(__file__))
    csrc_dir = os.environ.get("Q4S_CSRC_DIR", os.path.join(here, "csrc"))
    src_path = os.path.join(csrc_dir, "q4s_sm89_gguf.cu")
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"q4sfuse.sm89_prefill: CUDA source not found at {src_path}")

    with open(src_path, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:8]

    arch = (os.environ.get("Q4S_SM89_ARCH", "89") or "89").strip()
    tag = f"sm89_gguf_sm{arch}_{src_hash}"
    build_dir = _default_build_dir(tag)
    mod_name = f"q4sfuse_{tag}"

    from torch.utils.cpp_extension import load as _load_ext

    os.makedirs(build_dir, exist_ok=True)
    _EXT = _load_ext(
        name=mod_name,
        sources=[src_path],
        build_directory=build_dir,
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "-std=c++20",
            "--use_fast_math",
        ],
        verbose=False,
    )
    return _EXT


def _qtype_k_from_row_bytes(row_bytes: int, qtype: int) -> int:
    if qtype == _QTYPE_Q8_0:
        if row_bytes % 34 != 0:
            raise ValueError(f"Q8_0 row_bytes={row_bytes} not divisible by 34")
        return (row_bytes // 34) * 32
    if qtype == _QTYPE_Q6_K:
        if row_bytes % 210 != 0:
            raise ValueError(f"Q6_K row_bytes={row_bytes} not divisible by 210")
        return (row_bytes // 210) * 256
    raise ValueError(f"Unsupported SM89 GGUF qtype={qtype}")


def dequant_gguf_tensor(
    raw_u8: torch.Tensor,
    qtype: int,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Fast GPU GGML dequantization for Q8_0 / Q6_K (falls back to gguf.dequantize for others)."""
    if raw_u8.is_cuda and qtype in _QTYPE_SUPPORTED:
        raw_c = raw_u8.contiguous()
        k = _qtype_k_from_row_bytes(int(raw_c.shape[-1]), int(qtype))
        out_shape = (*raw_c.shape[:-1], k)
        out = torch.empty(out_shape, dtype=torch.float16, device=raw_c.device)
        sm89_ext().sm89_dequant_gguf(raw_c, int(qtype), out)
        return out if dtype == torch.float16 else out.to(dtype)

    import gguf

    arr = gguf.dequantize(raw_u8.detach().cpu().numpy(), gguf.GGMLQuantizationType(int(qtype)))
    return torch.from_numpy(arr).to(device=raw_u8.device, dtype=dtype)


def _get_dequant_scratch(device: torch.device, min_elems: int) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    buf = _DEQUANT_SCRATCH.get(idx)
    if buf is None or buf.numel() < min_elems:
        buf = torch.empty((max(min_elems, 64 * 1024 * 1024),), dtype=torch.float16, device=device)
        _DEQUANT_SCRATCH[idx] = buf
    return buf


def pack_qsa_block_to_v100(
    k_fp16: torch.Tensor,
    v_fp16: torch.Tensor,
    sub_block_size: int = 64,
    include_host_int8: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack FP16 QSA K/V `[num_tokens, H_kv, 256]` directly into V100 `q4sfuse` wire buffers.

    Returns:
      - `kv_u8`: `[H_kv, num_tokens // sub_block_size, 2 * sub_block_size * 148]` uint8
        (direct-DMA compatible with V100 `q4sfuse.qsa_nvfp4` `hs=148 u8` sub-blocks)
      - `host_int8_u8`: `[H_kv, num_tokens, 576]` uint8 (or None)
        (direct-DMA compatible with V100 `q4sfuse.qsa_nvfp4` `host_kv16` `int8/int8` refine slab)
    """
    num_tokens, num_kv_heads, head_dim = k_fp16.shape
    assert head_dim == 256 and v_fp16.shape == k_fp16.shape
    assert num_tokens % sub_block_size == 0
    num_sb = num_tokens // sub_block_size
    out_kv = torch.empty(
        (num_kv_heads, num_sb, 2 * sub_block_size * 148),
        dtype=torch.uint8,
        device=k_fp16.device,
    )
    out_host = (
        torch.empty((num_kv_heads, num_tokens, 576), dtype=torch.uint8, device=k_fp16.device)
        if include_host_int8
        else None
    )
    sm89_ext().sm89_pack_qsa_block_to_v100(k_fp16, v_fp16, int(sub_block_size), out_kv, out_host)
    return out_kv, out_host


def _patch_routed_experts_gguf_loader() -> None:
    """Fix vLLM 0.35.0 `RoutedExperts.weight_loader` to load GGUF MoE `qweight` & `qweight_type`."""
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    except Exception as exc:
        log.debug("q4sfuse.sm89_prefill: RoutedExperts unavailable (%s)", exc)
        return

    if getattr(RoutedExperts.weight_loader, "_q4s_sm89_gguf_patched", False):
        return

    orig_wl = RoutedExperts.weight_loader

    def _gguf_weight_loader(
        self: Any,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        is_gguf_type = getattr(param, "is_gguf_weight_type", False)
        if is_gguf_type:
            param.weight_type = int(loaded_weight.item())
            param.data.copy_(loaded_weight)
            return True if return_success else None

        is_gguf_weight = getattr(param, "is_gguf_weight", False)
        if is_gguf_weight:
            # Handle both 3D fused [E, rows, row_bytes] and 2D per-expert [rows, row_bytes].
            SHARD_ID_TO_DIM = {"w1": 0, "w2": 1, "w3": 0}
            shard_dim = SHARD_ID_TO_DIM[shard_id]
            full_load = loaded_weight.ndim == 3
            if full_load:
                shard_dim += 1
            if isinstance(param, UninitializedParameter):
                if full_load:
                    final_shape = list(loaded_weight.shape)
                    if shard_id in ("w1", "w3"):
                        final_shape[1] *= 2
                else:
                    num_e = int(self.moe_config.num_local_experts)
                    final_shape = [num_e, int(loaded_weight.shape[0]), int(loaded_weight.shape[1])]
                    if shard_id in ("w1", "w3"):
                        final_shape[1] *= 2
                tp_size = int(getattr(self.moe_config, "tp_size", 1))
                if tp_size > 1:
                    final_shape[shard_dim] //= tp_size
                param.materialize(final_shape, dtype=loaded_weight.dtype)

            expert_data = param.data if full_load else param.data[expert_id]
            if shard_id in ("w1", "w3"):
                half_dim = 1 if full_load else 0
                half_n = expert_data.shape[half_dim] // 2
                dst = (
                    expert_data.narrow(half_dim, 0 if shard_id == "w1" else half_n, half_n)
                )
                dst.copy_(loaded_weight.to(device=dst.device, dtype=dst.dtype))
            else:
                expert_data.copy_(loaded_weight.to(device=expert_data.device, dtype=expert_data.dtype))
            return True if return_success else None

        return orig_wl(
            self,
            param=param,
            loaded_weight=loaded_weight,
            weight_name=weight_name,
            shard_id=shard_id,
            expert_id=expert_id,
            return_success=return_success,
        )

    _gguf_weight_loader._q4s_sm89_gguf_patched = True  # type: ignore[attr-defined]
    RoutedExperts.weight_loader = _gguf_weight_loader  # type: ignore[method-assign]


def _patch_gguf_ops_and_layers() -> None:
    """Hook `vllm.model_executor.layers.quantization.gguf` for fast native SM89 execution."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization import gguf as gguf_mod

    if getattr(gguf_mod, "_q4s_sm89_patched", False):
        return
    gguf_mod._q4s_sm89_patched = True

    mode = sm89_mode()
    moe_mode = sm89_moe_mode()
    min_dim = _dense_min_dim()

    # 1. Replace `_ensure_gguf_cuda_ops` so SM89 NEVER attempts to compile `sm70_gguf`.
    def _sm89_ensure_ops() -> None:
        sm89_ext()

    gguf_mod._ensure_gguf_cuda_ops = _sm89_ensure_ops

    # 2. Replace `ops.ggml_dequantize` / `ops.ggml_dequantize_out` / `_dequantize_gguf_rows`
    #    (used by `GGUFEmbeddingMethod` for `embed_tokens` and `lm_head`!).
    def _sm89_ggml_dequantize(
        W: torch.Tensor, quant_type: int, m: int, n: int, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return dequant_gguf_tensor(W, int(quant_type), dtype=dtype or torch.float16)

    def _sm89_ggml_dequantize_out(W: torch.Tensor, out: torch.Tensor, quant_type: int) -> None:
        if W.is_cuda and int(quant_type) in _QTYPE_SUPPORTED and out.dtype == torch.float16:
            sm89_ext().sm89_dequant_gguf(W.contiguous(), int(quant_type), out)
        else:
            out.copy_(dequant_gguf_tensor(W, int(quant_type), dtype=out.dtype))

    ops.ggml_dequantize = _sm89_ggml_dequantize  # type: ignore[assignment]
    ops.ggml_dequantize_out = _sm89_ggml_dequantize_out  # type: ignore[assignment]

    def _sm89_dequantize_gguf_rows(
        quant: torch.Tensor, qweight_type: int, hidden_size: int, dtype: torch.dtype
    ) -> torch.Tensor:
        return dequant_gguf_tensor(quant, int(qweight_type), dtype=dtype)

    gguf_mod.dequantize_gguf_rows = _sm89_dequantize_gguf_rows  # type: ignore[assignment]

    # 3. Replace `_fused_mul_mat_gguf` (fallback for any remaining un-converted GGUF linear,
    #    including `lm_head` which runs at M=1!).
    def _sm89_fused_mul_mat_gguf(
        x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
    ) -> torch.Tensor:
        m = int(x.shape[0])
        if m == 0:
            return torch.empty((0, qweight.shape[0]), dtype=x.dtype, device=x.device)
        if int(qweight_type) in gguf_mod.UNQUANTIZED_TYPES:
            return x @ qweight.T
        n = int(qweight.shape[0])
        k = int(x.shape[1])
        # Chunk large N (e.g. lm_head vocab=248320!) to avoid allocating 1 GB FP16 scratch.
        max_elems = 32 * 1024 * 1024  # 64 MiB FP16
        chunk_n = max(1, min(n, max_elems // max(1, k)))
        scratch = _get_dequant_scratch(x.device, chunk_n * k)
        qw = qweight if qweight.is_contiguous() else qweight.contiguous()
        use_acc16 = (mode == "fp16") and (m >= 64) and (x.dtype == torch.float16)
        if chunk_n >= n:
            w16 = scratch[: n * k].view(n, k)
            _sm89_ggml_dequantize_out(qw, w16, int(qweight_type))
            if use_acc16:
                return sm89_ext().sm89_gemm_fp16_acc16(x, w16)
            return torch.mm(x, w16.T)
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        for n0 in range(0, n, chunk_n):
            n1 = min(n0 + chunk_n, n)
            cn = n1 - n0
            w16 = scratch[: cn * k].view(cn, k)
            _sm89_ggml_dequantize_out(qw[n0:n1], w16, int(qweight_type))
            if use_acc16:
                out[:, n0:n1].copy_(sm89_ext().sm89_gemm_fp16_acc16(x, w16))
            else:
                torch.mm(x, w16.T, out=out[:, n0:n1])
        return out

    gguf_mod.fused_mul_mat_gguf = _sm89_fused_mul_mat_gguf  # type: ignore[assignment]

    # 4. Hook `GGUFLinearMethod.process_weights_after_loading` & `apply`:
    #    Pre-convert heavy dense GGUF layers to W8A8 INT8 / FP8 (or exact FP16 for tiny layers).
    orig_lin_proc = gguf_mod.GGUFLinearMethod.process_weights_after_loading
    orig_lin_apply = gguf_mod.GGUFLinearMethod.apply

    def _sm89_linear_process(self: Any, layer: torch.nn.Module) -> None:
        global _LOGGED_DENSE
        orig_lin_proc(self, layer)
        # Skip embedding / lm_head (GGUFEmbeddingMethod subclasses GGUFLinearMethod).
        if isinstance(self, gguf_mod.GGUFEmbeddingMethod):
            return
        # If `_prepare_dense_weight` already promoted to UnquantizedLinearMethod, nothing to do.
        if not hasattr(layer, "qweight"):
            _DENSE_COUNTS["skipped_other"] += 1
            return
        if hasattr(layer, "gguf_shard_weights"):
            _DENSE_COUNTS["skipped_shard"] += 1
            return
        qw = layer.qweight
        if not qw.is_cuda or qw.ndim != 2 or qw.numel() == 0:
            _DENSE_COUNTS["skipped_other"] += 1
            return
        qtype = int(layer.qweight_type.weight_type)
        if qtype not in _QTYPE_SUPPORTED:
            _DENSE_COUNTS["skipped_other"] += 1
            return
        n = int(qw.shape[0])
        k = _qtype_k_from_row_bytes(int(qw.shape[1]), qtype)

        # Tiny projections (in_proj_b/a, HC down/inject/up) -> exact FP16 (< 80 MiB total).
        if n < min_dim or k < min_dim or (n % 16) != 0 or (k % 16) != 0:
            w16 = dequant_gguf_tensor(qw, qtype, dtype=torch.float16).contiguous()
            layer._sm89_fp16_w = w16
            layer._sm89_kind = "fp16"
            layer.qweight = Parameter(torch.empty((0,), dtype=torch.uint8, device=qw.device), False)
            _DENSE_COUNTS["fp16_tiny"] += 1
            return

        if mode in ("int8", "fp8"):
            is_fp8 = mode == "fp8"
            wq, wsc = sm89_ext().sm89_gguf_to_w8(qw.contiguous(), qtype, k, is_fp8)
            # Store row-major [N, K]; pass .t() -> col-major [K, N] stride (1, K) to cutlass_scaled_mm!
            layer._sm89_w_nk = wq.contiguous()
            layer._sm89_w_scale = wsc.view(1, n).contiguous()
            layer._sm89_kind = mode
            # Free raw GGUF weight immediately so peak VRAM stays lean!
            layer.qweight = Parameter(torch.empty((0,), dtype=torch.uint8, device=qw.device), False)
            _DENSE_COUNTS[mode] += 1
            if not _LOGGED_DENSE:
                _LOGGED_DENSE = True
                log.info(
                    "q4sfuse.sm89_prefill: dense GGUF -> SM89 W8A8 %s active (cutlass_scaled_mm, min_dim=%d)",
                    mode.upper(),
                    min_dim,
                )

    def _sm89_linear_apply(
        self: Any,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kind = getattr(layer, "_sm89_kind", None)
        if kind is None:
            return orig_lin_apply(self, layer, x, bias)

        if self.layout is not None:
            x = self.layout.input_to_gguf(x)

        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1])
        m = int(x2d.shape[0])
        if kind == "fp16":
            w16 = layer._sm89_fp16_w
            if m == 0:
                out = torch.empty((0, w16.shape[0]), dtype=x2d.dtype, device=x2d.device)
            elif m >= 64 and mode != "fp16_acc32" and x2d.dtype == torch.float16:
                out = sm89_ext().sm89_gemm_fp16_acc16(x2d, w16)
            else:
                out = torch.mm(x2d, w16.T)
        elif kind == "int8":
            w_col = layer._sm89_w_nk.t()
            w_sc = layer._sm89_w_scale
            n = int(w_col.shape[1])
            if m == 0:
                out = torch.empty((0, n), dtype=x2d.dtype, device=x2d.device)
            elif m > 2048 and n > 8192:
                # Dodge CUTLASS SM89 heuristic cliff at (M=4096, N=12288) -> 292 TOPS at M<=2048!
                out = torch.empty((m, n), dtype=x2d.dtype, device=x2d.device)
                for m0 in range(0, m, 2048):
                    m1 = min(m0 + 2048, m)
                    xq, xs, _ = ops.scaled_int8_quant(x2d[m0:m1])
                    out[m0:m1].copy_(ops.cutlass_scaled_mm(xq, w_col, xs, w_sc, x2d.dtype))
            else:
                xq, xs, _ = ops.scaled_int8_quant(x2d)
                out = ops.cutlass_scaled_mm(xq, w_col, xs, w_sc, x2d.dtype)
        elif kind == "fp8":
            w_col = layer._sm89_w_nk.t()
            w_sc = layer._sm89_w_scale
            n = int(w_col.shape[1])
            if m == 0:
                out = torch.empty((0, n), dtype=x2d.dtype, device=x2d.device)
            else:
                xq, xs = ops.scaled_fp8_quant(x2d, use_per_token_if_dynamic=True)
                out = ops.cutlass_scaled_mm(xq, w_col, xs, w_sc, x2d.dtype)
        else:
            return orig_lin_apply(self, layer, x, bias)

        if bias is not None:
            out.add_(bias)
        return out.reshape(*orig_shape, out.shape[-1])

    gguf_mod.GGUFLinearMethod.process_weights_after_loading = _sm89_linear_process  # type: ignore[method-assign]
    gguf_mod.GGUFLinearMethod.apply = _sm89_linear_apply  # type: ignore[method-assign]

    # 5. Hook `GGUFMoEMethod.process_weights_after_loading` & `apply`:
    #    Pre-convert routed experts to SM89 W8A8 INT8 / FP8 (or exact FP16 on-the-fly dequant).
    from vllm.model_executor.layers.fused_moe import fused_moe as _fm_mod
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    # Install tuned SM89 RTX 4090 config for (E=256, N=512) inside Triton MoE selector.
    if not getattr(_fm_mod.try_get_optimal_moe_config, "_q4s_sm89_tuned", False):
        _orig_try_cfg = _fm_mod.try_get_optimal_moe_config

        def _sm89_try_get_optimal_moe_config(
            w1_shape: tuple[int, ...],
            w2_shape: tuple[int, ...],
            top_k: int,
            dtype: str | None,
            M: int,
            *args: Any,
            **kwargs: Any,
        ) -> dict[str, int]:
            if len(w1_shape) == 3 and w1_shape[0] == 256 and w1_shape[1] == 1024 and w1_shape[2] == 2048:
                if dtype == "int8_w8a8":
                    return dict(_SM89_MOE_CONFIG_INT8)
                if dtype == "fp8_w8a8":
                    return dict(_SM89_MOE_CONFIG_FP8)
                if dtype is None:
                    return dict(_SM89_MOE_CONFIG_FP16)
            return _orig_try_cfg(w1_shape, w2_shape, top_k, dtype, M, *args, **kwargs)

        _sm89_try_get_optimal_moe_config._q4s_sm89_tuned = True  # type: ignore[attr-defined]
        _fm_mod.try_get_optimal_moe_config = _sm89_try_get_optimal_moe_config  # type: ignore[assignment]

    def _sm89_moe_process(self: Any, layer: Any) -> None:
        global _LOGGED_MOE
        w13 = layer.w13_qweight
        w2 = layer.w2_qweight
        if not w13.is_cuda or not w2.is_cuda:
            return
        qt13 = int(layer.w13_qweight_type.weight_type)
        qt2 = int(layer.w2_qweight_type.weight_type)
        if qt13 not in _QTYPE_SUPPORTED or qt2 not in _QTYPE_SUPPORTED:
            return

        if moe_mode in ("int8", "fp8"):
            is_fp8 = moe_mode == "fp8"
            k13 = _qtype_k_from_row_bytes(int(w13.shape[-1]), qt13)
            k2 = _qtype_k_from_row_bytes(int(w2.shape[-1]), qt2)
            # Convert w13 then immediately release raw w13 before converting w2 -> minimal peak VRAM!
            w13_q, w13_sc = sm89_ext().sm89_gguf_to_w8(w13.contiguous(), qt13, k13, is_fp8)
            layer.w13_qweight = Parameter(
                torch.empty((0,), dtype=torch.uint8, device=w13.device), False
            )
            del w13
            w2_q, w2_sc = sm89_ext().sm89_gguf_to_w8(w2.contiguous(), qt2, k2, is_fp8)
            layer.w2_qweight = Parameter(
                torch.empty((0,), dtype=torch.uint8, device=w2.device), False
            )
            del w2

            layer._sm89_moe_mode = moe_mode
            layer._sm89_w13 = w13_q.contiguous()
            layer._sm89_w2 = w2_q.contiguous()
            layer._sm89_w13_scale = w13_sc.unsqueeze(-1).contiguous()
            layer._sm89_w2_scale = w2_sc.unsqueeze(-1).contiguous()
            layer._sm89_qcfg = FusedMoEQuantConfig.make(
                quant_dtype=torch.float8_e4m3fn if is_fp8 else torch.int8,
                w1_scale=layer._sm89_w13_scale,
                w2_scale=layer._sm89_w2_scale,
                per_act_token_quant=True,
                per_out_ch_quant=True,
            )
            if not _LOGGED_MOE:
                _LOGGED_MOE = True
                log.info(
                    "q4sfuse.sm89_prefill: MoE GGUF -> SM89 W8A8 %s active (tuned Triton fused_experts, E=%d, 2I=%d, K=%d)",
                    moe_mode.upper(),
                    int(w13_q.shape[0]),
                    int(w13_q.shape[1]),
                    int(w13_q.shape[2]),
                )
        else:
            layer._sm89_moe_mode = "fp16"
            if not _LOGGED_MOE:
                _LOGGED_MOE = True
                log.info(
                    "q4sfuse.sm89_prefill: MoE GGUF -> exact SM89 FP16 dequant + Triton fused_experts active"
                )

    def _sm89_moe_apply(
        self: Any,
        layer: Any,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        mmode = getattr(layer, "_sm89_moe_mode", None)
        act_enum = layer.activation
        if mmode in ("int8", "fp8"):
            return _fm_mod.fused_experts(
                x,
                layer._sm89_w13,
                layer._sm89_w2,
                topk_weights,
                topk_ids,
                activation=act_enum,
                quant_config=layer._sm89_qcfg,
            )
        # Exact FP16 baseline mode: dequantize this layer's experts into reusable FP16 buffers.
        w13 = layer.w13_qweight
        w2 = layer.w2_qweight
        qt13 = int(layer.w13_qweight_type.weight_type)
        qt2 = int(layer.w2_qweight_type.weight_type)
        e = int(w13.shape[0])
        n13 = int(w13.shape[1])
        k13 = _qtype_k_from_row_bytes(int(w13.shape[2]), qt13)
        n2 = int(w2.shape[1])
        k2 = _qtype_k_from_row_bytes(int(w2.shape[2]), qt2)
        total = e * n13 * k13 + e * n2 * k2
        scratch = _get_dequant_scratch(x.device, total)
        w13_16 = scratch[: e * n13 * k13].view(e, n13, k13)
        w2_16 = scratch[e * n13 * k13 : total].view(e, n2, k2)
        sm89_ext().sm89_dequant_gguf(w13.contiguous(), qt13, w13_16)
        sm89_ext().sm89_dequant_gguf(w2.contiguous(), qt2, w2_16)
        return _fm_mod.fused_experts(
            x,
            w13_16,
            w2_16,
            topk_weights,
            topk_ids,
            activation=act_enum,
        )

    gguf_mod.GGUFMoEMethod.process_weights_after_loading = _sm89_moe_process  # type: ignore[method-assign]
    gguf_mod.GGUFMoEMethod.apply = _sm89_moe_apply  # type: ignore[method-assign]


def is_sm89_platform() -> bool:
    """Detect SM >= 8.0 cleanly without initializing a CUDA context in parent processes."""
    forced = (os.environ.get("Q4S_SM89_PREFILL", "") or "").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False
    try:
        from vllm.platforms import current_platform

        cap = current_platform.get_device_capability()
        if cap is not None and int(cap[0]) >= 8:
            return True
    except Exception:
        pass
    return False


def _patch_sm89_qsa_grouped_prefill() -> None:
    """Install exact grouped-row (G=8) SM89 Tensor-Core QSA sparse prefill + dense SDPA fastpath.

    Stock Triton `qsa_sparse_paged_attention` launches 1 query row per CTA (`BLOCK_N=32, num_warps=1`
    on SM89), streaming `16.8 GB/layer` of redundant KV reads (`6.0 ms/layer` = `60 ms` x10).
    Grouping 8 consecutive same-request query rows over their exact deduplicated compressed-block
    union cuts GDDR6X traffic ~6-8x and uses full 64x32 SM89 Tensor Core HMMA with bit-exact
    per-row bitmask + causal tail masking.
    """
    if (os.environ.get("Q4S_SM89_QSA_GROUPED", "1") or "1").strip() in ("0", "false", "no", "off"):
        return
    try:
        from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
        from vllm.triton_utils import tl, triton
    except Exception as exc:
        log.debug("q4sfuse.sm89_prefill: QSA ops unavailable (%s)", exc)
        return

    if getattr(qsa_ops.qsa_sparse_paged_attention, "_q4s_sm89_grouped_patched", False):
        return

    @triton.jit(do_not_specialize=["num_groups", "num_cache_blocks", "num_requests"])
    def _qsa_grouped_sm89_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        union_blocks_ptr,
        union_masks_ptr,
        union_counts_ptr,
        group_starts_ptr,
        group_lens_ptr,
        group_reqs_ptr,
        positions_ptr,
        block_table_ptr,
        output_ptr,
        output_gate_ptr,
        softmax_scale,
        stride_q_row,
        stride_q_head,
        stride_k_block,
        stride_k_token,
        stride_k_head,
        stride_v_block,
        stride_v_token,
        stride_v_head,
        stride_ub_group,
        stride_um_group,
        stride_table_req,
        stride_out_row,
        stride_out_head,
        stride_gate_row,
        stride_gate_head,
        num_groups,
        num_cache_blocks,
        num_requests,
        COMPRESS_RATIO: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        PAGE_TABLE_WIDTH: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        GROUP_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        gid = tl.program_id(0)
        kv_head = tl.program_id(1)
        if gid >= num_groups:
            return

        r0 = tl.load(group_starts_ptr + gid)
        glen = tl.load(group_lens_ptr + gid)
        req_id = tl.load(group_reqs_ptr + gid)
        ucount = tl.load(union_counts_ptr + gid)

        # M dimension = GROUP_Q (8) rows x GQA_GROUP (8) query heads = 64
        M_TOTAL: tl.constexpr = GROUP_Q * GQA_GROUP
        N_TOKS: tl.constexpr = BLOCK_B * COMPRESS_RATIO

        m_idx = tl.arange(0, M_TOTAL)
        g_of_m = m_idx // GQA_GROUP
        h_of_m = m_idx % GQA_GROUP
        row_of_m = r0 + g_of_m
        valid_m = g_of_m < glen

        first_head = kv_head * GQA_GROUP
        dims = tl.arange(0, HEAD_DIM)

        # Load Q [64, 256] once for all 8 query rows x 8 GQA heads.
        q = tl.load(
            q_ptr
            + row_of_m[:, None].to(tl.int64) * stride_q_row
            + (first_head + h_of_m[:, None]).to(tl.int64) * stride_q_head
            + dims[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        row_pos = tl.load(positions_ptr + row_of_m, mask=valid_m, other=-1).to(tl.int32)

        score_scale = softmax_scale * 1.4426950408889634
        m_i = tl.full((M_TOTAL,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((M_TOTAL,), dtype=tl.float32)
        acc = tl.zeros((M_TOTAL, HEAD_DIM), dtype=tl.float32)

        n_idx = tl.arange(0, N_TOKS)
        b_sub = n_idx // COMPRESS_RATIO
        t_sub = n_idx % COMPRESS_RATIO

        safe_req = tl.minimum(tl.maximum(req_id, 0), num_requests - 1)
        ub_base = union_blocks_ptr + gid.to(tl.int64) * stride_ub_group
        um_base = union_masks_ptr + gid.to(tl.int64) * stride_um_group

        num_tiles = tl.cdiv(ucount, BLOCK_B)
        for tile in range(0, num_tiles):
            u_offs = tile * BLOCK_B + b_sub
            u_valid = u_offs < ucount
            cblk = tl.load(ub_base + u_offs, mask=u_valid, other=0)
            bmask = tl.load(um_base + u_offs, mask=u_valid, other=0).to(tl.int32)

            tok_pos = cblk * COMPRESS_RATIO + t_sub
            page_idx = tok_pos // PAGE_SIZE
            page_off = tok_pos % PAGE_SIZE
            page_ok = u_valid & (tok_pos >= 0) & (page_idx >= 0) & (page_idx < PAGE_TABLE_WIDTH)
            safe_pidx = tl.where(page_ok, page_idx, 0)
            phys_blk = tl.load(
                block_table_ptr + safe_req.to(tl.int64) * stride_table_req + safe_pidx,
                mask=page_ok,
                other=-1,
            )
            kv_ok = page_ok & (phys_blk >= 0) & (phys_blk < num_cache_blocks)
            safe_pblk = tl.where(kv_ok, phys_blk, 0).to(tl.int64)
            safe_poff = tl.where(kv_ok, page_off, 0).to(tl.int64)

            k_ptrs = (
                k_cache_ptr
                + safe_pblk[:, None] * stride_k_block
                + safe_poff[:, None] * stride_k_token
                + kv_head * stride_k_head
                + dims[None, :]
            )
            v_ptrs = (
                v_cache_ptr
                + safe_pblk[:, None] * stride_v_block
                + safe_poff[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dims[None, :]
            )
            k = tl.load(k_ptrs, mask=kv_ok[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=kv_ok[:, None], other=0.0)

            # Exact bitmask + causal tail filter: [64, N_TOKS]
            row_selected = ((bmask[None, :] >> g_of_m[:, None]) & 1) != 0
            attn_mask = valid_m[:, None] & kv_ok[None, :] & row_selected & (tok_pos[None, :] <= row_pos[:, None])

            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * score_scale
            scores = tl.where(attn_mask, scores, float("-inf"))

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_new > float("-inf"), tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(attn_mask, tl.math.exp2(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_new

        has_val = l_i > 0.0
        inv_l = tl.where(has_val, 1.0 / tl.where(has_val, l_i, 1.0), 0.0)
        out_f = tl.where(has_val[:, None], acc * inv_l[:, None], 0.0).to(output_ptr.dtype.element_ty)

        gate = tl.load(
            output_gate_ptr
            + row_of_m[:, None].to(tl.int64) * stride_gate_row
            + (first_head + h_of_m[:, None]).to(tl.int64) * stride_gate_head
            + dims[None, :],
            mask=valid_m[:, None],
            other=0.0,
        ).to(tl.float32)
        gated = (out_f.to(tl.float32) * tl.sigmoid(gate)).to(output_ptr.dtype.element_ty)

        tl.store(
            output_ptr
            + row_of_m[:, None].to(tl.int64) * stride_out_row
            + (first_head + h_of_m[:, None]).to(tl.int64) * stride_out_head
            + dims[None, :],
            gated,
            mask=valid_m[:, None],
        )

    orig_qsa = qsa_ops.qsa_sparse_paged_attention

    def _sm89_qsa_sparse_paged_attention(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        out: torch.Tensor | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        *,
        output_gate: torch.Tensor,
        positions: torch.Tensor | None = None,
        compress_ratio: int = 0,
        valid_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_rows, num_q_heads, head_dim = q.shape
        num_kv_heads = int(k_cache.shape[2])
        gqa_group = num_q_heads // num_kv_heads
        # Activate grouped SM89 prefill for FP16/BF16 QSA prefill batches (M >= 64, valid_counts is None).
        if (
            use_prefill_config
            and valid_counts is None
            and positions is not None
            and compress_ratio == 4
            and head_dim == 256
            and gqa_group == 8
            and num_rows >= 64
            and q.dtype in (torch.float16, torch.bfloat16)
            and k_cache.dtype == q.dtype
            and int(indices.shape[1]) <= 512
        ):
            if out is None:
                out = torch.empty_like(q)
            # Fast dense causal SDPA path when all rows belong to 1 single request with pos < 2048!
            max_pos = int(positions.max().item())
            page_size = int(k_cache.shape[1])
            if max_pos < 2048 and max_pos + 1 <= page_size and int(block_table.shape[0]) >= 1:
                t2r_cpu = token_to_req.detach().cpu().tolist()
                if len(set(t2r_cpu)) == 1:
                    req0 = int(t2r_cpu[0])
                    p0 = int(positions[0].item())
                    # Verify strictly contiguous positions [p0 .. p0 + num_rows - 1] inside page 0.
                    if p0 == 0 and max_pos == num_rows - 1:
                        pb = int(block_table[req0, 0].item())
                        # k_cache: [blocks, page_size, H_kv, D] -> [1, H_kv, T, D]
                        kk = k_cache[pb, :num_rows].transpose(0, 1).unsqueeze(0)
                        vv = v_cache[pb, :num_rows].transpose(0, 1).unsqueeze(0)
                        qq = q.transpose(0, 1).unsqueeze(0)
                        sdpa_out = torch.nn.functional.scaled_dot_product_attention(
                            qq, kk, vv, is_causal=True, enable_gqa=True
                        )
                        out.copy_(sdpa_out.squeeze(0).transpose(0, 1) * torch.sigmoid(output_gate.float()).to(q.dtype))
                        return out

            # Build contiguous groups of <= 8 same-request rows (cached on CPU list in <50us).
            t2r_list = token_to_req.detach().cpu().tolist()
            starts: list[int] = []
            lens: list[int] = []
            reqs: list[int] = []
            i = 0
            while i < num_rows:
                r = t2r_list[i]
                j = i + 1
                lim = min(i + 8, num_rows)
                while j < lim and t2r_list[j] == r:
                    j += 1
                starts.append(i)
                lens.append(j - i)
                reqs.append(r)
                i = j

            dev = q.device
            g_starts = torch.tensor(starts, dtype=torch.int32, device=dev)
            g_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
            g_reqs = torch.tensor(reqs, dtype=torch.int32, device=dev)
            num_groups = len(starts)

            max_union = min(4096, 8 * int(indices.shape[1]) + 8)
            u_blocks, u_masks, u_counts = sm89_ext().sm89_build_qsa_block_union(
                indices.contiguous(),
                positions.contiguous(),
                g_starts,
                g_lens,
                int(compress_ratio),
                int(max_union),
            )
            softmax_scale = head_dim**-0.5
            _qsa_grouped_sm89_kernel[(num_groups, num_kv_heads)](
                q,
                k_cache,
                v_cache,
                u_blocks,
                u_masks,
                u_counts,
                g_starts,
                g_lens,
                g_reqs,
                positions,
                block_table,
                out,
                output_gate,
                softmax_scale,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                u_blocks.stride(0),
                u_masks.stride(0),
                block_table.stride(0),
                out.stride(0),
                out.stride(1),
                output_gate.stride(0),
                output_gate.stride(1),
                num_groups,
                int(k_cache.shape[0]),
                int(block_table.shape[0]),
                COMPRESS_RATIO=4,
                PAGE_SIZE=page_size,
                PAGE_TABLE_WIDTH=int(block_table.shape[1]),
                GQA_GROUP=8,
                GROUP_Q=8,
                HEAD_DIM=256,
                BLOCK_B=8,
                num_warps=4,
                num_stages=2,
            )
            return out

        return orig_qsa(
            q,
            k_cache,
            v_cache,
            indices,
            block_table,
            token_to_req,
            use_prefill_config,
            out,
            k_scale,
            v_scale,
            output_gate=output_gate,
            positions=positions,
            compress_ratio=compress_ratio,
            valid_counts=valid_counts,
        )

    _sm89_qsa_sparse_paged_attention._q4s_sm89_grouped_patched = True  # type: ignore[attr-defined]
    qsa_ops.qsa_sparse_paged_attention = _sm89_qsa_sparse_paged_attention  # type: ignore[assignment]


def _patch_sm89_unquantized_acc16() -> None:
    """Use CUBLAS_COMPUTE_16F (`248 TF` vs `150 TF`) on SM89 unquantized FP16 GEMMs (HC, ViT, routers)."""
    if (os.environ.get("Q4S_SM89_ACC16_UNQUANT", "1") or "1").strip() in ("0", "false", "no", "off"):
        return
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    except Exception:
        return
    if getattr(UnquantizedLinearMethod.apply, "_q4s_sm89_acc16", False):
        return
    orig_apply = UnquantizedLinearMethod.apply

    def _acc16_apply(
        self: Any,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = getattr(layer, "weight", None)
        if (
            w is not None
            and x.is_cuda
            and x.dtype == torch.float16
            and w.dtype == torch.float16
            and w.ndim == 2
        ):
            orig_shape = x.shape[:-1]
            x2d = x.reshape(-1, x.shape[-1])
            m = int(x2d.shape[0])
            if m >= 128 and int(w.shape[0]) >= 64 and int(w.shape[1]) >= 256:
                out = sm89_ext().sm89_gemm_fp16_acc16(x2d, w)
                if bias is not None:
                    out.add_(bias)
                return out.reshape(*orig_shape, out.shape[-1])
        return orig_apply(self, layer, x, bias)

    _acc16_apply._q4s_sm89_acc16 = True  # type: ignore[attr-defined]
    UnquantizedLinearMethod.apply = _acc16_apply  # type: ignore[method-assign]


class _Qwen4SmartInputNorm(torch.nn.Module):
    def __init__(self, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), rescale=1.0 / 255.0):
        super().__init__()
        self._mean = tuple(float(v) for v in mean)
        self._std = tuple(float(v) for v in std)
        self._rescale = float(rescale)

    @property
    def input_dtype(self) -> torch.dtype | None:
        return torch.uint8

    def forward(
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype
    ) -> torch.Tensor:
        if pixel_values.dtype == torch.uint8 or (
            pixel_values.numel() > 0 and float(pixel_values.max().item()) > 2.0
        ):
            # Qwen4 preprocessor_config: mean=std=0.5, rescale=1/255 -> (x/255 - 0.5)/0.5
            x = pixel_values.to(torch.float32)
            if self._mean == (0.5, 0.5, 0.5) and self._std == (0.5, 0.5, 0.5):
                x = x * (self._rescale * 2.0) - 1.0
            else:
                w = torch.tensor(
                    [self._rescale / s for s in self._std],
                    dtype=torch.float32,
                    device=x.device,
                )
                b = torch.tensor(
                    [-m / s for m, s in zip(self._mean, self._std)],
                    dtype=torch.float32,
                    device=x.device,
                )
                p, sz = x.shape
                x = (x.view(p, 3, sz // 3) * w.view(1, 3, 1) + b.view(1, 3, 1)).view(p, sz)
            return x.to(visual_dtype)
        return pixel_values.to(visual_dtype, copy=False)


def _patch_sm89_mm_input_norm() -> None:
    """Fix vLLM 0.35 Qwen4 device-side image normalization (`preprocessor_config.json` fallback).

    Qwen4Exp inherits `supports_mm_device_do_normalize = True`, so vLLM 0.35 disables CPU
    rescale/normalize in `Qwen2VLImageProcessorFast` and passes unnormalized [0..255] pixels
    to `Qwen3_VisionTransformer`. However `_load_norm_params()` fails to locate `image_mean` /
    `image_std` in `hf-vision-config/preprocessor_config.json`, falling back to identity
    `(mean=0, std=1, rescale=1)` and feeding raw `[0..255]` values into ViT (crushing red/blue
    into pink). Install a smart Qwen4 input norm that applies `(x/255 - 0.5)/0.5` whenever
    pixels are unnormalized (`uint8` or `max > 2.0`) and passes already-normalized `[-1, 1]`
    floats straight through as `visual_dtype`.
    """
    try:
        from vllm.model_executor.layers.fusion import mm_input_norm as mn
    except Exception:
        return
    if getattr(mn.build_mm_input_norm, "_q4s_sm89_patched", False):
        return

    orig_build = mn.build_mm_input_norm

    def _patched_build(model_config: Any, layout: Any = "pcl") -> Any:
        hf_cfg = getattr(model_config, "hf_config", None)
        mt = str(getattr(hf_cfg, "model_type", "") or "").lower()
        if "qwen4" in mt:
            # Read image_mean/image_std from preprocessor_config.json if available.
            mean, std, rescale = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 1.0 / 255.0
            for attr in ("hf_config_path", "tokenizer", "model"):
                p = getattr(model_config, attr, None)
                if p and os.path.isdir(str(p)):
                    pp_json = os.path.join(str(p), "preprocessor_config.json")
                    if os.path.isfile(pp_json):
                        try:
                            with open(pp_json, encoding="utf-8") as f:
                                cfg = json.load(f)
                            if "image_mean" in cfg and "image_std" in cfg:
                                mean = tuple(float(v) for v in cfg["image_mean"])
                                std = tuple(float(v) for v in cfg["image_std"])
                            if "rescale_factor" in cfg:
                                rescale = float(cfg["rescale_factor"])
                            break
                        except Exception:
                            pass
            return _Qwen4SmartInputNorm(mean=mean, std=std, rescale=rescale)
        return orig_build(model_config, layout=layout)

    _patched_build._q4s_sm89_patched = True  # type: ignore[attr-defined]
    mn.build_mm_input_norm = _patched_build  # type: ignore[assignment]
    try:
        from vllm.models.qwen4_exp.nvidia import model as q4_mod

        if hasattr(q4_mod, "build_mm_input_norm"):
            q4_mod.build_mm_input_norm = _patched_build  # type: ignore[attr-defined]
    except Exception:
        pass


def _install_sm89_profiler() -> None:
    """Opt-in per-component CUDA timing breakdown for SM89 prefill (`Q4S_SM89_PROFILE=1`)."""
    if (os.environ.get("Q4S_SM89_PROFILE", "0") or "0").strip() not in ("1", "true", "yes"):
        return
    try:
        from vllm.models.qwen4_exp.nvidia import model as q4_mod
    except Exception:
        return
    if getattr(q4_mod.Qwen4ExpModel.forward, "_q4s_sm89_prof", False):
        return

    _step_no = [0]
    _orig_model_fwd = q4_mod.Qwen4ExpModel.forward

    def _prof_model_fwd(self: Any, *args: Any, **kwargs: Any):
        inp = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if args else None)
        n_toks = int(inp.numel()) if isinstance(inp, torch.Tensor) else 0
        if n_toks < 1024:
            return _orig_model_fwd(self, *args, **kwargs)
        _step_no[0] += 1
        # Only profile steps 2..6 (warmed JIT) to avoid overhead on normal runs.
        if _step_no[0] not in (2, 3, 4, 5, 6):
            return _orig_model_fwd(self, *args, **kwargs)

        timings: dict[str, float] = {
            "ple": 0.0,
            "gdn_attn": 0.0,
            "qsa_attn": 0.0,
            "mlp_moe": 0.0,
            "hc_attn": 0.0,
            "hc_ffn": 0.0,
        }
        handles = []

        def _make_hooks(bucket: str):
            ev_s: list[torch.cuda.Event] = []

            def pre(_m, _inp):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                ev_s.append(e)

            def post(_m, _inp, _out):
                if ev_s:
                    es = ev_s.pop()
                    ee = torch.cuda.Event(enable_timing=True)
                    ee.record()
                    handles.append((bucket, es, ee))

            return pre, post

        hook_objs = []
        for layer in self.layers:
            if getattr(layer, "ple", None) is not None:
                p, q = _make_hooks("ple")
                hook_objs.append(layer.ple.register_forward_pre_hook(p))
                hook_objs.append(layer.ple.register_forward_hook(q))
            if getattr(layer, "linear_attn", None) is not None:
                p, q = _make_hooks("gdn_attn")
                hook_objs.append(layer.linear_attn.register_forward_pre_hook(p))
                hook_objs.append(layer.linear_attn.register_forward_hook(q))
            if getattr(layer, "self_attn", None) is not None:
                p, q = _make_hooks("qsa_attn")
                hook_objs.append(layer.self_attn.register_forward_pre_hook(p))
                hook_objs.append(layer.self_attn.register_forward_hook(q))
            if getattr(layer, "mlp", None) is not None:
                p, q = _make_hooks("mlp_moe")
                hook_objs.append(layer.mlp.register_forward_pre_hook(p))
                hook_objs.append(layer.mlp.register_forward_hook(q))
            if getattr(layer, "attn_hyper_connection", None) is not None:
                p, q = _make_hooks("hc_attn")
                hook_objs.append(layer.attn_hyper_connection.register_forward_pre_hook(p))
                hook_objs.append(layer.attn_hyper_connection.register_forward_hook(q))
            if getattr(layer, "mlp_hyper_connection", None) is not None:
                p, q = _make_hooks("hc_ffn")
                hook_objs.append(layer.mlp_hyper_connection.register_forward_pre_hook(p))
                hook_objs.append(layer.mlp_hyper_connection.register_forward_hook(q))

        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        try:
            out = _orig_model_fwd(self, *args, **kwargs)
        finally:
            e1.record()
            for h in hook_objs:
                h.remove()
        torch.cuda.synchronize()
        total_ms = e0.elapsed_time(e1)
        for bucket, es, ee in handles:
            timings[bucket] += es.elapsed_time(ee)
        acct = sum(timings.values())
        other = total_ms - acct
        log.info(
            "q4sfuse.sm89_profile[step=%d M=%d]: total=%.1fms (%.0f tok/s) | "
            "mlp_moe=%.1fms gdn_attn=%.1fms qsa_attn=%.1fms ple=%.1fms hc_attn=%.1fms hc_ffn=%.1fms other=%.1fms | dense_counts=%s",
            _step_no[0],
            n_toks,
            total_ms,
            n_toks / (total_ms / 1000.0),
            timings["mlp_moe"],
            timings["gdn_attn"],
            timings["qsa_attn"],
            timings["ple"],
            timings["hc_attn"],
            timings["hc_ffn"],
            other,
            _DENSE_COUNTS,
        )
        return out

    _prof_model_fwd._q4s_sm89_prof = True  # type: ignore[attr-defined]
    q4_mod.Qwen4ExpModel.forward = _prof_model_fwd  # type: ignore[method-assign]


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    _patch_routed_experts_gguf_loader()
    _patch_gguf_ops_and_layers()
    _patch_sm89_qsa_grouped_prefill()
    _patch_sm89_unquantized_acc16()
    _patch_sm89_mm_input_norm()
    _install_sm89_profiler()
    log.info(
        "q4sfuse.sm89_prefill: installed SM89 prefill stack (mode=%s, moe=%s, dense_min_dim=%d)",
        sm89_mode(),
        sm89_moe_mode(),
        _dense_min_dim(),
    )
