# SPDX-License-Identifier: Apache-2.0
"""AOT/JIT loader, workspace pool, and custom ops for NEUROMANCE SM70 Muse-Glimmer + DFlash2 kernels."""

from __future__ import annotations

import os
import threading
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms.volta import find_csrc_root, is_volta_gpu, load_sm70_ext
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_EXT_NAME = "_neuromance_sm70_muse_C"
_LOAD_LOCK = threading.Lock()
_EXT: Any = None
_FAILED = False

# Preallocated Split-K workspace per device (16 MiB total: max_rh_splits = 32768).
_SPLITK_MAX_RH_SPLITS = 32768
_SPLITK_WS: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

# Lazy TP4 IPC initialization guards (6.5 MiB DirectPush + 52 MiB 80-SM ARN).
_TP4_INIT_ATTEMPTED = False
_TP4_READY = False
_TP4_DP_ARGS: tuple[int, int, int, int, int, int] | None = None
_TP4_ARN_READY = False


def is_sm70_muse_enabled() -> bool:
    flag = os.environ.get("NEUROMANCE_SM70_MUSE", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_volta_gpu()


def ensure_sm70_muse_loaded(*, force_rebuild: bool = False, verbose: bool = False) -> Any | None:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_muse_C`."""
    global _EXT, _FAILED
    if _EXT is not None and not force_rebuild:
        return _EXT
    if (_FAILED and not force_rebuild) or not is_sm70_muse_enabled():
        return None

    with _LOAD_LOCK:
        if _EXT is not None and not force_rebuild:
            return _EXT
        try:
            csrc = find_csrc_root()
            src = csrc / "sm70_muse" / "sm70_muse_kernels.cu"
            if not src.is_file():
                _FAILED = True
                return None
            rebuild = force_rebuild or os.environ.get("NEUROMANCE_SM70_MUSE_REBUILD") == "1"
            logger.info_once(
                "Loading NEUROMANCE native sm_70 Muse-Glimmer/DFlash2 extension (%s)",
                _EXT_NAME,
            )
            _EXT = load_sm70_ext(
                name=_EXT_NAME,
                sources=[src],
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_70,code=sm_70",
                    "--use_fast_math",
                ],
                extra_cflags=["-O3"],
                extra_include_paths=[csrc, csrc / "sm70_muse", csrc / "sm70_vq"],
                watch_headers=[
                    csrc / "sm70_volta_check.h",
                    csrc / "sm70_vq" / "sm70_tp4_dp_h6656.cuh",
                    csrc / "sm70_muse" / "sm70_tp4_arn_h6656.cuh",
                    csrc / "sm70_muse" / "sm70_attn_mq_d128.cuh",
                ],
                is_python_module=True,
                force_rebuild=rebuild,
                verbose=verbose,
            )
            return _EXT
        except Exception as exc:
            logger.warning_once("Failed to load %s: %s", _EXT_NAME, exc)
            _FAILED = True
            return None


def get_splitk_workspace(
    device: torch.device, needed_rh_splits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _SPLITK_WS.get(dev_idx)
    if ws is not None and ws[1].numel() >= needed_rh_splits:
        return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    cap = max(needed_rh_splits, _SPLITK_MAX_RH_SPLITS)
    part_o = torch.empty((cap, 128), dtype=torch.float32, device=device)
    part_m = torch.empty((cap,), dtype=torch.float32, device=device)
    part_l = torch.empty((cap,), dtype=torch.float32, device=device)
    ws = (part_o, part_m, part_l)
    _SPLITK_WS[dev_idx] = ws
    return ws


def choose_splitk(
    num_reqs: int,
    q_per_req: int,
    num_q_heads: int,
    num_kv_heads: int,
    window_left: int,
    max_seq_len_hint: int | None = None,
) -> int:
    """Choose CUDA-graph-safe Split-K factor saturating 80 V100 SMs within 16 MiB workspace."""
    total_rh = num_reqs * q_per_req * num_q_heads
    if total_rh <= 0:
        return 1
    max_by_ws = max(1, _SPLITK_MAX_RH_SPLITS // total_rh)
    # Target ~160 CTAs for 64-thread HMMA FP8 attention (2 CTAs/SM on 80 V100 SMs).
    g = max(1, num_q_heads // max(1, num_kv_heads))
    q_tot = q_per_req * g
    q_tiles = 1 if q_tot <= 32 else (q_tot + 31) // 32
    base_ctas = max(1, num_reqs * num_kv_heads * q_tiles)
    target_splits = (160 + base_ctas - 1) // base_ctas
    # Cap splits for short sliding windows (W=2048 -> up to 32 splits of 64 tokens).
    if 0 <= window_left <= 2048:
        eff_len = window_left + q_per_req
        if max_seq_len_hint is not None and max_seq_len_hint > 0:
            eff_len = min(eff_len, max_seq_len_hint)
        max_useful = max(1, (eff_len + 63) // 64)
        target_splits = min(target_splits, max_useful, 32)
    elif max_seq_len_hint is not None and max_seq_len_hint > 0:
        max_useful = max(1, (max_seq_len_hint + 127) // 128)
        target_splits = min(target_splits, max_useful)
    return max(1, min(target_splits, max_by_ws, 64))


def sm70_grouped_attn_d128(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    *,
    q_per_req: int,
    window_left: int,
    causal: bool,
    softmax_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    max_seq_len_hint: int | None = None,
) -> bool:
    """Run native SM70 Split-K grouped multi-query paged attention (D=128).

    Returns True on success, False if unavailable.
    """
    ext = ensure_sm70_muse_loaded()
    if ext is None:
        return False
    num_reqs = int(seq_lens.shape[0])
    num_q_heads = int(q.shape[1])
    num_kv_heads = int(k_cache.shape[2])
    splits = choose_splitk(
        num_reqs,
        q_per_req,
        num_q_heads,
        num_kv_heads,
        window_left,
        max_seq_len_hint=max_seq_len_hint,
    )
    needed = num_reqs * q_per_req * num_q_heads * splits
    ws = get_splitk_workspace(q.device, needed) if splits > 1 else None
    if splits > 1 and ws is None:
        # Capturing without preallocated workspace: run single-split safely.
        splits = 1
    if ws is None:
        dummy = q.new_empty((1,), dtype=torch.float32)
        part_o = part_m = part_l = dummy
    else:
        part_o, part_m, part_l = ws
    ext.sm70_grouped_attn_d128(
        q.contiguous(),
        k_cache,
        v_cache,
        block_table.contiguous(),
        seq_lens.contiguous(),
        out,
        part_o,
        part_m,
        part_l,
        int(q_per_req),
        int(window_left),
        bool(causal),
        float(softmax_scale),
        float(k_scale),
        float(v_scale),
        int(splits),
    )
    return True


def init_tp4_sandwich_if_needed(device: torch.device) -> bool:
    """Initialize 4-rank NVLink P2P IPC pools for H=6656 TP4 DirectPush + 80-SM ARN."""
    global _TP4_INIT_ATTEMPTED, _TP4_READY, _TP4_DP_ARGS, _TP4_ARN_READY
    if _TP4_READY:
        return True
    if _TP4_INIT_ATTEMPTED:
        return False
    if os.environ.get("NEUROMANCE_MUSE_TP4_SANDWICH", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        _TP4_INIT_ATTEMPTED = True
        return False
    ext = ensure_sm70_muse_loaded()
    if ext is None:
        _TP4_INIT_ATTEMPTED = True
        return False
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            get_tp_group,
        )

        tp_size = get_tensor_model_parallel_world_size()
        if tp_size != 4:
            _TP4_INIT_ATTEMPTED = True
            return False
        tp_rank = get_tensor_model_parallel_rank()
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        local_handle = ext.tp4_sandwich_alloc_handle(int(dev_idx))
        tp_group = get_tp_group()
        handles: list[bytes] = [b""] * 4
        torch.distributed.all_gather_object(handles, local_handle, group=tp_group.cpu_group)
        ok = bool(ext.tp4_sandwich_init(int(tp_rank), handles, int(dev_idx)))
        _TP4_INIT_ATTEMPTED = True
        _TP4_READY = ok
        if ok:
            args = ext.tp4_dp_args()
            _TP4_DP_ARGS = (
                int(args[0]),
                int(args[1]),
                int(args[2]),
                int(args[3]),
                int(args[4]),
                int(args[5]),
            )
            # Also initialize 80-SM persistent ARN pool (52 MiB/rank) for M > 64 prefill!
            if os.environ.get("NEUROMANCE_MUSE_TP4_ARN", "1").strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            ):
                try:
                    arn_h = ext.tp4_arn_alloc_handle(int(dev_idx))
                    arn_hs: list[bytes] = [b""] * 4
                    torch.distributed.all_gather_object(arn_hs, arn_h, group=tp_group.cpu_group)
                    _TP4_ARN_READY = bool(ext.tp4_arn_init(int(tp_rank), arn_hs, int(dev_idx)))
                except Exception as arn_exc:
                    logger.warning_once("Failed to init SM70 TP4 ARN H=6656: %s", arn_exc)
                    _TP4_ARN_READY = False
            logger.info_once(
                "NEUROMANCE SM70 H=6656 TP4 DirectPush (6.5 MiB) + 80-SM ARN (%s, 52 MiB) enabled (rank=%d).",
                "ready" if _TP4_ARN_READY else "off",
                tp_rank,
            )
        return ok
    except Exception as exc:
        logger.warning_once("Failed to init SM70 TP4 DirectPush Sandwich Norm: %s", exc)
        _TP4_INIT_ATTEMPTED = True
        _TP4_READY = False
        _TP4_DP_ARGS = None
        _TP4_ARN_READY = False
        return False


def is_tp4_sandwich_ready() -> bool:
    return _TP4_READY


def get_tp4_dp_args() -> tuple[int, int, int, int, int, int] | None:
    return _TP4_DP_ARGS


def is_tp4_arn_ready() -> bool:
    return _TP4_ARN_READY


# ---------------------------------------------------------------------------
# TorchDynamo / CUDA-Graph safe custom ops
# ---------------------------------------------------------------------------


def _sm70_gemma_rmsnorm_impl(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    add_one: bool,
) -> torch.Tensor:
    ext = ensure_sm70_muse_loaded()
    if ext is None or not x.is_cuda or x.dtype != torch.float16 or (x.shape[-1] % 8) != 0:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = xf * inv
        if weight is not None:
            w = weight.float() + 1.0 if add_one else weight.float()
            y = y * w
        return y.to(x.dtype)
    xc = x.contiguous()
    out = torch.empty_like(xc)
    wc = weight.contiguous() if weight is not None else None
    ext.sm70_gemma_rmsnorm(xc, wc, out, float(eps), bool(add_one))
    return out


def _sm70_gemma_rmsnorm_fake(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    add_one: bool,
) -> torch.Tensor:
    del weight, eps, add_one
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="sm70_gemma_rmsnorm",
    op_func=_sm70_gemma_rmsnorm_impl,
    fake_impl=_sm70_gemma_rmsnorm_fake,
)


def _sm70_tp4_sandwich_h6656_impl(
    partial: torch.Tensor,
    res_in: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    pre_add_one: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = ensure_sm70_muse_loaded()
    pc = partial.contiguous()
    rc = res_in.contiguous()
    res_out = torch.empty_like(rc)
    norm_out = torch.empty_like(rc)
    m = pc.numel() // 6656
    if ext is not None and _TP4_READY and 0 < m <= 64:
        ext.sm70_tp4_sandwich_h6656(
            pc,
            rc,
            w_post.contiguous(),
            w_pre.contiguous(),
            res_out,
            norm_out,
            float(eps_post),
            float(eps_pre),
            bool(pre_add_one),
        )
        return res_out, norm_out
    if ext is not None and _TP4_ARN_READY and m >= 4:
        ext.sm70_tp4_arn_sandwich_h6656(
            pc,
            rc,
            w_post.contiguous(),
            w_pre.contiguous(),
            res_out,
            norm_out,
            float(eps_post),
            float(eps_pre),
            bool(pre_add_one),
            -1,
        )
        return res_out, norm_out
    from vllm.distributed import tensor_model_parallel_all_reduce

    reduced = tensor_model_parallel_all_reduce(pc).contiguous()
    if ext is not None and m > 0:
        ext.sm70_local_sandwich_h6656(
            reduced,
            rc,
            w_post.contiguous(),
            w_pre.contiguous(),
            res_out,
            norm_out,
            float(eps_post),
            float(eps_pre),
            bool(pre_add_one),
        )
        return res_out, norm_out
    # Pure torch fallback
    rf = reduced.float()
    post = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + eps_post) * (1.0 + w_post.float())).to(pc.dtype)
    res_out = rc + post
    nf = res_out.float()
    w2 = (1.0 + w_pre.float()) if pre_add_one else w_pre.float()
    norm_out = (nf * torch.rsqrt(nf.pow(2).mean(-1, keepdim=True) + eps_pre) * w2).to(pc.dtype)
    return res_out, norm_out


def _sm70_tp4_sandwich_h6656_fake(
    partial: torch.Tensor,
    res_in: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    pre_add_one: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del partial, w_post, w_pre, eps_post, eps_pre, pre_add_one
    return torch.empty_like(res_in), torch.empty_like(res_in)


direct_register_custom_op(
    op_name="sm70_tp4_sandwich_h6656",
    op_func=_sm70_tp4_sandwich_h6656_impl,
    fake_impl=_sm70_tp4_sandwich_h6656_fake,
)


def _sm70_muse_qk_rope_impl(
    qkvg: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    scale_query_by: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = ensure_sm70_muse_loaded()
    m = int(qkvg.shape[0])
    q_out = torch.empty((m, num_q_heads * 128), dtype=torch.float16, device=qkvg.device)
    k_out = torch.empty((m, num_kv_heads * 128), dtype=torch.float16, device=qkvg.device)
    assert ext is not None
    ext.sm70_muse_qk_rope(
        qkvg,
        positions,
        cos_sin,
        q_out,
        k_out,
        int(num_q_heads),
        int(num_kv_heads),
        float(eps),
        float(scale_query_by),
        bool(use_rope),
    )
    return q_out, k_out


def _sm70_muse_qk_rope_fake(
    qkvg: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    scale_query_by: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del positions, cos_sin, eps, scale_query_by, use_rope
    m = int(qkvg.shape[0])
    return (
        torch.empty((m, num_q_heads * 128), dtype=qkvg.dtype, device=qkvg.device),
        torch.empty((m, num_kv_heads * 128), dtype=qkvg.dtype, device=qkvg.device),
    )


direct_register_custom_op(
    op_name="sm70_muse_qk_rope",
    op_func=_sm70_muse_qk_rope_impl,
    fake_impl=_sm70_muse_qk_rope_fake,
)


def _sm70_sigmoid_mul_qkvg_impl(
    qkvg: torch.Tensor,
    attn_out: torch.Tensor,
    gate_offset: int,
) -> torch.Tensor:
    ext = ensure_sm70_muse_loaded()
    ac = attn_out.contiguous()
    out = torch.empty_like(ac)
    assert ext is not None
    ext.sm70_sigmoid_mul_qkvg(qkvg, ac, out, int(gate_offset))
    return out


def _sm70_sigmoid_mul_qkvg_fake(
    qkvg: torch.Tensor,
    attn_out: torch.Tensor,
    gate_offset: int,
) -> torch.Tensor:
    del qkvg, gate_offset
    return torch.empty_like(attn_out)


direct_register_custom_op(
    op_name="sm70_sigmoid_mul_qkvg",
    op_func=_sm70_sigmoid_mul_qkvg_impl,
    fake_impl=_sm70_sigmoid_mul_qkvg_fake,
)


# ---------------------------------------------------------------------------
# Phase A3: Fused QK-Norm + RoPE + FP8/FP16 Paged KV Cache Scatter
# ---------------------------------------------------------------------------
def _sm70_muse_qk_rope_cache_impl(
    qkvg: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    scale_query_by: float,
    use_rope: bool,
    layer_name: str,
) -> None:
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.utils.torch_utils import _resolve_layer_name
    from vllm.v1.attention.backends.flash_v100.kv_layout import split_paged_kv_cache

    ext = ensure_sm70_muse_loaded()
    assert ext is not None
    _, layer, kv_cache, slots = get_attention_context(_resolve_layer_name(layer_name))
    did_cache = False
    if slots is not None and kv_cache.numel() > 0:
        key_cache, value_cache = split_paged_kv_cache(kv_cache)
        common_ok = (
            key_cache.ndim == value_cache.ndim == 4
            and key_cache.shape == value_cache.shape
            and key_cache.shape[2:] == (num_kv_heads, 128)
            and key_cache.stride() == value_cache.stride()
            and key_cache.stride(3) == 1
            and slots.ndim == 1
            and slots.numel() >= qkvg.shape[0]
            and slots.dtype in (torch.int64, torch.int32)
        )
        if (
            common_ok
            and layer.kv_cache_dtype in ("fp8", "fp8_e4m3")
            and key_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
            and value_cache.dtype == key_cache.dtype
            and layer._k_scale.numel() == layer._v_scale.numel() == 1
        ):
            ext.sm70_muse_qk_rope_cache(
                qkvg.contiguous(),
                positions.contiguous(),
                cos_sin,
                q_out,
                k_out,
                slots.contiguous(),
                key_cache.view(torch.uint8),
                value_cache.view(torch.uint8),
                layer._k_scale,
                layer._v_scale,
                int(num_q_heads),
                int(num_kv_heads),
                float(eps),
                float(scale_query_by),
                bool(use_rope),
                True,
            )
            did_cache = True
        elif (
            common_ok
            and layer.kv_cache_dtype == "auto"
            and key_cache.dtype == value_cache.dtype == torch.float16
        ):
            dummy_s = qkvg.new_empty((1,), dtype=torch.float32)
            ext.sm70_muse_qk_rope_cache(
                qkvg.contiguous(),
                positions.contiguous(),
                cos_sin,
                q_out,
                k_out,
                slots.contiguous(),
                key_cache,
                value_cache,
                dummy_s,
                dummy_s,
                int(num_q_heads),
                int(num_kv_heads),
                float(eps),
                float(scale_query_by),
                bool(use_rope),
                False,
            )
            did_cache = True
    if not did_cache:
        ext.sm70_muse_qk_rope(
            qkvg,
            positions,
            cos_sin,
            q_out,
            k_out,
            int(num_q_heads),
            int(num_kv_heads),
            float(eps),
            float(scale_query_by),
            bool(use_rope),
        )
        if slots is not None and kv_cache.numel() > 0:
            q_sz = num_q_heads * 128
            kv_sz = num_kv_heads * 128
            v_slice = qkvg[:, q_sz + kv_sz : q_sz + 2 * kv_sz]
            layer.impl.do_kv_cache_update(  # type: ignore[attr-defined]
                layer,
                k_out.view(-1, num_kv_heads, 128),
                v_slice.view(-1, num_kv_heads, 128),
                kv_cache,
                slots,
            )


def _sm70_muse_qk_rope_cache_fake(
    qkvg: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    scale_query_by: float,
    use_rope: bool,
    layer_name: str,
) -> None:
    pass


direct_register_custom_op(
    op_name="sm70_muse_qk_rope_cache",
    op_func=_sm70_muse_qk_rope_cache_impl,
    fake_impl=_sm70_muse_qk_rope_cache_fake,
    mutates_args=["q_out", "k_out"],
)


# ---------------------------------------------------------------------------
# Phase A2+A3: Atomic Producer DirectPush + Consumer 1-Hop Sandwich Norm Ops
#   - M <= 64: 1-hop DirectPush (0 HBM partial write/read, 1 NVLink RTT!)
#   - M >  64: VQ GEMM + 80-SM persistent ARN Sandwich Norm (0 NCCL!)
# ---------------------------------------------------------------------------
def _sm70_muse_oproj_siggate_sandwich_impl(
    attn_out: torch.Tensor,
    qkvg: torch.Tensor,
    gate_offset: int,
    o_q8: torch.Tensor,
    o_d: torch.Tensor,
    group_size: int,
    res_in: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.platforms.sm70_vq import ensure_sm70_vq_loaded, vq8_linear

    ext = ensure_sm70_muse_loaded()
    vq = ensure_sm70_vq_loaded()
    ao = attn_out.contiguous()
    rc = res_in.contiguous()
    m = int(ao.shape[0])
    res_out = torch.empty_like(rc)
    norm_out = torch.empty_like(rc)

    # Measured 4x V100 sweet spot for o_proj SIG_GATE + 1-hop DP: M in [3, 12]
    # (beats 3-op path by +1.7..+2.5 us/layer; outside this range coalesced 2-hop / ARN wins).
    if ext is not None and _TP4_READY and _TP4_DP_ARGS is not None and 3 <= m <= 12:
        p0, p1, p2, p3, st_ptr, rank = _TP4_DP_ARGS
        vq.vq8_linear_siggate_dp(
            ao, qkvg.contiguous(), int(gate_offset), o_q8, o_d, int(group_size),
            p0, p1, p2, p3, st_ptr, rank,
        )
        ext.sm70_tp4_dp_sandwich_h6656(
            rc, w_post.contiguous(), w_pre.contiguous(), res_out, norm_out,
            float(eps_post), float(eps_pre), True,
        )
        return res_out, norm_out

    gated = torch.empty_like(ao)
    assert ext is not None
    ext.sm70_sigmoid_mul_qkvg(qkvg.contiguous(), ao, gated, int(gate_offset))
    partial = vq8_linear(gated, o_q8, o_d, group_size=group_size)
    return _sm70_tp4_sandwich_h6656_impl(
        partial, rc, w_post, w_pre, eps_post, eps_pre, True
    )


def _sm70_muse_oproj_siggate_sandwich_fake(
    attn_out: torch.Tensor,
    qkvg: torch.Tensor,
    gate_offset: int,
    o_q8: torch.Tensor,
    o_d: torch.Tensor,
    group_size: int,
    res_in: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(res_in), torch.empty_like(res_in)


direct_register_custom_op(
    op_name="sm70_muse_oproj_siggate_sandwich",
    op_func=_sm70_muse_oproj_siggate_sandwich_impl,
    fake_impl=_sm70_muse_oproj_siggate_sandwich_fake,
)


def _sm70_muse_down_vq6_sandwich_impl(
    mid: torch.Tensor,
    q4: torch.Tensor,
    q2: torch.Tensor,
    dm: torch.Tensor,
    group_size: int,
    res_in: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    pre_add_one: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.platforms.sm70_vq import ensure_sm70_vq_loaded, vq6_linear

    ext = ensure_sm70_muse_loaded()
    vq = ensure_sm70_vq_loaded()
    mc = mid.contiguous()
    rc = res_in.contiguous()
    m = int(mc.shape[0])
    res_out = torch.empty_like(rc)
    norm_out = torch.empty_like(rc)

    # Measured 4x V100 sweet spots for down_proj VQ6 1-hop DP:
    #   M in [10, 16] (+8.7 us) and M in [40, 64] (+2.0..+27.8 us).
    if (
        ext is not None
        and _TP4_READY
        and _TP4_DP_ARGS is not None
        and ((10 <= m <= 16) or (40 <= m <= 64))
    ):
        p0, p1, p2, p3, st_ptr, rank = _TP4_DP_ARGS
        vq.vq6_linear_dp(mc, q4, q2, dm, int(group_size), p0, p1, p2, p3, st_ptr, rank)
        ext.sm70_tp4_dp_sandwich_h6656(
            rc, w_post.contiguous(), w_pre.contiguous(), res_out, norm_out,
            float(eps_post), float(eps_pre), bool(pre_add_one),
        )
        return res_out, norm_out

    partial = vq6_linear(mc, q4, q2, dm, group_size=group_size)
    return _sm70_tp4_sandwich_h6656_impl(
        partial, rc, w_post, w_pre, eps_post, eps_pre, pre_add_one
    )


def _sm70_muse_down_vq6_sandwich_fake(
    mid: torch.Tensor,
    q4: torch.Tensor,
    q2: torch.Tensor,
    dm: torch.Tensor,
    group_size: int,
    res_in: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    pre_add_one: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(res_in), torch.empty_like(res_in)


direct_register_custom_op(
    op_name="sm70_muse_down_vq6_sandwich",
    op_func=_sm70_muse_down_vq6_sandwich_impl,
    fake_impl=_sm70_muse_down_vq6_sandwich_fake,
)


def _sm70_muse_down_vq8_sandwich_impl(
    mid: torch.Tensor,
    q8: torch.Tensor,
    d: torch.Tensor,
    group_size: int,
    res_in: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    pre_add_one: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.platforms.sm70_vq import ensure_sm70_vq_loaded, vq8_linear

    ext = ensure_sm70_muse_loaded()
    vq = ensure_sm70_vq_loaded()
    mc = mid.contiguous()
    rc = res_in.contiguous()
    m = int(mc.shape[0])
    res_out = torch.empty_like(rc)
    norm_out = torch.empty_like(rc)

    if ext is not None and _TP4_READY and _TP4_DP_ARGS is not None and 4 <= m <= 8:
        p0, p1, p2, p3, st_ptr, rank = _TP4_DP_ARGS
        vq.vq8_linear_dp(mc, q8, d, int(group_size), p0, p1, p2, p3, st_ptr, rank)
        ext.sm70_tp4_dp_sandwich_h6656(
            rc, w_post.contiguous(), w_pre.contiguous(), res_out, norm_out,
            float(eps_post), float(eps_pre), bool(pre_add_one),
        )
        return res_out, norm_out

    partial = vq8_linear(mc, q8, d, group_size=group_size)
    return _sm70_tp4_sandwich_h6656_impl(
        partial, rc, w_post, w_pre, eps_post, eps_pre, pre_add_one
    )


def _sm70_muse_down_vq8_sandwich_fake(
    mid: torch.Tensor,
    q8: torch.Tensor,
    d: torch.Tensor,
    group_size: int,
    res_in: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    pre_add_one: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(res_in), torch.empty_like(res_in)


direct_register_custom_op(
    op_name="sm70_muse_down_vq8_sandwich",
    op_func=_sm70_muse_down_vq8_sandwich_impl,
    fake_impl=_sm70_muse_down_vq8_sandwich_fake,
)
