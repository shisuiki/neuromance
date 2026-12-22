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

# Lazy TP4 IPC initialization guard.
_TP4_INIT_ATTEMPTED = False
_TP4_READY = False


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
                extra_include_paths=[csrc],
                watch_headers=[csrc / "sm70_volta_check.h"],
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
    # Target ~80-128 CTAs across (splits * q_tiles * num_reqs * num_kv_heads).
    g = max(1, num_q_heads // max(1, num_kv_heads))
    q_tot = q_per_req * g
    q_tiles = 1 if q_tot <= 32 else (q_tot + 63) // 64
    base_ctas = max(1, num_reqs * num_kv_heads * q_tiles)
    target_splits = (80 + base_ctas - 1) // base_ctas
    # Cap splits for short sliding windows (W=2048 -> up to 32 splits of 64 tokens
    # so B=1 SWA saturates 64/80 V100 SMs instead of 32/80).
    if 0 <= window_left <= 2048:
        eff_len = window_left + q_per_req
        if max_seq_len_hint is not None and max_seq_len_hint > 0:
            eff_len = min(eff_len, max_seq_len_hint)
        max_useful = max(1, (eff_len + 63) // 64)
        target_splits = min(target_splits, max_useful, 32)
    elif max_seq_len_hint is not None and max_seq_len_hint > 0:
        max_useful = max(1, (max_seq_len_hint + 255) // 256)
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
    """Initialize 4-rank NVLink P2P IPC mailbox for H=6656 TP4 DirectPush Sandwich Norm."""
    global _TP4_INIT_ATTEMPTED, _TP4_READY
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
            logger.info_once(
                "NEUROMANCE SM70 H=6656 TP4 DirectPush Sandwich Norm enabled (rank=%d, 6.5 MiB IPC).",
                tp_rank,
            )
        return ok
    except Exception as exc:
        logger.warning_once("Failed to init SM70 TP4 DirectPush Sandwich Norm: %s", exc)
        _TP4_INIT_ATTEMPTED = True
        _TP4_READY = False
        return False


def is_tp4_sandwich_ready() -> bool:
    return _TP4_READY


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
