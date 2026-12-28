# SPDX-License-Identifier: Apache-2.0
"""Shared runtime helpers for Q4S Volta (sm_70) EP=4 MoE engines (NVFP4 & GGUF/VQ68)."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

import torch
from torch import nn

from ._utils import env_bool, env_int
from .sm70_build import is_volta_device, is_volta_sm_at_least, load_pkg_sm70_ext

Q4S_E = 256
Q4S_E_LOCAL = 64
Q4S_TOPK = 8
Q4S_H = 2048
Q4S_I = 512
Q4S_N13 = 2 * Q4S_I  # 1024
Q4S_TP = 4
Q4S_SH_I = 128
MAX_FUSED_TOKENS = 8
MIN_FUSED_SMS = 80

_EXT_ROUTE_NAME = "q4s_ep4_route"

_DEVICE_SM70: dict[int, bool] = {}
_DEVICE_FUSED_OK: dict[int, bool] = {}
_EP4_HOT_DEPS: dict[str, Any] | None = None
_SHARED_OVERLAP_STATE: dict[int, dict[str, Any]] = {}


def is_ep4_overlap_shared_enabled() -> bool:
    """Overlap `shared_expert` on a dedicated aux stream against `router+route+MoE` in CUDA graphs."""
    raw = os.environ.get("Q4S_EP4_OVERLAP_SHARED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def ep4_shared_overlap_eager() -> bool:
    return os.environ.get("Q4S_EP4_OVERLAP_SHARED", "1").strip().lower() == "always"


def ep4_shared_smem_bytes() -> int:
    """Volta 52 KiB dynamic SMEM opt-in for SM-sharded Q8_0 `shared_expert` (0 = unsharded)."""
    if not env_bool("Q4S_UVA_SM_SPLIT", True):
        return 0
    return max(0, min(53248, env_int("Q4S_EP4_SHARED_SMEM", 53248)))


def ep4_shared_smem_max_m() -> int:
    """Max token count M using high-pri + 52 KiB SM-sharded aux stream (above uses pri=0, 0 B)."""
    return env_int("Q4S_EP4_SHARED_SMEM_MAX_M", 160, min_val=0)


def preallocate_ep4_shared_overlap_state(device: torch.device | str | int | None = None) -> dict[str, Any]:
    """Pre-allocate per-device aux streams + 64 per-layer CUDA events before graph capture."""
    dev, idx = device_index(device)
    state = _SHARED_OVERLAP_STATE.get(idx)
    if state is None:
        state = {
            "aux_hi": torch.cuda.Stream(device=dev, priority=-1),
            "aux_p0": torch.cuda.Stream(device=dev, priority=0),
            "ev_start": [torch.cuda.Event() for _ in range(64)],
            "ev_done": [torch.cuda.Event() for _ in range(64)],
        }
        _SHARED_OVERLAP_STATE[idx] = state
    return state


def run_shared_expert_overlapped(
    block: Any,
    x_c: torch.Tensor,
    *,
    m: int,
    use_q8_smem: bool = False,
) -> tuple[torch.Tensor, int]:
    """Run `block.shared_expert(x_c)` overlapped on aux stream during CUDA graph capture.

    Returns `(shared_out_contiguous, shared_ready_event_ptr)` where `shared_ready_event_ptr`
    is `0` when executed synchronously on the current stream (eager mode or disabled), or a
    `cudaEvent_t` integer pointer waited on right before `launch_combine` in C++.
    """
    capturing = torch.cuda.is_current_stream_capturing()
    if (
        not is_ep4_overlap_shared_enabled()
        or m <= MAX_FUSED_TOKENS
        or x_c.dtype != torch.float16
        or (not capturing and not ep4_shared_overlap_eager())
    ):
        sh = block.shared_expert(x_c)
        return (sh if sh.is_contiguous() else sh.contiguous()), 0

    _, dev_idx = device_index(x_c.device)
    state = _SHARED_OVERLAP_STATE.get(dev_idx)
    if state is None:
        if capturing:
            sh = block.shared_expert(x_c)
            return (sh if sh.is_contiguous() else sh.contiguous()), 0
        state = preallocate_ep4_shared_overlap_state(x_c.device)

    use_hi = m <= ep4_shared_smem_max_m()
    aux_stream: torch.cuda.Stream = state["aux_hi"] if use_hi else state["aux_p0"]
    smem = ep4_shared_smem_bytes() if (use_q8_smem and use_hi) else 0
    slot = int(getattr(block, "layer_idx", 0) or 0) % 64
    ev_start: torch.cuda.Event = state["ev_start"][slot]
    ev_done: torch.cuda.Event = state["ev_done"][slot]

    cur_stream = torch.cuda.current_stream(x_c.device)
    ev_start.record(cur_stream)
    x_c.record_stream(aux_stream)
    with torch.cuda.stream(aux_stream):
        aux_stream.wait_event(ev_start)
        if smem > 0:
            from .gguf_dense import q8_0_hmma_dyn_smem

            with q8_0_hmma_dyn_smem(smem):
                sh = block.shared_expert(x_c)
        else:
            sh = block.shared_expert(x_c)
        if not sh.is_contiguous():
            sh = sh.contiguous()
        ev_done.record(aux_stream)
    sh.record_stream(cur_stream)
    return sh, int(ev_done.cuda_event)

try:
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase as _QuantizeMethodBase,
    )
except Exception:

    class _QuantizeMethodBase:  # type: ignore[no-redef]
        uses_meta_device: bool = False


# ---------------------------------------------------------------------------
# CUDA extension loaders (exact sm_70 zero-spill flags, shared cache)
# ---------------------------------------------------------------------------


def load_ep4_ext(
    ext_name: str,
    cu_filename: str,
    *,
    watch_headers: Sequence[str] = (),
    verbose: bool = False,
    force_rebuild: bool = False,
) -> ModuleType:
    """Compile once (without --use_fast_math, exact sm_70 zero-spill launch bounds) and import."""
    return load_pkg_sm70_ext(
        ext_name,
        cu_filename,
        watch_headers=watch_headers,
        default_subdir=f"_build_{ext_name}",
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_70,code=sm_70",
            "-std=c++17",
            "--ptxas-options=-v",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        force_rebuild=force_rebuild,
        verbose=verbose,
    )


def load_ep4_route_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return load_ep4_ext(
        _EXT_ROUTE_NAME, "q4s_ep4_route.cu", verbose=verbose, force_rebuild=force_rebuild
    )


# ---------------------------------------------------------------------------
# Device capability helpers
# ---------------------------------------------------------------------------


def device_index(device: torch.device | str | int | None) -> tuple[torch.device, int]:
    dev = torch.device("cuda") if device is None else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    assert dev.type == "cuda" and dev.index is not None, f"Expected CUDA device, got {dev}"
    return dev, int(dev.index)


def is_sm70_device(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _DEVICE_SM70.get(idx)
    if ok is None:
        ok = is_volta_device(idx)
        _DEVICE_SM70[idx] = ok
    return ok


def is_fused_device_supported(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _DEVICE_FUSED_OK.get(idx)
    if ok is None:
        ok = is_volta_sm_at_least(MIN_FUSED_SMS, idx)
        _DEVICE_FUSED_OK[idx] = ok
    return ok


# ---------------------------------------------------------------------------
# Per-device scratch managers (CUDA-graph safe after preallocation)
# ---------------------------------------------------------------------------


def get_fused_scratch(
    store: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    label: str,
    prealloc_hint: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, idx = device_index(device)
    buf = store.get(idx)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{label} scratch buffer was not pre-allocated before CUDA graph capture; "
                f"call {prealloc_hint}(device) first."
            )
        logits = torch.empty((MAX_FUSED_TOKENS * (Q4S_E + 1),), dtype=torch.float32, device=dev)
        act = torch.empty(
            (MAX_FUSED_TOKENS * Q4S_TOPK * Q4S_I + MAX_FUSED_TOKENS * Q4S_SH_I,),
            dtype=torch.float16,
            device=dev,
        )
        counters = torch.zeros((2,), dtype=torch.int32, device=dev)
        buf = (logits, act, counters)
        store[idx] = buf
    return buf


def get_route_scratch(
    store: dict[int, dict[str, torch.Tensor]],
    device: torch.device,
    min_slots: int,
    *,
    prealloc_tokens: int,
    env_var: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, idx = device_index(device)
    entry = store.get(idx)
    if entry is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "q4s_ep4_route scratch buffer was not pre-allocated before CUDA graph capture; "
                "call preallocate_ep4_route_scratch(device) first."
            )
        init_slots = max(min_slots, prealloc_tokens * Q4S_TOPK)
        entry = {
            "counts": torch.zeros((Q4S_E_LOCAL,), dtype=torch.int32, device=dev),
            "base": torch.empty((Q4S_E_LOCAL,), dtype=torch.int32, device=dev),
            "meta": torch.empty((2,), dtype=torch.int32, device=dev),
            "rank": torch.empty((init_slots,), dtype=torch.int32, device=dev),
        }
        store[idx] = entry
    elif entry["rank"].numel() < min_slots:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"q4s_ep4_route rank scratch ({entry['rank'].numel()}) < {min_slots} during "
                f"CUDA graph capture; increase {env_var}."
            )
        rank = torch.empty((min_slots,), dtype=torch.int32, device=dev)
        return entry["counts"], entry["base"], entry["meta"], rank
    return entry["counts"], entry["base"], entry["meta"], entry["rank"]


def get_prefill_scratch(
    store: dict[int, dict[str, torch.Tensor]],
    device: torch.device,
    n13: int,
    h: int,
    inter: int,
    e_local: int,
    num_slots: int,
    mode: int,
    combine: bool,
    *,
    label: str,
    prealloc_hint: str,
    env_var: str,
    inv_perm_in_mode5: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    dev, idx = device_index(device)
    entry = store.get(idx)
    if entry is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{label} scratch was not pre-allocated before CUDA graph capture; "
                f"call {prealloc_hint}(device) first."
            )
        entry = {}
        store[idx] = entry

    def _ensure(key: str, need: int, dtype: torch.dtype, zero: bool = False) -> torch.Tensor:
        buf = entry.get(key)
        if buf is None or buf.numel() < need:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"{label} scratch {key!r} too small ({0 if buf is None else buf.numel()} < {need}) "
                    f"during CUDA graph capture; increase {env_var}."
                )
            new_buf = (
                torch.zeros((need,), dtype=dtype, device=dev)
                if zero
                else torch.empty((need,), dtype=dtype, device=dev)
            )
            if buf is None:
                entry[key] = new_buf
            return new_buf
        return buf

    wb0 = _ensure("w_buf0", (n13 * h) if mode == 5 else 1, torch.float16)
    need_tiles = max((num_slots // 8 + 2 * e_local + 4) * 4, 2048)
    tile_desc = _ensure("tile_desc", need_tiles, torch.int32)
    tile_count = _ensure("tile_count", 4, torch.int32)
    inter_buf = _ensure("inter_buf", (num_slots * inter) if mode != 5 else 1, torch.float16)
    y2_buf = _ensure("y2_buf", (num_slots * h) if (mode != 5 and combine) else 1, torch.float16)
    need_inv = num_slots if (combine and (inv_perm_in_mode5 or mode != 5)) else 1
    inv_perm = _ensure("inv_perm", need_inv, torch.int32)
    need_e = max(e_local, Q4S_E_LOCAL)
    counts = _ensure("counts", need_e, torch.int32, zero=True)
    base = _ensure("base", need_e, torch.int32)
    return wb0, tile_desc, tile_count, inter_buf, y2_buf, inv_perm, counts, base


def select_and_route_ep4_common(
    logits: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    topk: int,
    is_padding: torch.Tensor | None,
    *,
    return_local_counts: bool,
    small_m_max: int,
    get_route_scratch_fn: Callable[
        [torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Fused FP32 softmax + top-k + renormalize + zero-sync EP=4 bucket sort (`q4s_ep4_route.cu`)."""
    ext = load_ep4_route_ext()
    if logits.dtype != torch.float32:
        logits = logits.float()
    logits = logits.contiguous()

    tokens = int(logits.shape[0])
    e_local = int(expert_hi - expert_lo)
    s_total = tokens * int(topk)
    g_cap = min(s_total, e_local) if tokens > 0 else 0
    dev = logits.device

    ids = torch.empty((tokens, topk), dtype=torch.int32, device=dev)
    weights = torch.empty((s_total,), dtype=torch.float32, device=dev)
    src2dst = torch.empty((s_total,), dtype=torch.int32, device=dev)
    perm = torch.empty((s_total,), dtype=torch.int32, device=dev)
    gids = torch.empty((max(g_cap, 1),), dtype=torch.int32, device=dev)
    goff = torch.empty((max(g_cap, 1) + 1,), dtype=torch.int32, device=dev)
    local_counts = (
        torch.zeros((e_local,), dtype=torch.int32, device=dev) if return_local_counts else None
    )
    if tokens == 0:
        goff.zero_()
        return ids, weights, src2dst, perm, gids[:0], goff[:1], local_counts

    need_rank = not (tokens <= small_m_max and topk == 8)
    counts, base, meta, rank_buf = get_route_scratch_fn(dev, s_total if need_rank else 1)
    pad = is_padding.contiguous() if is_padding is not None else None

    ext.q4s_ep4_select_and_route(
        logits,
        pad,
        ids,
        weights,
        src2dst,
        perm,
        gids,
        goff,
        local_counts,
        counts,
        base,
        meta,
        rank_buf,
        int(topk),
        int(expert_lo),
        int(expert_hi),
    )
    return ids, weights, src2dst, perm, gids, goff, local_counts


# ---------------------------------------------------------------------------
# Cached prefill hot-path vLLM symbols, padding lookup, shared-expert & RS-IPC
# ---------------------------------------------------------------------------


def get_ep4_hot_deps() -> dict[str, Any]:
    """Lazily resolve vLLM prefill hot-path symbols once (avoids 200+ imports/step across 40 layers)."""
    global _EP4_HOT_DEPS
    if _EP4_HOT_DEPS is not None:
        return _EP4_HOT_DEPS

    from vllm import _custom_ops as ops
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.qwen4_exp.nvidia.sm70_hcx import (
        HCX_BATCH_M,
        can_defer_ll_allreduce,
        hc_prefill_sequence_parallel_active,
    )

    wait_hc_ag = None
    pop_pending_gl = None
    try:
        from vllm._sm70_flashnext_prefill_ops import (
            pop_pending_shared_gate_logits as _pop_gl,
            wait_hc_ag_peers_if_needed as _wait_ag,
        )

        wait_hc_ag = _wait_ag
        pop_pending_gl = _pop_gl
    except Exception:
        pass

    skinny_max_chunk = 2048
    get_skinny_ws = None
    try:
        from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
            _SKINNY_PREFILL_MAX_CHUNK as _smc,
            _get_skinny_prefill_ws as _gsw,
        )

        skinny_max_chunk = min(int(_smc), 2048)
        get_skinny_ws = _gsw
    except Exception:
        pass

    unquant_cls = None
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod as _ulm

        unquant_cls = _ulm
    except Exception:
        pass

    cur_rt_res = None
    try:
        from vllm.runtime_resources import current_runtime_resources as _crr

        cur_rt_res = _crr
    except Exception:
        pass

    skip_padding = False
    get_fc = None
    is_fc_avail = None
    try:
        import vllm.envs as envs
        from vllm.forward_context import get_forward_context, is_forward_context_available

        skip_padding = bool(getattr(envs, "VLLM_MOE_SKIP_PADDING", False))
        get_fc = get_forward_context
        is_fc_avail = is_forward_context_available
    except Exception:
        pass

    try:
        from vllm.platforms.sm70_moe import ensure_sm70_moe_loaded

        ensure_sm70_moe_loaded()
    except Exception:
        pass

    _EP4_HOT_DEPS = {
        "ops": ops,
        "tp_all_reduce": tensor_model_parallel_all_reduce,
        "hcx_batch_m": int(HCX_BATCH_M),
        "can_defer_ll_ar": can_defer_ll_allreduce,
        "hc_sp_active": hc_prefill_sequence_parallel_active,
        "wait_hc_ag": wait_hc_ag,
        "pop_pending_gl": pop_pending_gl,
        "skinny_max_chunk": skinny_max_chunk,
        "get_skinny_ws": get_skinny_ws,
        "has_skinny_op": hasattr(torch.ops._C, "skinny_moe_qpn_prefill_sm70")
        and get_skinny_ws is not None,
        "unquant_cls": unquant_cls,
        "cur_rt_res": cur_rt_res,
        "skip_padding": skip_padding,
        "get_fc": get_fc,
        "is_fc_avail": is_fc_avail,
    }
    return _EP4_HOT_DEPS


def current_is_padding(deps: dict[str, Any] | None = None) -> torch.Tensor | None:
    """Return active forward-context `is_padding` mask when `VLLM_MOE_SKIP_PADDING` is enabled."""
    d = _EP4_HOT_DEPS if deps is None else deps
    if d is not None:
        if d["skip_padding"] and d["is_fc_avail"] is not None and d["is_fc_avail"]():
            return getattr(d["get_fc"](), "is_padding", None)
        return None
    try:
        import vllm.envs as envs
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if getattr(envs, "VLLM_MOE_SKIP_PADDING", False) and is_forward_context_available():
            return getattr(get_forward_context(), "is_padding", None)
    except Exception:
        pass
    return None


def maybe_all_reduce_partial(
    out: torch.Tensor,
    rows: int,
    deps: dict[str, Any],
    *,
    prestaged: bool = False,
) -> torch.Tensor:
    if (
        prestaged
        or 0 < rows <= deps["hcx_batch_m"]
        or deps["hc_sp_active"]()
        or deps["can_defer_ll_ar"](rows)
    ):
        return out
    return deps["tp_all_reduce"](out)


def run_shared_expert_deferred_gate(
    shared_mlp: Any,
    x_c: torch.Tensor,
    pop_pending_gl: Any,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Run `shared_expert` with deferred sigmoid gate multiply, returning `(sh, pending_gl)`."""
    if shared_mlp is None:
        return None, None
    prev_defer = bool(getattr(shared_mlp, "_fn_defer_gate_to_moe", False))
    shared_mlp._fn_defer_gate_to_moe = True
    try:
        sh = shared_mlp(x_c)
    finally:
        shared_mlp._fn_defer_gate_to_moe = prev_defer
    pending_gl: torch.Tensor | None = None
    if isinstance(sh, torch.Tensor):
        if not sh.is_contiguous():
            sh = sh.contiguous()
        if pop_pending_gl is not None:
            down_w = getattr(getattr(shared_mlp, "down_proj", None), "weight", None)
            if isinstance(down_w, torch.Tensor):
                pending_gl = pop_pending_gl(x_c.device.index or 0, int(down_w.data_ptr()))
                if pending_gl is not None and not pending_gl.is_contiguous():
                    pending_gl = pending_gl.contiguous()
    return sh, pending_gl


def try_acquire_rs_ipc_view(
    rows: int,
    is_peer_consumer: bool,
    deps: dict[str, Any],
) -> tuple[Any, torch.Tensor, int] | None:
    """Acquire next HC prefill peer RS-IPC view for direct zero-copy prestaging if active."""
    if rows < 320 or not is_peer_consumer or deps["cur_rt_res"] is None:
        return None
    if not deps["hc_sp_active"]():
        return None
    resources = deps["cur_rt_res"]()
    owner = resources.get("hc_prefill_peer") if resources is not None else None
    if owner is None or not getattr(owner, "p2p_enabled", False):
        return None
    padded_rows = ((rows + 3) // 4) * 4
    ipc_view = owner.get_next_rs_view(padded_rows)
    if ipc_view is None:
        return None
    return owner, ipc_view, padded_rows


def finalize_rs_ipc_view(owner: Any, ipc_view: torch.Tensor, rows: int) -> torch.Tensor:
    out = ipc_view[:rows]
    owner.mark_rs_prestaged(int(out.data_ptr()), 0, True, int(ipc_view.data_ptr()), False)
    return out


# ---------------------------------------------------------------------------
# Custom-op registration, runner/quant stubs, activation & block init
# ---------------------------------------------------------------------------


def register_vllm_custom_ops(
    specs: Sequence[tuple[str, str, Callable[..., Any], Callable[..., Any]]],
) -> None:
    """Register `(op_name, schema, impl_fn, fake_fn)` into `torch.ops.vllm` idempotently."""
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        for op_name, _schema, impl_fn, fake_fn in specs:
            if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, op_name)):
                direct_register_custom_op(op_name=op_name, op_func=impl_fn, fake_impl=fake_fn)
    except Exception:
        lib = torch.library.Library("vllm", "FRAGMENT")
        for op_name, schema, impl_fn, fake_fn in specs:
            if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, op_name)):
                lib.define(schema)
                lib.impl(op_name, impl_fn, "CUDA")
                lib.impl(op_name, fake_fn, "Meta")


class Ep4RunnerStub:
    """Minimal runner shim so `enable_sm70_ll_partial_hc` wires all HC4 modules."""

    def __init__(self) -> None:
        self.output_transform: Any = None
        self._fused_output_is_reduced: bool = False


class Ep4QuantMethod(_QuantizeMethodBase):
    """Bridges EP4 expert modules into vLLM's `process_weights_after_loading` lifecycle."""

    uses_meta_device: bool = False

    def __init__(self, experts_cls: type[nn.Module]) -> None:
        self._experts_cls = experts_cls

    def create_weights(self, layer: nn.Module, *weight_args: Any, **extra_weight_attrs: Any) -> None:
        return

    def apply(self, layer: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        return layer(*args, **kwargs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if isinstance(layer, self._experts_cls):
            layer.process_weights_after_loading()


def should_activate_q4s_ep4_common(
    vllm_config: Any,
    prefix: str,
    *,
    enabled: bool,
) -> bool:
    """Common Q4S EP=4 SM70 eligibility checks shared by NVFP4 and GGUF/VQ68 MoE."""
    if not enabled or prefix.startswith("mtp.") or ".mtp." in prefix:
        return False
    try:
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.distributed import get_tensor_model_parallel_world_size

        if rocm_aiter_ops.is_fusion_moe_shared_experts_enabled():
            return False
        tp_size = get_tensor_model_parallel_world_size()
    except Exception:
        return False

    if tp_size != Q4S_TP or not is_sm70_device():
        return False

    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    config = getattr(model_config, "hf_text_config", None)
    if config is None or parallel_config is None:
        return False

    if (
        getattr(parallel_config, "enable_expert_parallel", False)
        or getattr(model_config, "dtype", None) != torch.float16
        or getattr(parallel_config, "use_sequence_parallel_moe", False)
        or getattr(parallel_config, "enable_eplb", False)
    ):
        return False
    eplb_cfg = getattr(parallel_config, "eplb_config", None)
    if int(getattr(eplb_cfg, "num_redundant_experts", 0) or 0) != 0:
        return False

    return (
        int(getattr(config, "num_experts", 0) or 0) == Q4S_E
        and int(getattr(config, "num_experts_per_tok", 0) or 0) == Q4S_TOPK
        and int(getattr(config, "hidden_size", 0) or 0) == Q4S_H
        and int(getattr(config, "moe_intermediate_size", 0) or 0) == Q4S_I
        and str(getattr(config, "hidden_act", "silu") or "silu").lower() == "silu"
        and getattr(config, "norm_topk_prob", None) is not False
    )


def import_ep4_block_vllm_syms() -> dict[str, Any] | None:
    """Import vLLM symbols required to wrap `Qwen4ExpSparseMoeBlock`, or return None."""
    try:
        from vllm.distributed import (
            get_ep_group,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            tensor_model_parallel_all_reduce,
        )
        from vllm.model_executor.layers.linear import ReplicatedLinear

        try:
            from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP as Qwen3NextMLP
        except ImportError:
            from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP as Qwen3NextMLP
        from vllm.model_executor.models.utils import extract_layer_index
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock
    except Exception:
        return None
    try:
        from vllm.config.execution_policy import layer_policy
    except ImportError:
        layer_policy = None
    return {
        "layer_policy": layer_policy,
        "get_ep_group": get_ep_group,
        "get_tp_rank": get_tensor_model_parallel_rank,
        "get_tp_size": get_tensor_model_parallel_world_size,
        "tp_all_reduce": tensor_model_parallel_all_reduce,
        "ReplicatedLinear": ReplicatedLinear,
        "Qwen3NextMLP": Qwen3NextMLP,
        "extract_layer_index": extract_layer_index,
        "Qwen4ExpSparseMoeBlock": Qwen4ExpSparseMoeBlock,
    }


def init_ep4_moe_block_common(
    block: Any,
    vllm_config: Any,
    prefix: str,
    reduce_results: bool,
    syms: dict[str, Any],
) -> tuple[Any, int]:
    """Initialize common `Qwen4ExpSparseMoeBlock` attributes, gate, and `shared_expert`."""
    block._sm70_partial_output = not reduce_results
    nn.Module.__init__(block)
    config = vllm_config.model_config.hf_text_config
    quant_config = vllm_config.quant_config

    block.layer_idx = syms["extract_layer_index"](prefix)
    block.tp_size = syms["get_tp_size"]()
    block.ep_group = syms["get_ep_group"]().device_group
    block.ep_rank = syms["get_ep_group"]().rank_in_group
    block.ep_size = block.ep_group.size()
    block.n_routed_experts = config.num_experts
    block.is_sequence_parallel = False
    block.enable_eplb = False

    block.n_logical_experts = block.n_routed_experts
    block.n_redundant_experts = 0
    block.n_physical_experts = block.n_logical_experts
    block.n_local_physical_experts = block.n_physical_experts // block.tp_size
    tp_rank = syms["get_tp_rank"]()
    block.physical_expert_start = tp_rank * block.n_local_physical_experts
    block.physical_expert_end = block.physical_expert_start + block.n_local_physical_experts
    block.n_shared_experts = int(config.shared_expert_intermediate_size > 0)

    ReplicatedLinear = syms["ReplicatedLinear"]
    block.gate = ReplicatedLinear(
        config.hidden_size,
        config.num_experts,
        bias=False,
        quant_config=None,
        prefix=f"{prefix}.gate",
    )
    block.shared_expert_gate = ReplicatedLinear(
        config.hidden_size,
        1,
        bias=False,
        quant_config=None,
        prefix=f"{prefix}.shared_expert_gate",
    )

    if config.shared_expert_intermediate_size <= 0:
        block.shared_expert = None
    else:
        Qwen3NextMLP = syms["Qwen3NextMLP"]
        sh_kwargs: dict[str, Any] = {
            "hidden_size": config.hidden_size,
            "intermediate_size": config.shared_expert_intermediate_size,
            "hidden_act": config.hidden_act,
            "quant_config": quant_config,
            "reduce_results": False,
            "expert_gate": block.shared_expert_gate,
            "prefix": f"{prefix}.shared_expert",
        }
        if "is_sequence_parallel" in inspect.signature(Qwen3NextMLP.__init__).parameters:
            sh_kwargs["is_sequence_parallel"] = False
        block.shared_expert = Qwen3NextMLP(**sh_kwargs)
        lp = syms["layer_policy"]
        if lp is not None and (
            lp().value("disable_shared_moe_overlap") or not lp().shared_moe_overlap
        ):
            block.shared_expert._vllm_disable_shared_experts_stream = True

    return config, int(tp_rank)


def use_sm70_decode_graph() -> bool:
    try:
        from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics

        return bool(use_sm70_decode_graph_semantics())
    except Exception:
        return False
