# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 CUDA extension loader & runtime helpers for Inkling2 Tiered TS-QJL2(K6V4) Global KV."""

from __future__ import annotations

import hashlib
import os
from typing import Any

import torch

from ._attn_kv_quant_base import env_aligned_tile, env_flag_on, plan_and_alloc_decode_ws
from ._cuda_loader import get_linear_slots, load_ext
from .attn_rel_dec_cuda import preallocate_workspace as preallocate_dec_ws

_EXT: Any = None
_STAGE_WS_BY_DEV: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_PF_STAGED_WS_BY_DEV: dict[tuple[str, int | None], torch.Tensor] = {}
_PF_STAGED_WS_MAX_SUB_H = 32768
_REFINE_WS_BY_DEV: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
_DEDUP_WS_BY_DEV: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
_DEDUP_HT_SIZE = 32768
_DEDUP_MAX_UNIQUE = 6144
_ACTIVE_OWNERS: list[Any] = []
_PREALLOC_INSTALLED = False
_COW_HOOK_INSTALLED = False
_IN_PROFILE_ONLY = False

PT = 16
HALF_B = 40
SUB_BYTES = 2688
MAX_B = 256
MAX_PAGES_PER_SEQ = 8192  # supports up to 131,072 tokens/seq

HOST_PREC_NONE = 0
HOST_PREC_INT8 = 1   # 144 B/tok/h (128B sym int8 + 16B 4xFP32 group-32 scales)
HOST_PREC_FP16 = 2   # 256 B/tok/h (128 x FP16)
HOST_PREC_K6V4 = 3   # 2688 B / (16-tok sub_id, h) compact K6V4 slab

_PREC_NAMES = {
    HOST_PREC_NONE: "none",
    HOST_PREC_INT8: "int8",
    HOST_PREC_FP16: "fp16",
    HOST_PREC_K6V4: "k6v4",
}
_HOST_KV_TABLE = {
    "k6v4": (HOST_PREC_K6V4, HOST_PREC_K6V4),
    "compact": (HOST_PREC_K6V4, HOST_PREC_K6V4),
    "int8": (HOST_PREC_INT8, HOST_PREC_INT8),
    "i8": (HOST_PREC_INT8, HOST_PREC_INT8),
    "i8i8": (HOST_PREC_INT8, HOST_PREC_INT8),
    "q8": (HOST_PREC_INT8, HOST_PREC_INT8),
    "i8f16": (HOST_PREC_INT8, HOST_PREC_FP16),
    "k8v16": (HOST_PREC_INT8, HOST_PREC_FP16),
    "int8_fp16": (HOST_PREC_INT8, HOST_PREC_FP16),
    "f16i8": (HOST_PREC_FP16, HOST_PREC_INT8),
    "k16v8": (HOST_PREC_FP16, HOST_PREC_INT8),
    "fp16_int8": (HOST_PREC_FP16, HOST_PREC_INT8),
    "fp16": (HOST_PREC_FP16, HOST_PREC_FP16),
    "f16": (HOST_PREC_FP16, HOST_PREC_FP16),
    "f16f16": (HOST_PREC_FP16, HOST_PREC_FP16),
    "half": (HOST_PREC_FP16, HOST_PREC_FP16),
}


def host_plane_bytes(prec: int) -> int:
    return 256 if prec == HOST_PREC_FP16 else (144 if prec == HOST_PREC_INT8 else 0)


def host_sub_bytes(k_prec: int, v_prec: int) -> int:
    if k_prec == HOST_PREC_K6V4 or v_prec == HOST_PREC_K6V4:
        return SUB_BYTES
    return PT * (host_plane_bytes(k_prec) + host_plane_bytes(v_prec))


def prec_name(prec: int) -> str:
    return _PREC_NAMES.get(int(prec), str(prec))


def ts_qjl2_global_enabled() -> bool:
    return env_flag_on("INKLING_TS_QJL2", "0")


def ts_qjl2_top_frac_cfg() -> float:
    return max(0.0, min(1.0, float(os.environ.get("INKLING_TS_TOP_FRAC", "0.125") or "0.125")))


def ts_qjl2_sinks_cfg() -> int:
    return env_aligned_tile("INKLING_TS_SINKS", "64", PT)


def ts_qjl2_recent_cfg() -> int:
    return env_aligned_tile("INKLING_TS_RECENT", "256", PT)


def ts_qjl2_hot_mb_cfg() -> float:
    return float(os.environ.get("INKLING_TS_HOT_MB", "384") or "384")


def _parse_single_prec(raw: str, is_k: bool) -> int:
    s = raw.strip().lower()
    if s in ("k6", "v4", "k6v4", "compact"):
        return HOST_PREC_K6V4
    if s in ("int8", "i8", "q8", "8"):
        return HOST_PREC_INT8
    if s in ("fp16", "f16", "half", "16"):
        return HOST_PREC_FP16
    raise ValueError(
        f"attn_rel_ts_qjl2_cuda: unsupported host {'K' if is_k else 'V'} precision {raw!r} "
        "(expected k6v4|int8|fp16)"
    )


def ts_qjl2_refine_mode_cfg() -> str:
    """Return Stage-2b refinement mode: 'off', 'v', or 'kv'."""
    raw = (os.environ.get("INKLING_TS_REFINE", "") or "").strip().lower()
    if not raw or raw in ("0", "false", "no", "off", "none"):
        return "off"
    if raw in ("v", "fp16v", "v_only"):
        return "v"
    if raw in ("1", "true", "yes", "on", "kv", "fp16kv", "both"):
        return "kv"
    raise ValueError(f"attn_rel_ts_qjl2_cuda: unsupported INKLING_TS_REFINE={raw!r} (expected off|v|kv)")


def ts_qjl2_host_prec_cfg() -> tuple[int, int]:
    """Return (host_k_prec, host_v_prec) for the single zero-duplication Tier-2 Host slab."""
    rmode = ts_qjl2_refine_mode_cfg()
    kv_raw = (os.environ.get("INKLING_TS_HOST_KV", "") or "").strip().lower()
    k_raw = (os.environ.get("INKLING_TS_HOST_K", "") or "").strip().lower()
    v_raw = (os.environ.get("INKLING_TS_HOST_V", "") or "").strip().lower()

    if kv_raw:
        if kv_raw not in _HOST_KV_TABLE:
            raise ValueError(
                f"attn_rel_ts_qjl2_cuda: unsupported INKLING_TS_HOST_KV={kv_raw!r} "
                "(expected k6v4|int8|i8f16|f16i8|fp16)"
            )
        kp, vp = _HOST_KV_TABLE[kv_raw]
    elif k_raw or v_raw:
        default_p = "fp16" if rmode != "off" else "k6v4"
        kp = _parse_single_prec(k_raw or default_p, True)
        vp = _parse_single_prec(v_raw or default_p, False)
    else:
        kp, vp = (HOST_PREC_K6V4, HOST_PREC_K6V4) if rmode == "off" else (HOST_PREC_FP16, HOST_PREC_FP16)

    if (kp == HOST_PREC_K6V4) != (vp == HOST_PREC_K6V4):
        raise ValueError(
            "attn_rel_ts_qjl2_cuda: compact k6v4 host mode applies to both K and V; "
            "for mixed precision use int8 + fp16 (e.g. INKLING_TS_HOST_K=int8 INKLING_TS_HOST_V=fp16)"
        )
    if rmode != "off" and kp == HOST_PREC_K6V4:
        raise ValueError(
            f"attn_rel_ts_qjl2_cuda: INKLING_TS_REFINE={rmode!r} requires unified host precision "
            "(set INKLING_TS_HOST_KV=int8|i8f16|f16i8|fp16)"
        )
    return kp, vp


def ts_qjl2_refine_eps_cfg() -> float:
    return max(0.0, float((os.environ.get("INKLING_TS_REFINE_EPS", "") or "0.001").strip()))


def ts_qjl2_refine_max_k_cfg() -> int:
    return max(16, int((os.environ.get("INKLING_TS_REFINE_MAX_K", "") or "256").strip()))


def ts_qjl2_refine_dedup_enabled() -> bool:
    return (os.environ.get("INKLING_TS_REFINE_DEDUP", "1") or "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def layer_seeds(prefix: str, pass_idx: int, tp_rank: int) -> tuple[int, int, int]:
    hk = hashlib.sha256(f"ink.tsqjl2.K.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    hq = hashlib.sha256(f"ink.tsqjl2.QJL.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    hv = hashlib.sha256(f"ink.tsqjl2.V.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    return (
        int.from_bytes(hk[:4], "little"),
        int.from_bytes(hq[:4], "little"),
        int.from_bytes(hv[:4], "little"),
    )


def load_attn_rel_ts_qjl2_ext(verbose: bool = False) -> Any:
    """Build (if needed) and import `inkling_attn_rel_ts_qjl2` from `csrc/attn_rel_ts_qjl2.cu`."""
    global _EXT
    if _EXT is None:
        _EXT = load_ext("inkling_attn_rel_ts_qjl2", "attn_rel_ts_qjl2.cu", "attn_rel_ts_qjl2", verbose=verbose)
    return _EXT


def get_ts_linear_slots(num_tokens: int, device: torch.device) -> torch.Tensor:
    return get_linear_slots(num_tokens, device, tag="TS-QJL2 linear_slots")


def get_ts_stage_ws(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    ws = _STAGE_WS_BY_DEV.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attn_rel_ts_qjl2_cuda: stage workspace cannot be allocated inside capture")
        ws = (
            torch.empty((MAX_B * 2, MAX_PAGES_PER_SEQ), dtype=torch.float32, device=device),
            torch.empty((MAX_B * 2, MAX_PAGES_PER_SEQ), dtype=torch.int32, device=device),
            torch.empty((MAX_B * 2, MAX_PAGES_PER_SEQ), dtype=torch.int32, device=device),
        )
        _STAGE_WS_BY_DEV[key] = ws
    return ws


def get_ts_refine_ws(
    device: torch.device,
    min_tokens: int = 2048,
    min_max_k: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    ws = _REFINE_WS_BY_DEV.get(key)
    if ws is None or ws[5] < min_tokens or ws[6] < min_max_k:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"attn_rel_ts_qjl2_cuda: refine workspace too small ({min_tokens}, {min_max_k}) inside capture"
            )
        t_cap = max(min_tokens, ws[5] if ws is not None else 2048)
        k_cap = max(min_max_k, ws[6] if ws is not None else 256)
        new_ws = (
            torch.empty((t_cap, 6), dtype=torch.float32, device=device),
            torch.empty((t_cap * 2, k_cap, 4), dtype=torch.int32, device=device),
            torch.empty((t_cap * 2, k_cap, 3), dtype=torch.float32, device=device),
            torch.zeros((t_cap * 2 * 2,), dtype=torch.int32, device=device),
            torch.zeros((2,), dtype=torch.int64, device=device),
            t_cap,
            k_cap,
        )
        if ws is None:
            _REFINE_WS_BY_DEV[key] = new_ws
        return new_ws[:5]
    return ws[:5]


def get_ts_refine_dedup_ws(
    device: torch.device,
    min_tokens: int = 2048,
    min_max_k: int = 256,
    slot_bytes: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    need_bytes = _DEDUP_MAX_UNIQUE * max(16, int(slot_bytes))
    ws = _DEDUP_WS_BY_DEV.get(key)
    if ws is None or ws[6] < min_tokens or ws[7] < min_max_k or int(ws[5].numel()) < need_bytes:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attn_rel_ts_qjl2_cuda: refine dedup workspace too small inside capture")
        t_cap = max(min_tokens, ws[6] if ws is not None else 2048)
        k_cap = max(min_max_k, ws[7] if ws is not None else 256)
        new_ws = (
            torch.empty((t_cap * 2, k_cap), dtype=torch.int32, device=device),
            torch.full((_DEDUP_HT_SIZE,), -1, dtype=torch.int32, device=device),
            torch.empty((_DEDUP_HT_SIZE,), dtype=torch.int32, device=device),
            torch.empty((_DEDUP_MAX_UNIQUE,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.empty((need_bytes,), dtype=torch.uint8, device=device),
            t_cap,
            k_cap,
        )
        if ws is None:
            _DEDUP_WS_BY_DEV[key] = new_ws
        return new_ws[:6]
    return ws[:6]


def get_pass_seeds(owner_mod: Any, pass_idx: int) -> tuple[int, int, int]:
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    seeds = owner_mod._ts_seeds.get(eff_pass)
    if seeds is None:
        seeds = layer_seeds(owner_mod.prefix, eff_pass, owner_mod.tp_rank)
        owner_mod._ts_seeds[eff_pass] = seeds
    return seeds


def _clear_ts_pools(owner_mod: Any) -> None:
    pools = getattr(owner_mod, "_ts_pools", None)
    if isinstance(pools, dict):
        pools.clear()
    dummy = getattr(owner_mod, "_ts_dummy_passes", None)
    if isinstance(dummy, set):
        dummy.clear()


def _alloc_ts_pool_tuple(
    owner_mod: Any, key_cache: torch.Tensor, total_sub_h: int, n_sink: int, n_rec: int, n_cold: int
) -> tuple:
    ext = load_attn_rel_ts_qjl2_ext()
    dev = key_cache.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n_tot = n_sink + n_rec + n_cold
    host_k_prec = int(getattr(owner_mod, "_ts_host_k_prec", HOST_PREC_K6V4))
    host_v_prec = int(getattr(owner_mod, "_ts_host_v_prec", HOST_PREC_K6V4))
    h_sub_bytes = host_sub_bytes(host_k_prec, host_v_prec)
    return (
        ext.alloc_mapped_pinned_u8(total_sub_h * h_sub_bytes, idx),
        torch.empty((n_tot, SUB_BYTES), dtype=torch.uint8, device=dev),
        torch.full((total_sub_h,), -1, dtype=torch.int32, device=dev),
        torch.full((n_tot,), -1, dtype=torch.int32, device=dev),
        torch.zeros((n_tot,), dtype=torch.int64, device=dev),
        torch.zeros((n_tot,), dtype=torch.int32, device=dev),
        torch.zeros((8,), dtype=torch.int32, device=dev),
        torch.zeros((2,), dtype=torch.int64, device=dev),
        n_sink, n_rec, n_cold, host_k_prec, host_v_prec,
    )


def _ensure_dummy_ts_pool(owner_mod: Any, pass_idx: int, key_cache: torch.Tensor) -> tuple:
    """Minimal pool for `profile_only` CUDA graph estimation (avoids double-charging hot_mb)."""
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    pools = owner_mod._ts_pools
    dummy_passes = getattr(owner_mod, "_ts_dummy_passes", None)
    if dummy_passes is None:
        dummy_passes = set()
        owner_mod._ts_dummy_passes = dummy_passes
    total_sub_h = max(2, int(key_cache.shape[0]) * (int(key_cache.shape[1]) // PT) * 2)
    cur = pools.get(eff_pass)
    if cur is not None and eff_pass in dummy_passes and cur[2].numel() == total_sub_h:
        return cur
    res = _alloc_ts_pool_tuple(owner_mod, key_cache, total_sub_h, 4, 4, 8)
    pools[eff_pass] = res
    dummy_passes.add(eff_pass)
    return res


def ensure_ts_pool(
    owner_mod: Any,
    pass_idx: int,
    key_cache: torch.Tensor,
    max_num_seqs: int = 64,
) -> tuple:
    """Return per-(layer, pass) Tier-1/Tier-2 pool buffers (SINGLE non-duplicated host_slab)."""
    num_blocks = int(key_cache.shape[0])
    if num_blocks <= 32 or _IN_PROFILE_ONLY:
        return _ensure_dummy_ts_pool(owner_mod, pass_idx, key_cache)
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    pools = owner_mod._ts_pools
    dummy_passes = getattr(owner_mod, "_ts_dummy_passes", None)
    total_sub_h = num_blocks * (int(key_cache.shape[1]) // PT) * 2
    cur = pools.get(eff_pass)
    if (
        cur is not None
        and cur[2].numel() == total_sub_h
        and not (isinstance(dummy_passes, set) and eff_pass in dummy_passes)
    ):
        return cur
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("attn_rel_ts_qjl2_cuda: tiered pool cannot be allocated inside CUDA graph capture")
    n_owners = max(1, len(_ACTIVE_OWNERS))
    n_passes_per = 1 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else max(1, len(owner_mod.conv_states))
    n_tot = max(512, int((ts_qjl2_hot_mb_cfg() * (1 << 20)) / (n_owners * n_passes_per)) // SUB_BYTES)
    s_pages = (int(owner_mod._ts_sinks) // PT) * 2
    r_pages = ((int(owner_mod._ts_recent) // PT + 2) * 2) if int(owner_mod._ts_recent) > 0 else 0
    n_sink = min(n_tot // 8, max(16, max_num_seqs) * s_pages) if s_pages > 0 else 0
    n_rec = min(n_tot // 4, max(16, max_num_seqs) * r_pages) if r_pages > 0 else 0
    n_cold = max(128, n_tot - n_sink - n_rec)

    res = _alloc_ts_pool_tuple(owner_mod, key_cache, total_sub_h, n_sink, n_rec, n_cold)
    pools[eff_pass] = res
    if isinstance(dummy_passes, set):
        dummy_passes.discard(eff_pass)
    return res


def _get_pf_staged_ws(device: torch.device, total_sub_h: int) -> torch.Tensor:
    if total_sub_h <= 0:
        return torch.empty((0, SUB_BYTES), dtype=torch.uint8, device=device)
    if total_sub_h > _PF_STAGED_WS_MAX_SUB_H:
        return torch.empty((total_sub_h, SUB_BYTES), dtype=torch.uint8, device=device)
    key = (device.type, device.index)
    ws = _PF_STAGED_WS_BY_DEV.get(key)
    if ws is None or ws.shape[0] < total_sub_h:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"attn_rel_ts_qjl2_cuda: prefill staged_k6v4 workspace too small ({total_sub_h}) inside capture"
            )
        cap = min(_PF_STAGED_WS_MAX_SUB_H, ((max(total_sub_h, 2048) + 511) // 512) * 512)
        ws = torch.empty((cap, SUB_BYTES), dtype=torch.uint8, device=device)
        _PF_STAGED_WS_BY_DEV[key] = ws
    return ws[:total_sub_h]


# --------------------------------------------------------------- CoW block-copy mirroring helpers

def _resolve_owner_pass_kc(owner: Any, pass_idx: int, storage_ptrs) -> tuple[int, int] | None:
    _, kvc = owner._pass_cache(pass_idx)
    kvc = kvc[0] if isinstance(kvc, (list, tuple)) and kvc else kvc
    if not (isinstance(kvc, torch.Tensor) and kvc.numel() > 0):
        return None
    if storage_ptrs is not None and kvc.untyped_storage().data_ptr() not in storage_ptrs:
        return None
    kc, _ = owner._split_kv_cache(kvc)
    return int(kc.shape[0]), int(kc.shape[1])


def _expand_cow_pairs(copies, ratio: int, pool_num_blocks: int) -> tuple[list[int], list[int]]:
    srcs: list[int] = []
    dsts: list[int] = []
    for item in copies:
        s_blk = int(getattr(item, "src_block_id", item[0]))
        d_blk = int(getattr(item, "dst_block_id", item[1]))
        if s_blk < 0 or d_blk < 0 or s_blk == d_blk:
            continue
        for r in range(ratio):
            sp, dp = s_blk * ratio + r, d_blk * ratio + r
            if sp < pool_num_blocks and dp < pool_num_blocks:
                srcs.append(sp)
                dsts.append(dp)
    return srcs, dsts


def _mirror_ts_cow_pools(copies, num_blocks: int, storage_ptrs) -> None:
    ext = None
    by_key: dict[tuple[str, int | None, int, int], tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    for owner in _ACTIVE_OWNERS:
        for pass_idx, pool in list((getattr(owner, "_ts_pools", None) or {}).items()):
            if pool is None:
                continue
            dims = _resolve_owner_pass_kc(owner, pass_idx, storage_ptrs)
            if dims is None:
                continue
            pool_num_blocks, page = dims
            sub_h_per_blk = (page // PT) * 2
            host_slab, _, hot_map, hot_owner, hot_sig, _, _, _, _, _, _, hk, hv = pool
            if host_slab is None or pool_num_blocks <= 0 or sub_h_per_blk <= 0:
                continue
            if int(hot_map.numel()) != pool_num_blocks * sub_h_per_blk:
                continue
            ratio = (pool_num_blocks // num_blocks) if (num_blocks > 0 and pool_num_blocks % num_blocks == 0) else 1
            dev = hot_map.device
            key = (dev.type, dev.index, ratio, pool_num_blocks)
            tensors = by_key.get(key)
            if tensors is None:
                srcs, dsts = _expand_cow_pairs(copies, ratio, pool_num_blocks)
                tensors = (
                    (torch.tensor(srcs, dtype=torch.int32, device=dev), torch.tensor(dsts, dtype=torch.int32, device=dev))
                    if srcs
                    else (None, None)
                )
                by_key[key] = tensors
            if tensors[0] is None or tensors[1] is None:
                continue
            if ext is None:
                ext = load_attn_rel_ts_qjl2_ext()
            ext.ts_qjl2_copy_blocks(
                host_slab, hot_map, hot_owner, hot_sig, tensors[0], tensors[1],
                sub_h_per_blk, pool_num_blocks, host_sub_bytes(hk, hv),
            )


def _invalidate_exact_cow_pools(copies, num_blocks: int, storage_ptrs) -> None:
    try:
        from . import attn_rel_k6v4_cuda as _k6
        from . import attn_rel_k8v4_cuda as _k8
        exact_groups = (
            (_k6._ACTIVE_OWNERS, "_k6v4_pools", _k6.ETILE),
            (_k8._ACTIVE_OWNERS, "_k8v4_pools", _k8.ETILE),
        )
    except Exception:  # noqa: BLE001
        return
    by_key: dict[tuple[str, int | None, int, int], torch.Tensor | None] = {}
    for owners_list, pools_attr, etile in exact_groups:
        for owner in owners_list:
            for pass_idx, pool in list((getattr(owner, pools_attr, None) or {}).items()):
                if pool is None or pool[0] is None:
                    continue
                dims = _resolve_owner_pass_kc(owner, pass_idx, storage_ptrs)
                if dims is None:
                    continue
                pool_num_blocks, page = dims
                sub_per_blk = page // etile
                em = pool[0]
                if pool_num_blocks <= 0 or sub_per_blk <= 0 or int(em.numel()) != pool_num_blocks * sub_per_blk:
                    continue
                ratio = (pool_num_blocks // num_blocks) if (num_blocks > 0 and pool_num_blocks % num_blocks == 0) else 1
                dev = em.device
                key = (dev.type, dev.index, ratio, pool_num_blocks)
                if key not in by_key:
                    _, dsts_e = _expand_cow_pairs(copies, ratio, pool_num_blocks)
                    by_key[key] = torch.tensor(dsts_e, dtype=torch.int64, device=dev) if dsts_e else None
                dst_i64 = by_key[key]
                if dst_i64 is not None:
                    em.view(pool_num_blocks, sub_per_blk).index_fill_(0, dst_i64, -1)


def _mirror_v035_inkling_cow(copies, num_blocks: int, storage_ptrs=None) -> None:
    if not copies:
        return
    _mirror_ts_cow_pools(copies, num_blocks, storage_ptrs)
    _invalidate_exact_cow_pools(copies, num_blocks, storage_ptrs)


def install_cow_copy_blocks_hook() -> None:
    """Register PartialPrefixCache CoW block-copy hook for Inkling TS-QJL2, K6V4, and K8V4."""
    global _COW_HOOK_INSTALLED
    if _COW_HOOK_INSTALLED:
        return
    try:
        from vllm.v1.worker import utils as _wu
    except Exception:  # noqa: BLE001
        return
    reg_fn = getattr(_wu, "register_kv_cache_block_copy_hook", None)
    if not callable(reg_fn):
        return
    if not getattr(_wu, "_inkling_ts_v035_copy_registered", False):
        reg_fn(_mirror_v035_inkling_cow)
        _wu._inkling_ts_v035_copy_registered = True
    _COW_HOOK_INSTALLED = True


def _prealloc_ts_for_capture(mgr, is_profiling: bool) -> None:
    dev = torch.device(mgr.device) if not isinstance(mgr.device, torch.device) else mgr.device
    if dev.type != "cuda":
        return
    get_ts_linear_slots(8192, dev)
    get_ts_stage_ws(dev)
    preallocate_dec_ws(slots=65536, device=dev)
    if ts_qjl2_refine_mode_cfg() != "off":
        mk = ts_qjl2_refine_max_k_cfg()
        get_ts_refine_ws(dev, min_tokens=2048, min_max_k=mk)
        if ts_qjl2_refine_dedup_enabled():
            kp, vp = ts_qjl2_host_prec_cfg()
            sb = host_plane_bytes(kp) + host_plane_bytes(vp)
            if sb > 0 and (sb & 15) == 0:
                get_ts_refine_dedup_ws(dev, min_tokens=2048, min_max_k=mk, slot_bytes=sb)
    cfg = getattr(mgr, "vllm_config", None)
    mseqs = int(cfg.scheduler_config.max_num_seqs) if cfg is not None else 64
    for owner in _ACTIVE_OWNERS:
        n_p = 1 if (owner.elr_global_kv or not owner.pass_caches) else len(owner.conv_states)
        for p in range(n_p):
            get_pass_seeds(owner, p)
            _, kvc = owner._pass_cache(p)
            if isinstance(kvc, torch.Tensor) and kvc.numel() > 0:
                kc, _ = owner._split_kv_cache(kvc)
                if is_profiling or int(kc.shape[0]) <= 32:
                    _ensure_dummy_ts_pool(owner, p, kc)
                else:
                    ensure_ts_pool(owner, p, kc, mseqs)


def _patch_ts_model_runner_profile_guard() -> None:
    try:
        from vllm.v1.worker.gpu import model_runner as MR

        R = MR.GPUModelRunner
        if hasattr(R, "capture_model") and not getattr(R, "_inkling_ts_cm_patched", False):
            orig_cm = R.capture_model

            def capture_model(self, *a, **kw):
                global _IN_PROFILE_ONLY
                if not bool(kw.get("profile_only", False)):
                    return orig_cm(self, *a, **kw)
                prev_flag = _IN_PROFILE_ONLY
                _IN_PROFILE_ONLY = True
                try:
                    return orig_cm(self, *a, **kw)
                finally:
                    _IN_PROFILE_ONLY = prev_flag
                    for owner in _ACTIVE_OWNERS:
                        _clear_ts_pools(owner)
                    torch.cuda.empty_cache()

            R.capture_model = capture_model
            R._inkling_ts_cm_patched = True
    except Exception:
        pass


def register_ts_owner(owner_mod: Any) -> None:
    global _PREALLOC_INSTALLED
    if owner_mod not in _ACTIVE_OWNERS:
        _ACTIVE_OWNERS.append(owner_mod)
    install_cow_copy_blocks_hook()
    if _PREALLOC_INSTALLED:
        return
    try:
        from vllm.v1.worker.gpu import cudagraph_utils as CU

        M = CU.CudaGraphManager
        if not getattr(M, "_inkling_ts_prealloc", False):
            prev = M.capture

            def capture(self, *a, **kw):
                is_profiling = (
                    getattr(self, "_capture_mem_samples", None) is not None or _IN_PROFILE_ONLY
                )
                try:
                    _prealloc_ts_for_capture(self, is_profiling)
                except Exception:
                    pass
                try:
                    return prev(self, *a, **kw)
                finally:
                    if is_profiling:
                        for owner in _ACTIVE_OWNERS:
                            _clear_ts_pools(owner)

            M.capture = capture
            M._inkling_ts_prealloc = True
        _patch_ts_model_runner_profile_guard()
        _PREALLOC_INSTALLED = True
    except Exception:
        pass


# ------------------------------------------------------------------ Kernel launch wrappers

def ts_qjl2_scatter_write_cuda(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    *,
    pool: tuple,
    seed_k: int,
    seed_qjl: int,
    seed_v: int,
    positions: torch.Tensor | None = None,
    token_seq_lens: torch.Tensor | None = None,
    sinks: int = 64,
    recent: int = 256,
) -> None:
    (
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, _, n_sink, n_rec, _, host_k_prec, host_v_prec,
    ) = pool
    load_attn_rel_ts_qjl2_ext().ts_qjl2_scatter_write(
        k_in, v_in, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        kv_slot_mapping, positions, token_seq_lens,
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
        int(sinks), int(recent), int(n_sink), int(n_rec),
        int(seed_k), int(seed_qjl), int(seed_v), int(host_k_prec), int(host_v_prec),
    )


def rel_ts_qjl2_decode_attention_cuda(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    pool: tuple,
    seed_k: int,
    seed_qjl: int,
    seed_v: int,
    ts_sinks: int = 64,
    ts_recent: int = 256,
    top_frac: float = 0.125,
    num_splits: int = 0,
    track_stats: bool = False,
    refine_mode: str = "off",
    refine_eps: float = 0.001,
    refine_max_k: int = 256,
) -> None:
    T_total = q.shape[0]
    if T_total == 0:
        return
    num_splits, o_part, ml_part = plan_and_alloc_decode_ws(q, cache_seqlens, max_query_len, num_splits)
    p_sc, p_sl, p_mp = get_ts_stage_ws(q.device)
    (
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, hot_stats, n_sink, n_rec, n_cold,
        host_k_prec, host_v_prec,
    ) = pool
    rmode_i = 0 if refine_mode == "off" else (1 if refine_mode == "v" else 2)
    lse_buf = ref_meta = ref_p = ref_cnt = ref_stats = None
    dedup_args: tuple[Any, ...] = (None, None, None, None, None, None)
    if rmode_i > 0:
        min_toks = max(T_total, num_actual_tokens)
        lse_buf, ref_meta, ref_p, ref_cnt, rstats_t = get_ts_refine_ws(
            q.device, min_tokens=min_toks, min_max_k=int(refine_max_k)
        )
        ref_stats = rstats_t if track_stats else None
        sb_rt = host_plane_bytes(host_k_prec) + host_plane_bytes(host_v_prec)
        if num_actual_tokens >= 2 and ts_qjl2_refine_dedup_enabled() and sb_rt > 0 and (sb_rt & 15) == 0:
            dedup_args = get_ts_refine_dedup_ws(
                q.device, min_tokens=min_toks, min_max_k=int(refine_max_k), slot_bytes=sb_rt
            )
    load_attn_rel_ts_qjl2_ext().attn_rel_ts_qjl2_dec_forward(
        q, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        rel_logits, gate, sinks, out, block_table, cache_seqlens, cu_seqlens_q,
        o_part, ml_part, p_sc, p_sl, p_mp,
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
        hot_stats if track_stats else None,
        int(max_query_len), int(num_actual_tokens), float(softmax_scale), int(num_splits),
        int(ts_sinks), int(ts_recent), float(top_frac), int(n_sink), int(n_rec), int(n_cold),
        int(seed_k), int(seed_qjl), int(seed_v), int(host_k_prec), int(host_v_prec),
        int(rmode_i), float(refine_eps), int(refine_max_k),
        lse_buf, ref_meta, ref_p, ref_cnt, ref_stats, *dedup_args,
    )


def rel_ts_qjl2_prefill_wmma_cuda(
    q: torch.Tensor,
    r: torch.Tensor,
    rel_proj: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    pool: tuple,
    seed_k: int,
    seed_v: int,
    seq_lens_cpu: torch.Tensor | None = None,
) -> None:
    if num_actual_tokens <= 0 or q.shape[0] == 0 or cache_seqlens.numel() == 0:
        return
    host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, _, _, _, _, _, _, host_k_prec, host_v_prec = pool
    n_reqs = int(cache_seqlens.numel())
    if seq_lens_cpu is not None and int(seq_lens_cpu.numel()) >= n_reqs:
        sl_list = seq_lens_cpu[:n_reqs].to(dtype=torch.int32).tolist()
    else:
        sl_list = cache_seqlens.to(dtype=torch.int32).tolist()
    cu_list = [0]
    total_subs = 0
    for sl in sl_list:
        if sl > 0:
            total_subs += (sl + PT - 1) // PT
        cu_list.append(total_subs)
    cu_sub_offsets = torch.tensor(cu_list, dtype=torch.int32, device=q.device)
    staged_k6v4 = _get_pf_staged_ws(q.device, total_subs * 2)
    load_attn_rel_ts_qjl2_ext().attn_rel_ts_qjl2_pf_wmma_forward(
        q, r, rel_proj, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
        gate, sinks, out, block_table, cache_seqlens, cu_seqlens_q,
        int(max_query_len), int(num_actual_tokens), float(softmax_scale),
        int(seed_k), int(seed_v), staged_k6v4, cu_sub_offsets,
        int(host_k_prec), int(host_v_prec),
    )


def dfly2_ts_qjl2_ctx_attn_cuda(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_all: torch.Tensor,
    out: torch.Tensor,
    lse_out: torch.Tensor | None,
    block_table: torch.Tensor,
    ctx_lens: torch.Tensor,
    anchor_pos: torch.Tensor,
    o_part: torch.Tensor,
    ml_part: torch.Tensor,
    *,
    Q: int,
    slot_fixed: int,
    softmax_scale: float,
    num_splits: int,
    pool: tuple,
    seed_k: int,
    seed_qjl: int,
    seed_v: int,
    ts_sinks: int = 64,
    ts_recent: int = 256,
    top_frac: float = 0.125,
) -> None:
    p_sc, p_sl, p_mp = get_ts_stage_ws(q.device)
    (
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, _, n_sink, n_rec, n_cold,
        host_k_prec, host_v_prec,
    ) = pool
    load_attn_rel_ts_qjl2_ext().dfly2_ts_qjl2_ctx_attn_forward(
        q, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        rel_all, out, lse_out, block_table, ctx_lens, anchor_pos,
        o_part, ml_part, p_sc, p_sl, p_mp,
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, None,
        int(Q), int(slot_fixed), float(softmax_scale), int(num_splits),
        int(ts_sinks), int(ts_recent), float(top_frac),
        int(n_sink), int(n_rec), int(n_cold),
        int(seed_k), int(seed_qjl), int(seed_v),
        int(host_k_prec), int(host_v_prec),
    )
