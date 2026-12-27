"""q27fuse.ts_qjl2 - Zero-spill Volta (sm_70) Tiered Two-Stage QJL2 + Hot-K6V4 + Unified Host Slab for Qwen3.8-27B.

Activated only when Q27_TS_QJL2=1 (mutually exclusive with Q27_K8V4, Q27_K6V4; zero impact when unset/0).
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import os

import torch

from . import _kv_quant_common as _C
from ._kv_quant_common import (
    FULL_LAYER_SET as FULL_LAYER_SET,
    FULL_LAYERS as FULL_LAYERS,
    MAX_B,
    MAX_ROUTE_A_TOK,
    TILE,
)

log = logging.getLogger("q27fuse.ts_qjl2")

HALF_B = 72
PT = 16
SUB_BYTES = 5376
MAX_PAGES_PER_SEQ = 8192  # supports up to 131,072 tokens/seq

HOST_PREC_NONE = 0
HOST_PREC_INT8 = 1   # 288 B/tok (256B sym int8 + 32B 8xFP32 group-32 scales)
HOST_PREC_FP16 = 2   # 512 B/tok (256 x FP16)
HOST_PREC_K6V4 = 3   # 336 B/tok (5376 B / 16-tok compact K6V4 sub-page)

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

_EXT = None
_WS: dict[tuple, tuple] = {}
_DEDUP_WS: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_DEDUP_HT_SIZE = 32768
_DEDUP_MAX_UNIQUE = 6144
_SEEN: set = set()
_ACTIVE_OWNERS: list = []
_IN_PROFILE_ONLY: bool = False


def host_plane_bytes(prec: int) -> int:
    return 512 if prec == HOST_PREC_FP16 else (288 if prec == HOST_PREC_INT8 else 0)


def host_sub_bytes(k_prec: int, v_prec: int) -> int:
    if k_prec == HOST_PREC_K6V4 or v_prec == HOST_PREC_K6V4:
        return SUB_BYTES
    return PT * (host_plane_bytes(k_prec) + host_plane_bytes(v_prec))


def enabled() -> bool:
    return _C.env_flag("Q27_TS_QJL2", "0")


def top_frac_cfg() -> float:
    return max(0.0, min(1.0, float(os.environ.get("Q27_TS_TOP_FRAC", "0.125") or "0.125")))


def sinks_cfg() -> int:
    return _C.align_up(_C.env_int("Q27_TS_SINKS", 64), PT)


def recent_cfg() -> int:
    return _C.align_up(_C.env_int("Q27_TS_RECENT", 256), PT)


def hot_mb_cfg() -> float:
    return float(os.environ.get("Q27_TS_HOT_MB", "512") or "512")


def mtp_enabled() -> bool:
    return _C.env_flag("Q27_TS_MTP", "1")


def _splits_cfg() -> int:
    return _C.env_int("Q27_TS_S", 128)


def _parse_single_prec(raw: str, is_k: bool) -> int:
    s = raw.strip().lower()
    if s in ("k6", "v4", "k6v4", "compact"):
        return HOST_PREC_K6V4
    if s in ("int8", "i8", "q8", "8"):
        return HOST_PREC_INT8
    if s in ("fp16", "f16", "half", "16"):
        return HOST_PREC_FP16
    raise ValueError(
        f"q27fuse.ts_qjl2: unsupported host {'K' if is_k else 'V'} precision {raw!r} (expected k6v4|int8|fp16)"
    )


def refine_mode_cfg() -> str:
    """Return Stage-2b refinement mode: 'off', 'v', or 'kv'."""
    raw = (os.environ.get("Q27_TS_REFINE", "") or "").strip().lower()
    if not raw:
        legacy = (os.environ.get("Q27_TS_HOST_FP16V", "") or "").strip().lower()
        if legacy in ("", "0", "false", "no", "off", "none"):
            return "off"
        return "kv" if legacy in ("kv", "fp16kv", "both") else "v"
    if raw in ("0", "false", "no", "off", "none"):
        return "off"
    if raw in ("v", "fp16v", "v_only"):
        return "v"
    if raw in ("1", "true", "yes", "on", "kv", "fp16kv", "both"):
        return "kv"
    raise ValueError(f"q27fuse.ts_qjl2: unsupported Q27_TS_REFINE={raw!r} (expected off|v|kv)")


def host_prec_cfg() -> tuple[int, int]:
    """Return (host_k_prec, host_v_prec) for the single non-duplicated Host Tier-2 slab."""
    rmode = refine_mode_cfg()
    kv_raw = (os.environ.get("Q27_TS_HOST_KV", "") or "").strip().lower()
    k_raw = (os.environ.get("Q27_TS_HOST_K", "") or "").strip().lower()
    v_raw = (os.environ.get("Q27_TS_HOST_V", "") or "").strip().lower()

    if kv_raw:
        if kv_raw not in _HOST_KV_TABLE:
            raise ValueError(
                f"q27fuse.ts_qjl2: unsupported Q27_TS_HOST_KV={kv_raw!r} (expected k6v4|int8|i8f16|f16i8|fp16)"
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
            "q27fuse.ts_qjl2: compact k6v4 host mode applies to both K and V; "
            "for mixed precision use int8 + fp16 (e.g. Q27_TS_HOST_K=int8 Q27_TS_HOST_V=fp16)"
        )
    if rmode != "off" and kp == HOST_PREC_K6V4:
        raise ValueError(
            f"q27fuse.ts_qjl2: Q27_TS_REFINE={rmode!r} requires unified host precision "
            "(set Q27_TS_HOST_KV=int8|i8f16|f16i8|fp16)"
        )
    return kp, vp


def host_fp16v_enabled() -> bool:
    return refine_mode_cfg() != "off"


def fp16v_eps_cfg() -> float:
    raw = (os.environ.get("Q27_TS_REFINE_EPS", "") or os.environ.get("Q27_TS_FP16V_EPS", "") or "0.001").strip()
    return max(0.0, float(raw))


def fp16v_max_k_cfg() -> int:
    raw = (os.environ.get("Q27_TS_REFINE_MAX_K", "") or os.environ.get("Q27_TS_FP16V_MAX_K", "") or "256").strip()
    return max(16, int(raw))


def refine_dedup_enabled() -> bool:
    return (os.environ.get("Q27_TS_REFINE_DEDUP", "1") or "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _ensure_dedup_workspace(
    dev: torch.device, slot_bytes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    need_bytes = _DEDUP_MAX_UNIQUE * max(16, int(slot_bytes))
    ws = _DEDUP_WS.get(idx)
    if ws is not None and int(ws[4].numel()) >= need_bytes:
        return ws
    with torch.cuda.device(dev):
        new_ws = (
            torch.full((_DEDUP_HT_SIZE,), -1, dtype=torch.int32, device=dev),
            torch.empty((_DEDUP_HT_SIZE,), dtype=torch.int32, device=dev),
            torch.empty((_DEDUP_MAX_UNIQUE,), dtype=torch.int32, device=dev),
            torch.zeros((1,), dtype=torch.int32, device=dev),
            torch.empty((need_bytes,), dtype=torch.uint8, device=dev),
        )
    if ws is None and not torch.cuda.is_current_stream_capturing():
        _DEDUP_WS[idx] = new_ws
    return new_ws


def layer_seeds(tag: str, tp_rank: int) -> tuple[int, int, int]:
    hk = hashlib.sha256(f"q27.tsqjl2.K.{tag}.r{tp_rank}".encode()).digest()
    hq = hashlib.sha256(f"q27.tsqjl2.QJL.{tag}.r{tp_rank}".encode()).digest()
    hv = hashlib.sha256(f"q27.tsqjl2.V.{tag}.r{tp_rank}".encode()).digest()
    return (
        int.from_bytes(hk[:4], "little"),
        int.from_bytes(hq[:4], "little"),
        int.from_bytes(hv[:4], "little"),
    )


def ts_qjl2_ext():
    global _EXT
    if _EXT is None:
        _EXT = _C.load_kv_ext(
            name="q27_attn_ts_qjl2_mq",
            default_cu="attn_ts_qjl2_mq.cu",
            build_suffix="_ts_qjl2",
            csrc_env="Q27_TS_QJL2_CSRC",
            build_env="Q27_TS_QJL2_BUILD",
        )
    return _EXT


def _get_offsets(dev: torch.device, Q: int) -> torch.Tensor:
    return _C.get_offsets(dev, Q)


def _pick_splits(B: int, Q: int) -> int:
    return _C.pick_splits_default(B, Q, _splits_cfg())


def _ensure_runtime_buffers(owner_mod, device: torch.device) -> None:
    _C.ensure_runtime_buffers(owner_mod, device, "_ts_", "ts_qjl2")


def _ensure_workspace(dev: torch.device, hkv: int = 1):
    key = (dev.index, hkv)
    ws = _WS.get(key)
    if ws is not None:
        return ws
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.ts_qjl2: workspace first allocated inside CUDA graph capture!"
    )
    ext = ts_qjl2_ext()
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ext.init(idx)
    n_po, n_pml = 16, 16
    with torch.cuda.device(dev):
        for Q in range(1, 9):
            for b in range(1, MAX_B + 1):
                a, c2 = ext.ts_qjl2_workspace(b * hkv, _pick_splits(b, Q), Q)
                n_po = max(n_po, int(a))
                n_pml = max(n_pml, int(c2))
        po = torch.empty((n_po,), dtype=torch.float32, device=dev)
        pml = torch.empty((n_pml,), dtype=torch.float32, device=dev)
        q_full_buf = torch.empty((MAX_ROUTE_A_TOK * 6 * 256,), dtype=torch.float16, device=dev)
        page_scores = torch.empty((MAX_B * hkv, MAX_PAGES_PER_SEQ), dtype=torch.float32, device=dev)
        page_slot = torch.empty((MAX_B * hkv, MAX_PAGES_PER_SEQ), dtype=torch.int32, device=dev)
        miss_pages = torch.empty((MAX_B * hkv, MAX_PAGES_PER_SEQ), dtype=torch.int32, device=dev)
        lse_buf, ref_meta, ref_p, ref_cnt = _alloc_refine_workspace(dev, hkv)
        for Q in range(1, 9):
            _get_offsets(dev, Q)
    _WS[key] = (po, pml, q_full_buf, page_scores, page_slot, miss_pages, lse_buf, ref_meta, ref_p, ref_cnt)
    if idx == 0:
        tot_mb = (
            (n_po + n_pml) * 4
            + q_full_buf.numel() * 2
            + (page_scores.numel() + page_slot.numel() + miss_pages.numel()) * 4
        ) / (1 << 20)
        log.warning("q27fuse.ts_qjl2: preallocated workspace %.2f MiB on cuda:%d", tot_mb, idx)
    return _WS[key]


def _alloc_refine_workspace(dev: torch.device, hkv: int):
    if not host_fp16v_enabled():
        return None, None, None, None
    mk = fp16v_max_k_cfg()
    lse_buf = torch.empty((MAX_ROUTE_A_TOK * hkv * 6,), dtype=torch.float32, device=dev)
    ref_meta = torch.empty((MAX_ROUTE_A_TOK * hkv, mk, 4), dtype=torch.int32, device=dev)
    ref_p = torch.empty((MAX_ROUTE_A_TOK * hkv, mk, 6), dtype=torch.float32, device=dev)
    ref_cnt = torch.zeros((MAX_ROUTE_A_TOK * hkv * 2,), dtype=torch.int32, device=dev)
    if refine_dedup_enabled():
        kp, vp = host_prec_cfg()
        sb = host_plane_bytes(kp) + host_plane_bytes(vp)
        if sb > 0 and (sb & 15) == 0:
            _ensure_dedup_workspace(dev, sb)
    return lse_buf, ref_meta, ref_p, ref_cnt


def _clear_tiered_pool(owner_mod) -> None:
    """Release per-layer tiered pool tensors (used after profile_only to prevent VRAM/host leaks)."""
    for attr in (
        "_ts_host_slab", "_ts_ref_stats", "_ts_hot_k6v4", "_ts_hot_map",
        "_ts_hot_owner", "_ts_hot_sig", "_ts_hot_ref", "_ts_hot_cursors", "_ts_hot_stats",
    ):
        setattr(owner_mod, attr, None)
    owner_mod._ts_n_sink_slots = 0
    owner_mod._ts_n_rec_slots = 0
    owner_mod._ts_n_cold_slots = 0
    owner_mod._ts_num_blocks = 0
    owner_mod._ts_sub_per_blk = 0
    owner_mod._ts_is_dummy_pool = False


def _bind_tiered_pool_tensors(
    owner_mod, k_cache: torch.Tensor, total_sub: int, n_sink: int, n_rec: int, n_cold: int, *, is_dummy: bool
) -> tuple[int, int]:
    ext = ts_qjl2_ext()
    dev = k_cache.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n_tot = n_sink + n_rec + n_cold
    sub_b_host = host_sub_bytes(owner_mod._ts_host_k_prec, owner_mod._ts_host_v_prec)
    owner_mod._ts_n_sink_slots = n_sink
    owner_mod._ts_n_rec_slots = n_rec
    owner_mod._ts_n_cold_slots = n_cold
    owner_mod._ts_num_blocks = int(k_cache.shape[0])
    owner_mod._ts_sub_per_blk = int(k_cache.shape[1]) // PT
    owner_mod._ts_host_sub_bytes = sub_b_host
    owner_mod._ts_host_slab = ext.alloc_mapped_pinned_u8(total_sub * sub_b_host, idx)
    owner_mod._ts_ref_stats = (
        torch.zeros((2,), dtype=torch.int64, device=dev) if owner_mod._ts_refine_mode != "off" else None
    )
    owner_mod._ts_hot_k6v4 = torch.empty((n_tot, SUB_BYTES), dtype=torch.uint8, device=dev)
    owner_mod._ts_hot_map = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
    owner_mod._ts_hot_owner = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
    owner_mod._ts_hot_sig = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
    owner_mod._ts_hot_ref = torch.zeros((n_tot,), dtype=torch.int32, device=dev)
    owner_mod._ts_hot_cursors = torch.zeros((8,), dtype=torch.int32, device=dev)
    owner_mod._ts_hot_stats = torch.zeros((2,), dtype=torch.int64, device=dev)
    owner_mod._ts_is_dummy_pool = is_dummy
    return idx, sub_b_host


def _ensure_dummy_tiered_pool(owner_mod, k_cache: torch.Tensor) -> None:
    """Bind a tiny (~43 KiB) dummy hot cache for profile_only / tiny KV caches (<=32 blocks)."""
    total_sub = max(1, int(k_cache.shape[0]) * (int(k_cache.shape[1]) // PT))
    if (
        owner_mod._ts_hot_map is not None
        and owner_mod._ts_hot_map.numel() == total_sub
        and getattr(owner_mod, "_ts_is_dummy_pool", False)
    ):
        return
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.ts_qjl2: dummy tiered pool first allocated inside CUDA graph capture!"
    )
    _bind_tiered_pool_tensors(owner_mod, k_cache, total_sub, 2, 2, 4, is_dummy=True)


def _ensure_tiered_pool(owner_mod, k_cache: torch.Tensor, max_num_seqs: int = 64) -> None:
    """Allocate per-layer Tier-2 mapped host K6V4 slab + Tier-1 GPU Hot-Page LRU cache (outside capture!)."""
    num_blocks = int(k_cache.shape[0])
    if num_blocks <= 32 or _IN_PROFILE_ONLY:
        _ensure_dummy_tiered_pool(owner_mod, k_cache)
        return
    total_sub = num_blocks * (int(k_cache.shape[1]) // PT)
    if (
        owner_mod._ts_hot_map is not None
        and owner_mod._ts_hot_map.numel() == total_sub
        and not getattr(owner_mod, "_ts_is_dummy_pool", False)
    ):
        return
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.ts_qjl2: tiered pool first allocated inside CUDA graph capture!"
    )
    n_layers = max(1, len(_ACTIVE_OWNERS))
    n_tot = max(256, int((hot_mb_cfg() * (1 << 20)) / n_layers) // SUB_BYTES)
    s_pages = owner_mod._ts_sinks // PT
    r_pages = (owner_mod._ts_recent // PT + 2) if owner_mod._ts_recent > 0 else 0
    n_sink = min(n_tot // 8, max(16, max_num_seqs) * s_pages) if s_pages > 0 else 0
    n_rec = min(n_tot // 4, max(16, max_num_seqs) * r_pages) if r_pages > 0 else 0
    n_cold = max(64, n_tot - n_sink - n_rec)

    idx, sub_b_host = _bind_tiered_pool_tensors(owner_mod, k_cache, total_sub, n_sink, n_rec, n_cold, is_dummy=False)
    if idx == 0 and owner_mod._ts_tag in ("L3", "mtp0"):
        gpu_mb = (
            owner_mod._ts_hot_k6v4.numel()
            + owner_mod._ts_hot_map.numel() * 4
            + owner_mod._ts_hot_owner.numel() * 4
            + owner_mod._ts_hot_sig.numel() * 8
            + owner_mod._ts_hot_ref.numel() * 4
        ) / (1 << 20)
        hk_prec, hv_prec = owner_mod._ts_host_k_prec, owner_mod._ts_host_v_prec
        host_lbl = "k6v4" if hk_prec == HOST_PREC_K6V4 else f"{_PREC_NAMES[hk_prec]}/{_PREC_NAMES[hv_prec]}"
        log.warning(
            "q27fuse.ts_qjl2: tiered pool on %s -> GPU hot=%.2f MiB (sink=%d, rec=%d, cold=%d slots), "
            "SINGLE mapped Host slab [%s, %d B/tok]=%.1f MiB (%d sub-pages, top_frac=%.3f, refine=%s, eps=%.4g)",
            owner_mod._ts_tag, gpu_mb, n_sink, n_rec, n_cold,
            host_lbl, sub_b_host // PT, (total_sub * sub_b_host) / (1 << 20), total_sub,
            owner_mod._ts_top_frac, owner_mod._ts_refine_mode, owner_mod._ts_fp16v_eps,
        )


def _ensure_pool_for_capture(owner, kc: torch.Tensor, mseqs: int, is_profiling: bool) -> None:
    if is_profiling or int(kc.shape[0]) <= 32:
        _ensure_dummy_tiered_pool(owner, kc)
    else:
        _ensure_tiered_pool(owner, kc, mseqs)


def _clear_all_tiered_pools() -> None:
    for owner in _ACTIVE_OWNERS:
        _clear_tiered_pool(owner)


def _install_prealloc() -> None:
    _C.install_prealloc(
        mode_name="ts_qjl2",
        patch_flag="_q27_ts_prealloc",
        active_owners=_ACTIVE_OWNERS,
        ensure_workspace_fn=_ensure_workspace,
        ensure_runtime_fn=_ensure_runtime_buffers,
        ensure_pool_fn=_ensure_pool_for_capture,
        log=log,
        is_profiling_fn=lambda mgr: getattr(mgr, "_capture_mem_samples", None) is not None or _IN_PROFILE_ONLY,
        on_profiling_finally=_clear_all_tiered_pools,
    )
    try:
        from vllm.v1.worker.gpu import model_runner as MR

        R = MR.GPUModelRunner
        if hasattr(R, "capture_model") and not getattr(R, "_q27_ts_cm_patched", False):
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
                    _clear_all_tiered_pools()
                    torch.cuda.empty_cache()

            R.capture_model = capture_model
            R._q27_ts_cm_patched = True
    except Exception:  # noqa: BLE001
        pass


def _copy_owner_blocks(owner, src_t: torch.Tensor, dst_t: torch.Tensor) -> None:
    ts_qjl2_ext().ts_qjl2_copy_blocks(
        owner._ts_host_slab, owner._ts_hot_map, owner._ts_hot_owner, owner._ts_hot_sig,
        src_t, dst_t, owner._ts_sub_per_blk, owner._ts_num_blocks, owner._ts_host_sub_bytes,
    )


def _mirror_v035_ts_cow(copies, num_blocks: int, storage_ptrs=None) -> None:
    if not copies or not _ACTIVE_OWNERS:
        return
    by_ratio: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    for owner in _ACTIVE_OWNERS:
        if owner._ts_host_slab is None or owner._ts_sub_per_blk <= 0:
            continue
        if not _C.owner_matches_storage(owner, storage_ptrs):
            continue
        nblks = owner._ts_num_blocks
        ratio = (nblks // num_blocks) if (num_blocks > 0 and nblks > 0 and nblks % num_blocks == 0) else 1
        tensors = by_ratio.get(ratio)
        if tensors is None:
            srcs, dsts = _C.expand_cow_block_pairs(copies, ratio, nblks)
            dev = owner._ts_hot_map.device
            tensors = (
                (torch.tensor(srcs, dtype=torch.int32, device=dev), torch.tensor(dsts, dtype=torch.int32, device=dev))
                if srcs
                else (None, None)
            )
            by_ratio[ratio] = tensors
        if tensors[0] is not None and tensors[1] is not None:
            _copy_owner_blocks(owner, tensors[0], tensors[1])


def _expand_zeroer_pairs(pairs, group_ids, ogid: int, ratio: int) -> tuple[list[int], list[int]]:
    srcs: list[int] = []
    dsts: list[int] = []
    has_groups = group_ids is not None and len(group_ids) == len(pairs)
    for idx, (s_blk, d_blk) in enumerate(pairs):
        if s_blk < 0 or d_blk < 0 or s_blk == d_blk:
            continue
        if has_groups and ogid >= 0 and group_ids[idx] >= 0 and group_ids[idx] != ogid:
            continue
        for r in range(ratio):
            srcs.append(int(s_blk) * ratio + r)
            dsts.append(int(d_blk) * ratio + r)
    return srcs, dsts


def _update_ts_owner_group_meta(groups) -> None:
    name_to_meta: dict[str, tuple[int, int]] = {}
    for grp in groups:
        gid = int(getattr(grp, "kv_cache_group_id", -1))
        spec = getattr(grp, "kv_cache_spec", None)
        sbs = int(getattr(spec, "storage_block_size", 0) or getattr(spec, "block_size", 0) or 0)
        for lname in getattr(grp, "layer_names", ()):
            name_to_meta[lname] = (gid, sbs)
    for owner in _ACTIVE_OWNERS:
        hit = name_to_meta.get(owner.attn.layer_name)
        if hit is not None:
            owner._ts_kv_group_id, owner._ts_kv_spec_bs = hit


def _mirror_zeroer_copy_pairs(pairs, group_ids=None) -> None:
    if not pairs or not _ACTIVE_OWNERS:
        return
    by_key: dict[tuple[int, int], tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    for owner in _ACTIVE_OWNERS:
        if owner._ts_host_slab is None or owner._ts_sub_per_blk <= 0:
            continue
        ogid = int(getattr(owner, "_ts_kv_group_id", -1))
        page = owner._ts_sub_per_blk * PT
        sbs = int(getattr(owner, "_ts_kv_spec_bs", 0) or 0)
        ratio = max(1, sbs // page) if (sbs > page and (sbs % page) == 0) else 1
        key = (ogid, ratio)
        tensors = by_key.get(key)
        if tensors is None:
            srcs, dsts = _expand_zeroer_pairs(pairs, group_ids, ogid, ratio)
            dev = owner._ts_hot_map.device
            tensors = (
                (torch.tensor(srcs, dtype=torch.int32, device=dev), torch.tensor(dsts, dtype=torch.int32, device=dev))
                if srcs
                else (None, None)
            )
            by_key[key] = tensors
        if tensors[0] is None or tensors[1] is None:
            continue
        if ("cow_copy", owner._ts_tag) not in _SEEN and owner._ts_hot_map.device.index == 0 and owner._ts_tag == "L3":
            _SEEN.add(("cow_copy", owner._ts_tag))
            log.warning(
                "q27fuse.ts_qjl2: PartialPrefixCache CoW host_slab mirror active (gid=%d, ratio=%d, pairs=%d, sub_bytes=%d)",
                ogid, ratio, int(tensors[0].numel()), int(owner._ts_host_sub_bytes),
            )
        _copy_owner_blocks(owner, tensors[0], tensors[1])


def _patch_kv_block_zeroer(_wu) -> None:
    Z = getattr(_wu, "KVBlockZeroer", None)
    if Z is None or getattr(Z, "_q27_ts_copy_patched", False) or not hasattr(Z, "copy_block_ids"):
        return
    orig_init_meta = Z.init_meta
    orig_copy = Z.copy_block_ids

    def init_meta(self, attn_groups_iter, *a, **kw):
        groups = list(attn_groups_iter)
        _update_ts_owner_group_meta(groups)
        return orig_init_meta(self, groups, *a, **kw)

    def copy_block_ids(self, pairs, group_ids=None):
        orig_copy(self, pairs, group_ids)
        _mirror_zeroer_copy_pairs(pairs, group_ids)

    Z.init_meta = init_meta
    Z.copy_block_ids = copy_block_ids
    Z._q27_ts_copy_patched = True


def _install_copy_blocks_hook() -> None:
    """Mirror PartialPrefixCache CoW block copies into Tier-2 mapped host_k6v4 and invalidate Tier-1 hot slots."""
    try:
        from vllm.v1.worker import utils as _wu
    except Exception:  # noqa: BLE001
        return
    reg_fn = getattr(_wu, "register_kv_cache_block_copy_hook", None)
    if callable(reg_fn) and not getattr(_wu, "_q27_ts_v035_copy_registered", False):
        reg_fn(_mirror_v035_ts_cow)
        _wu._q27_ts_v035_copy_registered = True
    _patch_kv_block_zeroer(_wu)


def _tag_aot_cache(tag: str) -> None:
    _C.tag_aot_cache(tag)


def _install_hybrid_block_sizing(mtp_on: bool) -> None:
    _C.install_hybrid_block_sizing(
        mode_name="ts_qjl2", bs_flag="_q27_ts_bs_patched", ret_flag="_q27_ts_ret_patched",
        half_b=HALF_B, tile=TILE, mtp_on=mtp_on, log_retention=log,
    )


class _TSQJL2Codec:
    max_dec_len: int | None = MAX_PAGES_PER_SEQ * PT

    def __init__(self, owner_mod) -> None:
        self.owner = owner_mod
        self.scale = float(owner_mod.scaling)
        self.eps = float(owner_mod.q_norm.variance_epsilon)
        self.tag = owner_mod._ts_tag
        self.sinks = owner_mod._ts_sinks
        self.recent = owner_mod._ts_recent
        self.top_frac = owner_mod._ts_top_frac
        self.seed_k = int(owner_mod._ts_seed_k)
        self.seed_qjl = int(owner_mod._ts_seed_qjl)
        self.seed_v = int(owner_mod._ts_seed_v)

    def reserve_bytes(self) -> int:
        try:
            from vllm import envs as _vllm_envs
            est_cg = bool(getattr(_vllm_envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", False))
        except Exception:  # noqa: BLE001
            est_cg = False
        return int((hot_mb_cfg() + (0.0 if est_cg else 160.0)) * (1 << 20))

    def prepare_runtime(self, dev: torch.device) -> None:
        _ensure_runtime_buffers(self.owner, dev)

    def prepare_pool(self, k_cache: torch.Tensor) -> None:
        if int(k_cache.shape[0]) <= 32 or _IN_PROFILE_ONLY:
            _ensure_dummy_tiered_pool(self.owner, k_cache)
        else:
            _ensure_tiered_pool(self.owner, k_cache)

    def needs_prefill_tok_seq_lens(self) -> bool:
        return self.recent > 0

    def get_route_a_q_buf(self, dev: torch.device, N: int) -> torch.Tensor:
        return _ensure_workspace(dev, 1)[2][: N * 6 * 256].view(N, 6, 256)

    def prep_write(
        self, qkv, positions, cos_sin_cache, slot_mapping, k_cache, v_cache,
        q_full, k_full, v_full, tok_seq_lens, k_scale: float, v_scale: float,
    ) -> None:
        o = self.owner
        ts_qjl2_ext().ts_qjl2_prep_write(
            qkv, positions, o._ts_q_norm_w1p, o._ts_k_norm_w1p,
            cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
            k_full, v_full,
            o._ts_host_slab, o._ts_hot_k6v4, o._ts_hot_map, o._ts_hot_owner,
            o._ts_hot_sig, o._ts_hot_ref, o._ts_hot_cursors, tok_seq_lens,
            self.sinks, self.recent, o._ts_n_sink_slots, o._ts_n_rec_slots,
            self.eps, k_scale, v_scale, self.seed_k, self.seed_qjl, self.seed_v,
            o._ts_host_k_prec, o._ts_host_v_prec,
        )

    def run_decode(
        self, dev, k_cache, v_cache, q_g, qkv_g, out_g, bt_g, per_row_lens,
        B_g: int, Q_g: int, k_scale: float, v_scale: float,
        *, is_route_a: bool, is_capturing: bool,
    ) -> None:
        o = self.owner
        ext = ts_qjl2_ext()
        po, pml, _, p_sc, p_sl, p_mp, lse_buf, ref_meta, ref_p, ref_cnt = _ensure_workspace(dev, 1)
        hk_prec, hv_prec = o._ts_host_k_prec, o._ts_host_v_prec
        rmode = o._ts_refine_mode
        if is_route_a and ("route_a", self.tag, Q_g) not in _SEEN and dev.index == 0:
            _SEEN.add(("route_a", self.tag, Q_g))
            log.warning(
                "q27fuse.ts_qjl2: Route A active (%s, B=%d, Q=%d, top_frac=%.3f, S=%d, W=%d, host=%s/%s, refine=%s, cap=%s)",
                self.tag, B_g, Q_g, self.top_frac, self.sinks, self.recent,
                _PREC_NAMES[hk_prec], _PREC_NAMES[hv_prec], rmode, is_capturing,
            )
        S_req = _pick_splits(B_g, Q_g)
        N_g = B_g * Q_g
        do_refine = (rmode != "off") and (is_route_a or N_g <= MAX_ROUTE_A_TOK)
        lse_slice = lse_buf[: N_g * 6] if do_refine else None
        ext.attn_ts_qjl2_mq(
            q_g, k_cache, v_cache, bt_g, per_row_lens, out_g, po, pml,
            p_sc[:B_g], p_sl[:B_g], p_mp[:B_g],
            o._ts_host_slab, o._ts_hot_k6v4, o._ts_hot_map, o._ts_hot_owner,
            o._ts_hot_sig, o._ts_hot_ref, o._ts_hot_cursors, o._ts_hot_stats,
            self.scale, k_scale, v_scale, Q_g, S_req, 1,
            self.sinks, self.recent, self.top_frac,
            o._ts_n_sink_slots, o._ts_n_rec_slots, o._ts_n_cold_slots,
            self.seed_k, self.seed_qjl, self.seed_v,
            None if do_refine else qkv_g, lse_slice,
            hk_prec, hv_prec,
        )
        if do_refine:
            dedup_args = (None, None, None, None, None)
            sb_rt = host_plane_bytes(hk_prec) + host_plane_bytes(hv_prec)
            if N_g >= 2 and refine_dedup_enabled() and sb_rt > 0 and (sb_rt & 15) == 0:
                dedup_args = _ensure_dedup_workspace(dev, sb_rt)
            ext.ts_qjl2_host_refine(
                q_g, o._ts_hot_k6v4, o._ts_host_slab, p_sl[:B_g], bt_g,
                per_row_lens, lse_slice, out_g,
                ref_meta[:N_g], ref_p[:N_g], ref_cnt[: 2 * N_g], o._ts_ref_stats,
                int(k_cache.shape[1]), self.scale, k_scale, v_scale, Q_g, o._ts_fp16v_eps,
                self.seed_k, self.seed_v, qkv_g,
                hk_prec, hv_prec, rmode == "kv",
                *dedup_args,
            )

    def gather_dequant(self, k_cache, v_cache, pf_bt, pf_sl_gpu, pf_cu_kv_gpu, k_all, v_all, k_scale, v_scale) -> bool:
        o = self.owner
        ext = ts_qjl2_ext()
        if o._ts_host_k_prec == HOST_PREC_K6V4:
            ext.ts_qjl2_gather_dequant(
                k_cache, v_cache, o._ts_host_slab, o._ts_hot_k6v4, o._ts_hot_map,
                o._ts_hot_owner, o._ts_hot_sig,
                pf_bt, pf_sl_gpu, pf_cu_kv_gpu, k_all, v_all,
                k_scale, v_scale, self.seed_k, self.seed_v, True,
            )
            return True
        ext.ts_qjl2_gather_host_kv(
            o._ts_host_slab, int(k_cache.shape[1]), int(k_cache.shape[0]),
            pf_bt, pf_sl_gpu, pf_cu_kv_gpu, k_all, v_all,
            o._ts_host_k_prec, o._ts_host_v_prec,
        )
        return False

    def rot_q(self, q_pf: torch.Tensor) -> None:
        ts_qjl2_ext().ts_qjl2_rot_q(q_pf, q_pf, self.seed_k)

    def gate_only(self, attn_out: torch.Tensor, qkv: torch.Tensor, out: torch.Tensor) -> None:
        ts_qjl2_ext().ts_qjl2_gate_only(attn_out, qkv, out)

    def post_prefill_gate(self, out_raw: torch.Tensor, qkv_pf: torch.Tensor, out_buf: torch.Tensor, use_rotated: bool) -> None:
        if use_rotated:
            ts_qjl2_ext().ts_qjl2_unrot_gate(out_raw, qkv_pf, out_buf, self.seed_v)
        else:
            ts_qjl2_ext().ts_qjl2_gate_only(out_raw, qkv_pf, out_buf)

    def log_route_b1(self, dev: torch.device, num_actual: int) -> None:
        if ("route_b1", self.tag) not in _SEEN and dev.index == 0:
            _SEEN.add(("route_b1", self.tag))
            log.warning("q27fuse.ts_qjl2: Route B1 cold prefill active (%s, N=%d)", self.tag, num_actual)

    def log_route_b2(self, dev: torch.device, _dec_seqs: int, _pf_seqs: int, num_seqs: int) -> None:
        if ("route_b2", self.tag) not in _SEEN and dev.index == 0:
            _SEEN.add(("route_b2", self.tag))
            hk, hv = self.owner._ts_host_k_prec, self.owner._ts_host_v_prec
            mode_lbl = "rotated-K6V4" if hk == HOST_PREC_K6V4 else f"direct-unrotated({_PREC_NAMES[hk]}/{_PREC_NAMES[hv]})"
            log.warning("q27fuse.ts_qjl2: Route B2 split decode + %s prefill active (%s, seqs=%d)", mode_lbl, self.tag, num_seqs)


def _make_ts_impl_forward(owner_mod):
    return _C.make_impl_forward(owner_mod, _TSQJL2Codec(owner_mod))


def apply() -> None:
    if not enabled():
        return
    assert not _C.env_flag("Q27_K8V4", "0"), "q27fuse: Q27_TS_QJL2 and Q27_K8V4 are mutually exclusive!"
    assert not _C.env_flag("Q27_K6V4", "0"), "q27fuse: Q27_TS_QJL2 and Q27_K6V4 are mutually exclusive!"

    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from vllm.utils.torch_utils import _encode_layer_name

    if getattr(Qwen3NextAttention, "_q27_ts_patched", False):
        return

    sinks, recent, top_frac, mtp_on = sinks_cfg(), recent_cfg(), top_frac_cfg(), mtp_enabled()
    rmode = refine_mode_cfg()
    hk_prec, hv_prec = host_prec_cfg()
    fp16v_eps = fp16v_eps_cfg()
    _tag_aot_cache(
        f"q27fuse.ts_qjl2/tf{top_frac:.4f}/s{sinks}/r{recent}/m{int(mtp_on)}/"
        f"hk{hk_prec}/hv{hv_prec}/ref{rmode}/v2"
    )
    _install_hybrid_block_sizing(mtp_on)

    orig_init = Qwen3NextAttention.__init__
    orig_fwd = Qwen3NextAttention.forward
    _orig_fwd_has_output = "output" in inspect.signature(orig_fwd).parameters

    def __init__(self, config, model_config=None, cache_config=None, quant_config=None, *args, prefix="", **kwargs):
        orig_init(self, config, model_config, cache_config, quant_config, *args, prefix=prefix, **kwargs)
        self._ts_active = False
        tag = _C.resolve_layer_tag(self, prefix, mtp_on)
        if tag is None:
            return
        tp_rank = get_tensor_model_parallel_rank()
        sk, sq, sv = layer_seeds(tag, tp_rank)
        self.sm70_qk_rope_prep = False
        self._ts_active = True
        self._ts_tag = tag
        self._ts_sinks = sinks
        self._ts_recent = recent
        self._ts_top_frac = top_frac
        self._ts_seed_k = sk
        self._ts_seed_qjl = sq
        self._ts_seed_v = sv
        self._ts_rt_ready = False
        self._ts_encoded_name = _encode_layer_name(self.attn.layer_name)
        self._ts_host_k_prec = hk_prec
        self._ts_host_v_prec = hv_prec
        self._ts_host_sub_bytes = host_sub_bytes(hk_prec, hv_prec)
        self._ts_refine_mode = rmode
        self._ts_fp16v_eps = fp16v_eps
        self._ts_kv_group_id = -1
        self._ts_kv_spec_bs = 0
        _clear_tiered_pool(self)
        _ACTIVE_OWNERS.append(self)

        _C.patch_attn_kv_spec(self.attn, "ts_qjl2", HALF_B)
        self.attn.impl.forward = _make_ts_impl_forward(self)
        if tp_rank == 0 and tag in ("L3", "mtp0"):
            host_lbl = "k6v4" if hk_prec == HOST_PREC_K6V4 else f"{_PREC_NAMES[hk_prec]}/{_PREC_NAMES[hv_prec]}"
            log.warning(
                "q27fuse.ts_qjl2: active on %s (144 B/tok VRAM idx, single Host slab [%s, %d B/tok], "
                "top_frac=%.3f, sinks=%d, recent=%d, hot_mb=%.0f, refine=%s, eps=%.4g)",
                tag, host_lbl, host_sub_bytes(hk_prec, hv_prec) // PT,
                top_frac, sinks, recent, hot_mb_cfg(), rmode, fp16v_eps,
            )

    def forward(
        self,
        positions: torch.Tensor,
        output: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
    ):
        if hidden_states is None:
            hidden_states = output
            output = None
        if not getattr(self, "_ts_active", False):
            return orig_fwd(self, positions, output, hidden_states) if _orig_fwd_has_output else orig_fwd(self, positions, hidden_states)
        return _C.run_attention_forward(self, positions, hidden_states, output, self._ts_encoded_name)

    Qwen3NextAttention.__init__ = __init__
    Qwen3NextAttention.forward = forward
    Qwen3NextAttention._q27_ts_patched = True
    _install_prealloc()
    _install_copy_blocks_hook()
    log.warning(
        "q27fuse.ts_qjl2: patched Qwen3NextAttention (144 B/tok VRAM idx, top_frac=%.3f, sinks=%d, recent=%d, mtp=%s)",
        top_frac, sinks, recent, mtp_on,
    )
