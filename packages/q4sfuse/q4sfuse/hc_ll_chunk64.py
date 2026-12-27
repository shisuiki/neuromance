"""q4sfuse.hc_ll_chunk64 - Chunked-64 SM70 HC LL collectives (M=65..256) & multi-agent PartialPrefixCache fixes.

Zero edits to vLLM site-packages.

1. **Chunked-64 `Sm70HcLLCommunicator` (`Q4S_HC_LL_CHUNK64=1`, opt-out `0`)**:
   Upstream `Sm70HcLLCommunicator.apply`, `allreduce_combine_norm`, `allreduce_combine`,
   and `sm70_hcx.can_defer_ll_allreduce` cap at `M <= 64`. At `B = 9..16` with `K = 7`
   DFly2-KV (`M = 96, 128`), all 80 HC blocks/step otherwise fall off that cliff into
   separate NCCL collectives and GEMMs. Slicing `64 < M <= 256` into 64-row chunks
   directly into pre-allocated contiguous outputs (zero `torch.cat`, 16B-aligned,
   CUDA-graph safe) keeps all 80 layers on the native NVLink LL fused kernels.

2. **Multi-Agent `PartialPrefixCache` Fixes**:
   - **Async CoW Eviction Race Fix (`Q4S_PARTIAL_PREFIX_COW_FIX=1`, opt-out `0`)**:
     Stamps `_q4s_created_step` on insert, protects `< 3`-step in-flight entries (and
     `< 16`-step freshly-minted cold entries) in `evict_one()`, defers releasing
     evicted in-flight owned blocks via `KVCacheManager._defer_release()`, and guards
     `take_block_copies_with_groups()` against duplicate `(dst, gid)` writes.
   - **Short-Turn Retention & 40% Cap (`Q4S_PARTIAL_PREFIX_FIX=1`, opt-out `0`)**:
     Keeps prompt-end boundaries in `partial_prefix_stops` and raises unpartitioned
     `PartialPrefixCache.max_blocks` to 40% of GPU blocks when `num_gpu_blocks >= 256`.
"""

from __future__ import annotations

from typing import Any

import torch

from ._utils import env_bool, env_int, get_logger

log = get_logger("hc_ll_chunk64")

_INSTALLED = False
_CHUNK_ROWS = 64
_DEFAULT_MAX_M = 256
_PARTIAL_INFLIGHT_STEPS = 3
_PARTIAL_COLD_GRACE_STEPS = 16


def hc_ll_chunk64_enabled() -> bool:
    return env_bool("Q4S_HC_LL_CHUNK64", True)


def hc_ll_chunk64_max_m() -> int:
    return min(env_int("Q4S_HC_LL_MAX_M", _DEFAULT_MAX_M, min_val=_CHUNK_ROWS), 512)


def partial_prefix_cow_fix_enabled() -> bool:
    return env_bool("Q4S_PARTIAL_PREFIX_COW_FIX", True)


def partial_prefix_fix_enabled() -> bool:
    return env_bool("Q4S_PARTIAL_PREFIX_FIX", True)


def _validate_hc_ll_ar_inputs(
    comm: Any,
    p0: torch.Tensor,
    p1: torch.Tensor | None,
    res: torch.Tensor,
    inj: torch.Tensor,
    max_m: int,
) -> tuple[int, int] | None:
    m = int(p0.shape[0])
    hd = int(p0.shape[1]) if p0.ndim == 2 else 0
    kd = 4 * hd
    if (
        not comm.can_allreduce
        or m > max_m
        or hd not in (2048, 2560)
        or p0.shape != (m, hd)
        or res.shape != (m, kd)
        or inj.shape != (m, 4)
        or not (p0.is_contiguous() and res.is_contiguous() and inj.is_contiguous())
        or p0.data_ptr() % 16 != 0
        or res.data_ptr() % 16 != 0
    ):
        return None
    if p1 is not None and (p1.shape != (m, hd) or not p1.is_contiguous() or p1.data_ptr() % 16 != 0):
        return None
    return m, kd


def _run_chunked_hc_ll_ar(
    comm: Any,
    p0: torch.Tensor,
    p1: torch.Tensor | None,
    res: torch.Tensor,
    inj: torch.Tensor,
    nw: torch.Tensor,
    eps_f: float,
    max_m: int,
    *,
    want_norm: bool,
) -> Any:
    dims = _validate_hc_ll_ar_inputs(comm, p0, p1, res, inj, max_m)
    if dims is None:
        return None
    m, kd = dims
    res_out = res.new_empty((m, kd))
    norm_out = res.new_empty((m, kd)) if want_norm else None
    op = torch.ops._C.sm70_hc_ll_allreduce_combine_norm_out
    for s in range(0, m, _CHUNK_ROWS):
        e = min(s + _CHUNK_ROWS, m)
        op(
            res_out[s:e],
            norm_out[s:e] if norm_out is not None else comm._empty_lora,
            p0[s:e],
            p1[s:e] if p1 is not None else comm._empty_lora,
            res[s:e],
            inj[s:e],
            nw,
            eps_f,
            comm.ar_counter,
            comm.ar_dirty_m,
            comm.ar_seq,
            comm.ar_pointers,
            comm.logical_rank,
        )
    return (res_out, norm_out) if want_norm else res_out


def _install_hc_ll_chunk64() -> bool:
    if not hc_ll_chunk64_enabled():
        return False
    try:
        from vllm.distributed.device_communicators import sm70_hc_ll as _ll_mod
        from vllm.models.qwen4_exp.nvidia import hyperconnection as _hc_mod
        from vllm.models.qwen4_exp.nvidia import sm70_hcx as _hcx_mod
    except Exception as exc:
        log.debug("q4sfuse.hc_ll_chunk64: 1Cat SM70 HC LL modules unavailable (%s)", exc)
        return False

    Comm = getattr(_ll_mod, "Sm70HcLLCommunicator", None)
    if Comm is None or getattr(Comm, "_q4s_chunk64_patched", False):
        return False

    max_m = hc_ll_chunk64_max_m()
    orig_apply = Comm.apply
    orig_ar_cn = Comm.allreduce_combine_norm
    orig_ar_c = Comm.allreduce_combine
    orig_can_defer = _hcx_mod.can_defer_ll_allreduce

    def _chunked_apply(self: Any, x: torch.Tensor, down: torch.Tensor, up: torch.Tensor):
        m = int(x.shape[0])
        if m <= _CHUNK_ROWS:
            return orig_apply(self, x, down, up)
        kd = int(x.shape[1]) if x.ndim == 2 else 0
        if (
            not self.status.get("enabled", False)
            or m > max_m
            or kd not in (8192, 10240)
            or not x.is_contiguous()
            or not ((self.optimized_loads or kd == 8192) and hasattr(torch.ops._C, "sm70_hc_ll_fused_down_up_out"))
        ):
            return None
        output = x.new_empty((m, kd // 4))
        injection = x.new_empty((m, 4))
        op = torch.ops._C.sm70_hc_ll_fused_down_up_out
        for s in range(0, m, _CHUNK_ROWS):
            e = min(s + _CHUNK_ROWS, m)
            op(
                x[s:e], down, up, self.partial, self.down_counter, self.up_counter,
                self.down_pointers, self.up_pointers, self.down_seq, self.up_seq,
                self.logical_rank, output[s:e], self._empty_lora, injection[s:e],
            )
        return output, injection

    def _chunked_allreduce_combine_norm(
        self: Any, p0: torch.Tensor, p1: torch.Tensor | None,
        res: torch.Tensor, inj: torch.Tensor, nw: torch.Tensor, eps: float,
    ):
        if int(p0.shape[0]) <= _CHUNK_ROWS:
            return orig_ar_cn(self, p0, p1, res, inj, nw, eps)
        return _run_chunked_hc_ll_ar(self, p0, p1, res, inj, nw, float(eps), max_m, want_norm=True)

    def _chunked_allreduce_combine(
        self: Any, p0: torch.Tensor, p1: torch.Tensor | None, res: torch.Tensor, inj: torch.Tensor
    ):
        if int(p0.shape[0]) <= _CHUNK_ROWS:
            return orig_ar_c(self, p0, p1, res, inj)
        return _run_chunked_hc_ll_ar(self, p0, p1, res, inj, self._empty_lora, 1e-6, max_m, want_norm=False)

    def _chunked_can_defer_ll_allreduce(rows: int, batch_m: int | None = None) -> bool:
        if rows <= _CHUNK_ROWS:
            if batch_m is None:
                return orig_can_defer(rows)
            try:
                return orig_can_defer(rows, batch_m)
            except TypeError:
                return orig_can_defer(rows)
        min_m = int(_hcx_mod.HCX_BATCH_M if batch_m is None else batch_m)
        return (
            min_m < rows <= max_m
            and not _hcx_mod.hc_prefill_sequence_parallel_active()
            and _hcx_mod.get_ll_allreduce_comm() is not None
        )

    Comm.apply = _chunked_apply  # type: ignore[method-assign]
    Comm.allreduce_combine_norm = _chunked_allreduce_combine_norm  # type: ignore[method-assign]
    Comm.allreduce_combine = _chunked_allreduce_combine  # type: ignore[method-assign]
    Comm._q4s_chunk64_patched = True

    _hcx_mod.can_defer_ll_allreduce = _chunked_can_defer_ll_allreduce  # type: ignore[assignment]
    _hc_mod.can_defer_ll_allreduce = _chunked_can_defer_ll_allreduce  # type: ignore[assignment]

    log.info(
        "q4sfuse.hc_ll_chunk64: enabled chunked-64 SM70 HC LL collectives (M=65..%d, zero-copy slices)",
        max_m,
    )
    return True


def _pick_evict_key(entries: Any, protected: Any, cur_step: int, hit_first: bool) -> Any | None:
    """Select LRU eviction candidate honoring in-flight (3-step) and cold-grace (16-step) windows."""
    tiers: list[tuple[int | None, int]] = []
    if hit_first:
        tiers.append((1, _PARTIAL_INFLIGHT_STEPS))   # Tier 0: mature hit entry
    tiers.append((0, _PARTIAL_COLD_GRACE_STEPS))     # Tier 1: mature cold entry
    tiers.append((None, _PARTIAL_INFLIGHT_STEPS))    # Tier 2: any mature entry
    tiers.append((None, -1))                         # Tier 3: last-resort in-flight entry

    for hit_req, min_age in tiers:
        for key, entry in entries.items():
            if entry is protected:
                continue
            if hit_req == 1 and entry.hit_count == 0:
                continue
            if hit_req == 0 and entry.hit_count != 0:
                continue
            if min_age >= 0:
                created = getattr(entry, "_q4s_created_step", None)
                if created is None or (cur_step - int(created)) < min_age:
                    continue
            return key
    return None


def _patch_ppc_cow_fix(PPC: Any) -> None:
    if getattr(PPC, "_q4s_cow_fix_patched", False):
        return
    orig_insert = PPC.insert
    orig_evict_one = PPC.evict_one
    orig_clear = PPC.clear

    def _safe_insert(self: Any, entry: Any) -> None:
        kcm = getattr(self, "_q4s_kcm", None)
        if kcm is not None:
            entry._q4s_created_step = int(getattr(kcm, "_step", 0))
        orig_insert(self, entry)

    def _safe_remove(self: Any, key: Any) -> None:
        entry = self.entries.pop(key)
        siblings = self.by_parent.get(key[0])
        if siblings is not None:
            siblings.discard(key)
            if not siblings:
                del self.by_parent[key[0]]
        self.num_blocks -= entry.owned_blocks
        for blk in entry.pinned_blocks:
            rem = self.pinned_ref_counts.get(blk.block_id, 1) - 1
            if rem <= 0:
                self.pinned_ref_counts.pop(blk.block_id, None)
                self.num_blocks -= 1
            else:
                self.pinned_ref_counts[blk.block_id] = rem

        owned = [b for blocks in entry.blocks for b in blocks]
        pinned = list(entry.pinned_blocks)
        kcm = getattr(self, "_q4s_kcm", None)
        if kcm is not None and not getattr(self, "_q4s_clearing", False) and owned:
            cur_step = int(getattr(kcm, "_step", 0))
            created_step = getattr(entry, "_q4s_created_step", None)
            copy_origins = getattr(kcm, "_copy_origin_this_step", None)
            in_origin_map = bool(copy_origins and any(b.block_id in copy_origins for b in owned))
            if (
                created_step is None
                or cur_step < int(created_step) + _PARTIAL_INFLIGHT_STEPS
                or in_origin_map
            ):
                kcm._defer_release(owned)
                if pinned:
                    self.block_pool.free_blocks(pinned)
                return
        self.block_pool.free_blocks(owned + pinned)

    def _safe_has_cold_evictable(self: Any, protected: Any = None) -> bool:
        kcm = getattr(self, "_q4s_kcm", None)
        if kcm is None:
            return any(e is not protected and e.hit_count == 0 for e in self.entries.values())
        cur_step = int(getattr(kcm, "_step", 0))
        return any(
            e is not protected
            and e.hit_count == 0
            and (created := getattr(e, "_q4s_created_step", None)) is not None
            and (cur_step - int(created)) >= _PARTIAL_COLD_GRACE_STEPS
            for e in self.entries.values()
        )

    def _safe_touch(self: Any, key: Any) -> None:
        if key in self.entries:
            self.entries.move_to_end(key)

    def _safe_evict_one(self: Any, protected: Any = None) -> bool:
        if not self.entries:
            return False
        kcm = getattr(self, "_q4s_kcm", None)
        if kcm is None or getattr(self, "_q4s_clearing", False):
            return orig_evict_one(self, protected=protected)
        cur_step = int(getattr(kcm, "_step", 0))
        hit_blocks = sum(e.num_blocks for e in self.entries.values() if e.hit_count)
        key = _pick_evict_key(self.entries, protected, cur_step, hit_first=(2 * hit_blocks > self.max_blocks))
        if key is None:
            return False
        self._remove(key)
        return True

    def _safe_clear(self: Any) -> None:
        self._q4s_clearing = True
        try:
            orig_clear(self)
        finally:
            self._q4s_clearing = False

    if not hasattr(PPC, "touch"):
        PPC.touch = _safe_touch  # type: ignore[method-assign]
    PPC.insert = _safe_insert  # type: ignore[method-assign]
    PPC._remove = _safe_remove  # type: ignore[method-assign]
    PPC.has_cold_evictable = _safe_has_cold_evictable  # type: ignore[method-assign]
    PPC.evict_one = _safe_evict_one  # type: ignore[method-assign]
    PPC.clear = _safe_clear  # type: ignore[method-assign]
    PPC._q4s_cow_fix_patched = True


def _install_kcm_touch_passed_partial(KCM: Any) -> None:
    if hasattr(KCM, "_touch_passed_partial_entries") or not hasattr(KCM, "get_computed_blocks"):
        return
    orig_get_computed = KCM.get_computed_blocks

    def _touch_passed_partial_entries(self: Any, request: Any, hit_length: int) -> None:
        cache = self.partial_cache
        if cache is None or not cache.entries or not hit_length:
            return
        hashed = len(request.block_hashes) * self.hash_block_size
        for b in request.prefix_cache_boundaries:
            if (
                b <= hit_length
                and b % self.partial_block_size
                and b // self.partial_block_size * self.partial_block_size <= hashed
            ):
                cache.touch(self._partial_key(request, b))
        if request.partial_prefix_entry is not None:
            cache.touch(request.partial_prefix_entry.key)

    def _wrapped_get_computed_blocks(self: Any, request: Any):
        res = orig_get_computed(self, request)
        try:
            num_computed = int(res[1])
            if num_computed > 0:
                self._touch_passed_partial_entries(request, num_computed)
        except Exception:
            pass
        return res

    KCM._touch_passed_partial_entries = _touch_passed_partial_entries  # type: ignore[method-assign]
    KCM.get_computed_blocks = _wrapped_get_computed_blocks  # type: ignore[method-assign]


def _patch_kcm_partial_prefix(KCM: Any, cow_fix: bool, tuning_fix: bool) -> None:
    orig_init_partial = KCM._init_partial_prefix_cache
    orig_take_copies = KCM.take_block_copies_with_groups

    def _wrapped_init_partial(self: Any, hash_block_size: int) -> None:
        orig_init_partial(self, hash_block_size)
        cache = getattr(self, "partial_cache", None)
        if cache is None:
            return
        if cow_fix:
            cache._q4s_kcm = self
            cache._q4s_clearing = False
        if not tuning_fix:
            return
        pool = getattr(self, "block_pool", None)
        if pool is None:
            return
        num_gpu_blocks = int(getattr(pool, "num_gpu_blocks", 0) or 0)
        state_blocks = int(getattr(pool, "_device_state_blocks", 0) or 0)
        if state_blocks == 0 and num_gpu_blocks >= 256:
            new_cap = max(cache.max_blocks, (num_gpu_blocks * 2) // 5)
            if new_cap > cache.max_blocks:
                old_cap = cache.max_blocks
                cache.max_blocks = new_cap
                log.info(
                    "q4sfuse.hc_ll_chunk64: raised PartialPrefixCache max_blocks %d -> %d (40%% of %d GPU blocks)",
                    old_cap, new_cap, num_gpu_blocks,
                )

    def _safe_take_block_copies_with_groups(self: Any) -> tuple[list[tuple[int, int]], list[int]]:
        copies, groups = orig_take_copies(self)
        if len(copies) <= 1:
            return copies, groups
        has_groups = len(groups) == len(copies)
        last_idx: dict[tuple[int, int], int] = {}
        dup = False
        for i, (_, dst) in enumerate(copies):
            key = (dst, groups[i] if has_groups else -1)
            dup = dup or (key in last_idx)
            last_idx[key] = i
        if not dup:
            return copies, groups
        log.warning(
            "q4sfuse.hc_ll_chunk64: deduplicated colliding kv_block_copies targeting same dst (%d -> %d)",
            len(copies), len(last_idx),
        )
        keep_indices = sorted(last_idx.values())
        return [copies[i] for i in keep_indices], ([groups[i] for i in keep_indices] if has_groups else groups)

    def _wrapped_partial_prefix_stops(self: Any, request: Any, start: int, end: int) -> tuple[int, ...]:
        if self.partial_cache is None or not request.prefix_cache_boundaries:
            return ()
        hashed = len(request.block_hashes) * self.hash_block_size
        return tuple(
            b
            for b in request.prefix_cache_boundaries
            if start < b < end
            and b % self.partial_block_size
            and b // self.partial_block_size * self.partial_block_size <= hashed
            and not self.partial_cache.contains(self._partial_key(request, b))
        )

    KCM._init_partial_prefix_cache = _wrapped_init_partial  # type: ignore[method-assign]
    if cow_fix:
        KCM.take_block_copies_with_groups = _safe_take_block_copies_with_groups  # type: ignore[method-assign]
    if tuning_fix:
        KCM.partial_prefix_stops = _wrapped_partial_prefix_stops  # type: ignore[method-assign]
        _install_kcm_touch_passed_partial(KCM)


def _install_partial_prefix_fix() -> bool:
    cow_fix = partial_prefix_cow_fix_enabled()
    tuning_fix = partial_prefix_fix_enabled()
    if not cow_fix and not tuning_fix:
        return False
    try:
        from vllm.v1.core import kv_cache_manager as _kcm_mod
        from vllm.v1.core import partial_prefix_cache as _ppc_mod
    except Exception as exc:
        log.debug("q4sfuse.hc_ll_chunk64: kv_cache_manager/partial_prefix_cache unavailable (%s)", exc)
        return False

    KCM = getattr(_kcm_mod, "KVCacheManager", None)
    PPC = getattr(_ppc_mod, "PartialPrefixCache", None)
    if KCM is None or getattr(KCM, "_q4s_partial_prefix_patched", False):
        return False

    if cow_fix and PPC is not None:
        _patch_ppc_cow_fix(PPC)
    _patch_kcm_partial_prefix(KCM, cow_fix, tuning_fix)
    KCM._q4s_partial_prefix_patched = True
    log.info(
        "q4sfuse.hc_ll_chunk64: enabled PartialPrefixCache fixes (cow_deferred_release=%s[inflight=%d,grace=%d,50pct_hit_cap], short_turn_40pct=%s)",
        cow_fix, _PARTIAL_INFLIGHT_STEPS, _PARTIAL_COLD_GRACE_STEPS, tuning_fix,
    )
    return True


def _install_volta_cuda128_cond_graph_bypass() -> bool:
    """Backport 1Cat-vLLM v1.6.1 (f79b538c7d) Volta CUDA >= 12.8 conditional-graph stall bypass
    into v1.6.0's `sm70_sparse_target` (automatic no-op on v1.6.1 where already merged).
    """
    try:
        from vllm.v1.worker.gpu.spec_decode import sm70_sparse_target as _st
    except Exception:
        return False
    if hasattr(_st, "_volta_cuda128_conditional_graph_stall") or getattr(_st, "_hc_cu128_patched", False):
        return False

    cuda_ver = getattr(torch.version, "cuda", None) or ""
    parts = cuda_ver.split(".")
    is_cu128_plus = False
    try:
        is_cu128_plus = len(parts) >= 2 and (int(parts[0]), int(parts[1])) >= (12, 8)
    except ValueError:
        is_cu128_plus = False
    if not is_cu128_plus:
        return False

    orig_try_graph = getattr(_st, "try_graph_greedy_draft_rejection", None)
    orig_capture = getattr(_st, "maybe_capture_sparse_target_graphs", None)

    def _is_sm70(dev: torch.device) -> bool:
        from .sm70_build import is_volta_device

        return is_volta_device(dev)

    if orig_try_graph is not None:
        def _guarded_try_graph(model: Any, rejection: Any, hidden: torch.Tensor, *args: Any, **kwargs: Any):
            if _is_sm70(hidden.device):
                return None
            return orig_try_graph(model, rejection, hidden, *args, **kwargs)
        _st.try_graph_greedy_draft_rejection = _guarded_try_graph  # type: ignore[assignment]

    if orig_capture is not None:
        def _guarded_capture(speculator: Any, *args: Any, **kwargs: Any):
            if _is_sm70(speculator.device):
                return None
            return orig_capture(speculator, *args, **kwargs)
        _st.maybe_capture_sparse_target_graphs = _guarded_capture  # type: ignore[assignment]

    _st._hc_cu128_patched = True  # type: ignore[attr-defined]
    log.info("q4sfuse.hc_ll_chunk64: backported Volta CUDA >= 12.8 conditional-graph stall bypass (-2ms/round)")
    return True


def _install_compact_topk_chunk64() -> bool:
    """Chunk `sm70_compact_topk.compact_half_topk` across 64-row slices when `M > 64`.

    Upstream `compact_half_topk` caps at `1 <= rows <= 64`, causing `B = 9..16` verifier
    batches (`M = 65..128`) to fall back to FP32-cast `torch.topk` (~1.4 ms vs ~0.25 ms).
    """
    try:
        from vllm.model_executor.layers import sm70_compact_topk as _ct
    except Exception:
        return False
    orig = getattr(_ct, "compact_half_topk", None)
    if orig is None or getattr(orig, "_hc_chunk64_wrapped", False):
        return False

    def _chunked_compact_half_topk(logits: torch.Tensor):
        if logits.ndim == 2 and logits.shape[0] <= 64:
            return orig(logits)
        if (
            not logits.is_cuda
            or logits.dtype != torch.float16
            or logits.ndim != 2
            or logits.shape[0] <= 0
            or logits.stride(1) != 1
        ):
            return None
        rows = int(logits.shape[0])
        vals = torch.empty((rows, 64), dtype=torch.float32, device=logits.device)
        ids = torch.empty((rows, 64), dtype=torch.int64, device=logits.device)
        for s in range(0, rows, 64):
            e = min(s + 64, rows)
            res = orig(logits[s:e])
            if res is None:
                return None
            vals[s:e].copy_(res[0])
            ids[s:e].copy_(res[1])
        return vals, ids

    _chunked_compact_half_topk._hc_chunk64_wrapped = True  # type: ignore[attr-defined]
    _ct.compact_half_topk = _chunked_compact_half_topk  # type: ignore[assignment]
    return True


def install() -> None:
    """Install chunked-64 HC LL collectives, compact_half_topk chunk64, PartialPrefixCache fixes, and Volta CUDA 12.8+ guard (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    _install_hc_ll_chunk64()
    _install_partial_prefix_fix()
    _install_volta_cuda128_cond_graph_bypass()
    _install_compact_topk_chunk64()
