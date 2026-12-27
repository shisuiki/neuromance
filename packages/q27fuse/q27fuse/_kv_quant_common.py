"""q27fuse._kv_quant_common - Shared runtime, preallocation, CoW, block-sizing, and Attention forward
scaffold for Q27 paged KV quantization modes (k6v4, k8v4, ts_qjl2).
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
from typing import Callable

import torch

FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63)
FULL_LAYER_SET = set(FULL_LAYERS)
TILE = 32
MAX_B = 256
MAX_ROUTE_A_TOK = 2048

_OFFSETS: dict[tuple[int | None, int], torch.Tensor] = {}
_AOT_TAGS: list[str] = []


def env_flag(name: str, default: str = "0") -> bool:
    return (os.environ.get(name, default) or default).strip() not in ("", "0", "false", "False")


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)) or str(default))


def align_up(v: int, mult: int) -> int:
    return ((v + mult - 1) // mult) * mult if v > 0 else 0


def load_kv_ext(
    *,
    name: str,
    default_cu: str,
    build_suffix: str,
    csrc_env: str,
    build_env: str,
):
    from .ops import _load, default_build_dir

    env_src = os.environ.get(csrc_env, "").strip()
    src = env_src if (env_src and os.path.isfile(env_src)) else default_cu
    bdir = os.environ.get(build_env, "").strip() or default_build_dir(build_suffix)
    return _load(
        name,
        src,
        build_suffix,
        extra_flags=["--ptxas-options=-v"],
        build_dir=bdir,
    )


def get_offsets(dev: torch.device, Q: int) -> torch.Tensor:
    key = (dev.index, Q)
    t = _OFFSETS.get(key)
    if t is None:
        t = torch.arange(-(Q - 1), 1, dtype=torch.int32, device=dev)
        _OFFSETS[key] = t
    return t


def pick_splits_default(B: int, Q: int, s_max: int) -> int:
    target_ctas = 320 if Q <= 2 else (240 if Q <= 4 else 160)
    return max(1, min(s_max, target_ctas // max(1, B)))


def ensure_runtime_buffers(owner_mod, device: torch.device, attr_prefix: str, mode_name: str) -> None:
    if getattr(owner_mod, f"{attr_prefix}rt_ready", False):
        return
    assert not torch.cuda.is_current_stream_capturing(), (
        f"q27fuse.{mode_name}: runtime buffers first initialized inside CUDA graph capture!"
    )
    setattr(
        owner_mod,
        f"{attr_prefix}q_norm_w1p",
        (1.0 + owner_mod.q_norm.weight.detach().to(device=device, dtype=torch.float32)).contiguous(),
    )
    setattr(
        owner_mod,
        f"{attr_prefix}k_norm_w1p",
        (1.0 + owner_mod.k_norm.weight.detach().to(device=device, dtype=torch.float32)).contiguous(),
    )
    setattr(owner_mod, f"{attr_prefix}rt_ready", True)


def ensure_exact_pool(
    owner_mod,
    k_cache: torch.Tensor,
    *,
    attr_prefix: str,
    mode_name: str,
    log: logging.Logger,
    pool_slots_override: int,
    max_num_seqs: int = 64,
) -> None:
    """Allocate per-layer ExactVPool buffers once kv_cache shape is known (outside CUDA graph capture!)."""
    sinks = getattr(owner_mod, f"{attr_prefix}sinks")
    recent = getattr(owner_mod, f"{attr_prefix}recent")
    if sinks <= 0 and recent <= 0:
        return
    num_blocks = int(k_cache.shape[0])
    page = int(k_cache.shape[1])
    hkv = int(k_cache.shape[2])
    total_sub = num_blocks * (page // TILE)
    cur_map = getattr(owner_mod, f"{attr_prefix}exact_map")
    if cur_map is not None and cur_map.numel() == total_sub:
        return
    assert not torch.cuda.is_current_stream_capturing(), (
        f"q27fuse.{mode_name}: ExactVPool first allocated inside CUDA graph capture!"
    )
    dev = k_cache.device
    s_tiles = sinks // TILE
    r_tiles = (recent // TILE + 2) if recent > 0 else 0
    n_sink, n_rec = _compute_exact_pool_slots(s_tiles, r_tiles, pool_slots_override, max_num_seqs)
    n_tot = n_sink + n_rec
    exact_map = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
    exact_owner = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
    exact_sig = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
    exact_v = torch.empty((n_tot, TILE, hkv, 256), dtype=torch.uint8, device=dev)
    exact_cursors = torch.zeros((2,), dtype=torch.int32, device=dev)

    setattr(owner_mod, f"{attr_prefix}n_sink_slots", n_sink)
    setattr(owner_mod, f"{attr_prefix}n_rec_slots", n_rec)
    setattr(owner_mod, f"{attr_prefix}num_blocks", num_blocks)
    setattr(owner_mod, f"{attr_prefix}tiles_per_blk", page // TILE)
    setattr(owner_mod, f"{attr_prefix}exact_map", exact_map)
    setattr(owner_mod, f"{attr_prefix}exact_owner", exact_owner)
    setattr(owner_mod, f"{attr_prefix}exact_sig", exact_sig)
    setattr(owner_mod, f"{attr_prefix}exact_v", exact_v)
    setattr(owner_mod, f"{attr_prefix}exact_cursors", exact_cursors)

    tag = getattr(owner_mod, f"{attr_prefix}tag")
    if dev.index == 0 and tag in ("L3", "mtp0"):
        mb = (
            exact_v.numel() + exact_map.numel() * 4 + exact_owner.numel() * 4 + exact_sig.numel() * 8
        ) / (1 << 20)
        log.warning(
            "q27fuse.%s: ExactVPool on %s -> sinks=%d (%d slots), recent=%d (%d slots), %.2f MiB/layer",
            mode_name, tag, sinks, n_sink, recent, n_rec, mb,
        )


def _compute_exact_pool_slots(s_tiles: int, r_tiles: int, ovr: int, max_num_seqs: int) -> tuple[int, int]:
    if ovr > 0:
        if s_tiles > 0 and r_tiles > 0:
            n_sink = max(s_tiles * 4, int(ovr * s_tiles / (s_tiles + r_tiles)))
            return n_sink, max(r_tiles * 4, ovr - n_sink)
        return (ovr, 0) if s_tiles > 0 else (0, ovr)
    n_sink = min(256, max(32, max_num_seqs) * s_tiles) if s_tiles > 0 else 0
    n_rec = min(512, max(32, max_num_seqs) * r_tiles) if r_tiles > 0 else 0
    return n_sink, n_rec


def owner_matches_storage(owner, storage_ptrs) -> bool:
    if storage_ptrs is None:
        return True
    kv_raw = getattr(owner.attn, "kv_cache", None)
    kv_t = kv_raw[0] if isinstance(kv_raw, (list, tuple)) and kv_raw else kv_raw
    if isinstance(kv_t, torch.Tensor) and kv_t.numel() > 0:
        return kv_t.untyped_storage().data_ptr() in storage_ptrs
    return True


def expand_cow_block_pairs(copies, ratio: int, num_blocks: int) -> tuple[list[int], list[int]]:
    srcs: list[int] = []
    dsts: list[int] = []
    for item in copies:
        s_blk = int(getattr(item, "src_block_id", item[0]))
        d_blk = int(getattr(item, "dst_block_id", item[1]))
        if s_blk < 0 or d_blk < 0 or s_blk == d_blk:
            continue
        for r in range(ratio):
            sp = s_blk * ratio + r
            dp = d_blk * ratio + r
            if sp < num_blocks and dp < num_blocks:
                srcs.append(sp)
                dsts.append(dp)
    return srcs, dsts


def _invalidate_exact_map_blocks(em: torch.Tensor, dst_blks: list[int], tpb: int) -> None:
    if len(dst_blks) <= 8:
        for dp in dst_blks:
            em[dp * tpb : (dp + 1) * tpb].fill_(-1)
    else:
        idx = torch.tensor(
            [dp * tpb + t for dp in dst_blks for t in range(tpb)],
            dtype=torch.int64,
            device=em.device,
        )
        em.index_fill_(0, idx, -1)


def install_exact_cow_hook(active_owners: list, attr_prefix: str, reg_flag: str) -> None:
    """Invalidate ExactVPool exact_map tiles on PartialPrefixCache CoW block copy."""
    try:
        from vllm.v1.worker import utils as _wu
    except Exception:  # noqa: BLE001
        return
    reg_fn = getattr(_wu, "register_kv_cache_block_copy_hook", None)
    if not callable(reg_fn) or getattr(_wu, reg_flag, False):
        return

    def _invalidate_cow(copies, num_blocks: int, storage_ptrs=None) -> None:
        if not copies or not active_owners:
            return
        by_ratio: dict[int, list[int]] = {}
        for owner in active_owners:
            em = getattr(owner, f"{attr_prefix}exact_map", None)
            tpb = int(getattr(owner, f"{attr_prefix}tiles_per_blk", 0))
            nblks = int(getattr(owner, f"{attr_prefix}num_blocks", 0))
            if em is None or tpb <= 0 or nblks <= 0 or not owner_matches_storage(owner, storage_ptrs):
                continue
            ratio = (nblks // num_blocks) if (num_blocks > 0 and nblks % num_blocks == 0) else 1
            dst_blks = by_ratio.get(ratio)
            if dst_blks is None:
                _, dst_blks = expand_cow_block_pairs(copies, ratio, nblks)
                by_ratio[ratio] = dst_blks
            if dst_blks:
                _invalidate_exact_map_blocks(em, dst_blks, tpb)

    reg_fn(_invalidate_cow)
    setattr(_wu, reg_flag, True)


def install_prealloc(
    *,
    mode_name: str,
    patch_flag: str,
    active_owners: list,
    ensure_workspace_fn: Callable,
    ensure_runtime_fn: Callable,
    ensure_pool_fn: Callable,
    log: logging.Logger,
    is_profiling_fn: Callable | None = None,
    on_profiling_finally: Callable | None = None,
) -> None:
    from vllm.v1.attention.backends.flash_v100 import kv_layout as _kv_layout
    from vllm.v1.worker.gpu import cudagraph_utils as CU

    M = CU.CudaGraphManager
    if getattr(M, patch_flag, False):
        return
    prev = M.capture

    def capture(self, *a, **kw):
        is_prof = bool(is_profiling_fn(self)) if is_profiling_fn is not None else False
        try:
            dev = torch.device(self.device) if not isinstance(self.device, torch.device) else self.device
            if dev.type == "cuda":
                ensure_workspace_fn(dev, 1)
                cfg = getattr(self, "vllm_config", None)
                mseqs = int(cfg.scheduler_config.max_num_seqs) if cfg is not None else 64
                for owner in active_owners:
                    ensure_runtime_fn(owner, dev)
                    kv_raw = getattr(owner.attn, "kv_cache", None)
                    kv_t = kv_raw[0] if isinstance(kv_raw, (list, tuple)) and len(kv_raw) > 0 else kv_raw
                    if isinstance(kv_t, torch.Tensor) and kv_t.numel() > 0:
                        kc, _ = _kv_layout.split_paged_kv_cache(kv_t)
                        ensure_pool_fn(owner, kc, mseqs, is_prof)
        except Exception as e:  # noqa: BLE001
            log.warning("q27fuse.%s: pre-capture init failed (%r)", mode_name, e)
        try:
            return prev(self, *a, **kw)
        finally:
            if is_prof and on_profiling_finally is not None:
                on_profiling_finally()

    M.capture = capture
    setattr(M, patch_flag, True)


def tag_aot_cache(tag: str) -> None:
    from vllm.compilation import decorators as D

    if tag not in _AOT_TAGS:
        _AOT_TAGS.append(tag)
    orig = D._model_hash_key
    if not getattr(orig, "_q27_kv_tagged", False):
        def _model_hash_key(fn):
            h = orig(fn)
            if _AOT_TAGS:
                h = hashlib.sha256((h + "|" + "|".join(_AOT_TAGS)).encode()).hexdigest()
            return h

        _model_hash_key._q27_kv_tagged = True
        D._model_hash_key = _model_hash_key

    try:
        from vllm.config.vllm import VllmConfig

        orig_ch = VllmConfig.compute_hash
        if not getattr(orig_ch, "_q27_kv_tagged", False):
            def _compute_hash(self):
                h = orig_ch(self)
                if _AOT_TAGS:
                    h = hashlib.sha256((h + "|" + "|".join(_AOT_TAGS)).encode()).hexdigest()
                return h

            _compute_hash._q27_kv_tagged = True
            VllmConfig.compute_hash = _compute_hash
    except Exception:  # noqa: BLE001
        pass


def _reset_default_hybrid_block_sizes(cc) -> None:
    if (cc.block_size or 0) > 256 and (
        getattr(cc, "mamba_cache_mode", None) == "align" or not hasattr(cc, "mamba_cache_mode")
    ):
        cc.block_size = 32
        cc.user_specified_block_size = False
        cc.mamba_block_size = None
        cc.user_specified_mamba_block_size = False
    elif not getattr(cc, "user_specified_block_size", False) and (cc.block_size or 0) > 256:
        cc.block_size = 32
        if not getattr(cc, "user_specified_mamba_block_size", False):
            cc.mamba_block_size = None


def _align_post_block_sizes(cc, half_b: int, tile: int) -> None:
    if cc.block_size and (cc.block_size % tile) != 0:
        cc.block_size = align_up(cc.block_size, tile)
        if getattr(cc, "mamba_page_size_padded", None) is not None:
            cc.mamba_page_size_padded = cc.block_size * 2 * half_b
    mbs = getattr(cc, "mamba_block_size", None)
    if isinstance(mbs, int) and mbs > 0 and cc.block_size and (mbs % cc.block_size) != 0:
        cc.mamba_block_size = align_up(mbs, cc.block_size)
    ret = getattr(cc, "prefix_cache_retention_interval", None)
    bs_eff = max(cc.block_size or 0, getattr(cc, "mamba_block_size", None) or 0)
    if isinstance(ret, int) and ret > 0 and bs_eff > 0 and (ret % bs_eff) != 0:
        cc.prefix_cache_retention_interval = align_up(ret, bs_eff)


def _patch_retention_alignment(mode_name: str, ret_flag: str, log: logging.Logger | None) -> None:
    try:
        from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator

        if getattr(KVCacheCoordinator, ret_flag, False):
            return
        orig_cfg_ret = KVCacheCoordinator.configure_prefix_cache_retention

        def _configure_retention(self, interval: int):
            if isinstance(interval, int) and interval > 0:
                mamba = [m for m in self.single_type_managers if hasattr(m, "block_size")]
                alignment = getattr(self, "lcm_block_size", mamba[0].block_size if mamba else 0)
                if alignment and alignment > 0 and (interval % alignment) != 0:
                    aligned = align_up(interval, alignment)
                    if log is not None:
                        log.warning(
                            "q27fuse.%s: aligning prefix_cache_retention_interval %d -> %d (alignment=%d)",
                            mode_name, interval, aligned, alignment,
                        )
                    interval = aligned
            return orig_cfg_ret(self, interval)

        KVCacheCoordinator.configure_prefix_cache_retention = _configure_retention
        setattr(KVCacheCoordinator, ret_flag, True)
    except Exception:  # noqa: BLE001
        pass


def install_hybrid_block_sizing(
    *,
    mode_name: str,
    bs_flag: str,
    ret_flag: str,
    half_b: int,
    tile: int,
    mtp_on: bool,
    log_retention: logging.Logger | None = None,
) -> None:
    """Align Mamba/Attention hybrid page sizing to a compressed KV mode's `half_b` width."""
    try:
        from vllm.platforms.interface import Platform
    except Exception:  # noqa: BLE001
        return
    if getattr(Platform, bs_flag, False) or not hasattr(Platform, "update_block_size_for_backend"):
        return
    orig_fn = Platform.update_block_size_for_backend.__func__

    @classmethod
    def _update_block_size(cls, vllm_config):
        mc = vllm_config.model_config
        cc = vllm_config.cache_config
        tc = getattr(mc, "hf_text_config", None)
        is_q35 = getattr(tc, "model_type", "") == "qwen3_5_text" and getattr(tc, "hidden_size", 0) == 5120
        has_mtp = vllm_config.speculative_config is not None
        has_dfly2 = bool(os.environ.get("Q27_DFLY2_CKPT", "").strip())
        if not is_q35 or (has_mtp and not mtp_on and not has_dfly2):
            return orig_fn(cls, vllm_config)

        orig_get_hs = mc.get_head_size
        draft_mc = getattr(vllm_config.speculative_config, "draft_model_config", None)
        orig_draft_hs = getattr(draft_mc, "get_head_size", None) if draft_mc is not None else None
        _reset_default_hybrid_block_sizes(cc)
        mc.get_head_size = lambda: half_b
        if draft_mc is not None and orig_draft_hs is not None:
            draft_mc.get_head_size = lambda: half_b
        try:
            res = orig_fn(cls, vllm_config)
        finally:
            mc.get_head_size = orig_get_hs
            if draft_mc is not None and orig_draft_hs is not None:
                draft_mc.get_head_size = orig_draft_hs
        _align_post_block_sizes(cc, half_b, tile)
        return res

    Platform.update_block_size_for_backend = _update_block_size
    setattr(Platform, bs_flag, True)
    _patch_retention_alignment(mode_name, ret_flag, log_retention)


def resolve_layer_tag(owner_mod, prefix: str, mtp_on: bool) -> str | None:
    if "mtp" in (prefix or "").lower():
        return "mtp0" if mtp_on else None
    lidx = getattr(owner_mod, "layer_idx", None)
    if lidx is None:
        from vllm.model_executor.models.utils import extract_layer_index
        lidx = extract_layer_index(prefix)
    return f"L{lidx}" if lidx in FULL_LAYER_SET else None


def patch_attn_kv_spec(attn_mod, mode_name: str, half_b: int) -> None:
    if hasattr(attn_mod, "get_kv_cache_config"):
        orig_get_cfg = attn_mod.get_kv_cache_config

        def _get_kv_cache_config(vllm_config):
            cfg = orig_get_cfg(vllm_config)
            if cfg is None:
                return None
            spec = cfg.spec
            assert spec.dtype in (torch.uint8, torch.float8_e4m3fn), (
                f"q27fuse.{mode_name} requires --kv-cache-dtype fp8, got spec.dtype={spec.dtype}"
            )
            return dataclasses.replace(
                cfg,
                spec=dataclasses.replace(
                    spec,
                    head_size=half_b,
                    head_size_v=half_b,
                    state_content_bytes=None,
                ),
            )

        attn_mod.get_kv_cache_config = _get_kv_cache_config
        return

    orig_get_spec = attn_mod.get_kv_cache_spec

    def _get_kv_cache_spec(vllm_config):
        spec = orig_get_spec(vllm_config)
        if spec is None:
            return None
        assert spec.dtype in (torch.uint8, torch.float8_e4m3fn), (
            f"q27fuse.{mode_name} requires --kv-cache-dtype fp8, got spec.dtype={spec.dtype}"
        )
        return dataclasses.replace(spec, head_size=half_b, head_size_v=half_b)

    attn_mod.get_kv_cache_spec = _get_kv_cache_spec


def run_attention_forward(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    output: torch.Tensor | None,
    encoded_name: str,
    *,
    direct_o_proj: bool = False,
) -> torch.Tensor:
    n = hidden_states.shape[0]
    qkv, _ = self.qkv_proj(hidden_states)
    attn_out = torch.empty((n, self.q_size), dtype=hidden_states.dtype, device=hidden_states.device)
    torch.ops.vllm.unified_attention_with_output(
        qkv,
        positions,
        positions,
        attn_out.view(n, self.num_heads, self.head_dim),
        encoded_name,
    )
    op = self.o_proj
    if (
        direct_o_proj
        and output is not None
        and output.shape == (n, self.hidden_size)
        and output.dtype == torch.float16
        and output.is_contiguous()
        and op.bias is None
        and not op.reduce_results
    ):
        target = getattr(op, "scheme", None) or getattr(op, "quant_method", None)
        sup = getattr(target, "supports_direct_output", None)
        if callable(sup) and sup(op):
            return target.apply_weights(op, attn_out, output=output)
    projected_output, _ = op(attn_out)
    if output is not None:
        output[:] = projected_output
    return projected_output


# --------------------------------------------------------- Shared Attention.impl.forward pipeline

def _handle_profile_pass(output: torch.Tensor, tag: str, reserve_bytes_fn: Callable[[], int]) -> torch.Tensor:
    if not torch.cuda.is_current_stream_capturing() and output.is_cuda and output.numel() >= 6 * 256:
        from vllm.v1.attention.backends.flash_v100 import dense_prefill as _dense_prefill

        q_prof = output.view(-1, 6, 256)
        _dense_prefill.profile_sm70_prefill_workspace(q_prof, 1)
        _dense_prefill.profile_sm70_long_prefix_workspaces(
            q_prof, num_kv_heads=1, max_model_len=32768, kv_block_size=2048, fp8_bridge=False
        )
        if tag == "L3":
            _get_pad = getattr(_dense_prefill, "_get_sm70_79t_q8192_padding_workspace", None)
            if _get_pad is not None:
                _get_pad(q_prof[:1].unsqueeze(0), 4096)
            _get_skv = getattr(_dense_prefill, "_get_prefill_dense_splitkv_workspace", None)
            if _get_skv is not None and q_prof.shape[0] >= 64:
                _get_skv(q_prof[:64].unsqueeze(0))
            res_bytes = int(reserve_bytes_fn())
            if res_bytes > 0:
                _res = torch.empty((res_bytes,), dtype=torch.uint8, device=output.device)
                del _res
    return output.fill_(0)


def _resolve_slot_mapping(attn_metadata, layer, N: int) -> torch.Tensor:
    sm = getattr(attn_metadata, "slot_mapping", None)
    if sm is None:
        from vllm.forward_context import get_forward_context

        sm_map = get_forward_context().slot_mapping
        sm = sm_map[layer.layer_name] if isinstance(sm_map, dict) else sm_map
    return sm[:N].contiguous()


def _is_uniform_qlen(attn_metadata, B_bt: int, max_q: int) -> bool:
    uni = getattr(attn_metadata, "is_uniform_qlen", None)
    if uni is None:
        uni = getattr(attn_metadata, "_q27_is_uniform_qlen", None)
    if uni is not None:
        return bool(uni)
    qsl_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    if qsl_cpu is not None and len(qsl_cpu) == B_bt + 1:
        uni = bool(torch.all((qsl_cpu[1:] - qsl_cpu[:-1]) == max_q).item())
    else:
        qsl = attn_metadata.query_start_loc
        uni = bool(torch.all((qsl[1:] - qsl[:-1]) == max_q).item()) if len(qsl) == B_bt + 1 else False
    try:
        attn_metadata._q27_is_uniform_qlen = uni
    except (AttributeError, TypeError):
        pass
    return uni


def _detect_route_a(attn_metadata, N: int, is_capturing: bool) -> tuple[bool, int, int]:
    max_q = int(attn_metadata.max_query_len)
    B_bt = int(attn_metadata.seq_lens.shape[0])
    if N > MAX_ROUTE_A_TOK:
        return False, 1, B_bt
    if max_q == 1 and N == B_bt:
        return True, 1, B_bt
    if 2 <= max_q <= 8 and B_bt > 0 and N == B_bt * max_q:
        if is_capturing or _is_uniform_qlen(attn_metadata, B_bt, max_q):
            return True, max_q, B_bt
    return False, 1, B_bt


def _compute_per_row_lens(
    attn_metadata, seq_lens: torch.Tensor, dev: torch.device, N: int, Q: int, *, allow_smallq: bool
) -> torch.Tensor:
    if Q == 1:
        return seq_lens.contiguous()
    if allow_smallq:
        smallq = getattr(attn_metadata, "smallq_decode_seq_lens", None)
        if smallq is not None and int(smallq.shape[0]) >= N:
            return smallq[:N].contiguous()
    offs = get_offsets(dev, Q)
    return (seq_lens[:, None] + offs[None, :]).clamp_(min=0).reshape(-1).contiguous()


def _cached_has_prefix(attn_metadata, kv_layout) -> bool:
    has_prefix = getattr(attn_metadata, "has_prefix_context_bool", None)
    if has_prefix is None:
        has_prefix = getattr(attn_metadata, "_q27_has_prefix", None)
    if has_prefix is None:
        has_prefix = kv_layout.has_prefix_context(attn_metadata)
        try:
            attn_metadata._q27_has_prefix = has_prefix
        except (AttributeError, TypeError):
            pass
    return bool(has_prefix)


def _cached_qsl_cpu(attn_metadata) -> torch.Tensor:
    qsl_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    if qsl_cpu is None:
        qsl_cpu = getattr(attn_metadata, "_q27_qsl_cpu", None)
    if qsl_cpu is None:
        qsl_cpu = attn_metadata.query_start_loc.cpu()
        try:
            attn_metadata._q27_qsl_cpu = qsl_cpu
        except (AttributeError, TypeError):
            pass
    return qsl_cpu


def _cached_seq_lens_cpu(attn_metadata, seq_lens_gpu: torch.Tensor, num_seqs: int) -> torch.Tensor:
    meta_sl = getattr(attn_metadata, "seq_lens_cpu", None)
    if meta_sl is not None and meta_sl.numel() >= num_seqs:
        return meta_sl[:num_seqs]
    cached_sl = getattr(attn_metadata, "_q27_seq_lens_cpu", None)
    if cached_sl is not None and cached_sl.numel() >= num_seqs:
        return cached_sl[:num_seqs]
    sl = seq_lens_gpu.cpu()
    try:
        attn_metadata._q27_seq_lens_cpu = sl
    except (AttributeError, TypeError):
        pass
    return sl


def _build_tok_seq_lens(
    seq_lens_cpu: torch.Tensor, qsl: torch.Tensor, N: int, dev: torch.device
) -> torch.Tensor:
    q_lens_cpu = qsl[1:] - qsl[:-1]
    tsl = torch.repeat_interleave(seq_lens_cpu.to(torch.int32), q_lens_cpu.to(torch.int64))
    if tsl.numel() < N:
        tsl = torch.cat([tsl, torch.zeros((N - tsl.numel(),), dtype=torch.int32)], dim=0)
    return tsl[:N].to(dev, non_blocking=True)


def _partition_route_b2_seqs(
    qsl_list: list[int],
    num_seqs: int,
    output: torch.Tensor,
    seq_lens_list: list[int] | None,
    max_dec_len: int | None,
) -> tuple[dict[int, list[tuple[int, int, int]]], list[tuple[int, int, int]]]:
    dec_groups: dict[int, list[tuple[int, int, int]]] = {}
    pf_seqs: list[tuple[int, int, int]] = []
    for b_i in range(num_seqs):
        qs = int(qsl_list[b_i])
        qe = int(qsl_list[b_i + 1])
        q_len = qe - qs
        if q_len <= 0:
            continue
        if seq_lens_list is not None and seq_lens_list[b_i] <= 0:
            output[qs:qe].zero_()
            continue
        can_dec = (1 <= q_len <= 8) and (
            max_dec_len is None or seq_lens_list is None or seq_lens_list[b_i] <= max_dec_len
        )
        if can_dec:
            dec_groups.setdefault(q_len, []).append((b_i, qs, qe))
        else:
            pf_seqs.append((b_i, qs, qe))
    return dec_groups, pf_seqs


def _slice_decode_group(
    items: list[tuple[int, int, int]],
    Q_g: int,
    block_table: torch.Tensor,
    seq_lens_gpu: torch.Tensor,
    q_full: torch.Tensor,
    qkv: torch.Tensor,
    output: torch.Tensor,
    dev: torch.device,
):
    B_g = len(items)
    b0 = items[0][0]
    if items[-1][0] - b0 == B_g - 1:
        bt_g = block_table[b0 : b0 + B_g]
        sl_g = seq_lens_gpu[b0 : b0 + B_g]
    else:
        b_idx = torch.tensor([it[0] for it in items], dtype=torch.int64, device=dev)
        bt_g = block_table.index_select(0, b_idx).contiguous()
        sl_g = seq_lens_gpu.index_select(0, b_idx).contiguous()

    tok0, tok1 = items[0][1], items[-1][2]
    if tok1 - tok0 == B_g * Q_g:
        q_g = q_full[tok0:tok1]
        if not q_g.is_contiguous():
            q_g = q_g.contiguous()
        qkv_g = qkv[tok0:tok1]
        if qkv_g.stride(1) != 1:
            qkv_g = qkv_g.contiguous()
        out_slice = output[tok0:tok1]
        out_direct = out_slice.is_contiguous()
        out_g = out_slice if out_direct else torch.empty_like(q_g)
        return bt_g, sl_g, q_g, qkv_g, out_g, out_direct, None, tok0, tok1

    tok_idx = torch.tensor(
        [t for _, qs, qe in items for t in range(qs, qe)],
        dtype=torch.int64,
        device=dev,
    )
    q_g = q_full.index_select(0, tok_idx).contiguous()
    qkv_g = qkv.index_select(0, tok_idx).contiguous()
    return bt_g, sl_g, q_g, qkv_g, torch.empty_like(q_g), False, tok_idx, tok0, tok1


def _run_route_b2_decode_groups(
    codec,
    dec_groups: dict[int, list[tuple[int, int, int]]],
    block_table: torch.Tensor,
    seq_lens_gpu: torch.Tensor,
    q_full: torch.Tensor,
    qkv: torch.Tensor,
    output: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    dev: torch.device,
    k_scale: float,
    v_scale: float,
) -> None:
    for Q_g, all_items in dec_groups.items():
        for g0 in range(0, len(all_items), MAX_B):
            items = all_items[g0 : g0 + MAX_B]
            B_g = len(items)
            bt_g, sl_g, q_g, qkv_g, out_g, out_direct, tok_idx, tok0, tok1 = _slice_decode_group(
                items, Q_g, block_table, seq_lens_gpu, q_full, qkv, output, dev
            )
            per_row_lens = _compute_per_row_lens(None, sl_g, dev, B_g * Q_g, Q_g, allow_smallq=False)
            codec.run_decode(
                dev, k_cache, v_cache, q_g, qkv_g, out_g, bt_g, per_row_lens, B_g, Q_g,
                k_scale, v_scale, is_route_a=False, is_capturing=False,
            )
            if not out_direct:
                if tok_idx is None:
                    output[tok0:tok1].copy_(out_g)
                else:
                    output.index_copy_(0, tok_idx, out_g)


def _run_prefill_fa2_seq(
    try_fa2,
    flash_attn_holder: list,
    q_pf: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    out_pf_buf: torch.Tensor,
    cu_pair,
    q_len: int,
    kv_len: int,
    scale: float,
    ops_mod,
) -> torch.Tensor:
    fa_out = None
    if try_fa2 is not None and q_len >= 64:
        fa_out = try_fa2(
            q_pf.unsqueeze(0),
            k_seq.unsqueeze(0),
            v_seq.unsqueeze(0),
            cu_seqlens_q=cu_pair[0],
            cu_seqlens_k=cu_pair[1],
            max_seqlen_q=q_len,
            max_seqlen_k=kv_len,
            softmax_scale=scale,
            causal=True,
            window_size=(-1, -1),
            out=out_pf_buf.unsqueeze(0),
        )
    if fa_out is None:
        if not flash_attn_holder:
            flash_attn_holder.append(ops_mod.get_flash_ops()[0])
        flash_attn_holder[0](
            q_pf.unsqueeze(0),
            k_seq.unsqueeze(0),
            v_seq.unsqueeze(0),
            softmax_scale=scale,
            causal=True,
            out=out_pf_buf.unsqueeze(0),
        )
        return out_pf_buf
    fa_t = fa_out[0] if isinstance(fa_out, tuple) else fa_out
    return fa_t.view_as(out_pf_buf) if isinstance(fa_t, torch.Tensor) else out_pf_buf


def _gather_prefill_metadata(
    pf_seqs: list[tuple[int, int, int]],
    block_table: torch.Tensor,
    seq_lens_gpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    dev: torch.device,
):
    P = len(pf_seqs)
    pb0 = pf_seqs[0][0]
    if pf_seqs[-1][0] - pb0 == P - 1:
        pf_bt = block_table[pb0 : pb0 + P]
        pf_sl_gpu = seq_lens_gpu[pb0 : pb0 + P].contiguous()
        pf_sl_cpu = seq_lens_cpu[pb0 : pb0 + P]
    else:
        pf_b_cpu = torch.tensor([it[0] for it in pf_seqs], dtype=torch.int64)
        pf_b_gpu = pf_b_cpu.to(dev, non_blocking=True)
        pf_bt = block_table.index_select(0, pf_b_gpu).contiguous()
        pf_sl_gpu = seq_lens_gpu.index_select(0, pf_b_gpu).contiguous()
        pf_sl_cpu = seq_lens_cpu.index_select(0, pf_b_cpu)
    pf_cu_kv_cpu = torch.zeros((P + 1,), dtype=torch.int32)
    torch.cumsum(pf_sl_cpu, dim=0, out=pf_cu_kv_cpu[1:])
    return pf_bt, pf_sl_gpu, pf_cu_kv_cpu, int(pf_cu_kv_cpu[-1].item())


def _run_route_b2_prefill_seqs(
    codec,
    pf_seqs: list[tuple[int, int, int]],
    block_table: torch.Tensor,
    seq_lens_gpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    q_full: torch.Tensor,
    qkv: torch.Tensor,
    output: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    scale: float,
    k_scale: float,
    v_scale: float,
    dense_prefill,
    ops_mod,
) -> None:
    pf_bt, pf_sl_gpu, pf_cu_kv_cpu, total_pf_kv = _gather_prefill_metadata(
        pf_seqs, block_table, seq_lens_gpu, seq_lens_cpu, dev
    )
    if total_pf_kv <= 0:
        for _, qs, qe in pf_seqs:
            if qe > qs:
                output[qs:qe].zero_()
        return

    pf_cu_kv_gpu = pf_cu_kv_cpu.to(dev, non_blocking=True)
    k_all = torch.empty((total_pf_kv, 1, 256), dtype=dtype, device=dev)
    v_all = torch.empty((total_pf_kv, 1, 256), dtype=dtype, device=dev)
    use_rotated = codec.gather_dequant(k_cache, v_cache, pf_bt, pf_sl_gpu, pf_cu_kv_gpu, k_all, v_all, k_scale, v_scale)

    try_fa2 = getattr(dense_prefill, "try_sm70_fa2_d256_prefill", None)
    cu_kv_list = pf_cu_kv_cpu.tolist()
    cu_pairs_gpu = None
    if try_fa2 is not None:
        cu_pairs_cpu = torch.zeros((len(pf_seqs), 2, 2), dtype=torch.int32)
        for p_i, (_, qs, qe) in enumerate(pf_seqs):
            cu_pairs_cpu[p_i, 0, 1] = qe - qs
            cu_pairs_cpu[p_i, 1, 1] = cu_kv_list[p_i + 1] - cu_kv_list[p_i]
        cu_pairs_gpu = cu_pairs_cpu.to(dev, non_blocking=True)

    flash_attn_holder: list = []
    for p_i, (_, qs, qe) in enumerate(pf_seqs):
        q_len = qe - qs
        ks, ke = cu_kv_list[p_i], cu_kv_list[p_i + 1]
        kv_len = ke - ks
        if q_len <= 0:
            continue
        if kv_len <= 0:
            output[qs:qe].zero_()
            continue
        q_pf = q_full[qs:qe]
        if not q_pf.is_contiguous():
            q_pf = q_pf.contiguous()
        if use_rotated:
            codec.rot_q(q_pf)
        out_pf = output[qs:qe]
        out_pf_direct = out_pf.is_contiguous()
        out_pf_buf = out_pf if out_pf_direct else torch.empty_like(q_pf)
        cu_pair = cu_pairs_gpu[p_i] if cu_pairs_gpu is not None else None
        out_raw = _run_prefill_fa2_seq(
            try_fa2, flash_attn_holder, q_pf, k_all[ks:ke], v_all[ks:ke],
            out_pf_buf, cu_pair, q_len, kv_len, scale, ops_mod,
        )
        qkv_pf = qkv[qs:qe]
        if qkv_pf.stride(1) != 1 or (qkv_pf.data_ptr() & 15) != 0:
            qkv_pf = qkv_pf.contiguous()
        codec.post_prefill_gate(out_raw, qkv_pf, out_pf_buf, use_rotated)
        if not out_pf_direct:
            out_pf.copy_(out_pf_buf)


def _run_route_b(
    codec,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    attn_metadata,
    output: torch.Tensor,
    dev: torch.device,
    N: int,
    k_scale: float,
    v_scale: float,
    dense_prefill,
    kv_layout,
    ops_mod,
) -> torch.Tensor:
    dtype = qkv.dtype
    has_prefix = _cached_has_prefix(attn_metadata, kv_layout)
    num_actual = min(int(attn_metadata.num_actual_tokens), N)
    qsl = kv_layout.normalize_query_start_loc_for_available_tokens(_cached_qsl_cpu(attn_metadata), num_actual)
    num_seqs = len(qsl) - 1
    seq_lens_gpu = attn_metadata.seq_lens[:num_seqs].contiguous() if num_seqs > 0 else attn_metadata.seq_lens[:0]

    need_sl_cpu = num_seqs > 0 and (has_prefix or codec.needs_prefill_tok_seq_lens())
    seq_lens_cpu = _cached_seq_lens_cpu(attn_metadata, seq_lens_gpu, num_seqs) if need_sl_cpu else None
    tok_seq_lens = (
        _build_tok_seq_lens(seq_lens_cpu, qsl, N, dev)
        if (codec.needs_prefill_tok_seq_lens() and seq_lens_cpu is not None)
        else None
    )

    q_full = torch.empty((N, 6, 256), dtype=dtype, device=dev)
    if not has_prefix:
        codec.log_route_b1(dev, num_actual)
        k_full = torch.empty((N, 1, 256), dtype=dtype, device=dev)
        v_full = torch.empty((N, 1, 256), dtype=dtype, device=dev)
        codec.prep_write(
            qkv, positions, cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
            k_full, v_full, tok_seq_lens, k_scale, v_scale,
        )
        dense_prefill.flash_v100_dense_prefill(
            query=q_full, key=k_full, value=v_full, output=output,
            query_start_loc=qsl, num_actual_tokens=num_actual,
            softmax_scale=codec.scale, causal=True, window_size=(-1, -1),
            query_start_loc_device=attn_metadata.query_start_loc,
        )
        codec.gate_only(output, qkv, output)
        return output

    codec.prep_write(
        qkv, positions, cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
        None, None, tok_seq_lens, k_scale, v_scale,
    )
    if num_seqs == 0:
        if num_actual < N:
            output[num_actual:].zero_()
        return output

    seq_lens_list = seq_lens_cpu.tolist() if seq_lens_cpu is not None else None
    dec_groups, pf_seqs = _partition_route_b2_seqs(
        qsl.tolist(), num_seqs, output, seq_lens_list, codec.max_dec_len
    )
    codec.log_route_b2(dev, sum(len(v) for v in dec_groups.values()), len(pf_seqs), num_seqs)

    if dec_groups:
        _run_route_b2_decode_groups(
            codec, dec_groups, attn_metadata.block_table, seq_lens_gpu, q_full, qkv, output,
            k_cache, v_cache, dev, k_scale, v_scale,
        )
    if pf_seqs:
        _run_route_b2_prefill_seqs(
            codec, pf_seqs, attn_metadata.block_table, seq_lens_gpu, seq_lens_cpu, q_full, qkv, output,
            k_cache, v_cache, dev, dtype, codec.scale, k_scale, v_scale, dense_prefill, ops_mod,
        )
    if num_actual < N:
        output[num_actual:].zero_()
    return output


def make_impl_forward(owner_mod, codec):
    """Build the unified Attention.impl.forward bound to a mode-specific `codec`."""
    from vllm.v1.attention.backends.flash_v100 import dense_prefill as _dense_prefill
    from vllm.v1.attention.backends.flash_v100 import kv_layout as _kv_layout
    from vllm.v1.attention.backends.flash_v100 import ops as _ops

    def impl_forward(
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale=None,
        output_block_scale=None,
    ) -> torch.Tensor:
        assert output is not None
        if attn_metadata is None:
            return _handle_profile_pass(output, codec.tag, codec.reserve_bytes)

        qkv = query
        positions = key
        dev = qkv.device
        codec.prepare_runtime(dev)

        N = int(qkv.shape[0])
        if N == 0:
            return output

        k_cache, v_cache = _kv_layout.split_paged_kv_cache(kv_cache)
        if k_cache.dtype != torch.uint8:
            k_cache = k_cache.view(torch.uint8)
            v_cache = v_cache.view(torch.uint8)
        codec.prepare_pool(k_cache)

        slot_mapping = _resolve_slot_mapping(attn_metadata, layer, N)
        cos_sin_cache = owner_mod.rotary_emb.cos_sin_cache
        k_scale = float(getattr(layer, "_k_scale_float", 1.0))
        v_scale = float(getattr(layer, "_v_scale_float", 1.0))

        is_capturing = torch.cuda.is_current_stream_capturing()
        use_route_a, Q, B_bt = _detect_route_a(attn_metadata, N, is_capturing)
        if use_route_a:
            q_full = codec.get_route_a_q_buf(dev, N)
            codec.prep_write(
                qkv, positions, cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
                None, None, None, k_scale, v_scale,
            )
            per_row_lens = _compute_per_row_lens(
                attn_metadata, attn_metadata.seq_lens[:B_bt], dev, N, Q, allow_smallq=True
            )
            codec.run_decode(
                dev, k_cache, v_cache, q_full, qkv, output, attn_metadata.block_table[:B_bt],
                per_row_lens, B_bt, Q, k_scale, v_scale, is_route_a=True, is_capturing=is_capturing,
            )
            return output

        return _run_route_b(
            codec, qkv, positions, cos_sin_cache, slot_mapping, k_cache, v_cache,
            attn_metadata, output, dev, N, k_scale, v_scale, _dense_prefill, _kv_layout, _ops,
        )

    return impl_forward
