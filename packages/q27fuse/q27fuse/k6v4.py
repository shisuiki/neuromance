"""q27fuse.k6v4 - Zero-spill Volta (sm_70) TurboQuant K6V4 paged KV cache & Exact-FP8 Sinks/Recent backend for Qwen3.8-27B.

Activated only when Q27_K6V4=1 (mutually exclusive with Q27_K8V4, Q27_TS_QJL2; zero impact when unset/0).
"""
from __future__ import annotations

import hashlib
import inspect
import logging

import torch

from . import _kv_quant_common as _C
from ._kv_quant_common import (
    FULL_LAYER_SET as FULL_LAYER_SET,
    FULL_LAYERS as FULL_LAYERS,
    MAX_B,
    MAX_ROUTE_A_TOK,
    TILE,
)

log = logging.getLogger("q27fuse.k6v4")

HALF_B = 168

_EXT = None
_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SEEN: set = set()
_ACTIVE_OWNERS: list = []


def enabled() -> bool:
    return _C.env_flag("Q27_K6V4", "0")


def sinks_cfg() -> int:
    return _C.align_up(_C.env_int("Q27_K6V4_SINKS", 64), TILE)


def recent_cfg() -> int:
    return _C.align_up(_C.env_int("Q27_K6V4_RECENT", 256), TILE)


def mtp_enabled() -> bool:
    return _C.env_flag("Q27_K6V4_MTP", "1")


def _splits_cfg() -> int:
    return _C.env_int("Q27_K6V4_S", 128)


def _pool_slots_override() -> int:
    return _C.env_int("Q27_K6V4_POOL_SLOTS", 0)


def layer_seeds(tag: str, tp_rank: int) -> tuple[int, int]:
    hk = hashlib.sha256(f"q27.k6v4.K.{tag}.r{tp_rank}".encode()).digest()
    hv = hashlib.sha256(f"q27.k6v4.V.{tag}.r{tp_rank}".encode()).digest()
    return int.from_bytes(hk[:4], "little"), int.from_bytes(hv[:4], "little")


def k6v4_ext():
    global _EXT
    if _EXT is None:
        _EXT = _C.load_kv_ext(
            name="q27_attn_k6v4_mq",
            default_cu="attn_k6v4_mq.cu",
            build_suffix="_k6v4",
            csrc_env="Q27_K6V4_CSRC",
            build_env="Q27_K6V4_BUILD",
        )
    return _EXT


def _get_offsets(dev: torch.device, Q: int) -> torch.Tensor:
    return _C.get_offsets(dev, Q)


def _pick_splits(B: int, Q: int) -> int:
    return _C.pick_splits_default(B, Q, _splits_cfg())


def _ensure_runtime_buffers(owner_mod, device: torch.device) -> None:
    _C.ensure_runtime_buffers(owner_mod, device, "_k6v4_", "k6v4")


def _ensure_workspace(dev: torch.device, hkv: int = 1):
    key = (dev.index, hkv)
    ws = _WS.get(key)
    if ws is not None:
        return ws
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.k6v4: workspace first allocated inside CUDA graph capture!"
    )
    ext = k6v4_ext()
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ext.init(idx)
    use_ex = (sinks_cfg() > 0) or (recent_cfg() > 0)
    n_po, n_pml = 16, 16
    with torch.cuda.device(dev):
        for Q in range(1, 9):
            for b in range(1, MAX_B + 1):
                a, c2 = ext.k6v4_workspace(b * hkv, _pick_splits(b, Q), Q, use_ex)
                n_po = max(n_po, int(a))
                n_pml = max(n_pml, int(c2))
        po = torch.empty((n_po,), dtype=torch.float32, device=dev)
        pml = torch.empty((n_pml,), dtype=torch.float32, device=dev)
        q_full_buf = torch.empty((MAX_ROUTE_A_TOK * 6 * 256,), dtype=torch.float16, device=dev)
        for Q in range(1, 9):
            _get_offsets(dev, Q)
    _WS[key] = (po, pml, q_full_buf)
    if idx == 0:
        tot_mb = ((n_po + n_pml) * 4 + q_full_buf.numel() * 2) / (1 << 20)
        log.warning(
            "q27fuse.k6v4: preallocated workspace %.2f MiB on cuda:%d (po=%d, pml=%d, exact=%s)",
            tot_mb, idx, n_po, n_pml, use_ex,
        )
    return _WS[key]


def _ensure_exact_pool(owner_mod, k_cache: torch.Tensor, max_num_seqs: int = 64) -> None:
    _C.ensure_exact_pool(
        owner_mod, k_cache, attr_prefix="_k6v4_", mode_name="k6v4",
        log=log, pool_slots_override=_pool_slots_override(), max_num_seqs=max_num_seqs,
    )


def _install_prealloc() -> None:
    _C.install_prealloc(
        mode_name="k6v4",
        patch_flag="_q27_k6v4_prealloc",
        active_owners=_ACTIVE_OWNERS,
        ensure_workspace_fn=_ensure_workspace,
        ensure_runtime_fn=_ensure_runtime_buffers,
        ensure_pool_fn=lambda owner, kc, mseqs, _prof: _ensure_exact_pool(owner, kc, mseqs),
        log=log,
    )


def _install_copy_blocks_hook() -> None:
    _C.install_exact_cow_hook(_ACTIVE_OWNERS, "_k6v4_", "_q27_k6v4_v035_copy_registered")


def _tag_aot_cache(tag: str) -> None:
    _C.tag_aot_cache(tag)


def _install_hybrid_block_sizing(mtp_on: bool) -> None:
    _C.install_hybrid_block_sizing(
        mode_name="k6v4", bs_flag="_q27_k6v4_bs_patched", ret_flag="_q27_k6v4_ret_patched",
        half_b=HALF_B, tile=TILE, mtp_on=mtp_on,
    )


class _K6V4Codec:
    max_dec_len: int | None = None

    def __init__(self, owner_mod) -> None:
        self.owner = owner_mod
        self.scale = float(owner_mod.scaling)
        self.eps = float(owner_mod.q_norm.variance_epsilon)
        self.tag = owner_mod._k6v4_tag
        self.sinks = owner_mod._k6v4_sinks
        self.recent = owner_mod._k6v4_recent
        self.seed_k = int(owner_mod._k6v4_seed_k)
        self.seed_v = int(owner_mod._k6v4_seed_v)

    def reserve_bytes(self) -> int:
        return 160 * 1024 * 1024

    def prepare_runtime(self, dev: torch.device) -> None:
        _ensure_runtime_buffers(self.owner, dev)

    def prepare_pool(self, k_cache: torch.Tensor) -> None:
        _ensure_exact_pool(self.owner, k_cache)

    def needs_prefill_tok_seq_lens(self) -> bool:
        return self.recent > 0 and self.owner._k6v4_exact_map is not None

    def get_route_a_q_buf(self, dev: torch.device, N: int) -> torch.Tensor:
        return _ensure_workspace(dev, 1)[2][: N * 6 * 256].view(N, 6, 256)

    def prep_write(
        self, qkv, positions, cos_sin_cache, slot_mapping, k_cache, v_cache,
        q_full, k_full, v_full, tok_seq_lens, k_scale: float, v_scale: float,
    ) -> None:
        o = self.owner
        k6v4_ext().k6v4_prep_write(
            qkv, positions, o._k6v4_q_norm_w1p, o._k6v4_k_norm_w1p,
            cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
            k_full, v_full,
            o._k6v4_exact_map, o._k6v4_exact_owner, o._k6v4_exact_sig,
            o._k6v4_exact_v, o._k6v4_exact_cursors, tok_seq_lens,
            self.sinks, self.recent, o._k6v4_n_sink_slots, o._k6v4_n_rec_slots,
            self.eps, k_scale, v_scale, self.seed_k, self.seed_v,
        )

    def run_decode(
        self, dev, k_cache, v_cache, q_g, qkv_g, out_g, bt_g, per_row_lens,
        B_g: int, Q_g: int, k_scale: float, v_scale: float,
        *, is_route_a: bool, is_capturing: bool,
    ) -> None:
        o = self.owner
        ext = k6v4_ext()
        po, pml, _ = _ensure_workspace(dev, 1)
        if is_route_a and ("route_a", self.tag, Q_g) not in _SEEN and dev.index == 0:
            _SEEN.add(("route_a", self.tag, Q_g))
            log.warning(
                "q27fuse.k6v4: Route A active (%s, B=%d, Q=%d, S=%d, W=%d, cap=%s)",
                self.tag, B_g, Q_g, self.sinks, self.recent, is_capturing,
            )
        S_req = _pick_splits(B_g, Q_g)
        if not is_route_a:
            use_ex = (o._k6v4_exact_map is not None) and (o._k6v4_exact_sig is not None) and (o._k6v4_exact_v is not None)
            n_po, n_pml = ext.k6v4_workspace(B_g, S_req, Q_g, use_ex)
            if n_po > po.numel():
                po = torch.empty((n_po,), dtype=torch.float32, device=dev)
            if n_pml > pml.numel():
                pml = torch.empty((n_pml,), dtype=torch.float32, device=dev)
        ext.attn_k6v4_mq(
            q_g, k_cache, v_cache, bt_g, per_row_lens, out_g, po, pml,
            self.scale, k_scale, v_scale, Q_g, S_req, 1, self.seed_k, self.seed_v,
            qkv_g, None, o._k6v4_exact_map, o._k6v4_exact_sig, o._k6v4_exact_v,
        )

    def gather_dequant(self, k_cache, v_cache, pf_bt, pf_sl_gpu, pf_cu_kv_gpu, k_all, v_all, k_scale, v_scale) -> bool:
        o = self.owner
        k6v4_ext().k6v4_gather_dequant(
            k_cache, v_cache, pf_bt, pf_sl_gpu, pf_cu_kv_gpu, k_all, v_all,
            k_scale, v_scale, self.seed_k, self.seed_v,
            o._k6v4_exact_map, o._k6v4_exact_sig, o._k6v4_exact_v, True,
        )
        return True

    def rot_q(self, q_pf: torch.Tensor) -> None:
        k6v4_ext().k6v4_rot_q(q_pf, q_pf, self.seed_k)

    def gate_only(self, attn_out: torch.Tensor, qkv: torch.Tensor, out: torch.Tensor) -> None:
        k6v4_ext().k6v4_gate_only(attn_out, qkv, out)

    def post_prefill_gate(self, out_raw: torch.Tensor, qkv_pf: torch.Tensor, out_buf: torch.Tensor, use_rotated: bool) -> None:
        if use_rotated:
            k6v4_ext().k6v4_unrot_gate(out_raw, qkv_pf, out_buf, self.seed_v)
        else:
            k6v4_ext().k6v4_gate_only(out_raw, qkv_pf, out_buf)

    def log_route_b1(self, dev: torch.device, num_actual: int) -> None:
        if ("route_b1", self.tag) not in _SEEN and dev.index == 0:
            _SEEN.add(("route_b1", self.tag))
            log.warning(
                "q27fuse.k6v4: Route B1 cold prefill active (%s, N=%d, S=%d, W=%d)",
                self.tag, num_actual, self.sinks, self.recent,
            )

    def log_route_b2(self, dev: torch.device, dec_seqs: int, pf_seqs: int, _num_seqs: int) -> None:
        if ("route_b2", self.tag) not in _SEEN and dev.index == 0:
            _SEEN.add(("route_b2", self.tag))
            log.warning(
                "q27fuse.k6v4: Route B2 split decode/prefill active (%s, dec_seqs=%d, pf_seqs=%d, S=%d, W=%d)",
                self.tag, dec_seqs, pf_seqs, self.sinks, self.recent,
            )


def _make_k6v4_impl_forward(owner_mod):
    return _C.make_impl_forward(owner_mod, _K6V4Codec(owner_mod))


def apply() -> None:
    if not enabled():
        return
    assert not _C.env_flag("Q27_K8V4", "0"), "q27fuse: Q27_K6V4=1 and Q27_K8V4=1 are mutually exclusive!"
    assert not _C.env_flag("Q27_TS_QJL2", "0"), "q27fuse: Q27_K6V4=1 and Q27_TS_QJL2=1 are mutually exclusive!"

    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from vllm.utils.torch_utils import _encode_layer_name

    if getattr(Qwen3NextAttention, "_q27_k6v4_patched", False):
        return

    sinks, recent, mtp_on = sinks_cfg(), recent_cfg(), mtp_enabled()
    _tag_aot_cache(f"q27fuse.k6v4/s{sinks}/r{recent}/m{int(mtp_on)}/v1")
    _install_hybrid_block_sizing(mtp_on)

    orig_init = Qwen3NextAttention.__init__
    orig_fwd = Qwen3NextAttention.forward
    _orig_fwd_has_output = "output" in inspect.signature(orig_fwd).parameters

    def __init__(self, config, model_config=None, cache_config=None, quant_config=None, *args, prefix="", **kwargs):
        orig_init(self, config, model_config, cache_config, quant_config, *args, prefix=prefix, **kwargs)
        self._k6v4_active = False
        tag = _C.resolve_layer_tag(self, prefix, mtp_on)
        if tag is None:
            return
        tp_rank = get_tensor_model_parallel_rank()
        seed_k, seed_v = layer_seeds(tag, tp_rank)
        self.sm70_qk_rope_prep = False
        self._k6v4_active = True
        self._k6v4_tag = tag
        self._k6v4_sinks = sinks
        self._k6v4_recent = recent
        self._k6v4_seed_k = seed_k
        self._k6v4_seed_v = seed_v
        self._k6v4_rt_ready = False
        self._k6v4_encoded_name = _encode_layer_name(self.attn.layer_name)
        self._k6v4_exact_map = None
        self._k6v4_exact_owner = None
        self._k6v4_exact_sig = None
        self._k6v4_exact_v = None
        self._k6v4_exact_cursors = None
        self._k6v4_n_sink_slots = 0
        self._k6v4_n_rec_slots = 0
        self._k6v4_num_blocks = 0
        self._k6v4_tiles_per_blk = 0
        _ACTIVE_OWNERS.append(self)

        _C.patch_attn_kv_spec(self.attn, "k6v4", HALF_B)
        self.attn.impl.forward = _make_k6v4_impl_forward(self)
        if tp_rank == 0 and tag in ("L3", "mtp0"):
            log.warning(
                "q27fuse.k6v4: active on %s (336 B/tok, 1.524x vs FP8, sinks=%d, recent=%d, mtp=%s)",
                tag, sinks, recent, mtp_on,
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
        if not getattr(self, "_k6v4_active", False):
            return orig_fwd(self, positions, output, hidden_states) if _orig_fwd_has_output else orig_fwd(self, positions, hidden_states)
        return _C.run_attention_forward(self, positions, hidden_states, output, self._k6v4_encoded_name)

    Qwen3NextAttention.__init__ = __init__
    Qwen3NextAttention.forward = forward
    Qwen3NextAttention._q27_k6v4_patched = True
    _install_prealloc()
    _install_copy_blocks_hook()
    log.warning("q27fuse.k6v4: patched Qwen3NextAttention (336 B/tok, sinks=%d, recent=%d, mtp=%s)", sinks, recent, mtp_on)
