"""q4sfuse.pp_fastpath - V2 runner PP fastpaths for Contiguous PP2 x TP4 & Disagg P + PP2-D.

Zero edits to 1Cat-vLLM site-packages; opt out via `Q4S_PP_FASTPATH=0`.

Transfers cleanly to both monolithic PP2 and Disaggregated Prefill + PP2-Decode (`P + PP2-D`):
  1. **V2 CUDA-graph padded intermediate-tensor bridge**:
     1Cat-vLLM's `VLLM_V41_PP_RANK0=1` (metadata-free TP0-only PCIe send/recv + NVLink
     CustomAllreduce inside PP1) sends exact unpadded `[:num_scheduled_tokens]` slices, whereas
     V2 `GPUModelRunner.execute_model` copies `[:num_tokens_after_padding]` (crashing whenever
     `num_scheduled_tokens < num_tokens_after_padding`, e.g. 248 vs 256 during warmup or padded
     decode/breakable-CG steps). Wrapping incoming `IntermediateTensors` in a lazy proxy
     preserves `AsyncIntermediateTensors` comm/prep overlap, copies exact `[:m]` tokens directly
     into `self.intermediate_tensors`, zero-pads the small bucket tail, and lets V2's
     `v[:n].copy_(v[:n])` become a zero-copy self-copy no-op.
     Note: On 1Cat-vLLM 1.6.1 V2, keep `VLLM_V41_PP_RECV_EARLY=0`, `VLLM_V41_PP_RECV_SIDE=0`,
     and `VLLM_V41_PP_SEND_DEFER=0` (those V1/IB flags race under V2 async / high-KV pressure).
  2. **Fused single-broadcast `PPHandler` (`PP1 -> PP0` reverse path)**:
     Replaces `PPHandler`'s 2 per-step cross-PCIe `torch.distributed.broadcast` calls
     (`token_packet` int64 + `combined` int32) and 2 per-step GPU tensor allocations with 1
     fused `(num_reqs, packet_width + 2)` int64 broadcast backed by an 8-slot persistent GPU
     ring buffer (~70 KB VRAM total), cutting reverse-path NCCL collectives in half.

Target deployment: homogenized symmetric 8x V100-SXM2-16GB (`4x PCIe 3.0 x8` per board,
`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `VLLM_PP_LAYER_PARTITION=20,20`, `DECODE_ONLY_NO_VIT=1`,
`GPU_UTIL=0.92`, `MAX_BATCHED=2048`) paired with a disaggregated SM89 prefill GPU.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any

import numpy as np
import torch

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.pp_fastpath")
except Exception:
    log = logging.getLogger("q4sfuse.pp_fastpath")

_INSTALLED = False
_RING_SLOTS = 8


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def enabled() -> bool:
    return _env_bool("Q4S_PP_FASTPATH", True)


def fused_bcast_enabled() -> bool:
    return enabled() and _env_bool("Q4S_PP_FUSE_BCAST", True)


def pp_gdn_spec_replay_enabled() -> bool:
    return enabled() and _env_bool("Q4S_PP_GDN_SPEC_REPLAY", True)


def blocking_copy_event_enabled() -> bool:
    return (os.environ.get("Q4S_BLOCKING_COPY_EVENT", "0") or "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _install_blocking_copy_event() -> bool:
    """Optional blocking=True (cudaEventBlockingSync) on AsyncOutput.copy_event."""
    if not blocking_copy_event_enabled():
        return False
    try:
        from vllm.v1.worker.gpu import async_utils as _au
    except Exception as exc:
        log.debug("q4sfuse.pp_fastpath: async_utils unavailable (%s)", exc)
        return False

    patched_any = False
    for cls_name in ("AsyncOutput", "AsyncPoolingOutput"):
        cls = getattr(_au, cls_name, None)
        if cls is None or getattr(cls, "_q4s_blocking_event_patched", False):
            continue
        orig_init = cls.__init__

        @functools.wraps(orig_init)
        def _wrapped_init(self: Any, *args: Any, _orig=orig_init, **kwargs: Any) -> None:
            _orig(self, *args, **kwargs)
            copy_stream = getattr(self, "copy_stream", None)
            if copy_stream is None and len(args) >= 5:
                copy_stream = args[4]
            if copy_stream is not None and torch.cuda.is_available():
                ev = torch.cuda.Event(blocking=True)
                ev.record(copy_stream)
                self.copy_event = ev

        cls.__init__ = _wrapped_init  # type: ignore[method-assign]
        cls._q4s_blocking_event_patched = True  # type: ignore[attr-defined]
        patched_any = True

    if patched_any:
        log.info(
            "q4sfuse.pp_fastpath: enabled blocking=True (cudaEventBlockingSync) on AsyncOutput.copy_event"
        )
    return patched_any


def _pad_tail_end(m: int, max_rows: int) -> int:
    """Round `m` up to the next 256-row boundary (clamped to `max_rows`).

    Covers every V2 decode CUDA-graph bucket (<= 256) and every Breakable Prefill CG
    bucket ([64, 128, 256, 384, 512, 768, 1024]) with at most 255 rows zeroed (< 3 us).
    """
    if m <= 0:
        return 0
    return min(max_rows, ((m + 255) // 256) * 256)


def _make_padded_proxy_class():
    from vllm.sequence import IntermediateTensors

    class _V2PaddedIntermediateTensors(IntermediateTensors):
        """Lazy proxy bridging unpadded PP_RANK0 receives to V2 padded graph buffers."""

        def __init__(
            self,
            inner: IntermediateTensors,
            target_buffers: IntermediateTensors,
            runner: Any,
        ) -> None:
            # Avoid triggering inner.tensors (which awaits async comm) during __init__.
            object.__setattr__(self, "_q4s_inner", inner)
            object.__setattr__(self, "_q4s_target", target_buffers)
            object.__setattr__(self, "_q4s_runner", runner)
            object.__setattr__(self, "_q4s_materialized", None)

        def wait_for_comm(self) -> None:
            inner = object.__getattribute__(self, "_q4s_inner")
            wait_fn = getattr(inner, "wait_for_comm", None)
            if callable(wait_fn):
                wait_fn()

        def __getattribute__(self, name: str):
            if name == "tensors":
                mat = object.__getattribute__(self, "_q4s_materialized")
                if mat is not None:
                    return mat
                inner = object.__getattribute__(self, "_q4s_inner")
                target = object.__getattribute__(self, "_q4s_target")
                runner = object.__getattribute__(self, "_q4s_runner")

                # Materialize async PP comm + NVLink broadcast lazily right before forward.
                src_tensors: dict[str, torch.Tensor] = inner.tensors
                dst_tensors: dict[str, torch.Tensor] = target.tensors

                if not getattr(runner, "_q4s_pp_buf_zeroed", False):
                    for dst in dst_tensors.values():
                        dst.zero_()
                    runner._q4s_pp_buf_zeroed = True

                for k, dst in dst_tensors.items():
                    t = src_tensors.get(k)
                    if t is None:
                        continue
                    m = int(t.shape[0])
                    if m > dst.shape[0]:
                        raise RuntimeError(
                            f"q4sfuse.pp_fastpath: received {m} rows for {k!r} "
                            f"exceeding persistent buffer capacity {dst.shape[0]}"
                        )
                    if m > 0 and t.data_ptr() != dst.data_ptr():
                        dst[:m].copy_(t)
                    tail_end = _pad_tail_end(m, int(dst.shape[0]))
                    if tail_end > m:
                        dst[m:tail_end].zero_()

                object.__setattr__(self, "_q4s_materialized", dst_tensors)
                return dst_tensors
            return object.__getattribute__(self, name)

    return _V2PaddedIntermediateTensors


def _patch_v2_runner_pp_pad() -> bool:
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except Exception as exc:
        log.debug("q4sfuse.pp_fastpath: V2 GPUModelRunner unavailable (%s)", exc)
        return False

    if getattr(GPUModelRunner, "_q4s_pp_pad_patched", False):
        return True

    proxy_cls = _make_padded_proxy_class()
    orig_execute = GPUModelRunner.execute_model

    def _wrapped_execute_model(
        self,
        scheduler_output,
        intermediate_tensors=None,
        *args,
        **kwargs,
    ):
        if (
            enabled()
            and not getattr(self, "is_first_pp_rank", True)
            and intermediate_tensors is not None
            and getattr(self, "intermediate_tensors", None) is not None
            and not isinstance(intermediate_tensors, proxy_cls)
        ):
            intermediate_tensors = proxy_cls(
                intermediate_tensors, self.intermediate_tensors, self
            )
        return orig_execute(self, scheduler_output, intermediate_tensors, *args, **kwargs)

    GPUModelRunner.execute_model = _wrapped_execute_model  # type: ignore[method-assign]
    GPUModelRunner._q4s_pp_pad_patched = True  # type: ignore[attr-defined]
    return True


def _get_fused_ring(handler: Any, min_rows: int) -> torch.Tensor:
    width = int(handler.packet_width) + 2
    ring = getattr(handler, "_q4s_fused_ring", None)
    if ring is None or ring.shape[1] < min_rows or ring.shape[2] != width:
        cap = max(int(handler.req_idx_gen_np.shape[0]), min_rows)
        ring = torch.empty(
            (_RING_SLOTS, cap, width),
            dtype=torch.int64,
            device=handler.device,
        )
        handler._q4s_fused_ring = ring
        handler._q4s_fused_step = 0
    step = int(getattr(handler, "_q4s_fused_step", 0))
    handler._q4s_fused_step = step + 1
    return ring[step % _RING_SLOTS, :min_rows]


def _patch_pp_handler_fused_bcast() -> bool:
    if not fused_bcast_enabled():
        return False
    try:
        from vllm.v1.worker.gpu import pp_utils
    except Exception as exc:
        log.debug("q4sfuse.pp_fastpath: V2 pp_utils unavailable (%s)", exc)
        return False

    handler_cls = getattr(pp_utils, "PPHandler", None)
    if handler_cls is None or getattr(handler_cls, "_q4s_fused_bcast_patched", False):
        return handler_cls is not None

    compute_mask = pp_utils.compute_need_sampled_mask
    pending_cls = pp_utils.PendingRecv

    def _fused_receive(self, input_batch) -> bool:
        assert not self.is_last_rank
        need_sampled_mask = compute_mask(input_batch)
        if need_sampled_mask is None:
            return False

        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]
        num_reqs = int(input_batch.num_reqs)
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            pkt = _get_fused_ring(self, num_reqs)
            torch.distributed.broadcast(
                pkt, src=self.last_rank, group=self.broadcast_group
            )
            sampled_tokens = pkt[:, : self.max_sample_len]
            draft_tokens = (
                pkt[:, self.max_sample_len : self.packet_width]
                if self.max_draft_len
                else None
            )
            num_sampled = pkt[:, self.packet_width].to(torch.int32)
            num_rejected = pkt[:, self.packet_width + 1].to(torch.int32)
            event = self.broadcast_stream.record_event()
            if pkt.is_cuda:
                pkt.record_stream(self.main_stream)
                num_sampled.record_stream(self.main_stream)
                num_rejected.record_stream(self.main_stream)

        self.queue.append(
            pending_cls(
                event=event,
                sampled_tokens=sampled_tokens,
                draft_tokens=draft_tokens,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                idx_mapping=input_batch.idx_mapping,
                idx_mapping_np=input_batch.idx_mapping_np,
                need_sampled_mask=need_sampled_mask,
                gen_at_receive_np=gen_at_receive_np,
            )
        )
        return bool(need_sampled_mask.all())

    def _fused_broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch,
        draft_token_ids: torch.Tensor | None = None,
    ) -> None:
        assert self.is_last_rank
        if compute_mask(input_batch) is None:
            return

        if sampled_token_ids.dtype != torch.int64 or sampled_token_ids.ndim != 2:
            raise ValueError("sampled_token_ids must be a 2D int64 tensor")
        if sampled_token_ids.shape[1] > self.max_sample_len:
            raise ValueError("sampled token width exceeds the PP receive contract")
        if self.max_draft_len:
            if draft_token_ids is None:
                raise ValueError("DFlash PP broadcast requires next-step draft tokens")
            if draft_token_ids.dtype != torch.int64 or draft_token_ids.ndim != 2:
                raise ValueError("draft_token_ids must be a 2D int64 tensor")
            if draft_token_ids.shape != (sampled_token_ids.shape[0], self.max_draft_len):
                raise ValueError("draft token shape does not match the PP contract")

        num_reqs = int(sampled_token_ids.shape[0])
        samp_w = int(sampled_token_ids.shape[1])
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            pkt = _get_fused_ring(self, num_reqs)
            if samp_w < self.max_sample_len:
                pkt[:, samp_w : self.max_sample_len].fill_(-1)
            pkt[:, :samp_w].copy_(sampled_token_ids)
            if draft_token_ids is not None:
                pkt[:, self.max_sample_len : self.packet_width].copy_(draft_token_ids)
            pkt[:, self.packet_width].copy_(num_sampled)
            pkt[:, self.packet_width + 1].copy_(num_rejected)
            torch.distributed.broadcast(
                pkt, src=self.last_rank, group=self.broadcast_group
            )
            if pkt.is_cuda:
                for tensor in (
                    pkt,
                    sampled_token_ids,
                    num_sampled,
                    num_rejected,
                ):
                    tensor.record_stream(self.broadcast_stream)
                if draft_token_ids is not None:
                    draft_token_ids.record_stream(self.broadcast_stream)

    handler_cls.receive = _fused_receive  # type: ignore[method-assign]
    handler_cls.broadcast = _fused_broadcast  # type: ignore[method-assign]
    handler_cls._q4s_fused_bcast_patched = True  # type: ignore[attr-defined]
    return True


def _patch_ple_offload_queue() -> bool:
    """Prevent transient `queue.Full` in PleOffloadConnector under PP2 rapid warmup/micro-batches."""
    try:
        from vllm.v1.ple_offload import connector as _ple_conn
    except Exception:
        return False
    cls = getattr(_ple_conn, "PleOffloadConnector", None)
    if cls is None or getattr(cls, "_q4s_ple_q_patched", False):
        return cls is not None
    orig_init = cls.__init__

    def _wrapped_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        import queue as _q

        rq = getattr(self, "_request_queue", None)
        if isinstance(rq, _q.Queue) and rq.maxsize > 0 and rq.maxsize < 8:
            rq.maxsize = 8

    cls.__init__ = _wrapped_init  # type: ignore[method-assign]
    cls._q4s_ple_q_patched = True  # type: ignore[attr-defined]
    return True


def _pp_gdn_spec_replay_qualified(
    model_config: Any,
    cache_config: Any,
    speculative_config: Any,
    parallel_config: Any,
) -> bool:
    """True when a PP>=2 SM70 Qwen4 MTP run qualifies for native GDN spec replay.

    1Cat-vLLM's ``sm70_mtp_verifier_qualified`` gates on ``pipeline_parallel_size == 1``,
    disabling ``sm70_gdn_spec_replay`` under PP=2 and forcing ``num_speculative_blocks=K``
    (37 fixed state blocks/req instead of 9, burning 70% of PP2-D's GPU KV pool at B=48).
    V2's ``PPHandler.drain_ready_sampled_outputs`` + ``postprocess_sampled`` already
    propagates ``num_sampled`` / ``replay_accepted_out`` from PP1 to PP0 before each
    request's next step, so native SM70 GDN verify + replay is safe under PP>=2.
    """
    if any(
        c is None
        for c in (model_config, cache_config, speculative_config, parallel_config)
    ):
        return False
    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1)
    if pp_size < 2:
        return False
    if getattr(parallel_config, "enable_dbo", False):
        return False
    if int(getattr(parallel_config, "ubatch_size", 0) or 0) > 1:
        return False
    if getattr(model_config, "dtype", None) != torch.float16:
        return False
    if getattr(model_config, "enforce_eager", False):
        return False

    architectures = set(getattr(model_config, "architectures", ()) or ())
    if not (
        architectures
        & {
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpForCausalLM",
            "Qwen4MoeForConditionalGeneration",
            "Qwen4MoeForCausalLM",
        }
    ):
        return False

    text = getattr(model_config, "hf_text_config", None)
    if not (
        getattr(text, "hidden_size", None) in (2048, 2560)
        and getattr(text, "num_attention_heads", None) in (16, 24)
        and getattr(text, "num_key_value_heads", None) in (1, 2)
        and getattr(text, "head_dim", None) == 256
        and getattr(text, "linear_key_head_dim", None) == 128
        and getattr(text, "linear_value_head_dim", None) == 128
    ):
        return False

    if getattr(cache_config, "mamba_cache_mode", None) not in ("align", "none"):
        return False
    if getattr(cache_config, "mamba_ssm_cache_dtype", "auto") not in (
        "auto",
        "float32",
    ):
        return False

    if getattr(speculative_config, "method", None) != "mtp":
        return False
    steps = int(getattr(speculative_config, "num_speculative_tokens", 0) or 0)
    if not (1 <= steps <= 7):
        return False
    state_toks_fn = getattr(speculative_config, "num_speculative_state_tokens", None)
    state_toks = int(state_toks_fn()) if callable(state_toks_fn) else steps
    if not (0 < state_toks < 8):
        return False

    try:
        from vllm.platforms import current_platform

        return bool(current_platform.is_device_capability(70))
    except Exception:
        return False


def _patch_pp_gdn_spec_replay() -> bool:
    """Enable ``sm70_gdn_verify`` + ``sm70_gdn_spec_replay`` on qualified PP>=2 SM70 Qwen4 runs."""
    if not pp_gdn_spec_replay_enabled():
        return False
    try:
        from vllm.config.kernel import KernelConfig
    except Exception as exc:
        log.debug("q4sfuse.pp_fastpath: KernelConfig unavailable (%s)", exc)
        return False

    if getattr(KernelConfig, "_q4s_pp_gdn_spec_replay_patched", False):
        return True

    orig_resolve_spec = getattr(KernelConfig, "resolve_speculative_defaults", None)
    orig_resolve_gdn = getattr(KernelConfig, "resolve_gdn", None)
    if orig_resolve_spec is None or orig_resolve_gdn is None:
        return False

    @functools.wraps(orig_resolve_spec)
    def _wrapped_resolve_spec(self: Any, cfg: Any) -> None:
        explicit_off = self.sm70_gdn_spec_replay is False
        orig_resolve_spec(self, cfg)
        if explicit_off or not pp_gdn_spec_replay_enabled():
            return
        if _pp_gdn_spec_replay_qualified(
            getattr(cfg, "model_config", None),
            getattr(cfg, "cache_config", None),
            getattr(cfg, "speculative_config", None),
            getattr(cfg, "parallel_config", None),
        ):
            self.sm70_gdn_verify = True
            self.sm70_gdn_spec_replay = True
            log.info(
                "q4sfuse.pp_fastpath: enabled SM70 GDN spec-replay under PP>=2 "
                "(sm70_gdn_verify=True, sm70_gdn_spec_replay=True; 0 speculative Mamba blocks/req)"
            )

    @functools.wraps(orig_resolve_gdn)
    def _wrapped_resolve_gdn(
        self: Any,
        model_config: Any,
        additional_config: Any,
        speculative_config: Any = None,
        parallel_config: Any = None,
    ) -> None:
        if pp_gdn_spec_replay_enabled() and self.sm70_gdn_spec_replay:
            self.sm70_gdn_verify = True
        orig_resolve_gdn(
            self,
            model_config,
            additional_config,
            speculative_config=speculative_config,
            parallel_config=parallel_config,
        )

    KernelConfig.resolve_speculative_defaults = _wrapped_resolve_spec  # type: ignore[method-assign]
    KernelConfig.resolve_gdn = _wrapped_resolve_gdn  # type: ignore[method-assign]
    KernelConfig._q4s_pp_gdn_spec_replay_patched = True  # type: ignore[attr-defined]
    return True


def install() -> None:
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    _INSTALLED = True

    pad_ok = _patch_v2_runner_pp_pad()
    bcast_ok = _patch_pp_handler_fused_bcast()
    gdn_replay_ok = _patch_pp_gdn_spec_replay()
    ple_q_ok = _patch_ple_offload_queue()
    blocking_ev_ok = _install_blocking_copy_event()
    pd_hook_ok = False
    try:
        from neuromance_kv.pd_api_hook import install_pd_decode_api_hook

        pd_hook_ok = install_pd_decode_api_hook()
    except Exception:
        pass
    if pad_ok or bcast_ok or gdn_replay_ok or pd_hook_ok or ple_q_ok or blocking_ev_ok:
        log.info(
            "q4sfuse.pp_fastpath: installed V2 PP fastpaths "
            "(v2_rank0_pad_bridge=%s, fused_pphandler_bcast=%s, pp_gdn_spec_replay=%s, "
            "ple_q_guard=%s, blocking_ev=%s, pd_api_hook=%s)",
            pad_ok,
            bcast_ok,
            gdn_replay_ok,
            ple_q_ok,
            blocking_ev_ok,
            pd_hook_ok,
        )
