"""q4sfuse.breakable_cg - Upstream vLLM P0 runtime backports for 1Cat-vLLM v1.6.1:

1. **Optional Blocking `AsyncOutput` Copy Events (`Q4S_BLOCKING_COPY_EVENT=0`, opt-in `1`)**:
   Backports upstream `vllm/v1/worker/gpu/async_utils.py`'s `torch.cuda.Event(blocking=True)`
   (`cudaEventBlockingSync`) for `AsyncOutput` and `AsyncPoolingOutput`. Opt-in because on
   dedicated CPU-pinned V100 serving (`VLLM_V41_PIN_CORES` + `VLLM_USE_SPINLOOP_EXT=1`),
   kernel futex wakeups add ~3-5 ms/step (-19% C=1 decode); enable `=1` only on oversubscribed
   multi-tenant hosts where CPU cores are shared.

2. **Breakable CUDA Graphs without `torch.compile` (`Q4S_BREAKABLE_CG=1`, opt-out `0`)**:
   Backports upstream `vllm/compilation/breakable_cudagraph.py`'s runtime stream-capture break
   architecture for Qwen4-35B-A3B prefill and mixed batches (`T <= max_bucket`, default buckets
   `64,128,256,384,512,768,1024` via `Q4S_BREAKABLE_CG_SIZES`). Supports both multimodal
   `inputs_embeds` (`Qwen4ExpForConditionalGeneration`) and text-only `input_ids` models.

   How it works:
   - During `GPUModelRunner.capture_model()`, captures each token bucket (largest-first, sharing
     `cudagraph_manager.pool` for near-zero extra VRAM) using `BreakableCUDAGraphCapture`.
   - Three stateful/dynamic op boundaries break stream capture cleanly into eager segments
     writing into static CUDA-graph-pool output buffers:
       * `Qwen4ExpPLELayer.forward` (10 layers, live `query_start_loc` / `ngram_context`)
       * `qwen_gdn_linear_attn._qwen_gdn_run_recurrent_core` (30 layers, dynamic GDN states)
       * `Qwen4ExpQSAAttention._run_qsa` (10 layers, dynamic QSA indexer & KV cache)
   - Everything between those boundaries (embeddings, 80 HyperConnection mix/combine + TP4
     all-reduce calls, RMSNorms, QKV/gate/O GEMMs, and all 40 EP4 GGUF/NVFP4 MoE layers) replays
     inside captured CUDA graph segments, eliminating the ~110 ms Python eager dispatch floor on
     short/medium (`b300..b1k`) prefills.
   - During capture, stateful breaks skip executing KV/SSM mutations completely (zero dummy state
     corruption); during replay, each eager break slices static bucket tensors to
     `[:num_actual_tokens]` so live attention/GDN/PLE see exact unpadded shapes.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import logging
import os
import threading
import time
import traceback
from collections.abc import Callable, Generator
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.breakable_cg")
except Exception:
    log = logging.getLogger("q4sfuse.breakable_cg")

_INSTALLED = False
_DEFAULT_BUCKETS = (64, 128, 256, 384, 512, 768, 1024)


def blocking_copy_event_enabled() -> bool:
    return (os.environ.get("Q4S_BLOCKING_COPY_EVENT", "0") or "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def breakable_cg_enabled() -> bool:
    return (os.environ.get("Q4S_BREAKABLE_CG", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def parse_bucket_sizes(raw: str | None = None) -> tuple[int, ...]:
    if raw is None:
        raw = os.environ.get("Q4S_BREAKABLE_CG_SIZES", "")
    raw = (raw or "").strip()
    if not raw:
        return _DEFAULT_BUCKETS
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val > 0:
            # Align to 4 rows for TP4 HC safety
            val = ((val + 3) // 4) * 4
            out.append(val)
    return tuple(sorted(set(out))) or _DEFAULT_BUCKETS


def select_bucket(num_tokens: int, buckets: tuple[int, ...]) -> int | None:
    """Return smallest captured bucket >= num_tokens, or None if out of range."""
    if num_tokens <= 0:
        return None
    for b in buckets:
        if num_tokens <= b:
            return b
    return None


def _weak_ref_tensor(x: Any) -> Any:
    if not isinstance(x, torch.Tensor):
        return x
    try:
        from vllm.utils.torch_utils import weak_ref_tensor

        return weak_ref_tensor(x)
    except Exception:
        return x


def _is_intermediate_tensors(x: Any) -> bool:
    return hasattr(x, "tensors") and isinstance(getattr(x, "tensors", None), dict)


def _weak_ref_tensors(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return _weak_ref_tensor(x)
    if _is_intermediate_tensors(x):
        return type(x)({k: _weak_ref_tensor(v) for k, v in x.tensors.items()})
    if isinstance(x, tuple):
        return tuple(_weak_ref_tensors(v) for v in x)
    if isinstance(x, list):
        return [_weak_ref_tensors(v) for v in x]
    return x


def _slice_leading(x: Any, n: int) -> Any:
    if isinstance(x, torch.Tensor):
        return x[:n]
    if _is_intermediate_tensors(x):
        return type(x)({k: v[:n] for k, v in x.tensors.items()})
    if isinstance(x, tuple):
        return tuple(_slice_leading(v, n) for v in x)
    if isinstance(x, list):
        return [_slice_leading(v, n) for v in x]
    return x


def _slice_positions(pos: torch.Tensor, n: int) -> torch.Tensor:
    return pos[..., :n]


# ---------------------------------------------------------------------------
# Runtime thread-local state shared between replay driver and eager breaks
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BreakableRuntimeState:
    """Live per-step dynamic metadata visible to eager break closures during replay."""

    num_actual_tokens: int
    query_start_loc: torch.Tensor | None = None
    ngram_context: torch.Tensor | None = None
    dummy_skip: bool = False

    _tls = threading.local()

    @classmethod
    def current(cls) -> BreakableRuntimeState | None:
        return getattr(cls._tls, "active", None)

    @classmethod
    @contextlib.contextmanager
    def scope(cls, state: BreakableRuntimeState) -> Generator[BreakableRuntimeState, None, None]:
        prev = getattr(cls._tls, "active", None)
        cls._tls.active = state
        try:
            yield state
        finally:
            cls._tls.active = prev


# ---------------------------------------------------------------------------
# Breakable CUDA graph capture context (upstream vLLM design)
# ---------------------------------------------------------------------------


class BreakableCUDAGraphCapture:
    """Stream-capture context supporting runtime eager breaks without `torch.compile`.

    Mirrors `vllm.compilation.breakable_cudagraph.BreakableCUDAGraphCapture`.
    Accepts an injectable `graph_factory` for deterministic CPU unit testing.
    """

    _tls = threading.local()

    @classmethod
    def current(cls) -> BreakableCUDAGraphCapture | None:
        return getattr(cls._tls, "active", None)

    def __init__(
        self,
        pool: Any | None = None,
        *,
        graph_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.pool = pool
        self._graph_factory = graph_factory or torch.cuda.CUDAGraph
        self.segments: list[Callable[[], Any]] = []
        self._num_graphs: int = 0
        self._num_eager_breaks: int = 0
        self._current_graph: Any | None = None
        self._capturing: bool = False

    def __enter__(self) -> BreakableCUDAGraphCapture:
        if getattr(BreakableCUDAGraphCapture._tls, "active", None) is not None:
            raise RuntimeError("Nested BreakableCUDAGraphCapture is not supported")
        BreakableCUDAGraphCapture._tls.active = self
        self._vllm_bcg_cls = None
        self._prev_vllm_bcg = None
        try:
            from vllm.compilation.breakable_cudagraph import (
                BreakableCUDAGraphCapture as _VllmBCG,
            )

            self._vllm_bcg_cls = _VllmBCG
            self._prev_vllm_bcg = getattr(_VllmBCG._tls, "active", None)
            _VllmBCG._tls.active = self
        except Exception:
            pass
        self._begin_segment()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None:
                self._end_segment()
            elif self._capturing and self._current_graph is not None:
                g = self._current_graph
                self._current_graph = None
                self._capturing = False
                try:
                    g.capture_end()
                except Exception:
                    pass
        finally:
            if self._vllm_bcg_cls is not None:
                self._vllm_bcg_cls._tls.active = self._prev_vllm_bcg
                self._vllm_bcg_cls = None
                self._prev_vllm_bcg = None
            BreakableCUDAGraphCapture._tls.active = None

    def _begin_segment(self) -> None:
        assert not self._capturing
        g = self._graph_factory()
        if self.pool is not None:
            g.capture_begin(pool=self.pool)
        else:
            g.capture_begin()
        self._current_graph = g
        self._capturing = True

    def _end_segment(self) -> None:
        if not self._capturing:
            return
        assert self._current_graph is not None
        g = self._current_graph
        self._current_graph = None
        self._capturing = False
        g.capture_end()
        self.segments.append(g.replay)
        self._num_graphs += 1

    def add_eager(
        self,
        replay_fn: Callable[[], Any],
        *,
        run_during_capture: bool = False,
    ) -> Any:
        """End current graph segment, record `replay_fn` for replay, and begin next segment.

        When `run_during_capture=False` (default for stateful KV/SSM/PLE ops during dummy
        capture), `replay_fn` is NOT executed during capture so zero KV/SSM states are mutated.
        """
        self._end_segment()
        result = replay_fn() if run_during_capture else None
        self.segments.append(replay_fn)
        self._num_eager_breaks += 1
        self._begin_segment()
        return result

    def replay(self) -> None:
        for seg in self.segments:
            seg()

    @property
    def num_graphs(self) -> int:
        return self._num_graphs

    @property
    def num_eager_breaks(self) -> int:
        return self._num_eager_breaks


# ---------------------------------------------------------------------------
# Part 1: Blocking copy_event patch for AsyncOutput / AsyncPoolingOutput
# ---------------------------------------------------------------------------


def _install_blocking_copy_event() -> bool:
    if not blocking_copy_event_enabled():
        return False
    try:
        from vllm.v1.worker.gpu import async_utils as _au
    except Exception as exc:
        log.debug("q4sfuse.breakable_cg: async_utils unavailable (%s)", exc)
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
            # Re-record on copy_stream with cudaEventBlockingSync so host synchronize()
            # sleeps instead of spinning a CPU core on the CUDA driver lock.
            copy_stream = getattr(self, "copy_stream", None)
            if copy_stream is None and len(args) >= 5:
                copy_stream = args[4]
            if copy_stream is not None and torch.cuda.is_available():
                ev = torch.cuda.Event(blocking=True)
                ev.record(copy_stream)
                self.copy_event = ev

        cls.__init__ = _wrapped_init
        cls._q4s_blocking_event_patched = True
        patched_any = True

    if patched_any:
        log.info(
            "q4sfuse.breakable_cg: enabled blocking=True (cudaEventBlockingSync) on AsyncOutput.copy_event"
        )
    return patched_any


# ---------------------------------------------------------------------------
# Part 2: Eager break decorators for Qwen4 PLE, GDN core, and QSA core
# ---------------------------------------------------------------------------


def _install_eager_break_hooks() -> bool:
    """Install break-point hooks on Qwen4 PLE, GDN recurrent core, and QSA core."""
    ok_ple = _hook_ple_break()
    ok_gdn = _hook_gdn_break()
    ok_qsa = _hook_qsa_break()
    if not (ok_gdn and ok_qsa):
        log.warning(
            "q4sfuse.breakable_cg: incomplete break hooks (ple=%s, gdn=%s, qsa=%s); disabling",
            ok_ple,
            ok_gdn,
            ok_qsa,
        )
        return False
    return True


def _hook_ple_break() -> bool:
    try:
        from vllm.models.qwen4_exp.nvidia import ple_layer as _ple_mod
    except Exception:
        return False
    PleCls = getattr(_ple_mod, "Qwen4ExpPLELayer", None)
    if PleCls is None or getattr(PleCls, "_q4s_breakable_patched", False):
        return PleCls is not None

    orig_forward = PleCls.forward

    @functools.wraps(orig_forward)
    def _breakable_ple_forward(
        self: Any,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        rt = BreakableRuntimeState.current()
        cap = BreakableCUDAGraphCapture.current()
        if cap is not None and cap._capturing:
            ple_out = torch.zeros_like(hidden_states)
            w_hs = _weak_ref_tensor(hidden_states)
            w_ids = _weak_ref_tensor(input_ids)
            w_out = _weak_ref_tensor(ple_out)
            layer_ref = self

            def _replay_ple() -> None:
                cur = BreakableRuntimeState.current()
                assert cur is not None
                n = cur.num_actual_tokens
                res = orig_forward(
                    layer_ref,
                    w_hs[:n],
                    w_ids[:n],
                    cur.query_start_loc,
                    cur.ngram_context,
                    *args,
                    **kwargs,
                )
                w_out[:n].copy_(res)
                if n < w_out.shape[0]:
                    w_out[n:].zero_()

            cap.add_eager(_replay_ple, run_during_capture=False)
            return ple_out
        if rt is not None and rt.dummy_skip:
            return torch.zeros_like(hidden_states)
        return orig_forward(
            self, hidden_states, input_ids, query_start_loc, ngram_context, *args, **kwargs
        )

    PleCls.forward = _breakable_ple_forward  # type: ignore[method-assign]
    orig_supports_prefetch = getattr(PleCls, "_supports_sm70_ple_prefetch", None)
    if orig_supports_prefetch is not None:

        @functools.wraps(orig_supports_prefetch)
        def _breakable_supports_prefetch(self: Any) -> bool:
            if (
                BreakableCUDAGraphCapture.current() is not None
                or BreakableRuntimeState.current() is not None
            ):
                return False
            return bool(orig_supports_prefetch(self))

        PleCls._supports_sm70_ple_prefetch = _breakable_supports_prefetch  # type: ignore[method-assign]
    PleCls._q4s_breakable_patched = True
    return True


def _hook_gdn_break() -> bool:
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as _gdn_mod
    except Exception:
        return False
    if getattr(_gdn_mod, "_q4s_breakable_gdn_patched", False):
        return True
    orig_core = getattr(_gdn_mod, "_qwen_gdn_run_recurrent_core", None)
    if orig_core is not None:

        @functools.wraps(orig_core)
        def _breakable_gdn_core(
            self: Any,
            *,
            mixed_qkv: torch.Tensor,
            b: torch.Tensor,
            a: torch.Tensor,
            core_attn_out: torch.Tensor,
            layer_name: Any,
            conv_state_cache: torch.Tensor | None = None,
            ssm_state_cache: torch.Tensor | None = None,
            z: torch.Tensor | None = None,
        ) -> torch.Tensor:
            rt = BreakableRuntimeState.current()
            cap = BreakableCUDAGraphCapture.current()
            if cap is not None and cap._capturing:
                w_qkv = _weak_ref_tensor(mixed_qkv)
                w_b = _weak_ref_tensor(b)
                w_a = _weak_ref_tensor(a)
                w_out = _weak_ref_tensor(core_attn_out)
                w_z = _weak_ref_tensor(z) if z is not None else None
                layer_ref = self

                def _replay_gdn() -> None:
                    cur = BreakableRuntimeState.current()
                    assert cur is not None
                    n = cur.num_actual_tokens
                    out_slice = w_out[:n]
                    ret = orig_core(
                        layer_ref,
                        mixed_qkv=w_qkv[:n],
                        b=w_b[:n],
                        a=w_a[:n],
                        core_attn_out=out_slice,
                        layer_name=layer_name,
                        conv_state_cache=conv_state_cache,
                        ssm_state_cache=ssm_state_cache,
                        z=w_z[:n] if w_z is not None else None,
                    )
                    if ret is not None and ret.data_ptr() != out_slice.data_ptr():
                        out_slice.copy_(ret)
                    if n < w_out.shape[0]:
                        w_out[n:].zero_()

                cap.add_eager(_replay_gdn, run_during_capture=False)
                return core_attn_out
            if rt is not None and rt.dummy_skip:
                return core_attn_out
            return orig_core(
                self,
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
                layer_name=layer_name,
                conv_state_cache=conv_state_cache,
                ssm_state_cache=ssm_state_cache,
                z=z,
            )

        _gdn_mod._qwen_gdn_run_recurrent_core = _breakable_gdn_core
        _gdn_mod._q4s_breakable_gdn_patched = True
        return True

    # vLLM 0.35+: hook QwenGatedDeltaNetAttention._forward_core and _forward_core_fused_norm_packed.
    GdnCls = getattr(_gdn_mod, "QwenGatedDeltaNetAttention", None)
    if GdnCls is None:
        return False
    orig_fc = getattr(GdnCls, "_forward_core", None)
    orig_fcp = getattr(GdnCls, "_forward_core_fused_norm_packed", None)
    if orig_fc is None:
        return False

    @functools.wraps(orig_fc)
    def _breakable_v035_forward_core(
        self: Any,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        rt = BreakableRuntimeState.current()
        cap = BreakableCUDAGraphCapture.current()
        if cap is not None and cap._capturing:
            w_qkv = _weak_ref_tensor(mixed_qkv)
            w_b = _weak_ref_tensor(b)
            w_a = _weak_ref_tensor(a)
            w_out = _weak_ref_tensor(core_attn_out)
            layer_ref = self

            def _replay_gdn_v035() -> None:
                cur = BreakableRuntimeState.current()
                assert cur is not None
                n = cur.num_actual_tokens
                orig_fc(
                    layer_ref,
                    mixed_qkv=w_qkv[:n],
                    b=w_b[:n],
                    a=w_a[:n],
                    core_attn_out=w_out[:n],
                )
                if n < w_out.shape[0]:
                    w_out[n:].zero_()

            cap.add_eager(_replay_gdn_v035, run_during_capture=False)
            return
        if rt is not None and rt.dummy_skip:
            core_attn_out.zero_()
            return
        orig_fc(self, mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core_attn_out)

    GdnCls._forward_core = _breakable_v035_forward_core  # type: ignore[method-assign]

    if orig_fcp is not None:

        @functools.wraps(orig_fcp)
        def _breakable_v035_forward_core_packed(
            self: Any,
            mixed_qkvz: torch.Tensor,
            ba: torch.Tensor,
            core_attn_out: torch.Tensor,
        ) -> None:
            rt = BreakableRuntimeState.current()
            cap = BreakableCUDAGraphCapture.current()
            if cap is not None and cap._capturing:
                w_qkvz = _weak_ref_tensor(mixed_qkvz)
                w_ba = _weak_ref_tensor(ba)
                w_out = _weak_ref_tensor(core_attn_out)
                layer_ref = self

                def _replay_gdn_packed_v035() -> None:
                    cur = BreakableRuntimeState.current()
                    assert cur is not None
                    n = cur.num_actual_tokens
                    orig_fcp(
                        layer_ref,
                        mixed_qkvz=w_qkvz[:n],
                        ba=w_ba[:n],
                        core_attn_out=w_out[:n],
                    )
                    if n < w_out.shape[0]:
                        w_out[n:].zero_()

                cap.add_eager(_replay_gdn_packed_v035, run_during_capture=False)
                return
            if rt is not None and rt.dummy_skip:
                core_attn_out.zero_()
                return
            orig_fcp(self, mixed_qkvz=mixed_qkvz, ba=ba, core_attn_out=core_attn_out)

        GdnCls._forward_core_fused_norm_packed = _breakable_v035_forward_core_packed  # type: ignore[method-assign]

    _gdn_mod._q4s_breakable_gdn_patched = True
    return True


def _hook_qsa_break() -> bool:
    try:
        from vllm.models.qwen4_exp.nvidia import qsa as _qsa_mod
    except Exception:
        return False
    QsaCls = getattr(_qsa_mod, "Qwen4ExpQSAAttention", None)
    if QsaCls is None or getattr(QsaCls, "_q4s_breakable_patched", False):
        return QsaCls is not None
    orig_run_qsa = getattr(QsaCls, "_run_qsa", None)
    if orig_run_qsa is None:
        return False

    @functools.wraps(orig_run_qsa)
    def _breakable_run_qsa(
        self: Any,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        output_gate: torch.Tensor | None,
        *extra: Any,
    ) -> None:
        rt = BreakableRuntimeState.current()
        cap = BreakableCUDAGraphCapture.current()
        if cap is not None and cap._capturing:
            w_hs = _weak_ref_tensor(hidden_states)
            w_pos = _weak_ref_tensor(positions)
            w_q = _weak_ref_tensor(query)
            w_k = _weak_ref_tensor(key)
            w_v = _weak_ref_tensor(value)
            w_out = _weak_ref_tensor(output)
            w_gate = _weak_ref_tensor(output_gate)
            w_extra = tuple(_weak_ref_tensor(x) for x in extra)
            layer_ref = self

            def _replay_qsa() -> None:
                cur = BreakableRuntimeState.current()
                assert cur is not None
                n = cur.num_actual_tokens
                orig_run_qsa(
                    layer_ref,
                    _slice_leading(w_hs, n),
                    _slice_positions(w_pos, n),
                    _slice_leading(w_q, n),
                    _slice_leading(w_k, n),
                    _slice_leading(w_v, n),
                    w_out[:n],
                    _slice_leading(w_gate, n),
                    *(_slice_leading(x, n) for x in w_extra),
                )
                if n < w_out.shape[0]:
                    w_out[n:].zero_()

            cap.add_eager(_replay_qsa, run_during_capture=False)
            return
        if rt is not None and rt.dummy_skip:
            output.zero_()
            return
        orig_run_qsa(
            self, hidden_states, positions, query, key, value, output, output_gate, *extra
        )

    QsaCls._run_qsa = _breakable_run_qsa  # type: ignore[method-assign]
    QsaCls._q4s_breakable_patched = True
    return True


# ---------------------------------------------------------------------------
# Breakable Prefill Graph Runner + Model Proxy
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _CapturedBucket:
    num_tokens: int
    capture: BreakableCUDAGraphCapture
    output: Any


def _resolve_eager_backbone(model: Any) -> Any | None:
    """Return the underlying `Qwen4ExpModel` whose `.forward()` bypasses `@support_torch_compile`."""
    lm = getattr(model, "language_model", model)
    backbone = getattr(lm, "model", None)
    if backbone is not None and callable(getattr(backbone, "forward", None)):
        return backbone
    return None


class BreakablePrefillRunner:
    """Manages captured breakable CUDA graph buckets and dispatches prefill/mixed forwards."""

    def __init__(
        self,
        model: Any,
        vllm_config: Any,
        model_state: Any,
        input_buffers: Any,
        pool: Any,
        buckets: tuple[int, ...],
        capture_context: Any = None,
        uses_inputs_embeds: bool = False,
        is_first_pp_rank: bool = True,
        is_last_pp_rank: bool = True,
        intermediate_tensors: Any = None,
    ) -> None:
        self.model = model
        self.eager_backbone = _resolve_eager_backbone(model)
        self.vllm_config = vllm_config
        self.model_state = model_state
        self.pool = pool
        self.capture_context = capture_context
        self.is_first_pp_rank = bool(is_first_pp_rank)
        self.is_last_pp_rank = bool(is_last_pp_rank)
        self.uses_inputs_embeds = bool(uses_inputs_embeds) and self.is_first_pp_rank
        max_model_batched = int(vllm_config.scheduler_config.max_num_batched_tokens)
        self.requested_buckets = tuple(b for b in buckets if b <= max_model_batched)
        self.entries: dict[int, _CapturedBucket] = {}
        self.captured_buckets: tuple[int, ...] = ()

        dev = input_buffers.input_ids.device
        id_dtype = input_buffers.input_ids.dtype
        pos_dtype = input_buffers.positions.dtype
        pos_prefix = tuple(input_buffers.positions.shape[:-1])
        emb_dtype = getattr(vllm_config.model_config, "dtype", torch.float16)
        hf_text = getattr(vllm_config.model_config, "hf_text_config", None)
        if hf_text is None:
            hf_text = getattr(vllm_config.model_config, "hf_config", None)
        hidden_size = int(getattr(hf_text, "hidden_size", 2048))

        # Probe `model_state.prepare_dummy_inputs` so M-RoPE `(3, T)` positions and
        # multimodal `inputs_embeds` match exact runtime tensor shapes/dtypes.
        try:
            probe = model_state.prepare_dummy_inputs(num_reqs=1, num_tokens=1)
            if isinstance(probe.get("positions"), torch.Tensor):
                pos_prefix = tuple(probe["positions"].shape[:-1])
                pos_dtype = probe["positions"].dtype
            if self.is_first_pp_rank and isinstance(probe.get("inputs_embeds"), torch.Tensor):
                self.uses_inputs_embeds = True
                hidden_size = int(probe["inputs_embeds"].shape[-1])
                emb_dtype = probe["inputs_embeds"].dtype
        except Exception:
            pass

        max_b = max(self.requested_buckets) if self.requested_buckets else 0
        self.static_input_ids = (
            torch.zeros((max_b,), dtype=id_dtype, device=dev)
            if (self.is_first_pp_rank and max_b > 0)
            else None
        )
        self.static_positions = (
            torch.zeros((*pos_prefix, max_b), dtype=pos_dtype, device=dev) if max_b > 0 else None
        )
        self.static_inputs_embeds: torch.Tensor | None = (
            torch.zeros((max_b, hidden_size), dtype=emb_dtype, device=dev)
            if (self.uses_inputs_embeds and max_b > 0)
            else None
        )
        self._inter_cls: Any = None
        self.static_intermediate: dict[str, torch.Tensor] | None = None
        if not self.is_first_pp_rank and _is_intermediate_tensors(intermediate_tensors) and max_b > 0:
            self._inter_cls = type(intermediate_tensors)
            self.static_intermediate = {
                k: torch.zeros((max_b, *v.shape[1:]), dtype=v.dtype, device=v.device)
                for k, v in intermediate_tensors.tensors.items()
            }
        self.replay_count: int = 0
        self.eager_fallback_count: int = 0
        self._logged_fallback_reason: bool = False

    @torch.inference_mode()
    def capture_all(self) -> list[int]:
        if not self.requested_buckets or self.static_positions is None:
            return []
        if self.is_first_pp_rank and self.static_input_ids is None:
            return []
        if not self.is_first_pp_rank and not self.static_intermediate:
            return []
        from vllm.config.compilation import CUDAGraphMode
        from vllm.distributed.parallel_state import GraphCaptureContext, get_tp_group
        from vllm.forward_context import BatchDescriptor, set_forward_context

        captured: list[int] = []
        t0 = time.perf_counter()
        dev = self.static_positions.device
        ordered = list(reversed(self.requested_buckets))

        def _make_call(b: int) -> tuple[Callable[..., Any], dict[str, Any], Any]:
            assert self.static_positions is not None
            pos_b = _slice_positions(self.static_positions, b)
            pos_b.zero_()
            if self.is_first_pp_rank:
                assert self.static_input_ids is not None
                ids_b: torch.Tensor | None = self.static_input_ids[:b]
                ids_b.zero_()
                embeds_b = (
                    self.static_inputs_embeds[:b] if self.static_inputs_embeds is not None else None
                )
                if embeds_b is not None:
                    embeds_b.zero_()
                inter_b: Any = None
            else:
                assert self.static_intermediate is not None and self._inter_cls is not None
                ids_b = None
                embeds_b = None
                inter_tensors = {}
                for k, v in self.static_intermediate.items():
                    sl = v[:b]
                    sl.zero_()
                    inter_tensors[k] = sl
                inter_b = self._inter_cls(inter_tensors)
            dummy_extra = self.model_state.prepare_dummy_inputs(num_reqs=1, num_tokens=b)
            call_kwargs = {
                "input_ids": ids_b,
                "positions": pos_b,
                "intermediate_tensors": inter_b,
                "inputs_embeds": embeds_b,
                "query_start_loc": dummy_extra.get("query_start_loc"),
                "ngram_context": dummy_extra.get("ngram_context"),
            }
            if self.eager_backbone is not None:
                import inspect

                fwd_params = inspect.signature(self.eager_backbone.forward).parameters
                if "deepstack_input_embeds" in fwd_params:
                    call_kwargs["deepstack_input_embeds"] = None
                if "hc_sequence_parallel" in fwd_params:
                    call_kwargs["hc_sequence_parallel"] = False
                target_fn = self.eager_backbone.forward
            else:
                target_fn = self.model
            bd = BatchDescriptor(num_tokens=b)
            return target_fn, call_kwargs, bd

        # 1. Warmup all buckets outside graph_capture (initializes cuBLAS / custom ops / scratch)
        for b in ordered:
            try:
                target_fn, call_kwargs, bd = _make_call(b)
                with (
                    set_forward_context(
                        None,
                        self.vllm_config,
                        num_tokens=b,
                        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                        batch_descriptor=bd,
                    ),
                    BreakableRuntimeState.scope(
                        BreakableRuntimeState(num_actual_tokens=b, dummy_skip=True)
                    ),
                ):
                    _ = target_fn(**call_kwargs)
            except Exception as exc:
                log.warning(
                    "q4sfuse.breakable_cg: warmup failed for bucket T=%d (%s); aborting\n%s",
                    b,
                    exc,
                    traceback.format_exc(),
                )
                return []

        if torch.cuda.is_available() and dev.type == "cuda":
            torch.cuda.synchronize(dev)

        # 2. Capture all buckets inside TP-group `graph_capture` scope so
        #    `expandable_segments` is temporarily disabled and `custom_all_reduce`
        #    registers every captured TP4 IPC graph buffer across peer GPUs on this PP stage.
        cap_ctx = (
            self.capture_context
            if self.capture_context is not None
            else GraphCaptureContext(torch.cuda.Stream(device=dev))
        )
        with get_tp_group().graph_capture(cap_ctx) as ctx:
            stream_ctx = (
                torch.cuda.stream(ctx.stream)
                if getattr(ctx, "stream", None) is not None
                else contextlib.nullcontext()
            )
            with stream_ctx:
                for b in ordered:
                    try:
                        target_fn, call_kwargs, bd = _make_call(b)
                        with (
                            set_forward_context(
                                None,
                                self.vllm_config,
                                num_tokens=b,
                                cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                                batch_descriptor=bd,
                            ),
                            BreakableCUDAGraphCapture(pool=self.pool) as cap,
                        ):
                            out = target_fn(**call_kwargs)
                            out = _weak_ref_tensors(out)
                        self.entries[b] = _CapturedBucket(num_tokens=b, capture=cap, output=out)
                        captured.append(b)
                    except Exception as exc:
                        log.warning(
                            "q4sfuse.breakable_cg: failed capturing bucket T=%d (%s); skipping\n%s",
                            b,
                            exc,
                            traceback.format_exc(),
                        )
                        break

        if torch.cuda.is_available() and dev.type == "cuda":
            torch.cuda.synchronize(dev)

        self.captured_buckets = tuple(sorted(captured))
        if self.captured_buckets:
            sample = self.entries[self.captured_buckets[0]].capture
            log.info(
                "q4sfuse.breakable_cg: captured %d prefill buckets %s in %.2fs "
                "(segments=%d graphs + %d eager breaks per bucket, pos_shape=%s, mm_embeds=%s, shared pool)",
                len(self.captured_buckets),
                list(self.captured_buckets),
                time.perf_counter() - t0,
                sample.num_graphs,
                sample.num_eager_breaks,
                tuple(self.static_positions.shape) if self.static_positions is not None else None,
                self.uses_inputs_embeds,
            )
        return list(self.captured_buckets)

    def _fallback(self, reason: str, n: int | None = None) -> None:
        if not self._logged_fallback_reason and (
            n is None or (self.captured_buckets and n <= self.captured_buckets[-1])
        ):
            self._logged_fallback_reason = True
            log.info("q4sfuse.breakable_cg: first small-batch eager fallback (%s, n=%s)", reason, n)

    def can_replay(self, kwargs: dict[str, Any]) -> int | None:
        if not self.captured_buckets:
            return None
        if getattr(self.model, "use_deepstack", False):
            self._fallback("use_deepstack")
            return None
        positions = kwargs.get("positions")
        if positions is None or self.static_positions is None:
            self._fallback("missing positions")
            return None
        if tuple(positions.shape[:-1]) != tuple(self.static_positions.shape[:-1]):
            self._fallback(
                f"pos_prefix={tuple(positions.shape[:-1])}!=static={tuple(self.static_positions.shape[:-1])}",
            )
            return None
        inter = kwargs.get("intermediate_tensors")
        if self.is_first_pp_rank:
            if inter is not None:
                return None
            input_ids = kwargs.get("input_ids")
            if input_ids is None:
                self._fallback("missing input_ids")
                return None
            n = int(input_ids.shape[0])
            bucket = select_bucket(n, self.captured_buckets)
            if bucket is None:
                return None
            inputs_embeds = kwargs.get("inputs_embeds")
            if self.uses_inputs_embeds:
                if inputs_embeds is None or self.static_inputs_embeds is None:
                    self._fallback("expected inputs_embeds", n)
                    return None
                if (
                    inputs_embeds.ndim != 2
                    or inputs_embeds.shape[1] != self.static_inputs_embeds.shape[1]
                ):
                    self._fallback(f"embeds_shape={tuple(inputs_embeds.shape)}", n)
                    return None
            elif inputs_embeds is not None:
                self._fallback("unexpected inputs_embeds", n)
                return None
            if int(positions.shape[-1]) != n:
                self._fallback(f"pos_len={positions.shape[-1]}!=n", n)
                return None
            if inputs_embeds is not None and int(inputs_embeds.shape[0]) != n:
                self._fallback(f"embeds_len={inputs_embeds.shape[0]}!=n", n)
                return None
        else:
            if not _is_intermediate_tensors(inter) or not self.static_intermediate:
                self._fallback("missing intermediate_tensors")
                return None
            n = int(positions.shape[-1])
            bucket = select_bucket(n, self.captured_buckets)
            if bucket is None:
                return None
            if set(inter.tensors.keys()) != set(self.static_intermediate.keys()):
                self._fallback("intermediate_keys_mismatch", n)
                return None
            for k, static_v in self.static_intermediate.items():
                v = inter.tensors[k]
                if int(v.shape[0]) != n or tuple(v.shape[1:]) != tuple(static_v.shape[1:]):
                    self._fallback(f"intermediate_shape[{k}]={tuple(v.shape)}", n)
                    return None
        # Only intercept when NOT already capturing a graph and NOT in FULL mode
        if BreakableCUDAGraphCapture.current() is not None:
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        return bucket

    @torch.inference_mode()
    def replay(self, bucket: int, kwargs: dict[str, Any]) -> Any:
        assert self.static_positions is not None
        positions: torch.Tensor = kwargs["positions"]
        if self.is_first_pp_rank:
            assert self.static_input_ids is not None
            input_ids: torch.Tensor = kwargs["input_ids"]
            n = int(input_ids.shape[0])
            self.static_input_ids[:n].copy_(input_ids)
            if n < bucket:
                self.static_input_ids[n:bucket].zero_()
            if self.static_inputs_embeds is not None:
                inputs_embeds: torch.Tensor = kwargs["inputs_embeds"]
                self.static_inputs_embeds[:n].copy_(inputs_embeds)
                if n < bucket:
                    self.static_inputs_embeds[n:bucket].zero_()
        else:
            assert self.static_intermediate is not None
            inter = kwargs["intermediate_tensors"]
            n = int(positions.shape[-1])
            for k, static_v in self.static_intermediate.items():
                static_v[:n].copy_(inter.tensors[k])
                if n < bucket:
                    static_v[n:bucket].zero_()
        _slice_positions(self.static_positions, n).copy_(positions)
        if n < bucket:
            self.static_positions[..., n:bucket].zero_()

        entry = self.entries[bucket]
        rt = BreakableRuntimeState(
            num_actual_tokens=n,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            dummy_skip=False,
        )
        with BreakableRuntimeState.scope(rt):
            entry.capture.replay()
        self.replay_count += 1
        if self.replay_count == 1:
            log.info(
                "q4sfuse.breakable_cg: first live prefill replay (n=%d -> bucket=%d, mm_embeds=%s, pp_first=%s, pp_last=%s)",
                n,
                bucket,
                self.uses_inputs_embeds,
                self.is_first_pp_rank,
                self.is_last_pp_rank,
            )
        return _slice_leading(entry.output, n)


def _install_runner_hook() -> bool:
    if not breakable_cg_enabled():
        return False
    try:
        from vllm.v1.worker.gpu import model_runner as _mr_mod
    except Exception as exc:
        log.debug("q4sfuse.breakable_cg: model_runner unavailable (%s)", exc)
        return False

    RunnerCls = getattr(_mr_mod, "GPUModelRunner", None)
    if RunnerCls is None or getattr(RunnerCls, "_q4s_breakable_cg_patched", False):
        return False

    if not _install_eager_break_hooks():
        return False

    from .profile import is_q4s_config

    orig_capture_model = RunnerCls.capture_model

    @functools.wraps(orig_capture_model)
    def _wrapped_capture_model(self: Any, *args: Any, **kwargs: Any) -> int:
        # Ensure EP4 GGUF route & prefill scratch buffers cover our largest breakable bucket
        # BEFORE FULL decode graphs capture their persistent pointers (GGUF quant only; never
        # during memory profiling runs).
        try:
            if not kwargs.get("profile_only", False):
                mc = getattr(self.vllm_config, "model_config", None)
                hf_cfg = getattr(mc, "hf_config", None)
                model_path_str = str(getattr(mc, "model", "") or "").lower()
                qname = str(getattr(mc, "quantization", "") or "").lower()
                is_ep4_quant = qname in ("gguf", "volta_q68") or model_path_str.endswith(".gguf")
                if is_q4s_config(hf_cfg) and is_ep4_quant:
                    max_b = max(parse_bucket_sizes(), default=0)
                    if max_b > 0:
                        from . import ep4_moe_gguf as _ep4_gguf

                        _ep4_gguf.preallocate_ep4_route_scratch(self.device, max_tokens=max_b)
                        _ep4_gguf.preallocate_ep4_gguf_prefill_scratch(self.device, max_tokens=max_b)
        except Exception:
            pass
        res = orig_capture_model(self, *args, **kwargs)
        try:
            if kwargs.get("profile_only", False):
                return res
            cc = getattr(self.vllm_config, "compilation_config", None)
            cg_mode = getattr(cc, "cudagraph_mode", None)
            if cg_mode is not None and getattr(cg_mode, "has_piecewise_cudagraphs", lambda: False)():
                log.info(
                    "q4sfuse.breakable_cg: native piecewise CUDA graphs active (%s); skipping",
                    cg_mode,
                )
                return res
            hf_cfg = getattr(self.vllm_config.model_config, "hf_config", None)
            if not is_q4s_config(hf_cfg):
                return res
            if self.lora_config is not None:
                return res
            inter_t = getattr(self, "intermediate_tensors", None)
            if not self.is_first_pp_rank and not _is_intermediate_tensors(inter_t):
                return res
            cg_mgr = getattr(self, "cudagraph_manager", None)
            if cg_mgr is None or not cg_mgr.needs_capture():
                return res

            buckets = parse_bucket_sizes()
            if not buckets:
                return res

            pool = getattr(cg_mgr, "pool", None)
            cap_ctx = None
            get_cap_ctx = getattr(cg_mgr, "get_capture_context", None)
            if callable(get_cap_ctx):
                try:
                    cap_ctx = get_cap_ctx()
                except Exception:
                    cap_ctx = None
            uses_mm_embeds = bool(
                getattr(self, "supports_mm_inputs", False)
                or getattr(getattr(self, "model_state", None), "supports_mm_inputs", False)
            )
            runner = BreakablePrefillRunner(
                model=self.model,
                vllm_config=self.vllm_config,
                model_state=self.model_state,
                input_buffers=self.input_buffers,
                pool=pool,
                buckets=buckets,
                capture_context=cap_ctx,
                uses_inputs_embeds=uses_mm_embeds,
                is_first_pp_rank=self.is_first_pp_rank,
                is_last_pp_rank=self.is_last_pp_rank,
                intermediate_tensors=inter_t,
            )
            gc.collect()
            torch.cuda.empty_cache()
            captured = runner.capture_all()
            if not captured:
                return res

            # Wrap self.model.forward so non-FULL (prefill/mixed) calls dispatch to
            # captured breakable graphs cleanly while FULL decode graphs stay untouched.
            orig_model_forward = self.model.forward

            @functools.wraps(orig_model_forward)
            def _breakable_model_forward(*args: Any, **kwargs: Any) -> Any:
                if not args:
                    b = runner.can_replay(kwargs)
                    if b is not None:
                        return runner.replay(b, kwargs)
                runner.eager_fallback_count += 1
                return orig_model_forward(*args, **kwargs)

            self.model.forward = _breakable_model_forward
            self._q4s_breakable_prefill_runner = runner
        except Exception as exc:
            log.warning("q4sfuse.breakable_cg: capture setup skipped (%s)", exc)
        return res

    RunnerCls.capture_model = _wrapped_capture_model
    RunnerCls._q4s_breakable_cg_patched = True
    return True


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    if breakable_cg_enabled():
        os.environ.setdefault(
            "Q4S_EP4_GGUF_PREALLOC_TOKENS",
            str(max(parse_bucket_sizes(), default=1024)),
        )
    _install_blocking_copy_event()
    _install_runner_hook()
