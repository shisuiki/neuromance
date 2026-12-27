"""CPU-only unit tests for q4sfuse.pp_fastpath (V2 PP_RANK0 pad bridge & fused PPHandler)."""

from __future__ import annotations

import contextlib
import sys
import types
from collections import deque
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from q4sfuse import pp_fastpath


def test_pad_tail_end_covers_all_cg_buckets() -> None:
    assert pp_fastpath._pad_tail_end(0, 1024) == 0
    assert pp_fastpath._pad_tail_end(1, 1024) == 256
    assert pp_fastpath._pad_tail_end(248, 1024) == 256
    assert pp_fastpath._pad_tail_end(256, 1024) == 256
    assert pp_fastpath._pad_tail_end(257, 1024) == 512
    assert pp_fastpath._pad_tail_end(513, 1024) == 768
    assert pp_fastpath._pad_tail_end(769, 1024) == 1024
    assert pp_fastpath._pad_tail_end(1000, 1000) == 1000


def test_v2_padded_proxy_preserves_lazy_wait_and_fixes_248_to_256(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _IntermediateTensors:
        def __init__(self, tensors):
            self.tensors = tensors

    seq_mod = types.ModuleType("vllm.sequence")
    seq_mod.IntermediateTensors = _IntermediateTensors  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.sequence", seq_mod)

    proxy_cls = pp_fastpath._make_padded_proxy_class()

    waited = {"count": 0}

    class _FakeAsync(_IntermediateTensors):
        def __init__(self, payload):
            super().__init__(payload)
            self._waited = False

        def wait_for_comm(self):
            if not self._waited:
                waited["count"] += 1
                self._waited = True

        def __getattribute__(self, name: str):
            if name == "tensors" and not object.__getattribute__(self, "_waited"):
                object.__getattribute__(self, "wait_for_comm")()
            return object.__getattribute__(self, name)

    # Simulate unpadded PP_RANK0 receive of 248 rows into persistent 1024-row buffer
    # containing NaNs prior to first-call zeroing.
    src_data = torch.arange(248 * 8, dtype=torch.float16).reshape(248, 8)
    inner = _FakeAsync({"hidden_states": src_data})
    dst_buf = torch.full((1024, 8), float("nan"), dtype=torch.float16)
    target = _IntermediateTensors({"hidden_states": dst_buf})
    runner = types.SimpleNamespace()

    proxy = proxy_cls(inner, target, runner)
    assert isinstance(proxy, _IntermediateTensors)
    # Construction MUST NOT trigger async comm wait early!
    assert waited["count"] == 0

    # Accessing .tensors lazily triggers wait_for_comm, copies [:248], and zeros tail [248:256].
    mat = proxy.tensors
    assert waited["count"] == 1
    assert mat["hidden_states"].shape == (1024, 8)
    assert torch.equal(mat["hidden_states"][:248], src_data)
    assert torch.all(mat["hidden_states"][248:256] == 0)
    assert torch.all(mat["hidden_states"][256:] == 0)

    # V2 model_runner.py:3236 padded copy (n=256) now succeeds cleanly as a self-copy no-op!
    n = 256
    copied = dst_buf[:n].copy_(proxy.tensors["hidden_states"][:n])
    assert copied.shape == (256, 8)
    assert torch.equal(copied[:248], src_data)
    assert torch.all(copied[248:256] == 0)
    # Second .tensors access uses cached materialized dict without re-waiting.
    assert waited["count"] == 1


def test_fused_pphandler_broadcast_and_receive_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class _PendingRecv:
        event: object
        sampled_tokens: torch.Tensor
        draft_tokens: torch.Tensor | None
        num_sampled: torch.Tensor
        num_rejected: torch.Tensor
        idx_mapping: torch.Tensor
        idx_mapping_np: np.ndarray
        need_sampled_mask: np.ndarray
        gen_at_receive_np: np.ndarray

    class _DummyStream:
        def wait_stream(self, _other):
            pass

        def record_event(self):
            return object()

    class _StubPPHandler:
        def __init__(self, is_last: bool):
            self.is_last_rank = is_last
            self.last_rank = 1
            self.max_sample_len = 8
            self.max_draft_len = 7
            self.packet_width = 15
            self.device = torch.device("cpu")
            self.main_stream = _DummyStream()
            self.broadcast_stream = _DummyStream()
            self.broadcast_group = "fake_grp"
            self.queue = deque()
            self.req_idx_gen_np = np.zeros(16, dtype=np.int32)

        def receive(self, input_batch):
            raise NotImplementedError

        def broadcast(self, *args, **kwargs):
            raise NotImplementedError

    pp_mod = types.ModuleType("vllm.v1.worker.gpu.pp_utils")
    pp_mod.PPHandler = _StubPPHandler  # type: ignore[attr-defined]
    pp_mod.PendingRecv = _PendingRecv  # type: ignore[attr-defined]
    pp_mod.compute_need_sampled_mask = lambda ib: np.ones(ib.num_reqs, dtype=bool)  # type: ignore[attr-defined]

    for name in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.pp_utils", pp_mod)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    wire_log: list[torch.Tensor] = []

    def _fake_bcast(tensor, src=None, group=None):
        if len(wire_log) % 2 == 0:
            # Sender call: capture exact payload sent over wire.
            wire_log.append(tensor.clone())
        else:
            # Receiver call: populate receiver buffer from last sender payload.
            tensor.copy_(wire_log[-1])
            wire_log.append(tensor.clone())

    monkeypatch.setattr(torch.distributed, "broadcast", _fake_bcast)

    assert pp_fastpath._patch_pp_handler_fused_bcast() is True

    sender = _StubPPHandler(is_last=True)
    receiver = _StubPPHandler(is_last=False)
    ib = types.SimpleNamespace(
        num_reqs=3,
        idx_mapping=torch.tensor([0, 2, 5], dtype=torch.int32),
        idx_mapping_np=np.array([0, 2, 5], dtype=np.int32),
    )

    sampled = torch.tensor([[10, 11, -1, -1], [20, -1, -1, -1], [30, 31, 32, 33]], dtype=torch.int64)
    drafts = torch.arange(21, dtype=torch.int64).reshape(3, 7) + 100
    n_samp = torch.tensor([2, 1, 4], dtype=torch.int32)
    n_rej = torch.tensor([2, 3, 0], dtype=torch.int32)

    sender.broadcast(sampled, n_samp, n_rej, ib, draft_token_ids=drafts)
    all_dec = receiver.receive(ib)

    # Exactly ONE broadcast call per side (2 total) instead of TWO per side!
    assert len(wire_log) == 2
    assert wire_log[0].shape == (3, 17)
    assert all_dec is True
    assert len(receiver.queue) == 1
    slot = receiver.queue.popleft()
    assert torch.equal(slot.sampled_tokens[:, :4], sampled)
    assert torch.all(slot.sampled_tokens[:, 4:] == -1)
    assert torch.equal(slot.draft_tokens, drafts)
    assert slot.num_sampled.dtype == torch.int32 and torch.equal(slot.num_sampled, n_samp)
    assert slot.num_rejected.dtype == torch.int32 and torch.equal(slot.num_rejected, n_rej)


def test_pp_gdn_spec_replay_patch_enables_only_qualified_pp2_sm70(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PP>=2 SM70 Qwen4 MTP activates sm70_gdn_verify + sm70_gdn_spec_replay,
    respects explicit False opt-outs, and leaves PP=1 or non-SM70 untouched.
    """
    plat_mod = types.ModuleType("vllm.platforms")
    plat_state = {"is_sm70": True}
    plat_mod.current_platform = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_device_capability=lambda cap: plat_state["is_sm70"] and cap == 70
    )

    class _StubGdn:
        def __init__(self):
            self.resolved_native_verify: list[bool] = []

        def resolve(self, *, additional_config=None, native_verify=False):
            self.resolved_native_verify.append(bool(native_verify))

    class _StubKernelConfig:
        def __init__(self, spec_replay=None):
            self.sm70_gdn_verify = False
            self.sm70_gdn_spec_replay = spec_replay
            self.gdn = _StubGdn()

        def resolve_speculative_defaults(self, cfg):
            # Emulate 1Cat-vLLM's PP==1 gate leaving sm70_gdn_spec_replay=False under PP>=2.
            if self.sm70_gdn_spec_replay is None:
                self.sm70_gdn_spec_replay = (
                    getattr(cfg.parallel_config, "pipeline_parallel_size", 1) == 1
                )

        def resolve_gdn(
            self, model_config, additional_config, speculative_config=None, parallel_config=None
        ):
            self.gdn.resolve(
                additional_config=additional_config,
                native_verify=self.sm70_gdn_verify,
            )

    cfg_pkg = types.ModuleType("vllm.config")
    kernel_mod = types.ModuleType("vllm.config.kernel")
    kernel_mod.KernelConfig = _StubKernelConfig  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.platforms", plat_mod)
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_pkg)
    monkeypatch.setitem(sys.modules, "vllm.config.kernel", kernel_mod)
    monkeypatch.setenv("Q4S_PP_FASTPATH", "1")
    monkeypatch.setenv("Q4S_PP_GDN_SPEC_REPLAY", "1")

    assert pp_fastpath._patch_pp_gdn_spec_replay() is True

    def _make_cfg(pp_size=2, k=7, mode="align", dtype=torch.float16, eager=False):
        return types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                architectures=["Qwen4ExpForConditionalGeneration"],
                dtype=dtype,
                enforce_eager=eager,
                hf_text_config=types.SimpleNamespace(
                    hidden_size=2560,
                    num_attention_heads=16,
                    num_key_value_heads=2,
                    head_dim=256,
                    linear_key_head_dim=128,
                    linear_value_head_dim=128,
                ),
            ),
            cache_config=types.SimpleNamespace(
                mamba_cache_mode=mode,
                mamba_ssm_cache_dtype="float32",
            ),
            speculative_config=types.SimpleNamespace(
                method="mtp",
                num_speculative_tokens=k,
                num_speculative_state_tokens=lambda: k,
            ),
            parallel_config=types.SimpleNamespace(
                pipeline_parallel_size=pp_size,
                enable_dbo=False,
                ubatch_size=0,
            ),
        )

    # 1. Qualified PP=2 SM70 Qwen4 MTP(k=7) -> enabled + native_verify=True!
    kc = _StubKernelConfig(spec_replay=None)
    cfg_pp2 = _make_cfg(pp_size=2, k=7)
    kc.resolve_speculative_defaults(cfg_pp2)
    kc.resolve_gdn(cfg_pp2.model_config, None, cfg_pp2.speculative_config, cfg_pp2.parallel_config)
    assert kc.sm70_gdn_spec_replay is True
    assert kc.sm70_gdn_verify is True
    assert kc.gdn.resolved_native_verify == [True]

    # 2. Explicit sm70_gdn_spec_replay=False opt-out is honored.
    kc_off = _StubKernelConfig(spec_replay=False)
    kc_off.resolve_speculative_defaults(cfg_pp2)
    kc_off.resolve_gdn(cfg_pp2.model_config, None, cfg_pp2.speculative_config, cfg_pp2.parallel_config)
    assert kc_off.sm70_gdn_spec_replay is False
    assert kc_off.sm70_gdn_verify is False
    assert kc_off.gdn.resolved_native_verify == [False]

    # 3. Non-SM70 GPU (e.g. SM89 4090) -> never enabled.
    plat_state["is_sm70"] = False
    kc_sm89 = _StubKernelConfig(spec_replay=None)
    kc_sm89.resolve_speculative_defaults(cfg_pp2)
    assert kc_sm89.sm70_gdn_spec_replay is False
    assert kc_sm89.sm70_gdn_verify is False
    plat_state["is_sm70"] = True

    # 4. Env opt-out Q4S_PP_GDN_SPEC_REPLAY=0 -> leaves stock PP=2 behavior.
    monkeypatch.setenv("Q4S_PP_GDN_SPEC_REPLAY", "0")
    kc_env = _StubKernelConfig(spec_replay=None)
    kc_env.resolve_speculative_defaults(cfg_pp2)
    assert kc_env.sm70_gdn_spec_replay is False
    assert kc_env.sm70_gdn_verify is False
