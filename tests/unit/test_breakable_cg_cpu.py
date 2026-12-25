"""CPU unit tests for q4sfuse.breakable_cg (BreakableCUDAGraphCapture & runtime hooks)."""

from __future__ import annotations

import pytest
import torch

from q4sfuse import breakable_cg as bcg


class _FakeGraph:
    """Deterministic CPU stand-in for torch.cuda.CUDAGraph."""

    def __init__(self, log: list[str], gid: int) -> None:
        self._log = log
        self._gid = gid
        self.begun = False
        self.ended = False
        self.pool = None

    def capture_begin(self, pool=None) -> None:
        self.begun = True
        self.pool = pool
        self._log.append(f"begin:{self._gid}")

    def capture_end(self) -> None:
        self.ended = True
        self._log.append(f"end:{self._gid}")

    def replay(self) -> None:
        self._log.append(f"replay:{self._gid}")


def test_bucket_parsing_and_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("Q4S_BREAKABLE_CG_SIZES", raising=False)
    assert bcg.parse_bucket_sizes() == (64, 128, 256, 384, 512, 768, 1024)
    # Rounds up non-multiple-of-4 values cleanly for TP4 HC safety
    assert bcg.parse_bucket_sizes("64, 130, 512, 256") == (64, 132, 256, 512)

    buckets = (64, 128, 256, 384, 512, 768, 1024)
    assert bcg.select_bucket(0, buckets) is None
    assert bcg.select_bucket(1, buckets) == 64
    assert bcg.select_bucket(64, buckets) == 64
    assert bcg.select_bucket(300, buckets) == 384
    assert bcg.select_bucket(1024, buckets) == 1024
    assert bcg.select_bucket(1025, buckets) is None


def test_breakable_capture_segment_splitting_and_replay_order() -> None:
    events: list[str] = []
    counter = {"n": 0}

    def mk_graph() -> _FakeGraph:
        gid = counter["n"]
        counter["n"] += 1
        return _FakeGraph(events, gid)

    state_buf = torch.zeros(16, 4)
    eager_calls: list[int] = []

    with bcg.BreakableCUDAGraphCapture(pool="pool0", graph_factory=mk_graph) as cap:
        assert bcg.BreakableCUDAGraphCapture.current() is cap

        def eager_op_0() -> None:
            rt = bcg.BreakableRuntimeState.current()
            assert rt is not None
            n = rt.num_actual_tokens
            eager_calls.append(n)
            state_buf[:n].fill_(float(n))
            events.append(f"eager0:n={n}")

        def eager_op_1() -> None:
            rt = bcg.BreakableRuntimeState.current()
            assert rt is not None
            events.append(f"eager1:n={rt.num_actual_tokens}")

        cap.add_eager(eager_op_0, run_during_capture=False)
        cap.add_eager(eager_op_1, run_during_capture=False)

    assert bcg.BreakableCUDAGraphCapture.current() is None
    # Stateful eager ops MUST NOT have mutated state during dummy capture
    assert eager_calls == []
    assert float(state_buf.abs().max()) == 0.0
    assert cap.num_graphs == 3
    assert cap.num_eager_breaks == 2
    assert events == [
        "begin:0",
        "end:0",
        "begin:1",
        "end:1",
        "begin:2",
        "end:2",
    ]

    # Replay with actual token count 7 < bucket 16
    events.clear()
    with bcg.BreakableRuntimeState.scope(bcg.BreakableRuntimeState(num_actual_tokens=7)):
        cap.replay()

    assert events == ["replay:0", "eager0:n=7", "replay:1", "eager1:n=7", "replay:2"]
    assert eager_calls == [7]
    assert torch.all(state_buf[:7] == 7.0)
    assert torch.all(state_buf[7:] == 0.0)


def test_slice_positions_handles_1d_and_3d_mrope() -> None:
    p1 = torch.arange(16)
    p3 = torch.arange(48).view(3, 16)
    assert tuple(bcg._slice_positions(p1, 5).shape) == (5,)
    assert tuple(bcg._slice_positions(p3, 5).shape) == (3, 5)
    assert torch.equal(bcg._slice_positions(p3, 5), p3[:, :5])


def test_env_opt_out_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("Q4S_BLOCKING_COPY_EVENT", raising=False)
    assert not bcg.blocking_copy_event_enabled()
    monkeypatch.setenv("Q4S_BREAKABLE_CG", "0")
    monkeypatch.setenv("Q4S_BLOCKING_COPY_EVENT", "false")
    assert not bcg.breakable_cg_enabled()
    assert not bcg.blocking_copy_event_enabled()
    monkeypatch.setenv("Q4S_BREAKABLE_CG", "1")
    monkeypatch.setenv("Q4S_BLOCKING_COPY_EVENT", "1")
    assert bcg.breakable_cg_enabled()
    assert bcg.blocking_copy_event_enabled()


def test_resolve_eager_backbone_unwraps_multimodal_and_causal() -> None:
    class _Backbone:
        def __call__(self, *args, **kwargs):
            raise AssertionError("must call .forward() directly, not compiled __call__")

        def forward(self, *args, **kwargs):
            return "eager_ok"

    class _Causal:
        def __init__(self) -> None:
            self.model = _Backbone()

    class _Multimodal:
        def __init__(self) -> None:
            self.language_model = _Causal()

    mm = _Multimodal()
    bb = bcg._resolve_eager_backbone(mm)
    assert bb is mm.language_model.model
    assert bb.forward() == "eager_ok"

    causal = _Causal()
    assert bcg._resolve_eager_backbone(causal) is causal.model


class _FakeIntermediateTensors:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors = tensors


def test_intermediate_tensors_slice_and_pp_runner_replay() -> None:
    inter = _FakeIntermediateTensors({"hidden_states": torch.arange(32).view(8, 4).float()})
    sliced = bcg._slice_leading(inter, 3)
    assert isinstance(sliced, _FakeIntermediateTensors)
    assert tuple(sliced.tensors["hidden_states"].shape) == (3, 4)
    assert torch.equal(sliced.tensors["hidden_states"], inter.tensors["hidden_states"][:3])

    class _DummyCfg:
        class scheduler_config:
            max_num_batched_tokens = 256

        class model_config:
            dtype = torch.float16

            class hf_text_config:
                hidden_size = 4

    class _DummyBuffers:
        input_ids = torch.zeros(16, dtype=torch.int32)
        positions = torch.zeros(3, 16, dtype=torch.int64)

    class _DummyModelState:
        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int):
            return {"positions": torch.zeros(3, num_tokens, dtype=torch.int64)}

    class _DummyModel:
        use_deepstack = False

    # PP1 (non-first, last) runner validates intermediate_tensors and slices Tensor output.
    pp1_runner = bcg.BreakablePrefillRunner(
        model=_DummyModel(),
        vllm_config=_DummyCfg(),
        model_state=_DummyModelState(),
        input_buffers=_DummyBuffers(),
        pool=None,
        buckets=(64,),
        is_first_pp_rank=False,
        is_last_pp_rank=True,
        intermediate_tensors=_FakeIntermediateTensors(
            {"hidden_states": torch.zeros(16, 8, dtype=torch.float16)}
        ),
    )
    assert pp1_runner.static_input_ids is None
    assert pp1_runner.static_intermediate is not None
    assert tuple(pp1_runner.static_intermediate["hidden_states"].shape) == (64, 8)

    out_buf = torch.zeros(64, 4, dtype=torch.float16)

    def _fake_replay() -> None:
        assert pp1_runner.static_intermediate is not None
        out_buf.copy_(pp1_runner.static_intermediate["hidden_states"][:, :4] * 2.0)

    class _FakeCap:
        def replay(self) -> None:
            _fake_replay()

    pp1_runner.captured_buckets = (64,)
    pp1_runner.entries[64] = bcg._CapturedBucket(num_tokens=64, capture=_FakeCap(), output=out_buf)  # type: ignore[arg-type]

    live_in = _FakeIntermediateTensors(
        {"hidden_states": torch.arange(40, dtype=torch.float16).view(5, 8)}
    )
    kwargs = {
        "input_ids": None,
        "positions": torch.zeros(3, 5, dtype=torch.int64),
        "intermediate_tensors": live_in,
        "inputs_embeds": None,
    }
    assert pp1_runner.can_replay(kwargs) == 64
    got = pp1_runner.replay(64, kwargs)
    assert tuple(got.shape) == (5, 4)
    assert torch.equal(got, live_in.tensors["hidden_states"][:, :4] * 2.0)


def test_spec_k_uniform_pp_ready_drafts() -> None:
    from types import SimpleNamespace
    from q4sfuse import spec_k

    r_ready_long = SimpleNamespace(
        spec_token_ids=[-1] * 7,
        is_prefill_chunk=False,
        num_output_placeholders=0,
        next_decode_eligible_step=4,
    )
    r_ready_short = SimpleNamespace(
        spec_token_ids=[-1] * 3,
        is_prefill_chunk=False,
        num_output_placeholders=0,
        next_decode_eligible_step=4,
    )
    r_inflight = SimpleNamespace(
        spec_token_ids=[-1] * 7,
        is_prefill_chunk=False,
        num_output_placeholders=8,
        next_decode_eligible_step=5,
    )
    sched = SimpleNamespace(
        use_pp=True,
        current_step=4,
        running=[r_ready_long, r_ready_short, r_inflight],
    )
    spec_k._uniform_pp_ready_drafts(sched)
    assert len(r_ready_long.spec_token_ids) == 3
    assert len(r_ready_short.spec_token_ids) == 3
    # In-flight request MUST remain untouched!
    assert len(r_inflight.spec_token_ids) == 7
