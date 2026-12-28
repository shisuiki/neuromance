"""CPU unit tests for Apache-2.0 upstream vLLM fold-ins and neuromance-kv hardening.

Covers:
  1. `7a3b1e3b` (#65880): `BlockTables._num_blocks_dirty` skips no-op UVA flushes.
  2. `38995247` (#77150): Batched `mark_evictable` and rank-sorted LRU prefix refresh.
  3. `f66f0dee` (#77508): `TieringOffloadingManager.commit_hits` primary capacity check.
  4. `1962218a` (#65820): Dynamic per-tensor FP8 `_padding_masked_scale` ignores padding rows.
  5. `fc9a0e6d` (#74588) & `9cd47f57` (#70439): NaN draft-logit rejection guards and
     in-place MTP shift `tl.debug_barrier()` source/AST verification.
  6. `neuromance_kv.flash_ring.touch()`: Cross-DP stale-epoch clock-bit refresh.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import struct
import sys
import threading
import time
import types
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ROOT = REPO_ROOT / "engine"
PKGS_ROOT = REPO_ROOT / "packages"


def _load_file_module(mod_name: str, rel_path: str) -> types.ModuleType:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_pkg_stubs(
    monkeypatch: pytest.MonkeyPatch,
    modules: Mapping[str, types.ModuleType],
) -> None:
    """Install temporary sys.modules entries via monkeypatch so zero stubs leak."""
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _pkg_chain(names: Iterable[str]) -> dict[str, types.ModuleType]:
    out: dict[str, types.ModuleType] = {}
    for name in names:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in out:
                m = types.ModuleType(sub)
                m.__path__ = []  # type: ignore[attr-defined]
                out[sub] = m
    for name, mod in out.items():
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            setattr(out[parent], attr, mod)
    return out


# ---------------------------------------------------------------------------
# 1. 7a3b1e3b (#65880): BlockTables._num_blocks_dirty
# ---------------------------------------------------------------------------


def test_block_tables_num_blocks_dirty_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """apply_staged_writes skips num_blocks.copy_to_uva() when clean and flushes once when dirty."""
    stubs = _pkg_chain(
        [
            "vllm.triton_utils",
            "vllm.utils.math_utils",
            "vllm.v1.attention.backends.utils",
            "vllm.v1.worker.gpu.buffer_utils",
        ]
    )

    class _TritonStub:
        @staticmethod
        def jit(fn=None, **_kwargs):
            if fn is not None:
                return fn
            return lambda f: f

    class _TlStub:
        constexpr = Any

    stubs["vllm.triton_utils"].triton = _TritonStub  # type: ignore[attr-defined]
    stubs["vllm.triton_utils"].tl = _TlStub  # type: ignore[attr-defined]
    stubs["vllm.utils.math_utils"].round_up = lambda x, y: ((x + y - 1) // y) * y  # type: ignore[attr-defined]
    stubs["vllm.v1.attention.backends.utils"].PAD_SLOT_ID = -1  # type: ignore[attr-defined]

    class _FakeStagedWriteTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device):
            self.gpu = torch.zeros(shape, dtype=dtype, device=device)
            self.writes: list[tuple[int, int, list[int]]] = []
            self.apply_calls = 0

        def stage_write(self, row: int, start: int, vals: Iterable[int]) -> None:
            self.writes.append((row, start, list(vals)))

        def apply_write(self) -> None:
            self.apply_calls += 1
            for row, start, vals in self.writes:
                if vals:
                    self.gpu[row, start : start + len(vals)] = torch.tensor(
                        vals, dtype=self.gpu.dtype, device=self.gpu.device
                    )
            self.writes.clear()

    class _FakeUvaBackedTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype):
            self.cpu = torch.zeros(shape, dtype=dtype)
            self.gpu = torch.zeros(shape, dtype=dtype)
            self.np = self.cpu.numpy()
            self.copy_calls = 0

        def copy_to_uva(self) -> None:
            self.copy_calls += 1
            self.gpu.copy_(self.cpu)

    class _FakeFusedStagedWriter:
        def __init__(self, device: torch.device, max_num_writes: int):
            self.device = device
            self.max_num_writes = max_num_writes
            self.apply_calls = 0

        def apply(self, tables: list[_FakeStagedWriteTensor], _ptrs: Any, _strides: Any) -> None:
            self.apply_calls += 1
            for t in tables:
                t.apply_write()

    buf_mod = stubs["vllm.v1.worker.gpu.buffer_utils"]
    buf_mod.FusedStagedWriter = _FakeFusedStagedWriter  # type: ignore[attr-defined]
    buf_mod.StagedWriteTensor = _FakeStagedWriteTensor  # type: ignore[attr-defined]
    buf_mod.UvaBackedTensor = _FakeUvaBackedTensor  # type: ignore[attr-defined]
    buf_mod._load_ptr = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    _install_pkg_stubs(monkeypatch, stubs)
    bt_mod = _load_file_module(
        "_test_foldin_block_table",
        "engine/vllm/v1/worker/gpu/block_table.py",
    )
    monkeypatch.setitem(sys.modules, "_test_foldin_block_table", bt_mod)
    BlockTables = bt_mod.BlockTables

    # Single KV cache group
    bt = BlockTables(
        block_sizes=[16],
        max_num_reqs=4,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[8],
        device=torch.device("cpu"),
    )
    assert bt._num_blocks_dirty is False
    bt.apply_staged_writes()
    assert bt.num_blocks.copy_calls == 0

    bt.append_block_ids(req_index=0, new_block_ids=([1, 2],), overwrite=True)
    assert bt._num_blocks_dirty is True
    bt.apply_staged_writes()
    assert bt.num_blocks.copy_calls == 1
    assert bt._num_blocks_dirty is False
    assert bt.num_blocks.gpu[0, 0].item() == 2

    # Repeated clean flush must skip UVA copy
    bt.apply_staged_writes()
    assert bt.num_blocks.copy_calls == 1

    # Incremental append re-dirties and flushes once
    bt.append_block_ids(req_index=0, new_block_ids=([3, 4, 5],), overwrite=False)
    assert bt._num_blocks_dirty is True
    bt.apply_staged_writes()
    assert bt.num_blocks.copy_calls == 2
    assert bt._num_blocks_dirty is False
    assert bt.num_blocks.gpu[0, 0].item() == 5

    # Multi-group path also gates num_blocks flush cleanly
    bt2 = BlockTables(
        block_sizes=[16, 64],
        max_num_reqs=2,
        max_num_batched_tokens=32,
        max_num_blocks_per_group=[4, 4],
        device=torch.device("cpu"),
    )
    bt2.apply_staged_writes()
    assert bt2.num_blocks.copy_calls == 0
    bt2.append_block_ids(req_index=1, new_block_ids=([7], [9, 10]), overwrite=True)
    bt2.apply_staged_writes()
    assert bt2.num_blocks.copy_calls == 1
    assert bt2.num_blocks.gpu[:, 1].tolist() == [1, 2]
    bt2.apply_staged_writes()
    assert bt2.num_blocks.copy_calls == 1


# ---------------------------------------------------------------------------
# Helpers for isolated KV-offload loading (38995247 & f66f0dee)
# ---------------------------------------------------------------------------


def _load_kv_offload_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, types.ModuleType]:
    """Load real vendored kv_offload CPU & tiering modules with zero external deps."""
    stubs = _pkg_chain(
        [
            "vllm.logger",
            "vllm.utils.math_utils",
            "vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics",
            "vllm.v1.metrics.cache_hit_source",
            "vllm.v1.kv_hints",
            "vllm.v1.kv_offload.config",
            "vllm.v1.kv_offload.base",
            "vllm.v1.kv_offload.cpu.common",
            "vllm.v1.kv_offload.cpu.hints",
            "vllm.v1.kv_offload.cpu.retention",
            "vllm.v1.kv_offload.cpu.shared_offload_region",
            "vllm.v1.kv_offload.cpu.policies.eviction_index",
            "vllm.v1.kv_offload.cpu.policies.base",
            "vllm.v1.kv_offload.cpu.policies.lru",
            "vllm.v1.kv_offload.cpu.policies.arc",
            "vllm.v1.kv_offload.cpu.policies.factory",
            "vllm.v1.kv_offload.cpu.manager",
            "vllm.v1.kv_offload.tiering.backpressure",
            "vllm.v1.kv_offload.tiering.base",
            "vllm.v1.kv_offload.tiering.metrics",
            "vllm.v1.kv_offload.tiering.manager",
        ]
    )

    stubs["vllm.logger"].init_logger = logging.getLogger  # type: ignore[attr-defined]
    stubs["vllm.utils.math_utils"].cdiv = lambda a, b: (a + b - 1) // b  # type: ignore[attr-defined]

    class _StatsStub:
        def observe_histogram(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def increase_counter(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    stubs[
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics"
    ].OffloadingConnectorStats = _StatsStub  # type: ignore[attr-defined]

    class _KvHintsEnvelope:
        pass

    stubs["vllm.v1.kv_hints"].KvHintsEnvelope = _KvHintsEnvelope  # type: ignore[attr-defined]

    class _SharedOffloadRegionStub:
        pass

    stubs[
        "vllm.v1.kv_offload.cpu.shared_offload_region"
    ].SharedOffloadRegion = _SharedOffloadRegionStub  # type: ignore[attr-defined]

    _install_pkg_stubs(monkeypatch, stubs)

    # Load real vendored modules in dependency order
    loaded: dict[str, types.ModuleType] = {}
    ordered = [
        (
            "vllm.v1.metrics.cache_hit_source",
            "engine/vllm/v1/metrics/cache_hit_source.py",
        ),
        (
            "vllm.v1.kv_offload.config",
            "engine/vllm/v1/kv_offload/config.py",
        ),
        ("vllm.v1.kv_offload.base", "engine/vllm/v1/kv_offload/base.py"),
        ("vllm.v1.kv_offload.cpu.common", "engine/vllm/v1/kv_offload/cpu/common.py"),
        ("vllm.v1.kv_offload.cpu.hints", "engine/vllm/v1/kv_offload/cpu/hints.py"),
        (
            "vllm.v1.kv_offload.cpu.policies.eviction_index",
            "engine/vllm/v1/kv_offload/cpu/policies/eviction_index.py",
        ),
        (
            "vllm.v1.kv_offload.cpu.policies.base",
            "engine/vllm/v1/kv_offload/cpu/policies/base.py",
        ),
        (
            "vllm.v1.kv_offload.cpu.policies.lru",
            "engine/vllm/v1/kv_offload/cpu/policies/lru.py",
        ),
        (
            "vllm.v1.kv_offload.cpu.policies.arc",
            "engine/vllm/v1/kv_offload/cpu/policies/arc.py",
        ),
        (
            "vllm.v1.kv_offload.cpu.policies.factory",
            "engine/vllm/v1/kv_offload/cpu/policies/factory.py",
        ),
        (
            "vllm.v1.kv_offload.cpu.retention",
            "engine/vllm/v1/kv_offload/cpu/retention.py",
        ),
        ("vllm.v1.kv_offload.cpu.manager", "engine/vllm/v1/kv_offload/cpu/manager.py"),
        (
            "vllm.v1.kv_offload.tiering.backpressure",
            "engine/vllm/v1/kv_offload/tiering/backpressure.py",
        ),
        (
            "vllm.v1.kv_offload.tiering.base",
            "engine/vllm/v1/kv_offload/tiering/base.py",
        ),
    ]
    for mod_name, rel_path in ordered:
        mod = _load_file_module(mod_name, rel_path)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        loaded[mod_name] = mod

    # Stub TieringMetricsTracker (not under test; avoids prometheus/metrics import chain)
    class _TieringMetricsStub:
        primary_tier_label = ("cpu", "local")

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def tier_label(self, idx: int) -> tuple[str, str]:
            return (f"sec{idx}", "local")

        def __getattr__(self, _name: str) -> Any:
            return lambda *_args, **_kwargs: None

    stubs["vllm.v1.kv_offload.tiering.metrics"].TieringMetricsTracker = (  # type: ignore[attr-defined]
        _TieringMetricsStub
    )
    tier_mgr = _load_file_module(
        "vllm.v1.kv_offload.tiering.manager",
        "engine/vllm/v1/kv_offload/tiering/manager.py",
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_offload.tiering.manager", tier_mgr)
    loaded["vllm.v1.kv_offload.tiering.manager"] = tier_mgr
    return loaded


# ---------------------------------------------------------------------------
# 2. 38995247 (#77150): LRU batched mark_evictable & reused prefix refresh
# ---------------------------------------------------------------------------


def test_lru_policy_batched_mark_evictable_and_prefix_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LRU batched mark_evictable & on_request_access maintain tail-first O(1) order and refresh prefixes."""
    mods = _load_kv_offload_modules(monkeypatch)
    base = mods["vllm.v1.kv_offload.base"]
    pbase = mods["vllm.v1.kv_offload.cpu.policies.base"]
    lru_mod = mods["vllm.v1.kv_offload.cpu.policies.lru"]
    arc_mod = mods["vllm.v1.kv_offload.cpu.policies.arc"]
    mgr_mod = mods["vllm.v1.kv_offload.cpu.manager"]

    make_offload_key = base.make_offload_key
    StoreTrigger = base.StoreTrigger
    ChunkStatus = pbase.ChunkStatus
    LRUCachePolicy = lru_mod.LRUCachePolicy
    ARCCachePolicy = arc_mod.ARCCachePolicy
    CPUOffloadingManager = mgr_mod.CPUOffloadingManager

    def _ctx(req_id: str, positions: dict[Any, int]) -> Any:
        return base.ReqContext(req_id=req_id, _offload_key_positions=positions)

    # 2a. Group-major keys: batched mark_evictable appends all keys into O(1) index.tail
    keys = [
        make_offload_key(i.to_bytes(8, "big"), group)
        for group in (1, 0)
        for i in range(4)
    ]
    positions = {k: (i % 4 + 1) * 16 for i, k in enumerate(keys)}
    ctx = _ctx("writer", positions)

    policy = LRUCachePolicy(16)
    index = policy._indexes[False]
    for i, key in enumerate(keys):
        chunk = ChunkStatus(i)
        policy.insert(key, chunk, ctx)
        chunk.ref_cnt = 0

    policy.mark_evictable(keys)
    assert len(index.tail) == len(keys)
    assert not index.sorted_ranks

    # Evicting 2 chunks takes the furthest tail position (64) before earlier positions
    evicted = policy.evict(2, set())
    assert evicted is not None
    assert [positions[k] for k, _ in evicted] == [64, 64]

    # 2b. on_request_access refreshes reused prefix into O(1) tail in increasing rank order
    policy2 = LRUCachePolicy(16)
    index2 = policy2._indexes[False]
    for i, key in enumerate(keys):
        c = ChunkStatus(i)
        c.ref_cnt = 0
        policy2.insert(key, c, ctx)
    policy2.on_request_finished([keys], set(), set(), ctx)
    policy2.on_request_access(keys, _ctx("reader", positions))
    assert len(index2.tail) == len(keys)
    assert not index2.sorted_ranks

    # 2c. ARCCachePolicy accepts batched mark_evictable
    arc = ARCCachePolicy(8)
    arc_keys = [make_offload_key(i.to_bytes(8, "big"), 0) for i in range(3)]
    arc_ctx = _ctx("arc-w", {k: (i + 1) * 16 for i, k in enumerate(arc_keys)})
    for i, k in enumerate(arc_keys):
        c = ChunkStatus(i)
        arc.insert(k, c, arc_ctx)
        c.ref_cnt = 0
    arc.mark_evictable(arc_keys)
    assert len(arc._evictable) == 3

    # 2d. CPUOffloadingManager end-to-end: reused prefix stays warm & tail-first in index.tail
    manager = CPUOffloadingManager(num_chunks=6, cache_policy="lru")
    p_a = [make_offload_key(f"a{i}".encode().ljust(8, b"\x00"), 0) for i in range(3)]
    p_b = [make_offload_key(f"b{i}".encode().ljust(8, b"\x00"), 0) for i in range(3)]
    pos_a = {k: (i + 1) * 16 for i, k in enumerate(p_a)}
    pos_b = {k: (i + 1) * 16 for i, k in enumerate(p_b)}

    ctx_a = _ctx("req-a", pos_a)
    out_a = manager.prepare_store(p_a, ctx_a, trigger=StoreTrigger.ON_COMPUTE)
    assert out_a is not None
    manager.complete_store(out_a.keys_to_store, ctx_a, trigger=StoreTrigger.ON_COMPUTE)
    assert isinstance(manager._policy, LRUCachePolicy)
    assert list(manager._policy._indexes[False].tail) == list(reversed(p_a))
    assert not manager._policy._indexes[False].sorted_ranks
    manager.on_request_finished(ctx_a)

    ctx_b = _ctx("req-b", pos_b)
    out_b = manager.prepare_store(p_b, ctx_b, trigger=StoreTrigger.ON_COMPUTE)
    assert out_b is not None
    manager.complete_store(out_b.keys_to_store, ctx_b, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(ctx_b)

    # Reuse prefix A via prepare_load + complete_load -> refreshes A ahead of B in eviction order
    ctx_reuse = _ctx("req-reuse-a", pos_a)
    manager.prepare_load(p_a, ctx_reuse)
    manager.complete_load(p_a, ctx_reuse)
    assert not manager._policy._indexes[False].sorted_ranks
    assert list(manager._policy._indexes[False].tail)[-len(p_a) :] == list(reversed(p_a))

    # Storing 2 new chunks must evict from B's tail first, keeping all of reused prefix A
    p_c = [make_offload_key(f"c{i}".encode().ljust(8, b"\x00"), 0) for i in range(2)]
    ctx_c = _ctx("req-c", {k: (i + 1) * 16 for i, k in enumerate(p_c)})
    out_c = manager.prepare_store(p_c, ctx_c, trigger=StoreTrigger.ON_COMPUTE)
    assert out_c is not None
    assert out_c.evicted_keys == [p_b[2], p_b[1]]
    assert all(manager.lookup(k, ctx_reuse) is base.LookupResult.HIT for k in p_a)


# ---------------------------------------------------------------------------
# 3. f66f0dee (#77508): TieringOffloadingManager.commit_hits capacity check
# ---------------------------------------------------------------------------


def test_tiering_commit_hits_short_circuits_above_primary_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """commit_hits returns None and releases plan without probing secondary tiers when len(wanted) > primary capacity."""
    mods = _load_kv_offload_modules(monkeypatch)
    base = mods["vllm.v1.kv_offload.base"]
    tbase = mods["vllm.v1.kv_offload.tiering.base"]
    tmgr = mods["vllm.v1.kv_offload.tiering.manager"]

    LookupResult = base.LookupResult
    make_offload_key = base.make_offload_key

    class _SpySecondaryTier(tbase.SecondaryTierManager):
        medium = base.Medium.STORAGE

        def __init__(self, present_keys: set[Any]) -> None:
            self.present_keys = present_keys
            self.lookup_calls: list[Any] = []
            self.access_mode = mods["vllm.v1.kv_offload.config"].OffloadAccessMode.READWRITE
            self.locality = base.Locality.LOCAL
            self.tier_type = "spy_tier"

        def lookup(self, key: Any, req_context: Any) -> Any:
            self.lookup_calls.append(key)
            return LookupResult.HIT if key in self.present_keys else LookupResult.MISS

        def submit_store(self, job_metadata: Any) -> None:
            pass

        def submit_load(self, job_metadata: Any) -> None:
            pass

        def get_finished_jobs(self) -> Iterable[Any]:
            return ()

        def drain_jobs(self) -> None:
            pass

        def shutdown(self) -> None:
            pass

    keys = [make_offload_key(i.to_bytes(8, "big"), 0) for i in range(6)]
    primary = tmgr.CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=None)
    secondary = _SpySecondaryTier(present_keys=set(keys))
    manager = tmgr.TieringOffloadingManager(
        lock=threading.Lock(),
        primary_tier=primary,
        secondary_tiers=[secondary],
    )
    ctx = base.ReqContext(req_id="req-oversized")
    manager.on_new_request(ctx)

    # Seed a prior valid plan on the same request to verify _release_plan runs on short-circuit.
    committed = manager.commit_hits(keys[:2], ctx)
    assert committed is not None
    assert len(committed) == 2
    assert len(secondary.lookup_calls) == 2
    assert "req-oversized" in manager._req_state
    assert manager._req_state["req-oversized"].plan_sources

    secondary.lookup_calls.clear()

    # 5 distinct keys > primary capacity (4) -> must short-circuit with ZERO secondary lookups
    res = manager.commit_hits(keys[:5], ctx)
    assert res is None
    assert secondary.lookup_calls == []
    assert not manager._req_state["req-oversized"].plan_sources

    # Duplicates collapse to 4 distinct keys (== primary capacity) -> must NOT short-circuit
    fitting_with_dup = keys[:4] + [keys[0]]
    res_fit = manager.commit_hits(fitting_with_dup, ctx)
    assert res_fit is not None
    assert len(res_fit) == 4
    assert len(secondary.lookup_calls) == 4

    # Empty keys releases plan with zero lookups
    secondary.lookup_calls.clear()
    assert manager.commit_hits([], ctx) is None
    assert secondary.lookup_calls == []
    assert not manager._req_state["req-oversized"].plan_sources


# ---------------------------------------------------------------------------
# 4. 1962218a (#65820): Dynamic per-tensor FP8 _padding_masked_scale
# ---------------------------------------------------------------------------


def test_quant_fp8_padding_masked_scale_ignores_padding_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extreme/inf values in CUDA-graph padding rows must not inflate per-tensor FP8 scales."""
    stubs = _pkg_chain(
        [
            "vllm._custom_ops",
            "vllm._aiter_ops",
            "vllm.forward_context",
            "vllm.model_executor.custom_op",
            "vllm.model_executor.layers.quantization.utils.fp8_utils",
            "vllm.model_executor.layers.quantization.utils.quant_utils",
            "vllm.platforms",
            "vllm.utils.deep_gemm",
        ]
    )

    fp8_dtype = torch.float8_e4m3fn
    fp8_max = float(torch.finfo(fp8_dtype).max)
    fp8_min = -fp8_max

    class _PlatformStub:
        @staticmethod
        def fp8_dtype() -> torch.dtype:
            return fp8_dtype

        @staticmethod
        def is_cuda() -> bool:
            return False

    stubs["vllm.platforms"].current_platform = _PlatformStub()  # type: ignore[attr-defined]

    class _AiterStub:
        @staticmethod
        def is_linear_fp8_enabled() -> bool:
            return False

    stubs["vllm._aiter_ops"].rocm_aiter_ops = _AiterStub()  # type: ignore[attr-defined]

    class _DeepGemmFmt:
        UE8M0 = "ue8m0"

        @staticmethod
        def from_oracle() -> str:
            return "fp32"

    dg_mod = stubs["vllm.utils.deep_gemm"]
    dg_mod.DeepGemmQuantScaleFMT = _DeepGemmFmt  # type: ignore[attr-defined]
    dg_mod.is_deep_gemm_e8m0_used = lambda: False  # type: ignore[attr-defined]
    dg_mod.is_deep_gemm_supported = lambda: False  # type: ignore[attr-defined]

    @dataclass(frozen=True)
    class _GroupShape:
        row: int
        col: int

        def is_per_tensor(self) -> bool:
            return self.row == -1 and self.col == -1

        def is_per_token(self) -> bool:
            return self.row == 1 and self.col == -1

        def is_per_group(self) -> bool:
            return self.row > 0 and self.col > 0

    _GroupShape.PER_TENSOR = _GroupShape(-1, -1)  # type: ignore[attr-defined]
    _GroupShape.PER_TOKEN = _GroupShape(1, -1)  # type: ignore[attr-defined]

    qu_mod = stubs["vllm.model_executor.layers.quantization.utils.quant_utils"]
    qu_mod.GroupShape = _GroupShape  # type: ignore[attr-defined]
    qu_mod.get_fp8_min_max = lambda: (fp8_min, fp8_max)  # type: ignore[attr-defined]
    qu_mod.prep_scale_for_group_broadcast = lambda s, _x, _gs: s  # type: ignore[attr-defined]
    qu_mod.group_broadcast = lambda s, _shape: s  # type: ignore[attr-defined]

    class _CustomOpStub:
        def __init__(self, compile_native: bool = True):
            self.compile_native = compile_native

        @classmethod
        def register(cls, _name: str):
            return lambda sub: sub

    stubs["vllm.model_executor.custom_op"].CustomOp = _CustomOpStub  # type: ignore[attr-defined]

    cuda_calls: list[dict[str, Any]] = []

    def _fake_scaled_fp8_quant(x: torch.Tensor, scale: torch.Tensor | None, **kwargs: Any):
        cuda_calls.append({"x": x, "scale": scale, **kwargs})
        return x, scale

    stubs["vllm._custom_ops"].scaled_fp8_quant = _fake_scaled_fp8_quant  # type: ignore[attr-defined]

    fc_state: dict[str, Any] = {"available": False, "is_padding": None}

    class _FCStub:
        @property
        def is_padding(self) -> torch.Tensor | None:
            return fc_state["is_padding"]

    @contextmanager
    def _with_fc(is_padding: torch.Tensor | None):
        prev_avail, prev_pad = fc_state["available"], fc_state["is_padding"]
        fc_state["available"] = True
        fc_state["is_padding"] = is_padding
        try:
            yield
        finally:
            fc_state["available"] = prev_avail
            fc_state["is_padding"] = prev_pad

    fc_mod = stubs["vllm.forward_context"]
    fc_mod.is_forward_context_available = lambda: fc_state["available"]  # type: ignore[attr-defined]
    fc_mod.get_forward_context = lambda: _FCStub()  # type: ignore[attr-defined]

    _install_pkg_stubs(monkeypatch, stubs)
    qfp8_mod = _load_file_module(
        "_test_foldin_input_quant_fp8",
        "engine/vllm/model_executor/layers/quantization/input_quant_fp8.py",
    )
    monkeypatch.setitem(sys.modules, "_test_foldin_input_quant_fp8", qfp8_mod)
    QuantFP8 = qfp8_mod.QuantFP8

    quant_tensor = QuantFP8(static=False, group_shape=_GroupShape.PER_TENSOR)
    quant_token = QuantFP8(static=False, group_shape=_GroupShape.PER_TOKEN)

    x = torch.ones((8, 64), dtype=torch.float32) * 2.0
    x[0] = 1e4
    x[1] = -1e9
    x[2] = float("inf")
    is_padding = torch.tensor([True, True, True, False, False, False, False, False])

    # Without forward context -> returns None
    assert quant_tensor._padding_masked_scale(x) is None

    expected_scale = 2.0 / fp8_max
    with _with_fc(is_padding):
        # 1. Direct helper ignores extreme/inf padding rows
        masked_scale = quant_tensor._padding_masked_scale(x)
        assert masked_scale is not None
        assert masked_scale.shape == (1,)
        assert masked_scale.item() == pytest.approx(expected_scale, rel=1e-6)

        # 2. forward_native uses masked scale and accurately quantizes real rows
        q_out, scale = quant_tensor.forward_native(x)
        assert scale.item() == pytest.approx(expected_scale, rel=1e-6)
        dequant_real = q_out[3:].float() * scale
        assert torch.allclose(dequant_real, torch.full_like(dequant_real, 2.0), atol=1e-2)

        # 3. forward_cuda forwards masked scale into ops.scaled_fp8_quant
        _, cuda_scale = quant_tensor.forward_cuda(x)
        assert cuda_scale is not None
        assert cuda_scale.item() == pytest.approx(expected_scale, rel=1e-6)
        assert len(cuda_calls) == 1
        assert cuda_calls[0]["scale"] is cuda_scale

        # 4. Row count mismatch does NOT apply mask
        assert quant_tensor._padding_masked_scale(x[3:6]) is None
        _, unmasked_scale = quant_tensor.forward_native(x[3:6])
        assert unmasked_scale.item() == pytest.approx(expected_scale, rel=1e-6)

        # 5. Per-token quantization ignores per-tensor padding helper
        assert quant_token._padding_masked_scale(x) is None

    # 6. is_padding=None returns None
    with _with_fc(None):
        assert quant_tensor._padding_masked_scale(x) is None


# ---------------------------------------------------------------------------
# 5. fc9a0e6d (#74588), 9cd47f57 (#70439), 1962218a (#65820) source/AST guards
# ---------------------------------------------------------------------------


def _func_source(path: Path, func_name: str) -> str:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    lines = text.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            assert node.end_lineno is not None
            return "\n".join(lines[node.lineno - 1 : node.end_lineno])
    raise AssertionError(f"Function {func_name} not found in {path}")


def test_rejection_sampler_nan_guards_and_mtp_barriers_in_source() -> None:
    """Verify fc9a0e6d NaN guards, 9cd47f57 debug_barrier(), and 1962218a is_padding wiring."""
    rsu_path = ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
    rsu_text = rsu_path.read_text(encoding="utf-8")
    ast.parse(rsu_text, filename=str(rsu_path))

    # fc9a0e6d (#74588) — all 5 NaN guards
    max_sumexp = _func_source(rsu_path, "_compute_max_and_sumexp")
    assert "has_nan = tl.sum((logits != logits).to(tl.int32), axis=0) > 0" in max_sumexp
    assert 'float("nan")' in max_sumexp

    cum_log_p = _func_source(rsu_path, "_compute_cumulative_log_p_kernel")
    assert "log_ratio = log_p + (target_logprob - draft_logprob)" in cum_log_p
    assert "log_ratio == log_ratio" in cum_log_p
    assert 'float("-inf")' in cum_log_p

    res_mass = _func_source(rsu_path, "_compute_local_residual_mass_kernel")
    assert "draft_log_probs == draft_log_probs" in res_mass

    rej_kern = _func_source(rsu_path, "_rejection_kernel")
    assert "residual_mass != residual_mass" in rej_kern
    assert "prefix_joint_ratio != prefix_joint_ratio" in rej_kern

    resample_kern = _func_source(rsu_path, "_resample_kernel")
    assert "if draft_lse != draft_lse:" in resample_kern
    assert "residual_logits = target_logits" in resample_kern

    # Preserve NEUROMANCE dflash2 customizations
    assert "def _dflash2_compact_target_row(" in rsu_text
    assert "isinstance(draft_logits_cache, torch.Tensor)" in rsu_text

    # 9cd47f57 (#70439) — tl.debug_barrier() between load and in-place store
    mtp_path = ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py"
    ast.parse(mtp_path.read_text(encoding="utf-8"), filename=str(mtp_path))
    for fn_name in ("_shift_input_ids_kernel", "_shift_input_embeds_kernel"):
        fn_src = _func_source(mtp_path, fn_name)
        load_idx = fn_src.index("tl.load(")
        # Find the loop's tl.load -> tl.debug_barrier -> tl.store ordering
        loop_part = fn_src[fn_src.index("for i in range(") :]
        loop_load = loop_part.index("tl.load(")
        loop_barrier = loop_part.index("tl.debug_barrier()")
        loop_store = loop_part.index("tl.store(")
        assert load_idx >= 0
        assert loop_load < loop_barrier < loop_store

    # 1962218a (#65820) — model_runner & standalone_model_runner always populate is_padding
    for rel in (
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/worker/cpu/standalone_model_runner.py",
    ):
        p = ENGINE_ROOT / rel
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p))
        assert "VLLM_MOE_SKIP_PADDING" not in src


# ---------------------------------------------------------------------------
# 6. neuromance-kv flash_ring cross-DP touch() epoch sync
# ---------------------------------------------------------------------------


def test_flash_ring_touch_syncs_stale_epoch_before_refreshing_clock_bit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cross-DP reader with stale _local_epoch must sync epoch in touch() and refresh ref_bit."""
    stubs = _pkg_chain(["vllm.v1.kv_offload.base", "vllm.v1.kv_offload.tiering.base"])

    @dataclass
    class _ReqContext:
        req_id: str = "req0"

    @dataclass
    class _JobMeta:
        job_id: int
        keys: list[bytes]
        block_ids: Any
        is_promotion: bool
        req_context: _ReqContext | None = None

    @dataclass
    class _JobResult:
        job_id: int
        success: bool

    class _SecondaryBase:
        def __init__(self, spec: Any = None, view: Any = None, tier_type: str = "", **_kw: Any):
            self.offloading_spec = spec
            self.primary_kv_view = view
            self.tier_type = tier_type

    stubs["vllm.v1.kv_offload.base"].OffloadKey = bytes  # type: ignore[attr-defined]
    stubs["vllm.v1.kv_offload.base"].ReqContext = _ReqContext  # type: ignore[attr-defined]
    stubs["vllm.v1.kv_offload.base"].RequestOffloadingContext = object  # type: ignore[attr-defined]
    stubs["vllm.v1.kv_offload.tiering.base"].JobId = int  # type: ignore[attr-defined]
    stubs["vllm.v1.kv_offload.tiering.base"].JobMetadata = _JobMeta  # type: ignore[attr-defined]
    stubs["vllm.v1.kv_offload.tiering.base"].JobResult = _JobResult  # type: ignore[attr-defined]
    stubs["vllm.v1.kv_offload.tiering.base"].SecondaryTierManager = _SecondaryBase  # type: ignore[attr-defined]

    _install_pkg_stubs(monkeypatch, stubs)
    fr_mod = _load_file_module(
        "_test_foldin_flash_ring",
        "packages/neuromance-kv/neuromance_kv/flash_ring.py",
    )
    monkeypatch.setitem(sys.modules, "_test_foldin_flash_ring", fr_mod)

    ring_dir = str(tmp_path / "shared_ring")
    block_bytes = 4096
    max_bytes = 4 * block_bytes
    buf_a = np.ones((2, block_bytes), dtype=np.uint8)
    buf_b = np.zeros((2, block_bytes), dtype=np.uint8)
    key0 = b"k0".ljust(32, b"\x00") + struct.pack("<I", 0)

    tier_a = fr_mod.NeuromanceFlashRingTier(
        offloading_spec=None,
        primary_kv_view=memoryview(buf_a),
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=1,
        n_write_threads=1,
        direct_io=False,
        shared_index=True,
        group_idx=0,
        layout_hash="a" * 64,
        log_interval_s=0.0,
    )
    tier_b = fr_mod.NeuromanceFlashRingTier(
        offloading_spec=None,
        primary_kv_view=memoryview(buf_b),
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=1,
        n_write_threads=1,
        direct_io=False,
        shared_index=True,
        group_idx=0,
        layout_hash="a" * 64,
        log_interval_s=0.0,
    )
    try:
        ctx = _ReqContext("dp0")
        tier_a.submit_store(_JobMeta(1, [key0], np.array([0], dtype=np.int64), False, ctx))
        deadline = time.monotonic() + 10.0
        while not list(tier_a.get_finished_jobs()):
            assert time.monotonic() < deadline
            time.sleep(0.001)

        # Simulate clock hand clearing ref_bit -> 0 on the slot written by DP0
        with tier_a._locked(exclusive=True):
            slot_idx, gen = tier_a._ready_map[fr_mod._key_digest(key0)]
            d, st, _ref, _p, pins, pid, cur_gen, ts, _r = tier_a._read_slot_locked(slot_idx)
            assert cur_gen == gen
            tier_a._write_slot_locked(slot_idx, d, st, 0, pins, pid, cur_gen, ts)

        # tier_b has NOT called lookup() yet so its _local_epoch is stale
        assert tier_b._local_epoch != tier_b._read_epoch()
        tier_b.touch([key0], _ReqContext("dp1"))

        with tier_b._locked(exclusive=False):
            _, _, ref_after, *_ = tier_b._read_slot_locked(slot_idx)
        assert ref_after == 1
    finally:
        tier_b.shutdown()
        tier_a.shutdown()
