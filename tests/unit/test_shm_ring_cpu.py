"""CPU unit tests for honeycomb_kv.flash_ring.HoneycombShmRingTier & cross-process DP sharing."""

from __future__ import annotations

import multiprocessing as mp
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from test_flash_ring_cpu import _ensure_vllm_kv_offload_stub, _make_aligned_view, _wait_jobs


def _dp0_writer_proc(
    ring_dir: str,
    max_bytes: int,
    block_bytes: int,
    layout_hash: str,
    seed: int,
    ready_evt: Any,
    done_evt: Any,
) -> None:
    _ensure_vllm_kv_offload_stub()
    from honeycomb_kv.flash_ring import HoneycombShmRingTier
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key
    from vllm.v1.kv_offload.tiering.base import JobMetadata

    buf, kv_view = _make_aligned_view(4, block_bytes)
    rng = np.random.default_rng(seed)
    for i in range(4):
        buf[i] = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)

    keys = [make_offload_key(f"dp0-blk-{i}".encode().ljust(32, b"\x00")[:32], 0) for i in range(4)]
    tier = HoneycombShmRingTier(
        offloading_spec=None,
        primary_kv_view=kv_view,
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=2,
        n_write_threads=2,
        group_idx=0,
        layout_hash=layout_hash,
        log_interval_s=0.0,
    )
    try:
        ctx = ReqContext(req_id="dp0-req")
        tier.submit_store(JobMetadata(1, keys, np.arange(4, dtype=np.int64), False, ctx))
        assert _wait_jobs(tier, {1})[1] is True
        ready_evt.set()
        done_evt.wait(timeout=15.0)
    finally:
        tier.shutdown()


def test_shm_ring_cross_process_dp0_to_dp1_and_readonly_index(tmp_path: Path) -> None:
    """DP0 writes blocks into honeycomb_shm_ring; live DP1 process hits & reads bit-exact."""
    _ensure_vllm_kv_offload_stub()
    from honeycomb_kv.flash_ring import HoneycombShmRingTier, ReadOnlyRingIndex
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key
    from vllm.v1.kv_offload.tiering.base import JobMetadata

    ring_dir = str(tmp_path / "shm_ring")
    block_bytes = 64 * 1024
    max_bytes = 6 * block_bytes
    layout_hash = "c" * 64
    seed = 777

    # Reproduce expected patterns deterministically in parent (DP1)
    rng = np.random.default_rng(seed)
    expected = [rng.integers(0, 256, size=block_bytes, dtype=np.uint8).tobytes() for _ in range(4)]
    keys = [make_offload_key(f"dp0-blk-{i}".encode().ljust(32, b"\x00")[:32], 0) for i in range(4)]

    mp_ctx = mp.get_context("spawn")
    ready_evt = mp_ctx.Event()
    done_evt = mp_ctx.Event()
    proc = mp_ctx.Process(
        target=_dp0_writer_proc,
        args=(ring_dir, max_bytes, block_bytes, layout_hash, seed, ready_evt, done_evt),
    )
    proc.start()
    try:
        assert ready_evt.wait(timeout=20.0), "DP0 writer process timed out"

        # DP1 attaches concurrently while DP0 is STILL ALIVE
        buf1, kv_view1 = _make_aligned_view(6, block_bytes)
        dp1 = HoneycombShmRingTier(
            offloading_spec=None,
            primary_kv_view=kv_view1,
            ring_dir=ring_dir,
            max_bytes=max_bytes,
            n_read_threads=2,
            n_write_threads=2,
            group_idx=0,
            layout_hash=layout_hash,
            log_interval_s=0.0,
        )
        try:
            st = dp1.get_stats()
            assert st["backend"] == "shm_mmap"
            assert st["direct_io"] is False
            assert st["ready_slots"] == 4

            ctx1 = ReqContext(req_id="dp1-req")
            assert all(dp1.lookup(k, ctx1) is True for k in keys)

            buf1[:4] = 0
            dp1.submit_load(JobMetadata(42, keys, np.arange(4, dtype=np.int64), True, ctx1))
            assert _wait_jobs(dp1, {42})[42] is True
            for i in range(4):
                assert buf1[i].tobytes() == expected[i]

            # ReadOnlyRingIndex (router zero-lock fast inspector) sees exact same 4 digests
            ro = ReadOnlyRingIndex(str(Path(ring_dir) / "ring_g0.idx"))
            try:
                assert ro.layout_hash_hex == layout_hash
                assert ro.num_slots == 6
                assert len(ro.ready_digests()) == 4
                assert all(ro.contains_key(k) for k in keys)
                assert not ro.contains_key(make_offload_key(b"missing".ljust(32, b"\x00"), 0))
            finally:
                ro.close()
        finally:
            dp1.shutdown()
    finally:
        done_evt.set()
        proc.join(timeout=15.0)
        assert proc.exitcode == 0


def test_shm_ring_layout_hash_mismatch_isolates_stale_ring(tmp_path: Path) -> None:
    """Opening an existing SHM ring with a different layout_hash resets cleanly (never corrupts KV)."""
    _ensure_vllm_kv_offload_stub()
    from honeycomb_kv.flash_ring import HoneycombShmRingTier
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key
    from vllm.v1.kv_offload.tiering.base import JobMetadata

    ring_dir = str(tmp_path / "shm_mismatch")
    block_bytes = 32 * 1024
    max_bytes = 4 * block_bytes
    k0 = make_offload_key(b"old-model-blk".ljust(32, b"\x00"), 0)

    buf1, kv1 = _make_aligned_view(2, block_bytes)
    buf1[0] = 0x5A
    t1 = HoneycombShmRingTier(
        offloading_spec=None,
        primary_kv_view=kv1,
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        group_idx=0,
        layout_hash="1" * 64,
        log_interval_s=0.0,
    )
    try:
        ctx = ReqContext("r1")
        t1.submit_store(JobMetadata(1, [k0], np.array([0], dtype=np.int64), False, ctx))
        assert _wait_jobs(t1, {1})[1] is True
        assert t1.lookup(k0, ctx) is True
    finally:
        t1.shutdown()

    # Re-open with a different model/quant layout_hash -> must reset cleanly and miss k0
    buf2, kv2 = _make_aligned_view(2, block_bytes)
    t2 = HoneycombShmRingTier(
        offloading_spec=None,
        primary_kv_view=kv2,
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        group_idx=0,
        layout_hash="2" * 64,
        log_interval_s=0.0,
    )
    try:
        assert t2.lookup(k0, ReqContext("r2")) is False
        assert t2.get_stats()["ready_slots"] == 0
    finally:
        t2.shutdown()
