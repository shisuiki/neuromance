"""NEUROMANCE 3-tier hybrid KV offloading (`NeuromanceTieredOffloadingSpec`) with atomic Host-UVA refine.

Extends vLLM / 1Cat-vLLM's ``TieringOffloadingSpec`` without modifying site-packages:
  1. Reserves deterministic tail space in the attention KV group's
     ``SharedOffloadRegion`` for Honeycomb's Host-UVA refinement slab (Q4S
     ``host_kv16``, Q27 ``_ts_host_slab``, Inkling ``pool[0]``).
  2. Aligns every group's per-worker ``cpu_page_size`` to 4096 bytes so
     ``SharedOffloadRegion`` rows satisfy zero-copy Linux ``O_DIRECT`` alignment
     for ``HoneycombFlashRingTier``.
  3. Proportionally partitions ``max_bytes`` across KV cache groups for
     ``honeycomb_flash_ring`` secondary tiers and injects a DP-invariant
     ``layout_hash`` so DP0 and DP1 share a single bounded NVMe Flash Ring.
  4. Wraps GPU<->CPU transfer handlers to move GPU KV blocks AND Host-UVA
     refinement slab slices atomically on the same CUDA transfer stream (plus
     TS-QJL2 ``hot_map`` invalidation on CPU->GPU load).
"""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import ExitStack
from typing import Any

import numpy as np
import torch
from typing_extensions import override

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

try:
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
except ImportError:
    UniformTypeKVCacheSpecs = None  # type: ignore[assignment,misc]

from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    OffloadingManager,
)

try:
    from vllm.v1.kv_offload.base import (
        BlockIDsLoadStoreSpec,
        CanonicalKVCacheRef,
        GPULoadStoreSpec,
    )
    from vllm.v1.kv_offload.cpu.gpu_worker import (
        CpuGpuOffloadingHandlers,
        SingleDirectionOffloadingHandler,
        Transfer,
        compute_sub_block_ptrs,
    )
    from vllm.v1.kv_offload.cpu.manager import GroupedCPUOffloadingManager
    from vllm.v1.kv_offload.cpu.spec import mamba_state_slots
    from vllm.v1.kv_offload.worker.worker import TransferSpec

    _LEGACY_HANDLERS_API = True
except ImportError:
    BlockIDsLoadStoreSpec = Any  # type: ignore[assignment,misc]
    CanonicalKVCacheRef = Any  # type: ignore[assignment,misc]
    GPULoadStoreSpec = Any  # type: ignore[assignment,misc]
    CpuGpuOffloadingHandlers = Any  # type: ignore[assignment,misc]
    SingleDirectionOffloadingHandler = object  # type: ignore[assignment,misc]
    Transfer = Any  # type: ignore[assignment,misc]
    compute_sub_block_ptrs = None  # type: ignore[assignment]
    GroupedCPUOffloadingManager = Any  # type: ignore[assignment,misc]
    mamba_state_slots = None  # type: ignore[assignment]
    TransferSpec = Any  # type: ignore[assignment,misc]
    _LEGACY_HANDLERS_API = False

from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from neuromance_kv.refine_hooks import (
    RefinePlan,
    ResolvedRefineGroup,
    discover_refine_plan,
    discover_refine_plan_v035,
    dispatch_refine_copies,
    resolve_refine_group,
)

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)


_HONEYCOMB_RING_TYPES = frozenset(
    {
        "neuromance_flash_ring",
        "neuromance_shm_ring",
        "honeycomb_flash_ring",
        "honeycomb_shm_ring",
    }
)


def _align_up(n: int, align: int) -> int:
    if align <= 1:
        return n
    return ((n + align - 1) // align) * align


def _compute_dp_invariant_layout_hash(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    partition_by_group: bool,
    block_size_factor: int,
    cpu_group_page_sizes: dict[int, int],
    cpu_page_size_per_worker: int,
    refine_plan: RefinePlan,
) -> str:
    """Compute a SHA-256 layout hash identical across DP replicas and restarts."""
    mc = vllm_config.model_config
    pc = vllm_config.parallel_config
    cc = vllm_config.cache_config
    ac = vllm_config.attention_config

    payload = {
        "schema": "honeycomb-kv-v1",
        "model": str(getattr(mc, "model", "")),
        "revision": str(getattr(mc, "revision", "")),
        "dtype": str(getattr(mc, "dtype", "")),
        "quantization": str(getattr(mc, "quantization", "")),
        "tp": int(getattr(pc, "tensor_parallel_size", 1)),
        "pp": int(getattr(pc, "pipeline_parallel_size", 1)),
        "dcp": int(getattr(pc, "decode_context_parallel_size", 1)),
        "cache_dtype": str(getattr(cc, "cache_dtype", "")),
        "block_size": int(getattr(cc, "block_size", 0) or 0),
        "mamba_block_size": getattr(cc, "mamba_block_size", None),
        "mamba_cache_mode": str(getattr(cc, "mamba_cache_mode", "")),
        "mamba_ssm_cache_dtype": str(getattr(cc, "mamba_ssm_cache_dtype", "")),
        "retention_interval": getattr(cc, "prefix_cache_retention_interval", None),
        "attention_backend": str(getattr(ac, "backend", "")),
        "partition_by_group": bool(partition_by_group),
        "block_size_factor": int(block_size_factor),
        "cpu_page_size_per_worker": int(cpu_page_size_per_worker),
        "cpu_group_page_sizes": {
            str(k): int(v) for k, v in sorted(cpu_group_page_sizes.items())
        },
        "groups": [
            {
                "gid": idx,
                "block_size": int(g.kv_cache_spec.block_size),
                "prefix_cacheable": bool(g.kv_cache_spec.prefix_cacheable),
                "layers": list(g.layer_names),
            }
            for idx, g in enumerate(kv_cache_config.kv_cache_groups)
        ],
        "tensors": [
            {
                "page_size": int(t.size // kv_cache_config.num_blocks)
                if kv_cache_config.num_blocks > 0
                else 0,
                "shared_by": list(t.shared_by),
            }
            for t in kv_cache_config.kv_cache_tensors
        ],
        "refine": refine_plan.signature,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class _RefineStreamMixin:
    """Shared Host-UVA refine group resolution, dedicated-stream dispatch, and shutdown."""

    _refine_plan: RefinePlan
    _refine_views_map: dict[int, list[Any]]
    _resolved_groups: dict[int, ResolvedRefineGroup]
    _refine_stream: torch.cuda.Stream | None

    def _init_refine_stream(
        self, refine_plan: RefinePlan, refine_views_map: dict[int, list[Any]]
    ) -> None:
        self._refine_plan = refine_plan
        self._refine_views_map = refine_views_map
        self._resolved_groups = {}
        # Dedicated stream so Host-RAM H2H refine copies overlap 100% with GPU PCIe DMA
        self._refine_stream = None

    def _refine_group_context(
        self, group_idx: int
    ) -> tuple[int, torch.Tensor | None, str]:
        raise NotImplementedError

    def _get_resolved(self, group_idx: int) -> ResolvedRefineGroup:
        res = self._resolved_groups.get(group_idx)
        if res is not None:
            return res
        num_gpu_blocks, sample_gpu, log_tag = self._refine_group_context(group_idx)
        res = resolve_refine_group(
            self._refine_plan,
            group_idx,
            num_gpu_blocks,
            gpu_group_sample_tensor=sample_gpu,
        )
        expected = len(self._refine_views_map[group_idx])
        assert len(res.slab_views) == expected, (
            f"{log_tag}: resolved slab count {len(res.slab_views)} != "
            f"CPU refine views {expected}"
        )
        self._resolved_groups[group_idx] = res
        return res

    def _dispatch_refine_stream(
        self,
        ref_src: np.ndarray,
        ref_dst: np.ndarray,
        ref_sizes: np.ndarray,
        *,
        compute_stream: torch.cuda.Stream,
        prev_end_event: Any,
        is_src_access_order_any: bool,
        join_stream: torch.cuda.Stream,
    ) -> None:
        if self._refine_stream is None:
            self._refine_stream = torch.cuda.Stream()
        rstream = self._refine_stream
        rstream.wait_stream(compute_stream)
        if prev_end_event is not None:
            rstream.wait_event(prev_end_event)
        with torch.cuda.stream(rstream):
            dispatch_refine_copies(
                ref_src,
                ref_dst,
                ref_sizes,
                rstream,
                is_src_access_order_any=is_src_access_order_any,
            )
        join_stream.wait_stream(rstream)

    @staticmethod
    def _invalidate_hot_maps(
        hot_map_invalidations: list[tuple[list[torch.Tensor], np.ndarray]],
    ) -> None:
        for hot_maps, dst_gpu_ids in hot_map_invalidations:
            if len(dst_gpu_ids) == 0:
                continue
            idx_t = torch.from_numpy(dst_gpu_ids).to(device=hot_maps[0].device)
            for hm in hot_maps:
                hm.index_fill_(0, idx_t, -1)

    def shutdown(self) -> None:
        self._resolved_groups.clear()
        self._refine_views_map.clear()
        super().shutdown()  # type: ignore[misc]
        self._refine_stream = None


class HoneycombOffloadingHandler(_RefineStreamMixin, SingleDirectionOffloadingHandler):
    """GPU<->CPU handler transferring GPU KV AND Host-UVA refinement slabs atomically."""

    def __init__(
        self,
        gpu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        block_size_factor: int,
        kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
        gpu_to_cpu: bool,
        refine_plan: RefinePlan,
        refine_cpu_layer_views: dict[int, list[torch.Tensor]],
        num_gpu_blocks: int,
        mmap_region: SharedOffloadRegion | None = None,
        group_mmap_regions: dict[int, SharedOffloadRegion] | None = None,
    ) -> None:
        super().__init__(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            block_size_factor=block_size_factor,
            kv_cache_groups_data_refs=kv_cache_groups_data_refs,
            gpu_to_cpu=gpu_to_cpu,
            mmap_region=mmap_region,
            group_mmap_regions=group_mmap_regions,
        )
        # group_idx -> list[int8 CPU tensor view (num_cpu_blocks, per_layer_cpu_bytes)]
        self._refine_cpu_layer_views = refine_cpu_layer_views
        self._num_gpu_blocks = int(num_gpu_blocks)
        self._init_refine_stream(refine_plan, refine_cpu_layer_views)

    def _refine_group_context(
        self, group_idx: int
    ) -> tuple[int, torch.Tensor | None, str]:
        sample_gpu: torch.Tensor | None = None
        refs = self.kv_cache_groups_data_refs[group_idx]
        if refs:
            t_idx = refs[0].tensor_idx
            sample_gpu = (
                self.src_tensors[t_idx] if self.gpu_to_cpu else self.dst_tensors[t_idx]
            )
        return self._num_gpu_blocks, sample_gpu, "honeycomb_kv"

    def _fill_ptr_pair(
        self,
        group_src: np.ndarray,
        group_dst: np.ndarray,
        src_skip: int,
        dst_skip: int,
        s_tensor: torch.Tensor,
        d_tensor: torch.Tensor,
        src_out: np.ndarray,
        dst_out: np.ndarray,
        sizes_out: np.ndarray,
        nbytes: int,
    ) -> None:
        compute_sub_block_ptrs(group_src, self.src_block_size_factor, src_out, s_tensor, skip_count=src_skip)
        compute_sub_block_ptrs(group_dst, self.dst_block_size_factor, dst_out, d_tensor, skip_count=dst_skip)
        sizes_out[:] = nbytes

    def _append_group_refine_ops(
        self,
        gid: int,
        group_src: np.ndarray,
        group_dst: np.ndarray,
        src_skip: int,
        dst_skip: int,
        group_size: int,
        ref_src: np.ndarray,
        ref_dst: np.ndarray,
        ref_sizes: np.ndarray,
        ref_op_idx: int,
        hot_map_invalidations: list[tuple[list[torch.Tensor], np.ndarray]],
    ) -> tuple[int, int]:
        resolved = self._get_resolved(gid)
        layer_bytes = resolved.per_layer_gpu_block_bytes
        added_bytes = 0
        for slab_view, cpu_view in zip(resolved.slab_views, self._refine_cpu_layer_views[gid]):
            end_idx = ref_op_idx + group_size
            s_t, d_t = (slab_view, cpu_view) if self.gpu_to_cpu else (cpu_view, slab_view)
            self._fill_ptr_pair(
                group_src, group_dst, src_skip, dst_skip, s_t, d_t,
                ref_src[ref_op_idx:end_idx], ref_dst[ref_op_idx:end_idx],
                ref_sizes[ref_op_idx:end_idx], layer_bytes,
            )
            added_bytes += group_size * layer_bytes
            ref_op_idx = end_idx
        if (not self.gpu_to_cpu) and resolved.hot_map_views:
            hot_map_invalidations.append(
                (resolved.hot_map_views, np.asarray(group_dst, dtype=np.int64))
            )
        return ref_op_idx, added_bytes

    def _collect_transfer_ops(
        self,
        src_blocks: np.ndarray,
        dst_blocks: np.ndarray,
        group_sizes: list[int],
        block_indices: list[int],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[list[torch.Tensor], np.ndarray]],
        int,
    ]:
        num_src_blocks, num_dst_blocks = len(src_blocks), len(dst_blocks)
        num_gpu_ops = sum(
            gs * len(refs) for gs, refs in zip(group_sizes, self.kv_cache_groups_data_refs) if gs
        )
        num_ref_ops = sum(
            gs * len(self._refine_cpu_layer_views[gid])
            for gid, gs in enumerate(group_sizes)
            if gs and gid in self._refine_cpu_layer_views
        )

        all_src = np.empty(num_gpu_ops, dtype=np.int64)
        all_dst = np.empty(num_gpu_ops, dtype=np.int64)
        all_sizes = np.empty(num_gpu_ops, dtype=np.int64)
        ref_src = np.empty(num_ref_ops, dtype=np.int64)
        ref_dst = np.empty(num_ref_ops, dtype=np.int64)
        ref_sizes = np.empty(num_ref_ops, dtype=np.int64)
        hot_map_invalidations: list[tuple[list[torch.Tensor], np.ndarray]] = []
        src_offset = dst_offset = gpu_op_idx = ref_op_idx = num_transfer_bytes = 0

        for gid, (group_size, block_idx, group_data_refs) in enumerate(
            zip(group_sizes, block_indices, self.kv_cache_groups_data_refs)
        ):
            if group_size == 0:
                continue
            src_skip = block_idx % self.src_block_size_factor
            dst_skip = block_idx % self.dst_block_size_factor
            src_end = src_offset + cdiv(group_size + src_skip, self.src_block_size_factor)
            dst_end = dst_offset + cdiv(group_size + dst_skip, self.dst_block_size_factor)
            assert src_end <= num_src_blocks and dst_end <= num_dst_blocks
            group_src, group_dst = src_blocks[src_offset:src_end], dst_blocks[dst_offset:dst_end]

            # 1. Standard GPU KV canonical tensors
            for data_ref in group_data_refs:
                end_idx = gpu_op_idx + group_size
                self._fill_ptr_pair(
                    group_src, group_dst, src_skip, dst_skip,
                    self.src_tensors[data_ref.tensor_idx], self.dst_tensors[data_ref.tensor_idx],
                    all_src[gpu_op_idx:end_idx], all_dst[gpu_op_idx:end_idx],
                    all_sizes[gpu_op_idx:end_idx], data_ref.page_size_bytes,
                )
                num_transfer_bytes += group_size * data_ref.page_size_bytes
                gpu_op_idx = end_idx

            # 2. NEUROMANCE Host-UVA refinement slabs for this group
            if gid in self._refine_cpu_layer_views:
                ref_op_idx, added_bytes = self._append_group_refine_ops(
                    gid, group_src, group_dst, src_skip, dst_skip, group_size,
                    ref_src, ref_dst, ref_sizes, ref_op_idx, hot_map_invalidations,
                )
                num_transfer_bytes += added_bytes

            src_offset, dst_offset = src_end, dst_end

        assert src_offset == num_src_blocks and dst_offset == num_dst_blocks
        assert gpu_op_idx == num_gpu_ops and ref_op_idx == num_ref_ops
        return all_src, all_dst, all_sizes, ref_src, ref_dst, ref_sizes, hot_map_invalidations, num_transfer_bytes

    @override
    def transfer_async(self, job_id: int, transfer_spec: TransferSpec) -> bool:
        src_spec, dst_spec = transfer_spec
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

        src_blocks, dst_blocks = src_spec.block_ids, dst_spec.block_ids
        assert src_blocks.ndim == 1 and dst_blocks.ndim == 1

        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        assert isinstance(gpu_spec, GPULoadStoreSpec)
        group_sizes, block_indices = gpu_spec.group_sizes, gpu_spec.block_indices
        assert len(group_sizes) == len(self.kv_cache_groups_data_refs)
        assert len(block_indices) == len(self.kv_cache_groups_data_refs)

        (
            all_src, all_dst, all_sizes,
            ref_src, ref_dst, ref_sizes,
            hot_map_invalidations, num_transfer_bytes,
        ) = self._collect_transfer_ops(src_blocks, dst_blocks, group_sizes, block_indices)
        num_gpu_ops, num_ref_ops = len(all_src), len(ref_src)

        stream = self._stream_pool.pop() if self._stream_pool else torch.cuda.Stream()
        start_event = self._event_pool.pop() if self._event_pool else torch.Event(enable_timing=True)
        end_event = self._event_pool.pop() if self._event_pool else torch.Event(enable_timing=True)

        # Wait for compute stream (D2H waits for KV+Host-UVA writes; H2D waits for zeroing)
        compute_stream = torch.cuda.current_stream()
        stream.wait_stream(compute_stream)
        last_event = self._transfers[-1].end_event if self._transfers else None
        if last_event is not None:
            stream.wait_event(last_event)

        is_src_access_order_any = not self.gpu_to_cpu
        with torch.cuda.stream(stream):
            start_event.record(stream)
            if num_gpu_ops > 0:
                ops.swap_blocks_batch(
                    torch.from_numpy(all_src),
                    torch.from_numpy(all_dst),
                    torch.from_numpy(all_sizes),
                    is_src_access_order_any=is_src_access_order_any,
                )

        if num_ref_ops > 0:
            self._dispatch_refine_stream(
                ref_src, ref_dst, ref_sizes,
                compute_stream=compute_stream,
                prev_end_event=last_event,
                is_src_access_order_any=is_src_access_order_any,
                join_stream=stream,
            )

        with torch.cuda.stream(stream):
            self._invalidate_hot_maps(hot_map_invalidations)
            end_event.record(stream)

        self._transfer_events[job_id] = end_event
        self._transfers.append(
            Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
            )
        )
        return True


if not _LEGACY_HANDLERS_API:
    from vllm.v1.kv_offload.base import (
        BlockIDsLoadStoreSpec as _V035BlockIDsLoadStoreSpec,
        DevicePointers as _V035DevicePointers,
    )
    from vllm.v1.kv_offload.cpu.common import CPUOffloadingInfo as _V035CPUOffloadingInfo
    from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint as _V035LocalCPUEndpoint
    from vllm.v1.kv_offload.cpu.platforms.factory import (
        get_device_runtime as _v035_get_device_runtime,
    )
    from vllm.v1.kv_offload.cpu.rows import TensorRows as _V035TensorRows
    from vllm.v1.kv_offload.cpu.shared_offload_region import (
        REGION_SEGMENTS as _V035_REGION_SEGMENTS,
    )
    from vllm.v1.kv_offload.cpu.worker import (
        CPUOffloadingWorker as _V035CPUOffloadingWorker,
        SingleDirectionOffloadingHandler as _V035SingleDirectionHandler,
        compute_sub_block_ptrs as _v035_compute_sub_block_ptrs,
    )
    from vllm.v1.kv_offload.pointer_utils import (
        iter_pointer_groups as _v035_iter_pointer_groups,
    )

    class _NeuromanceV035SingleDirectionHandler(
        _RefineStreamMixin, _V035SingleDirectionHandler
    ):
        """vLLM 0.35+ GPU<->CPU handler carrying Host-UVA refine slabs atomically."""

        def __init__(
            self,
            *,
            refine_plan: RefinePlan,
            refine_cpu_rows: dict[int, list[_V035TensorRows]],
            group_gpu_geom: dict[int, tuple[int, int, int, torch.Tensor]],
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self._refine_cpu_rows = refine_cpu_rows
            # pos -> (base_ptr_u64, row_stride_bytes, num_gpu_blocks, sample_gpu_tensor)
            self._group_gpu_geom = group_gpu_geom
            self._init_refine_stream(refine_plan, refine_cpu_rows)

        def _refine_group_context(
            self, group_idx: int
        ) -> tuple[int, torch.Tensor | None, str]:
            _, _, num_gpu_blocks, sample_gpu = self._group_gpu_geom[group_idx]
            return num_gpu_blocks, sample_gpu, "neuromance_kv"

        def _plan_refine_copies(
            self,
            device_ptrs: _V035DevicePointers,
            cpu_spec: _V035BlockIDsLoadStoreSpec,
        ) -> tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            list[tuple[list[torch.Tensor], np.ndarray]],
            int,
        ] | None:
            cpu_blocks = cpu_spec.block_ids
            num_ref_ops = 0
            group_entries: list[tuple[int, np.ndarray, np.ndarray, int, int]] = []
            cpu_offset = 0
            for g in _v035_iter_pointer_groups(device_ptrs, self.blocks_per_chunk):
                cpu_end = cpu_offset + g.n_chunks
                if g.group_idx in self._refine_cpu_rows and g.group_size > 0:
                    base_ptr, row_stride, num_gpu_blocks, _ = self._group_gpu_geom[g.group_idx]
                    dev_ptrs0 = device_ptrs.ptrs[
                        g.dev_ptr_offset : g.dev_ptr_offset + g.group_size
                    ]
                    delta = dev_ptrs0 - np.uint64(base_ptr)
                    assert np.all((delta % np.uint64(row_stride)) == 0), (
                        f"neuromance_kv: unaligned device pointer for group {g.group_idx}"
                    )
                    gpu_ids = (delta // np.uint64(row_stride)).astype(np.int64)
                    assert int(gpu_ids.min()) >= 0 and int(gpu_ids.max()) < num_gpu_blocks, (
                        f"neuromance_kv: gpu block id out of range [0, {num_gpu_blocks})"
                    )
                    group_entries.append(
                        (g.group_idx, gpu_ids, cpu_blocks[cpu_offset:cpu_end], g.group_size, g.skip)
                    )
                    num_ref_ops += g.group_size * len(self._refine_cpu_rows[g.group_idx])
                cpu_offset = cpu_end

            if num_ref_ops == 0:
                return None

            ref_src = np.empty(num_ref_ops, dtype=np.uint64)
            ref_dst = np.empty(num_ref_ops, dtype=np.uint64)
            ref_sizes = np.empty(num_ref_ops, dtype=np.int64)
            hot_map_invalidations: list[tuple[list[torch.Tensor], np.ndarray]] = []
            ref_op_idx = ref_bytes = 0
            slab_arr, cpu_arr = (
                (ref_src, ref_dst) if self.device_to_cpu else (ref_dst, ref_src)
            )
            for gid, gpu_ids, grp_cpu_blocks, group_size, cpu_skip in group_entries:
                resolved = self._get_resolved(gid)
                layer_bytes = resolved.per_layer_gpu_block_bytes
                gpu_ids_u64 = gpu_ids.astype(np.uint64)
                for slab_view, cpu_row in zip(resolved.slab_views, self._refine_cpu_rows[gid]):
                    end_idx = ref_op_idx + group_size
                    slab_arr[ref_op_idx:end_idx] = np.uint64(slab_view.data_ptr()) + gpu_ids_u64 * np.uint64(
                        slab_view.stride(0) * slab_view.element_size()
                    )
                    _v035_compute_sub_block_ptrs(
                        grp_cpu_blocks, self.blocks_per_chunk, cpu_arr[ref_op_idx:end_idx],
                        cpu_row, skip_count=cpu_skip,
                    )
                    ref_sizes[ref_op_idx:end_idx] = layer_bytes
                    ref_bytes += group_size * layer_bytes
                    ref_op_idx = end_idx
                if (not self.device_to_cpu) and resolved.hot_map_views:
                    hot_map_invalidations.append((resolved.hot_map_views, gpu_ids))
            assert ref_op_idx == num_ref_ops
            return ref_src, ref_dst, ref_sizes, hot_map_invalidations, ref_bytes

        def transfer_async(
            self,
            job_id: int,
            device_ptrs: _V035DevicePointers,
            cpu_spec: _V035BlockIDsLoadStoreSpec,
        ) -> bool:
            if self._fatal is not None:
                return False

            planned = self._plan_refine_copies(device_ptrs, cpu_spec)
            if planned is None:
                return super().transfer_async(job_id, device_ptrs, cpu_spec)
            ref_src, ref_dst, ref_sizes, hot_map_invalidations, ref_bytes = planned

            compute_stream = torch.cuda.current_stream()
            prev_end_event = (
                getattr(self._transfers[-1].stream, "_end", None)
                if self._transfers
                else None
            )

            ok = super().transfer_async(job_id, device_ptrs, cpu_spec)
            if not ok:
                return False

            transfer = self._job_transfers.get(job_id)
            if transfer is None or transfer.failed:
                return ok

            t_stream = getattr(transfer.stream, "_stream", None)
            t_end = getattr(transfer.stream, "_end", None)
            if t_stream is None or t_end is None:
                raise RuntimeError(
                    "neuromance_kv: expected TorchCopyStream with _stream/_end for atomic refine"
                )

            # Join refine stream onto transfer stream and re-record end event so
            # done() / synchronize() / make_compute_wait() cover BOTH GPU KV & Host-UVA!
            self._dispatch_refine_stream(
                ref_src,
                ref_dst,
                ref_sizes,
                compute_stream=compute_stream,
                prev_end_event=prev_end_event,
                is_src_access_order_any=not self.device_to_cpu,
                join_stream=t_stream,
            )
            with torch.cuda.stream(t_stream):
                self._invalidate_hot_maps(hot_map_invalidations)
                t_end.record(t_stream)
            transfer.num_bytes += ref_bytes
            return True

    class _NeuromanceV035CPUOffloadingWorker(_V035CPUOffloadingWorker):
        """CPUOffloadingWorker using _NeuromanceV035SingleDirectionHandler."""

        def __init__(
            self,
            endpoint: _V035LocalCPUEndpoint,
            *,
            refine_plan: RefinePlan,
            refine_cpu_tensors: list[torch.Tensor],
            refine_cpu_rows: dict[int, list[_V035TensorRows]],
            group_gpu_geom: dict[int, tuple[int, int, int, torch.Tensor]],
        ) -> None:
            self._endpoint = endpoint
            self._refine_cpu_tensors = refine_cpu_tensors
            canonical_layout = endpoint.canonical_layout
            cpu_rows = endpoint.cpu_rows
            blocks_per_chunk = endpoint.blocks_per_chunk
            layer_refs = endpoint.layer_refs_per_group

            def make_handler(device_to_cpu: bool) -> _NeuromanceV035SingleDirectionHandler:
                return _NeuromanceV035SingleDirectionHandler(
                    cpu_rows=cpu_rows,
                    blocks_per_chunk=blocks_per_chunk,
                    layer_refs_per_group=layer_refs,
                    device_to_cpu=device_to_cpu,
                    canonical_layout=canonical_layout,
                    engine=endpoint.create_engine(device_to_cpu),
                    refine_plan=refine_plan,
                    refine_cpu_rows=refine_cpu_rows,
                    group_gpu_geom=group_gpu_geom,
                )

            self._store_handler = make_handler(device_to_cpu=True)
            self._load_handler = make_handler(device_to_cpu=False)
            self._expedited_load_handler = make_handler(device_to_cpu=False)

        def shutdown(self) -> None:
            self._refine_cpu_tensors.clear()
            super().shutdown()


class HoneycombTieredOffloadingSpec(TieringOffloadingSpec):
    """3-tier Honeycomb KV Offloading Spec (VRAM <-> Host DRAM <-> Fixed Flash/SHM Ring)."""

    if hasattr(TieringOffloadingSpec, "extra_config_keys"):
        extra_config_keys = TieringOffloadingSpec.extra_config_keys | {
            "include_host_refine",
            "page_align_bytes",
        }

    def __init__(self, vllm_config: Any, kv_cache_config: Any = None) -> None:
        if kv_cache_config is None:
            self._init_v035(vllm_config)
            return
        self._init_legacy(vllm_config, kv_cache_config)

    def _init_v035(self, cfg: Any) -> None:
        """Initialize under vendored vLLM 0.35+ 1-arg ``TieringOffloadingSpec(config)`` API."""
        super().__init__(cfg)
        self.page_align_bytes: int = int(self.extra_config.get("page_align_bytes", 4096))
        include_refine = bool(self.extra_config.get("include_host_refine", True))
        self.refine_plan = discover_refine_plan_v035(
            cfg, include_host_refine=include_refine
        )
        if self.refine_plan.has_refine and self.cpu_page_size_per_worker > 0:
            total_extra = sum(self.refine_plan.group_extra_bytes.values())
            cpu_bytes_to_use = int(self.extra_config.get("cpu_bytes_to_use") or 0)
            world_size = int(cfg.parallel.world_size)
            region_copies = (
                world_size // int(cfg.parallel.local_world_size)
                if self.replicated_layout
                else 1
            )
            region_budget = cpu_bytes_to_use // max(1, region_copies)
            self.cpu_page_size_per_worker = _align_up(
                self.cpu_page_size_per_worker + total_extra, self.page_align_bytes
            )
            aligned_chunk = _align_up(
                self.cpu_page_size_per_worker * self._num_kv_copies(),
                self.BLOCK_SIZE_ALIGNMENT,
            )
            if (
                self.SHARED_REGION_PER_RANK
                and self._uses_shared_region()
                and not self.replicated_layout
            ):
                aligned_chunk = world_size * _align_up(
                    self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT
                )
            self.kv_bytes_per_chunk = aligned_chunk
            if cpu_bytes_to_use > 0:
                self.num_chunks = region_budget // aligned_chunk
            if self.num_chunks < 1:
                raise ValueError(
                    f"NeuromanceTieredOffloadingSpec: cpu_bytes_to_use={cpu_bytes_to_use} "
                    f"too small for 1 chunk with Host-UVA refine ({aligned_chunk} B)"
                )
            if not _LEGACY_HANDLERS_API:
                self.cpu_info = _V035CPUOffloadingInfo.from_config(
                    cfg, self.num_chunks, self.kv_bytes_per_chunk * region_copies
                )

        payload = {
            "schema": "neuromance-kv-v2",
            "model": str(getattr(cfg.model, "name", "")),
            "dtype": str(getattr(cfg.model, "dtype", "")),
            "tp": int(getattr(cfg.parallel, "tp_size", 1)),
            "pp": int(getattr(cfg.parallel, "pp_size", 1)),
            "dcp": int(getattr(cfg.parallel, "dcp_size", 1)),
            "pcp": int(getattr(cfg.parallel, "pcp_size", 1)),
            "tokens_per_hash": int(getattr(cfg.cache, "tokens_per_hash", 0)),
            "blocks_per_chunk": int(getattr(cfg.cache, "blocks_per_chunk", 1)),
            "worker_kv_bytes_per_block": int(getattr(cfg, "worker_kv_bytes_per_block", 0)),
            "cpu_page_size_per_worker": int(getattr(self, "cpu_page_size_per_worker", 0)),
            "replicated_layout": bool(getattr(cfg, "replicated_layout", False)),
            "canonical_layout": bool(getattr(cfg, "canonical_layout", False)),
            "groups": [
                {
                    "gid": int(g.group_id),
                    "tokens_per_block": int(g.tokens_per_block),
                    "layers": list(g.layer_names),
                }
                for g in getattr(cfg, "groups", ())
            ],
            "refine": self.refine_plan.signature,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.layout_hash = hashlib.sha256(raw).hexdigest()
        logger.info(
            "NeuromanceTieredOffloadingSpec (vLLM 0.35+): num_chunks=%d, "
            "cpu_page_per_worker=%.2f MiB, refine=%s, layout_hash=%s",
            int(getattr(self, "num_chunks", 0)),
            int(getattr(self, "cpu_page_size_per_worker", 0)) / (1 << 20),
            self.refine_plan.signature,
            self.layout_hash[:12],
        )

    def _init_legacy(self, vllm_config: Any, kv_cache_config: Any) -> None:
        """Initialize under 1Cat-vLLM 1.6.1 2-arg ``TieringOffloadingSpec`` API."""
        super().__init__(vllm_config, kv_cache_config)

        include_refine = bool(self.extra_config.get("include_host_refine", True))
        self.page_align_bytes = int(self.extra_config.get("page_align_bytes", 4096))
        self.refine_plan: RefinePlan = discover_refine_plan(
            vllm_config,
            kv_cache_config,
            block_size_factor=getattr(self, "block_size_factor", 1),
            include_host_refine=include_refine,
        )

        # Vendored vLLM 0.35+ TieringOffloadingSpec natively enforces 4096B SharedOffloadRegion
        # alignment and uses CPUOffloadingWorker + create_secondary_tier(parent_ctx).
        if not _LEGACY_HANDLERS_API or not hasattr(self, "cpu_group_page_sizes"):
            self.layout_hash = _compute_dp_invariant_layout_hash(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                partition_by_group=bool(getattr(self, "partition_by_group", False)),
                block_size_factor=int(getattr(self, "block_size_factor", 1)),
                cpu_group_page_sizes=dict(getattr(self, "cpu_group_page_sizes", {})),
                cpu_page_size_per_worker=int(
                    getattr(self, "cpu_page_size_per_worker", 0)
                ),
                refine_plan=self.refine_plan,
            )
            return

        # Recompute page sizes (GPU KV + Host-UVA refine, 4096B aligned) and block counts
        cpu_bytes_to_use = int(self.extra_config["cpu_bytes_to_use"])
        world_size = vllm_config.parallel_config.world_size
        budget_per_worker = cpu_bytes_to_use // world_size

        if self.partition_by_group:
            self._recompute_partitioned_budget(
                kv_cache_config, cpu_bytes_to_use, world_size, budget_per_worker
            )
        else:
            total_extra = sum(self.refine_plan.group_extra_bytes.values())
            self.cpu_page_size_per_worker = _align_up(
                self.cpu_page_size_per_worker + total_extra, self.page_align_bytes
            )
            kv_bytes_per_block = self.cpu_page_size_per_worker * world_size
            self.num_blocks = (
                cpu_bytes_to_use // kv_bytes_per_block if kv_bytes_per_block > 0 else 0
            )
            if self.num_blocks < 1:
                raise ValueError(
                    f"HoneycombTieredOffloadingSpec: cpu_bytes_to_use={cpu_bytes_to_use} "
                    f"too small for 1 block ({kv_bytes_per_block} B)"
                )

        self.layout_hash = _compute_dp_invariant_layout_hash(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            partition_by_group=self.partition_by_group,
            block_size_factor=self.block_size_factor,
            cpu_group_page_sizes=self.cpu_group_page_sizes,
            cpu_page_size_per_worker=self.cpu_page_size_per_worker,
            refine_plan=self.refine_plan,
        )
        logger.info(
            "HoneycombTieredOffloadingSpec: partitioned=%s, num_blocks=%d, "
            "cpu_page_per_worker=%.2f MiB, refine=%s, group_pages=%s, "
            "group_blocks=%s, layout_hash=%s",
            self.partition_by_group,
            self.num_blocks,
            self.cpu_page_size_per_worker / (1 << 20),
            self.refine_plan.signature,
            self.cpu_group_page_sizes,
            self.cpu_group_num_blocks,
            self.layout_hash[:12],
        )

    def _recompute_partitioned_budget(
        self,
        kv_cache_config: Any,
        cpu_bytes_to_use: int,
        world_size: int,
        budget_per_worker: int,
    ) -> None:
        mamba_groups: set[int] = set()
        mamba_spec: MambaSpec | None = None
        for i, group in enumerate(kv_cache_config.kv_cache_groups):
            if not group.kv_cache_spec.prefix_cacheable:
                continue
            spec = group.kv_cache_spec
            if UniformTypeKVCacheSpecs is not None and isinstance(spec, UniformTypeKVCacheSpecs):
                spec = next(iter(spec.kv_cache_specs.values()))
            if isinstance(spec, MambaSpec):
                mamba_groups.add(i)
                mamba_spec = spec

        for gid in list(self.cpu_group_page_sizes):
            extra = self.refine_plan.group_extra_bytes.get(gid, 0)
            self.cpu_group_page_sizes[gid] = _align_up(
                self.cpu_group_page_sizes[gid] + extra, self.page_align_bytes
            )

        self.cpu_page_size_per_worker = sum(self.cpu_group_page_sizes.values())
        token_page = sum(
            page for i, page in self.cpu_group_page_sizes.items() if i not in mamba_groups
        )
        state_page = sum(self.cpu_group_page_sizes[i] for i in mamba_groups)
        assert mamba_spec is not None
        block_size = mamba_spec.block_size * self.block_size_factor

        def state_slots(num_token_blocks: int) -> int:
            return mamba_state_slots(
                num_token_blocks,
                block_size,
                block_size,
                mamba_spec,
                self.retention_interval,
                self.state_slots_reference_tokens,
            )

        def bytes_per_worker(num_token_blocks: int) -> int:
            return num_token_blocks * token_page + state_slots(num_token_blocks) * state_page

        num_blocks = 0
        if token_page + state_page > 0:
            num_blocks = budget_per_worker // (token_page + state_page)
            while bytes_per_worker(num_blocks + 1) <= budget_per_worker:
                num_blocks += 1
            while num_blocks > 0 and bytes_per_worker(num_blocks) > budget_per_worker:
                num_blocks -= 1
        if num_blocks < 1:
            raise ValueError(
                f"HoneycombTieredOffloadingSpec: cpu_bytes_to_use={cpu_bytes_to_use} "
                f"is too small for even 1 grouped block (token_page={token_page} B/rank, "
                f"state_page={state_page} B/rank, world_size={world_size})"
            )
        self.num_blocks = num_blocks
        for gid in self.cpu_group_page_sizes:
            self.cpu_group_num_blocks[gid] = (
                state_slots(num_blocks) if gid in mamba_groups else num_blocks
            )
        if self.persistent_layout is not None:
            self.persistent_layout["group_pages"] = dict(self.cpu_group_page_sizes)
            self.persistent_layout["honeycomb_refine"] = self.refine_plan.signature

    def _partition_flash_ring_max_bytes(self, total_max_bytes: int) -> dict[int, int]:
        """Partition Flash Ring max_bytes proportionally across KV groups."""
        world_size = self.vllm_config.parallel_config.world_size
        weights = {
            gid: max(1, self.cpu_group_num_blocks[gid] * self.cpu_group_page_sizes[gid])
            for gid in self.cpu_group_page_sizes
        }
        total_w = sum(weights.values())
        out: dict[int, int] = {}
        for gid, w in weights.items():
            row_stride = _align_up(self.cpu_group_page_sizes[gid] * world_size, 4096)
            share = int(total_max_bytes * (w / total_w))
            # Guarantee at least 1 slot per group
            out[gid] = max(row_stride, (share // row_stride) * row_stride)
        return out

    def _prepare_tier_config(
        self,
        raw_cfg: dict[str, Any],
        group_idx: int,
        group_max_bytes_map: dict[int, int] | None,
    ) -> dict[str, Any]:
        cfg = raw_cfg.copy()
        if cfg.get("type") in _HONEYCOMB_RING_TYPES:
            cfg.setdefault("group_idx", group_idx)
            cfg.setdefault("layout_hash", self.layout_hash)
            if group_max_bytes_map is not None and group_idx in group_max_bytes_map:
                cfg["max_bytes"] = group_max_bytes_map[group_idx]
        return cfg

    @override
    def _get_grouped_manager(self, enable_events: bool) -> OffloadingManager:
        if int(self.extra_config.get("store_threshold", 0)) >= 2:
            raise ValueError(
                "store_threshold is not supported for HoneycombTieredOffloadingSpec"
            )
        # Precompute proportional per-group Flash/SHM Ring budgets
        per_tier_budgets: list[dict[int, int] | None] = []
        for cfg in self.secondary_tier_configs:
            if cfg.get("type") in _HONEYCOMB_RING_TYPES and "max_bytes" in cfg:
                per_tier_budgets.append(
                    self._partition_flash_ring_max_bytes(int(cfg["max_bytes"]))
                )
            else:
                per_tier_budgets.append(None)

        with ExitStack() as cleanup:
            regions = self._create_group_regions(None)
            for region in regions.values():
                cleanup.callback(region.cleanup)
                region.unlink()
            managers: dict[int, OffloadingManager] = {}
            for group, region in regions.items():
                primary = CPUPrimaryTierOffloadingManager(
                    num_blocks=self.cpu_group_num_blocks[group],
                    cache_policy=self.eviction_policy,  # type: ignore[arg-type]
                    enable_events=enable_events,
                    mmap_region=region,
                )
                cleanup.callback(primary.shutdown)
                tiers = []
                for cfg, budget_map in zip(self.secondary_tier_configs, per_tier_budgets):
                    tier_cfg = self._prepare_tier_config(cfg, group, budget_map)
                    tier = SecondaryTierFactory.create_secondary_tier(
                        tier_cfg, primary.get_kv_memoryview(), self
                    )
                    cleanup.callback(tier.shutdown)
                    tiers.append(tier)
                managers[group] = TieringOffloadingManager(
                    primary_tier=primary,
                    secondary_tiers=tiers,
                    enable_events=enable_events,
                )
            manager = GroupedCPUOffloadingManager(managers)
            cleanup.pop_all()
            return manager

    def get_manager(self, *args: Any, **kwargs: Any) -> OffloadingManager:
        if getattr(self, "_manager", None) is not None:
            return self._manager
        if getattr(self, "partition_by_group", False) and _LEGACY_HANDLERS_API:
            return super().get_manager(*args, **kwargs)

        # Inject group_idx=0 and layout_hash into neuromance_flash_ring / neuromance_shm_ring
        orig_cfgs = getattr(self, "secondary_tier_configs", None)
        if orig_cfgs is None:
            return super().get_manager(*args, **kwargs)
        self.secondary_tier_configs = [
            self._prepare_tier_config(cfg, 0, None) for cfg in orig_cfgs
        ]
        try:
            return super().get_manager(*args, **kwargs)
        finally:
            self.secondary_tier_configs = orig_cfgs

    @override
    def create_handlers(self, kv_caches: CanonicalKVCaches) -> CpuGpuOffloadingHandlers:
        handlers = super().create_handlers(kv_caches)
        if not self.refine_plan.has_refine:
            return handlers

        g2c = handlers.gpu_to_cpu_handler
        c2g = handlers.cpu_to_gpu_handler
        assert isinstance(g2c, SingleDirectionOffloadingHandler)
        assert isinstance(c2g, SingleDirectionOffloadingHandler)

        # Carve Host-UVA refine CPU views from the tail of each refine group's SharedOffloadRegion
        refine_cpu_layer_views: dict[int, list[torch.Tensor]] = {}
        for gid, gs in self.refine_plan.groups.items():
            if self.partition_by_group:
                region = g2c._group_mmap_regions.get(gid)
            else:
                region = g2c._mmap_region
            if region is None:
                raise RuntimeError(
                    f"honeycomb_kv: missing SharedOffloadRegion for refine group {gid}"
                )
            per_layer_cpu_b = gs.per_layer_gpu_block_bytes * self.block_size_factor
            layer_views = [
                region.create_next_view(per_layer_cpu_b) for _ in gs.layer_names
            ]
            refine_cpu_layer_views[gid] = layer_views

        # Transfer ownership of mmap regions cleanly to the wrapped gpu_to_cpu handler
        mmap_region = g2c._mmap_region
        group_mmap_regions = dict(g2c._group_mmap_regions)
        g2c._mmap_region = None
        g2c._group_mmap_regions = {}

        num_gpu_blocks = int(self.kv_cache_config.num_blocks)

        handlers.gpu_to_cpu_handler = HoneycombOffloadingHandler(
            gpu_tensors=list(g2c.src_tensors),
            cpu_tensors=list(g2c.dst_tensors),
            block_size_factor=self.block_size_factor,
            kv_cache_groups_data_refs=g2c.kv_cache_groups_data_refs,
            gpu_to_cpu=True,
            refine_plan=self.refine_plan,
            refine_cpu_layer_views=refine_cpu_layer_views,
            num_gpu_blocks=num_gpu_blocks,
            mmap_region=mmap_region,
            group_mmap_regions=group_mmap_regions,
        )
        handlers.cpu_to_gpu_handler = HoneycombOffloadingHandler(
            gpu_tensors=list(c2g.dst_tensors),
            cpu_tensors=list(c2g.src_tensors),
            block_size_factor=self.block_size_factor,
            kv_cache_groups_data_refs=c2g.kv_cache_groups_data_refs,
            gpu_to_cpu=False,
            refine_plan=self.refine_plan,
            refine_cpu_layer_views=refine_cpu_layer_views,
            num_gpu_blocks=num_gpu_blocks,
        )
        return handlers

    if not _LEGACY_HANDLERS_API:

        @override
        def create_worker(self, kv_caches: CanonicalKVCaches) -> _V035CPUOffloadingWorker:
            if not self.refine_plan.has_refine:
                return super().create_worker(kv_caches)
            if self.secondary_tier_configs and self.config.parallel.world_size > 1:
                from vllm.v1.kv_offload.tiering.spec import _reject_workers_across_nodes

                _reject_workers_across_nodes()
            runtime = _v035_get_device_runtime()
            worker_index = self.config.parallel.rank
            engine_rank = worker_index % self._workers_per_engine
            rank = (
                0
                if self.replicated_layout
                else engine_rank // self.config.canonical_kv_replicas
            )
            prefault_shard = self._replicated_prefault_shard
            if self.config.canonical_layout:
                self._validate_canonical_refs(kv_caches)
            worker_mmap = SharedOffloadRegion(
                engine_id=self._engine_id,
                num_chunks=self.num_chunks,
                rank=rank,
                kv_bytes_per_chunk=self.kv_bytes_per_chunk,
                cpu_page_size=self.cpu_page_size_per_worker,
                barrier=self._shared_region_barrier,
                unlink_owner=not self._scheduler_maps_region and self.worker_rank == 0,
                num_segments=_V035_REGION_SEGMENTS,
                populate_shard=None if self.async_init else prefault_shard,
                populate=not self.async_init,
                registrar=runtime,
            )
            endpoint = _V035LocalCPUEndpoint(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_chunks=self.num_chunks,
                mmap_region=worker_mmap,
                canonical_layout=self.config.canonical_layout,
                defer_host_setup=self.async_init,
                prefault_shard=prefault_shard,
                pin_pace=self.async_init_pin_pace,
                runtime=runtime,
            )
            try:
                refine_cpu_tensors: list[torch.Tensor] = []
                refine_cpu_rows: dict[int, list[_V035TensorRows]] = {}
                group_gpu_geom: dict[int, tuple[int, int, int, torch.Tensor]] = {}
                for pos, gs in self.refine_plan.groups.items():
                    refs = kv_caches.group_data_refs[pos]
                    if not refs:
                        continue
                    t0 = kv_caches.tensors[refs[0].tensor_idx].tensor
                    group_gpu_geom[pos] = (
                        int(t0.data_ptr()),
                        int(t0.stride(0) * t0.element_size()),
                        int(t0.shape[0]),
                        t0,
                    )
                    per_layer_cpu_b = gs.per_layer_gpu_block_bytes * self.blocks_per_chunk
                    rows_for_group: list[_V035TensorRows] = []
                    for _ in gs.layer_names:
                        view = worker_mmap.create_next_worker_view(per_layer_cpu_b)
                        refine_cpu_tensors.append(view)
                        rows_for_group.append(_V035TensorRows.of(view))
                    refine_cpu_rows[pos] = rows_for_group
                return _NeuromanceV035CPUOffloadingWorker(
                    endpoint=endpoint,
                    refine_plan=self.refine_plan,
                    refine_cpu_tensors=refine_cpu_tensors,
                    refine_cpu_rows=refine_cpu_rows,
                    group_gpu_geom=group_gpu_geom,
                )
            except Exception:
                endpoint.abort_startup_cleanup()
                raise


# Canonical NEUROMANCE alias (HoneycombTieredOffloadingSpec preserved for compatibility)
NeuromanceTieredOffloadingSpec = HoneycombTieredOffloadingSpec
