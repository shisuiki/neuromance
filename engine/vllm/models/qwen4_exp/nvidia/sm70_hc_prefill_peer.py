# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4 Volta NVLink P2P prefill HC sequence-parallel runtime (H=2048).

For large prefill steps (`M > 256`, eager / non-capturing), sharding the
4-stream `[M, 8192]` HyperConnection state across TP4 (`[ceil(M/4), 8192]` per
rank) cuts HC compute and peak activation memory by 4x and replaces replicated
NCCL AllReduce + Triton HC kernels with lockless NVLink P2P SM70 kernels from
`torch.ops.vllm_sm70_fn_prefill`:
- `hc_p2p_reduce_combine_norm`: 1-step P2P ReduceScatter + HC4 combine + norm
- `hc_p2p_unpack_gather_weights_h2048`: lockless P2P sharded HC weight gather
  with async double-buffered next-layer prefetch (reclaims ~480 MiB/GPU!)
- `hc_split_silu_h256`: fused down-proj split + HC/4 SiLU
- `hc_p2p_up_gate_mix_h2048_peers_pull` / `_allgather`: fused Up + sigmoid +
  gate-mix + NVLink P2P AllGather
- `hc_p2p_allgather_rows`: lockless P2P AllGather for final multi-stream state
"""

from __future__ import annotations

import ctypes
import os
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.sm70_comm import ensure_sm70_comm_loaded
from vllm.platforms.sm70_flashnext import (
    ensure_sm70_flashnext_loaded,
    is_sm70_flashnext_enabled,
)
from vllm.platforms.volta import is_volta_gpu

logger = init_logger(__name__)


def is_sm70_hc_prefill_sp_enabled() -> bool:
    flag = os.environ.get("NEUROMANCE_SM70_HC_PREFILL_SP", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_sm70_flashnext_enabled() and is_volta_gpu()


def is_sm70_hc_sharded_weights_enabled() -> bool:
    flag = os.environ.get("NEUROMANCE_SM70_HC_SHARDED", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_sm70_hc_prefill_sp_enabled()


def hc_sp_shard_rows(value: torch.Tensor, tp_group: Any) -> torch.Tensor:
    """Return this rank's contiguous `[ceil(M/W), C]` slice without full-tensor padding."""
    w = int(tp_group.world_size)
    rank = int(tp_group.rank_in_group)
    m = int(value.shape[0])
    rows = (m + w - 1) // w
    start = rank * rows
    end = min(start + rows, m)
    if start + rows <= m:
        return value[start:end].contiguous()
    # Tail rank needs zero padding: allocate only this rank's 1/W slice!
    out = torch.empty((rows, *value.shape[1:]), dtype=value.dtype, device=value.device)
    valid = max(0, end - start)
    if valid > 0:
        out[:valid].copy_(value[start:end])
    if valid < rows:
        out[valid:].zero_()
    return out


class Sm70HcPrefillPeerRuntime:
    """Reusable TP4 NVLink P2P IPC banks for H=2048 prefill HC sequence-parallel."""

    def __init__(
        self,
        group: Any,
        device: torch.device,
        max_rows: int = 8192,
        hidden_size: int = 2048,
        sharded_weights: bool = True,
    ) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        self.group = group
        self.device = device
        self.rank = int(group.rank_in_group)
        self.world_size = int(group.world_size)
        self.max_rows = int(max_rows)
        self.hidden_size = int(hidden_size)
        self.hc_hidden_size = 4 * self.hidden_size
        self.p2p_enabled = False
        self.sharded_weights_enabled = False
        self.pointers: list[int] = []
        self.rs_bank_bytes = 0
        self.w_bank_bytes = 0
        self.ag_bank_bytes = 0
        self.rs_ptrs: list[int] = []
        self.w_ptrs: list[int] = []
        self.ag_ptrs: list[int] = []
        self.rs_sync: list[int] = []
        self.w_sync: list[int] = []
        self.ag_sync: list[int] = []
        self.rs_ep: torch.Tensor | None = None
        self.w_ep: torch.Tensor | None = None
        self.ag_ep: torch.Tensor | None = None
        self._ag_ep_host = 0
        self.full_down_bufs: list[torch.Tensor] = []
        self.full_up_bufs: list[torch.Tensor] = []
        self._async_w_enabled = False
        self._w_prefetch_stream: torch.cuda.Stream | None = None
        self._w_ready_event: torch.cuda.Event | None = None
        self._w_free_events: list[torch.cuda.Event] = []
        self._w_main_sync_event: torch.cuda.Event | None = None
        self._ag_done_event: torch.cuda.Event | None = None
        self._w_buf_idx = 0
        self._prev_dyn_key: tuple[int, int] | None = None
        self._next_dyn_after: dict[
            tuple[int, int], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._prefetched_dyn_key: tuple[int, int] | None = None
        self._prefetched_dyn_buf_idx = -1

        if self.world_size != 4 or self.hidden_size != 2048:
            return
        ns = ensure_sm70_flashnext_loaded()
        if ns is None or not (
            hasattr(ns, "hc_p2p_reduce_combine_norm")
            and hasattr(ns, "hc_split_silu_h256")
            and hasattr(ns, "hc_p2p_up_gate_mix_h2048_allgather")
            and hasattr(ns, "hc_p2p_allgather_rows")
        ):
            return
        try:
            ensure_sm70_comm_loaded()
        except Exception:
            return

        local_dev = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        device = torch.device("cuda", local_dev)
        self.device = device

        p2p_local_ok = bool(
            hasattr(torch.ops._C, "sm70_ring_native_peer_atomics")
            and torch.accelerator.device_count() >= 4
        )
        if p2p_local_ok:
            uuids = [""] * 4
            dist.all_gather_object(
                uuids,
                current_platform.get_device_uuid(local_dev),
                group=group.cpu_group,
            )
            visible = {
                current_platform.get_device_uuid(i): i
                for i in range(torch.accelerator.device_count())
            }
            p2p_local_ok = all(
                u in visible
                and (
                    visible[u] == local_dev
                    or bool(
                        torch.ops._C.sm70_ring_native_peer_atomics(
                            local_dev, visible[u]
                        )
                    )
                )
                for u in uuids
            )
        p2p_flags = [False] * 4
        dist.all_gather_object(p2p_flags, p2p_local_ok, group=group.cpu_group)
        if not all(p2p_flags):
            return

        use_sw = bool(
            sharded_weights
            and is_sm70_hc_sharded_weights_enabled()
            and hasattr(ns, "hc_p2p_unpack_gather_weights_h2048")
        )
        padded_max_rows = ((self.max_rows + 3) // 4) * 4
        # 2 alternating RS banks + optional 4 dynamic weight slots (8.50 MiB)
        # + 2 alternating AG banks + 256B sync tail.
        self.rs_bank_bytes = padded_max_rows * self.hidden_size * 2
        self.w_bank_bytes = (72 * 8192 + 2048 * 256) * 2 if use_sw else 0
        self.ag_bank_bytes = padded_max_rows * self.hidden_size * 2
        self.sync_bytes = 256
        self.total_bytes = (
            2 * self.rs_bank_bytes
            + (4 * self.w_bank_bytes if use_sw else 0)
            + 2 * self.ag_bank_bytes
            + self.sync_bytes
        )

        with torch.accelerator.device_index(local_dev):
            self.pointers = [
                int(p)
                for p in CustomAllreduce.create_shared_buffer(
                    self.total_bytes, group.cpu_group, peer_ranks={0, 1, 2, 3}
                )
            ]
            ctypes.CDLL("libcudart.so").cudaMemset(
                ctypes.c_void_p(self.pointers[self.rank]), 0, self.total_bytes
            )
            w_off = 2 * self.rs_bank_bytes
            ag_off = w_off + (4 * self.w_bank_bytes if use_sw else 0)
            self.rs_ptrs = list(self.pointers)
            self.w_ptrs = [p + w_off for p in self.pointers]
            self.ag_ptrs = [p + ag_off for p in self.pointers]
            self.rs_sync = [p + self.total_bytes - 256 for p in self.pointers]
            self.w_sync = [p + self.total_bytes - 192 for p in self.pointers]
            self.ag_sync = [p + self.total_bytes - 128 for p in self.pointers]
            self.rs_ep = torch.zeros(2, dtype=torch.int32, device=device)
            self.w_ep = torch.zeros(2, dtype=torch.int32, device=device)
            self.ag_ep = torch.zeros(2, dtype=torch.int32, device=device)
            self._ag_ep_host = 0
            if use_sw:
                self.full_down_bufs = [
                    torch.zeros((272, 8192), dtype=torch.float16, device=device),
                    torch.zeros((272, 8192), dtype=torch.float16, device=device),
                ]
                self.full_up_bufs = [
                    torch.empty((8192, 256), dtype=torch.float16, device=device),
                    torch.empty((8192, 256), dtype=torch.float16, device=device),
                ]
                self._w_prefetch_stream = torch.cuda.Stream(device=device)
                self._w_ready_event = torch.cuda.Event()
                self._w_free_events = [torch.cuda.Event(), torch.cuda.Event()]
                self._w_main_sync_event = torch.cuda.Event()
                self._ag_done_event = torch.cuda.Event()
                self._async_w_enabled = (
                    os.environ.get("NEUROMANCE_SM70_HC_ASYNC_W", "1").strip().lower()
                    not in ("0", "false", "no", "off")
                )
            torch.accelerator.synchronize(device)
        dist.barrier(group=group.cpu_group)
        self.p2p_enabled = True
        self.sharded_weights_enabled = use_sw
        extra_mb = (
            (
                sum(t.nbytes for t in self.full_down_bufs)
                + sum(t.nbytes for t in self.full_up_bufs)
            )
            / (1024.0 * 1024.0)
            if use_sw
            else 0.0
        )
        logger.info_once(
            "NEUROMANCE SM70 HC prefill P2P runtime enabled "
            "(TP4 NVLink, H=%d, max_rows=%d, ipc=%.1f MiB/GPU, sharded_w=%s[+%.1f MiB], async_w=%s).",
            self.hidden_size,
            padded_max_rows,
            self.total_bytes / (1024.0 * 1024.0),
            use_sw,
            extra_mb,
            self._async_w_enabled,
        )

    def can_combine_norm(
        self,
        hidden: torch.Tensor,
        first: torch.Tensor,
        second: torch.Tensor | None,
        injection: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        return bool(
            self.p2p_enabled
            and not torch.cuda.is_current_stream_capturing()
            and 64 <= first.shape[0] <= ((self.max_rows + 3) // 4) * 4
            and first.shape == (4 * hidden.shape[0], self.hidden_size)
            and hidden.shape[1] == self.hc_hidden_size
            and injection.shape == (hidden.shape[0], 4)
            and weight.numel() in (self.hidden_size, self.hc_hidden_size)
            and hidden.dtype == first.dtype == injection.dtype == weight.dtype == torch.float16
            and hidden.device == first.device == injection.device == weight.device == self.device
            and (
                second is None
                or (
                    second.shape == first.shape
                    and second.dtype == torch.float16
                    and second.device == self.device
                )
            )
        )

    def combine_norm(
        self,
        hidden: torch.Tensor,
        first: torch.Tensor,
        second: torch.Tensor | None,
        injection: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        normalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_c = hidden if hidden.is_contiguous() else hidden.contiguous()
        f_c = first if first.is_contiguous() else first.contiguous()
        s_c = (
            None
            if second is None
            else (second if second.is_contiguous() else second.contiguous())
        )
        inj_c = injection if injection.is_contiguous() else injection.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        updated = torch.empty_like(h_c)
        normalized = torch.empty_like(h_c) if normalize else h_c.new_empty((0,))
        torch.ops.vllm_sm70_fn_prefill.hc_p2p_reduce_combine_norm(
            updated,
            normalized,
            h_c,
            f_c,
            s_c,
            inj_c,
            w_c,
            float(eps),
            bool(normalize),
            *self.rs_ptrs,
            *self.rs_sync,
            self.rs_ep,
            self.rs_bank_bytes,
            self.rank,
            False,
            False,
            False,
        )
        return updated, normalized

    def can_up_gate_mix_allgather(
        self, x: torch.Tensor, lora: torch.Tensor, full_up: torch.Tensor
    ) -> bool:
        return bool(
            self.p2p_enabled
            and not torch.cuda.is_current_stream_capturing()
            and x.ndim == 2
            and x.shape[0] > 0
            and x.shape[1] == 8192
            and lora.shape == (x.shape[0], 256)
            and full_up.shape == (8192, 256)
            and x.shape[0] * 2048 * 2 <= self.ag_bank_bytes
            and x.dtype == lora.dtype == full_up.dtype == torch.float16
            and x.device == lora.device == full_up.device == self.device
        )

    def up_gate_mix_allgather(
        self,
        x: torch.Tensor,
        lora: torch.Tensor,
        full_up: torch.Tensor,
        *,
        allow_ipc_view: bool = True,
    ) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        lora_c = lora if lora.is_contiguous() else lora.contiguous()
        up_c = full_up if full_up.is_contiguous() else full_up.contiguous()
        local_rows = x_c.shape[0]
        out_rows = 4 * local_rows
        fits_full_ipc = out_rows * 2048 * 2 <= self.ag_bank_bytes
        if (
            allow_ipc_view
            and fits_full_ipc
            and hasattr(
                torch.ops.vllm_sm70_fn_prefill, "hc_p2p_up_gate_mix_h2048_peers_pull"
            )
            and hasattr(torch.ops.vllm_sm70_fn_prefill, "wrap_ipc_half_2d")
        ):
            slot = self._ag_ep_host & 1
            ptr = self.ag_ptrs[self.rank] + slot * self.ag_bank_bytes
            torch.ops.vllm_sm70_fn_prefill.hc_p2p_up_gate_mix_h2048_peers_pull(
                x_c,
                lora_c,
                up_c,
                out_rows,
                *self.ag_ptrs,
                *self.ag_sync,
                self.ag_ep,
                self.ag_bank_bytes,
                self.rank,
            )
            self._ag_ep_host += 1
            return torch.ops.vllm_sm70_fn_prefill.wrap_ipc_half_2d(
                ptr, out_rows, 2048, self.device.index or 0
            )
        out = torch.empty((out_rows, 2048), dtype=torch.float16, device=self.device)
        torch.ops.vllm_sm70_fn_prefill.hc_p2p_up_gate_mix_h2048_allgather(
            out,
            x_c,
            lora_c,
            up_c,
            *self.ag_ptrs,
            *self.ag_sync,
            self.ag_ep,
            self.ag_bank_bytes,
            self.rank,
        )
        self._ag_ep_host += 1
        return out

    def can_project_sharded_h2048(
        self, x: torch.Tensor, down_shard: torch.Tensor, up_shard: torch.Tensor
    ) -> bool:
        return bool(
            self.p2p_enabled
            and self.sharded_weights_enabled
            and not torch.cuda.is_current_stream_capturing()
            and x.ndim == 2
            and 1 <= x.shape[0] <= (self.max_rows + 3) // 4
            and x.shape[1] == 8192
            and x.dtype == torch.float16
            and x.device == self.device
            and down_shard.ndim == 2
            and down_shard.shape[0] in (64, 68, 72)
            and down_shard.shape[1] == 8192
            and down_shard.dtype == torch.float16
            and down_shard.device == self.device
            and up_shard.shape == (2048, 256)
            and up_shard.dtype == torch.float16
            and up_shard.device == self.device
            and x.shape[0] * 2048 * 2 <= self.ag_bank_bytes
        )

    def project_sharded_h2048(
        self,
        x: torch.Tensor,
        down_shard: torch.Tensor,
        up_shard: torch.Tensor,
        *,
        use_combine: bool = True,
        allow_ipc_view: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gather local FP16 HC shards over NVLink P2P (pack_mode=0) + fused down/up/AG."""
        x_c = x if x.is_contiguous() else x.contiguous()
        d_c = down_shard if down_shard.is_contiguous() else down_shard.contiguous()
        u_c = up_shard if up_shard.is_contiguous() else up_shard.contiguous()
        main_stream = torch.cuda.current_stream(self.device)
        cur_dyn_key = (int(d_c.data_ptr()), int(u_c.data_ptr()))
        if self._prev_dyn_key is not None and self._prev_dyn_key != cur_dyn_key:
            self._next_dyn_after[self._prev_dyn_key] = (d_c, u_c)
        self._prev_dyn_key = cur_dyn_key

        if (
            self._prefetched_dyn_key == cur_dyn_key
            and self._prefetched_dyn_buf_idx >= 0
            and self._w_ready_event is not None
        ):
            buf_idx = self._prefetched_dyn_buf_idx
            main_stream.wait_event(self._w_ready_event)
        else:
            if self._prefetched_dyn_key is not None and self._w_ready_event is not None:
                main_stream.wait_event(self._w_ready_event)
            buf_idx = self._w_buf_idx
            torch.ops.vllm_sm70_fn_prefill.hc_p2p_unpack_gather_weights_h2048(
                self.full_down_bufs[buf_idx],
                self.full_up_bufs[buf_idx],
                d_c,
                u_c,
                0,
                *self.w_ptrs,
                *self.w_sync,
                self.w_ep,
                self.rank,
                0,
                1,
                2,
                3,
                False,
            )
            if self._w_main_sync_event is not None:
                self._w_main_sync_event.record(main_stream)
        self._prefetched_dyn_key = None
        self._prefetched_dyn_buf_idx = -1

        cur_down = self.full_down_bufs[buf_idx]
        cur_up = self.full_up_bufs[buf_idx]
        m = x_c.shape[0]
        down_out = torch.mm(x_c, cur_down.T)
        lora = torch.empty((m, 256), dtype=torch.float16, device=self.device)
        if use_combine:
            injection: torch.Tensor | None = torch.empty(
                (m, 4), dtype=torch.float16, device=self.device
            )
            torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(
                lora, injection, down_out
            )
        else:
            injection = None
            torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(lora, None, down_out)
        block_input = self.up_gate_mix_allgather(
            x_c, lora, cur_up, allow_ipc_view=allow_ipc_view
        )
        if self._w_free_events:
            self._w_free_events[buf_idx].record(main_stream)

        if (
            self._async_w_enabled
            and self._w_prefetch_stream is not None
            and self._w_ready_event is not None
            and self._ag_done_event is not None
            and self._w_main_sync_event is not None
        ):
            next_dyn = self._next_dyn_after.get(cur_dyn_key)
            next_buf_idx = buf_idx ^ 1
            self._w_buf_idx = next_buf_idx
            if next_dyn is not None:
                ndown, nup = next_dyn
                self._ag_done_event.record(main_stream)
                with torch.cuda.stream(self._w_prefetch_stream):
                    self._w_prefetch_stream.wait_event(self._ag_done_event)
                    self._w_prefetch_stream.wait_event(
                        self._w_free_events[next_buf_idx]
                    )
                    self._w_prefetch_stream.wait_event(self._w_main_sync_event)
                    torch.ops.vllm_sm70_fn_prefill.hc_p2p_unpack_gather_weights_h2048(
                        self.full_down_bufs[next_buf_idx],
                        self.full_up_bufs[next_buf_idx],
                        ndown,
                        nup,
                        0,
                        *self.w_ptrs,
                        *self.w_sync,
                        self.w_ep,
                        self.rank,
                        0,
                        1,
                        2,
                        3,
                        True,
                    )
                    self._w_ready_event.record(self._w_prefetch_stream)
                self._prefetched_dyn_key = (int(ndown.data_ptr()), int(nup.data_ptr()))
                self._prefetched_dyn_buf_idx = next_buf_idx
        return block_input, injection

    def allgather_rows_into(
        self, out: torch.Tensor, local: torch.Tensor
    ) -> torch.Tensor:
        """AllGather `local` `[local_rows, C]` into `out` `[out_rows, C]`."""
        src = local if local.is_contiguous() else local.contiguous()
        row_bytes = src.shape[1] * src.element_size()
        if (
            self.p2p_enabled
            and not torch.cuda.is_current_stream_capturing()
            and src.ndim == 2
            and out.ndim == 2
            and out.is_contiguous()
            and out.device == src.device == self.device
            and out.dtype == src.dtype
            and (row_bytes % 16) == 0
            and src.shape[0] * row_bytes <= self.ag_bank_bytes
        ):
            torch.ops.vllm_sm70_fn_prefill.hc_p2p_allgather_rows(
                out,
                src,
                *self.ag_ptrs,
                *self.ag_sync,
                self.ag_ep,
                self.ag_bank_bytes,
                self.rank,
            )
            self._ag_ep_host += 1
            return out
        gathered = self.group.all_gather(src, dim=0)
        out.copy_(gathered[: out.shape[0]])
        return out

    def allgather_rows(self, local: torch.Tensor, out_rows: int) -> torch.Tensor:
        if out_rows == 0:
            return local.new_empty((0, local.shape[1]))
        out = torch.empty(
            (out_rows, local.shape[1]), dtype=local.dtype, device=local.device
        )
        return self.allgather_rows_into(out, local)


_PREFILL_PEER_RUNTIME: Sm70HcPrefillPeerRuntime | None = None
_PREFILL_PEER_TRIED = False


def get_hc_prefill_peer_runtime(
    device: torch.device,
    *,
    max_rows: int = 8192,
    hidden_size: int = 2048,
    sharded_weights: bool = True,
) -> Sm70HcPrefillPeerRuntime | None:
    global _PREFILL_PEER_RUNTIME, _PREFILL_PEER_TRIED
    if _PREFILL_PEER_RUNTIME is not None:
        return _PREFILL_PEER_RUNTIME if _PREFILL_PEER_RUNTIME.p2p_enabled else None
    if _PREFILL_PEER_TRIED or not is_sm70_hc_prefill_sp_enabled():
        return None
    _PREFILL_PEER_TRIED = True
    try:
        from vllm.distributed import get_tp_group

        rt = Sm70HcPrefillPeerRuntime(
            get_tp_group(),
            device,
            max_rows=max_rows,
            hidden_size=hidden_size,
            sharded_weights=sharded_weights,
        )
        _PREFILL_PEER_RUNTIME = rt
        return rt if rt.p2p_enabled else None
    except Exception as exc:
        logger.warning_once(
            "NEUROMANCE SM70 HC prefill P2P runtime unavailable: %s", exc
        )
        return None


def current_hc_prefill_peer_runtime() -> Sm70HcPrefillPeerRuntime | None:
    if _PREFILL_PEER_RUNTIME is not None and _PREFILL_PEER_RUNTIME.p2p_enabled:
        return _PREFILL_PEER_RUNTIME
    return None
