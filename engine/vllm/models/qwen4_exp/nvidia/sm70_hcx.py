# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-launch TP4 Volta HCX 1-hop runtime for Qwen4-35B-A3B (H=2048).

Fuses TP4 AllReduce + HC4 combine + grouped GemmaRMSNorm + HC down/SiLU +
HC up/sigmoid/gate-mix into one NVLink P2P kernel (`sm70_hcx_h2048_1hop_out`)
for 1 <= M <= 64, and delegates larger decode batches (65..256 when chunk64 is
active) to `Sm70HcLLCommunicator`.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.sm70_comm import ensure_sm70_comm_loaded, is_sm70_comm_enabled
from vllm.platforms.volta import is_volta_gpu

logger = init_logger(__name__)

HD, KD, LORA, INJ = 2560, 10240, 320, 4
HCX_MAX_M = 64
HCX_BATCH_M = 0
HCX_H2048_1HOP_BATCH_M = 64

HCX_GROUPS = 5
AR_M8_SENT_BYTES = 524288
AR_M64_SENT_BYTES = 4194304
AR_BYTES = HCX_GROUPS * 4 * 80 * 256 * 8 + AR_M64_SENT_BYTES
LORA_M8_SENT_BYTES = 32768
LORA_M64_SENT_BYTES = 262144
LORA_BYTES = HCX_GROUPS * 8 * 336 * 8 + LORA_M64_SENT_BYTES
HB_M8_SENT_BYTES = 131072
HB_M64_SENT_BYTES = 1048576
HB_BYTES = HCX_GROUPS * 8 * HD * 4 + HB_M64_SENT_BYTES
TOP1_ROWS = 64
TOP1_BYTES = 2 * 2 * TOP1_ROWS * 16
COL_AG_SLOT_BYTES = 131072 * 4 + 4096
COL_AG_BYTES = 2 * 4 * COL_AG_SLOT_BYTES + 512

_LANE_R = [(L & 3) + (4 if L & 16 else 0) for L in range(32)]
_LANE_Q = [(L >> 2) & 3 for L in range(32)]
_H2048_1HOP_DEVICES: set[int] = set()
_PREFILL_SEQUENCE_PARALLEL: ContextVar[bool] = ContextVar(
    "qwen4_exp_hc_prefill_sequence_parallel", default=False
)


def is_sm70_hcx_enabled() -> bool:
    flag = os.environ.get("NEUROMANCE_SM70_HCX", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_sm70_comm_enabled() and is_volta_gpu()


def register_h2048_1hop_device(device: torch.device) -> None:
    if device.type == "cuda" and device.index is not None:
        _H2048_1HOP_DEVICES.add(int(device.index))


def hcx_batch_m_for(width: int, tensor: torch.Tensor) -> int:
    if width == 2048 and tensor.is_cuda and tensor.device.index in _H2048_1HOP_DEVICES:
        return HCX_H2048_1HOP_BATCH_M
    return HCX_BATCH_M


@contextmanager
def hc_prefill_sequence_parallel_context(enabled: bool):
    token = _PREFILL_SEQUENCE_PARALLEL.set(enabled)
    try:
        yield
    finally:
        _PREFILL_SEQUENCE_PARALLEL.reset(token)


def hc_prefill_sequence_parallel_active() -> bool:
    return _PREFILL_SEQUENCE_PARALLEL.get()


def get_ll_allreduce_comm():
    try:
        from vllm.distributed import get_tp_group

        comm = getattr(get_tp_group().device_communicator, "hc_ll_comm", None)
    except (AssertionError, AttributeError, RuntimeError):
        return None
    return comm if comm is not None and getattr(comm, "can_allreduce", False) else None


def can_defer_ll_allreduce(rows: int, batch_m: int = HCX_BATCH_M) -> bool:
    return (
        batch_m < rows <= HCX_MAX_M
        and not hc_prefill_sequence_parallel_active()
        and get_ll_allreduce_comm() is not None
    )


def pack_down_1hop_fp16(
    w: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack sharded [272, 8192] HC down+inj weights in exact FP16 for H=2048 1-hop."""
    assert w.dtype == torch.float16 and w.shape == (272, 8192)
    dev = w.device
    col_of_lane = torch.tensor(
        [q * 8 + r for q, r in zip(_LANE_Q, _LANE_R)], dtype=torch.long, device=dev
    )
    cols = w[rank * 64 : (rank + 1) * 64]
    wd_fp16 = (
        cols.view(2, 32, 2, 2, 64, 4, 8)
        .permute(4, 0, 2, 3, 5, 1, 6)
        .reshape(64, 8, 4, 32, 8)[:, :, :, col_of_lane, :]
        .contiguous()
    )
    inj_w = w[256 + rank].view(4, 64, 32).permute(1, 0, 2).contiguous()
    return wd_fp16, inj_w


def pack_up_1hop_fp16(w: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack interleaved sharded [8192, 256] HC up weights in exact FP16 for H=2048 1-hop."""
    assert w.dtype == torch.float16 and w.shape == (8192, 256)
    dev = w.device
    col_of_lane = torch.tensor(
        [q * 8 + r for q, r in zip(_LANE_Q, _LANE_R)], dtype=torch.long, device=dev
    )
    wu_fp16 = (
        w.view(4, 64, 4, 8, 8, 4, 8)[:, :, rank, :, :, :, :]
        .permute(1, 3, 4, 0, 2, 5)
        .reshape(64, 8, 4, 32, 8)[:, :, :, col_of_lane, :]
        .contiguous()
    )
    wu_empty = torch.empty(0, dtype=torch.float16, device=dev)
    return wu_fp16, wu_empty


class Sm70HcxRuntime:
    """Peer buffers and scratch shared by every HCX 1-hop call of one process."""

    def __init__(self, group, device: torch.device):
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )
        from vllm.distributed.device_communicators.sm70_ring import find_peer_order

        self.reason: str | None = None
        self.full = False
        self.top1_enabled = False
        self.group = group
        self.rank = dist.get_rank(group)
        if not is_sm70_hcx_enabled():
            self.reason = "disabled"
            return
        if dist.get_world_size(group) != 4:
            self.reason = "requires_tp4"
            return
        try:
            ensure_sm70_comm_loaded()
        except Exception as exc:
            self.reason = f"comm_extension_load_failed:{exc}"
            return
        if not hasattr(torch.ops._C, "sm70_hcx_h2048_1hop_out"):
            self.reason = "operator_missing"
            return

        import pynvml

        local = device.index
        if local is None:
            local = torch.accelerator.current_device_index()
        device = torch.device("cuda", local)
        uuids = [""] * 4
        dist.all_gather_object(
            uuids, current_platform.get_device_uuid(local), group=group
        )
        visible = {
            current_platform.get_device_uuid(i): i
            for i in range(torch.accelerator.device_count())
        }
        if not all(u in visible for u in uuids):
            self.reason = "requires_local_visible_peer_group"
            return
        pynvml.nvmlInit()
        try:
            handles = [pynvml.nvmlDeviceGetHandleByUUID(u) for u in uuids]
            direct = [
                [
                    i == j
                    or pynvml.nvmlDeviceGetP2PStatus(
                        handles[i], handles[j], pynvml.NVML_P2P_CAPS_INDEX_NVLINK
                    )
                    == pynvml.NVML_P2P_STATUS_OK
                    for j in range(4)
                ]
                for i in range(4)
            ]
        finally:
            pynvml.nvmlShutdown()
        self.full = all(direct[i][j] for i in range(4) for j in range(4))
        order = (0, 1, 2, 3) if self.full else find_peer_order(direct)
        if order is None:
            self.reason = "requires_two_direct_nvlink_peers_per_rank"
            return
        self.logical_rank = order.index(self.rank)
        peers = (
            {0, 1, 2, 3}
            if self.full
            else {
                order[self.logical_rank ^ 1],
                order[self.logical_rank ^ 2],
                self.rank,
            }
        )
        ok = all(
            bool(torch.ops._C.sm70_ring_native_peer_atomics(local, visible[uuids[p]]))
            for p in peers
            if p != self.rank
        )
        admitted = [False] * 4
        dist.all_gather_object(admitted, ok, group=group)
        if not all(admitted):
            self.reason = "direct_cuda_peer_access_unavailable"
            return
        total = AR_BYTES + LORA_BYTES + HB_BYTES + TOP1_BYTES + COL_AG_BYTES
        with torch.accelerator.device_index(local):
            pointers = CustomAllreduce.create_shared_buffer(
                total, group=group, peer_ranks=peers
            )
            base = [pointers[r] for r in order]
            ar_sent_bytes = AR_M8_SENT_BYTES + AR_M64_SENT_BYTES
            lora_sent_bytes = LORA_M8_SENT_BYTES + LORA_M64_SENT_BYTES
            hb_sent_bytes = HB_M8_SENT_BYTES + HB_M64_SENT_BYTES
            self.ar = [p if p else 0 for p in base]
            self.ar_sentinel = [p + AR_BYTES - ar_sent_bytes if p else 0 for p in base]
            self.lora = [p + AR_BYTES if p else 0 for p in base]
            self.lora_sentinel = [
                p + AR_BYTES + LORA_BYTES - lora_sent_bytes if p else 0 for p in base
            ]
            self.hb = [p + AR_BYTES + LORA_BYTES if p else 0 for p in base]
            self.hb_sentinel = [
                p + AR_BYTES + LORA_BYTES + HB_BYTES - hb_sent_bytes if p else 0
                for p in base
            ]
            self.top1_buffers = [
                p + AR_BYTES + LORA_BYTES + HB_BYTES if p else 0 for p in base
            ]
            self.col_ag_buffers = [
                p + AR_BYTES + LORA_BYTES + HB_BYTES + TOP1_BYTES if p else 0
                for p in base
            ]
            if hasattr(torch.ops._C, "sm70_hcx_init_sentinel_ar"):
                torch.ops._C.sm70_hcx_init_sentinel_ar(
                    self.ar_sentinel[self.logical_rank], ar_sent_bytes
                )
                torch.ops._C.sm70_hcx_init_sentinel_ar(
                    self.lora_sentinel[self.logical_rank], lora_sent_bytes
                )
                torch.ops._C.sm70_hcx_init_sentinel_ar(
                    self.hb_sentinel[self.logical_rank], hb_sent_bytes
                )
            self.top1_seq = torch.zeros(1, device=device, dtype=torch.int32)
            self.col_ag_seq = torch.zeros(1, device=device, dtype=torch.int32)
            self.sq = torch.zeros(
                max(HCX_GROUPS * 80 * 8 * 4, 64 * 64 * 4),
                device=device,
                dtype=torch.float32,
            )
            self.dpart = torch.zeros(
                HCX_GROUPS * 80 * 8 * 96 * 4, device=device, dtype=torch.float32
            )
            self.bar = torch.zeros(5, device=device, dtype=torch.int32)
            self.seq = torch.zeros(2, device=device, dtype=torch.int32)
            torch.accelerator.synchronize()
        dist.barrier(group=group)
        logger.info_once(
            "NEUROMANCE SM70 HCX 1-hop runtime enabled (order=%s, full_mesh=%s).",
            tuple(order),
            self.full,
        )

    @property
    def enabled(self) -> bool:
        return self.reason is None

    def run_1hop(
        self,
        partial: torch.Tensor,
        hidden: torch.Tensor,
        injection: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        packed_1hop: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        secondary: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = partial.shape[0]
        p0_c = partial.contiguous()
        p1_c = None if secondary is None else secondary.contiguous()
        h_c = hidden.contiguous()
        inj_c = injection.contiguous()
        hidden_out = torch.empty_like(h_c)
        block = p0_c.new_empty((m, p0_c.shape[1]))
        injection_out = p0_c.new_empty((m, INJ))
        wd_fp16, inj_w, wu_fp16, wu_empty = packed_1hop
        op = torch.ops._C.sm70_hcx_h2048_1hop_out
        if m <= 64:
            op(
                p0_c,
                p1_c,
                h_c,
                inj_c,
                norm_weight,
                float(eps),
                wd_fp16,
                inj_w,
                wu_fp16,
                wu_empty,
                hidden_out,
                block,
                injection_out,
                self.sq,
                self.dpart,
                self.bar,
                self.seq,
                self.ar_sentinel,
                self.lora_sentinel,
                self.hb_sentinel,
                self.logical_rank,
                None,
                None,
                None,
                -1,
                False,
            )
            return hidden_out, block, injection_out
        for s in range(0, m, 64):
            e = min(s + 64, m)
            op(
                p0_c[s:e],
                None if p1_c is None else p1_c[s:e],
                h_c[s:e],
                inj_c[s:e],
                norm_weight,
                float(eps),
                wd_fp16,
                inj_w,
                wu_fp16,
                wu_empty,
                hidden_out[s:e],
                block[s:e],
                injection_out[s:e],
                self.sq,
                self.dpart,
                self.bar,
                self.seq,
                self.ar_sentinel,
                self.lora_sentinel,
                self.hb_sentinel,
                self.logical_rank,
                None,
                None,
                None,
                -1,
                False,
            )
        return hidden_out, block, injection_out

    def top1(self, pairs: torch.Tensor) -> torch.Tensor | None:
        if not self.enabled or not 1 <= pairs.shape[0] <= TOP1_ROWS:
            return None
        out = torch.empty(pairs.shape[0], dtype=torch.int64, device=pairs.device)
        torch.ops._C.sm70_top1x_out(
            out,
            pairs.float().contiguous(),
            self.top1_buffers,
            self.top1_seq,
            self.logical_rank,
        )
        return out


_RUNTIME: Sm70HcxRuntime | None = None


def current_hcx_runtime() -> Sm70HcxRuntime | None:
    return _RUNTIME


def get_hcx_runtime(device: torch.device) -> Sm70HcxRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        from vllm.distributed import get_tp_group

        _RUNTIME = Sm70HcxRuntime(get_tp_group().cpu_group, device)
    return _RUNTIME


def maybe_col_allgather(
    src: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor | None:
    """1-stage NVLink TP4 column AllGather [M, C] -> [M, 4*C] for FP16."""
    runtime = current_hcx_runtime()
    if (
        runtime is None
        or not runtime.enabled
        or not runtime.full
        or not src.is_cuda
        or src.dtype != torch.float16
        or src.ndim != 2
        or src.shape[0] < 1
        or src.shape[1] % 8 != 0
        or src.numel() > 131072
        or not hasattr(torch.ops._C, "sm70_hcx_col_allgather_out")
    ):
        return None
    src_c = src.contiguous()
    out_shape = (src_c.shape[0], src_c.shape[1] * 4)
    target = (
        out
        if (
            out is not None
            and out.shape == out_shape
            and out.dtype == torch.float16
            and out.device == src_c.device
            and out.is_contiguous()
        )
        else src_c.new_empty(out_shape)
    )
    torch.ops._C.sm70_hcx_col_allgather_out(
        target, src_c, runtime.col_ag_buffers, runtime.col_ag_seq, runtime.logical_rank
    )
    return target
