# SPDX-License-Identifier: Apache-2.0
"""Volta (`sm_70`) fused TP4 row-push All-Reduce + FP32 Residual Add + Gemma RMSNorm."""

from __future__ import annotations

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.platforms.sm70_comm import ensure_sm70_comm_loaded, is_sm70_comm_enabled

logger = init_logger(__name__)

_ARN_HIDDEN = 5120
_ARN_MAX_M = 64


class Sm70Tp4ArnCommunicator:
    """Lazily initialized TP4 2-slot NaN-sentinel IPC mailbox for M=1..64, H=5120."""

    def __init__(
        self,
        *,
        cpu_group: dist.ProcessGroup,
        device: torch.device,
        rank_in_group: int,
        world_size: int,
    ) -> None:
        self.cpu_group = cpu_group
        self.device = device
        self.rank_in_group = int(rank_in_group)
        self.world_size = int(world_size)
        self._ctx: int = 0
        self._failed: bool = False
        self._logged: bool = False

    def _ensure_ready(self) -> bool:
        if self._ctx != 0:
            return True
        if self._failed or self.world_size != 4 or not is_sm70_comm_enabled():
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            ops = ensure_sm70_comm_loaded()
            if not hasattr(ops, "sm70_tp4_arn_init"):
                self._failed = True
                return False
            with torch.cuda.device(self.device):
                mine = int(ops.sm70_tp4_arn_alloc_buf())
                my_handle = ops.sm70_tp4_arn_ipc_handle(mine)
                handles: list[torch.Tensor | None] = [None] * self.world_size
                dist.all_gather_object(handles, my_handle, group=self.cpu_group)
                ptrs = [
                    mine if r == self.rank_in_group else int(ops.sm70_tp4_arn_ipc_open(handles[r]))
                    for r in range(self.world_size)
                ]
                self._ctx = int(ops.sm70_tp4_arn_init(ptrs, self.rank_in_group))
            if self.rank_in_group == 0:
                logger.info(
                    "SM70 fused TP4 AR+GemmaRMSNorm mailbox active "
                    "(M=1..%d, H=%d, 5.0 MiB/rank, graph-safe).",
                    _ARN_MAX_M,
                    _ARN_HIDDEN,
                )
            return True
        except Exception as exc:
            self._failed = True
            logger.warning("SM70 fused TP4 AR+GemmaRMSNorm init failed (%r); falling back.", exc)
            return False

    def can_use(
        self,
        input_: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        if self._failed or self.world_size != 4:
            return False
        if (
            input_.ndim != 2
            or not (1 <= int(input_.shape[0]) <= _ARN_MAX_M)
            or int(input_.shape[1]) != _ARN_HIDDEN
            or input_.dtype != torch.float16
            or not input_.is_cuda
            or not input_.is_contiguous()
            or (input_.data_ptr() & 15) != 0
        ):
            return False
        if (
            residual.shape != input_.shape
            or residual.dtype not in (torch.float32, torch.float16)
            or not residual.is_contiguous()
            or (residual.data_ptr() & 15) != 0
        ):
            return False
        if (
            weight.numel() != _ARN_HIDDEN
            or weight.dtype not in (torch.float16, torch.float32)
            or not weight.is_contiguous()
            or (weight.data_ptr() & 15) != 0
        ):
            return False
        return self._ensure_ready()

    def run(
        self,
        input_: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty_like(input_)
        res_out = torch.empty(input_.shape, dtype=torch.float32, device=input_.device)
        torch.ops._C.sm70_tp4_arn_run(
            self._ctx,
            input_,
            residual,
            weight,
            float(epsilon),
            out,
            res_out,
        )
        if not self._logged and self.rank_in_group == 0:
            self._logged = True
            logger.info(
                "SM70 fused TP4 AR+GemmaRMSNorm first call (M=%d, res=%s, w=%s).",
                int(input_.shape[0]),
                residual.dtype,
                weight.dtype,
            )
        return out, res_out
