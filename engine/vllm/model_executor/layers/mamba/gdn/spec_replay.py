# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred commit of speculative GDN recurrent state on Volta (sm_70).

Stock MTP / DFlash verification stores the recurrent state after every verified
position in `num_speculative_tokens` extra state blocks per request, and the
next round reads the accepted one. With `spec_replay`, the SM70 CUDA verifier
instead reads the request's committed state, replays the previous round's
accepted tokens from a small per-request buffer (normalized k, v, decay, beta),
commits the result, and evaluates the current round without storing per-position
states. Requests then hold zero speculative state blocks, and replay adds zero
state traffic.

Each request owns two buffer sides: verification writes side `s` and replays
side `s ^ 1`; the host flips `s` once per verified step. Aligned prefix-cache
checkpoints are stored by the verification itself, at the in-round position
that completes a Mamba block.

A round ending exactly on a block boundary is the exception: its running state
lives in the block that ends there, and that slot must keep the committed state
the next round replays onto. Such a round stores no checkpoint; if all its
tokens are accepted, the next round starts on the boundary and stores the
replayed state to that block instead (`ckpt_token = -1`); otherwise the next
round still crosses the boundary and stores it in-round as usual.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from vllm import envs
from vllm.triton_utils import tl, triton

TMAX = 8  # native SM70 replay verifier's per-sequence token capacity
HEAD_DIM = 128

_STATE: SpecReplayState | None = None


def spec_replay_enabled(vllm_config) -> bool:
    """Whether Volta SM70 GDN speculative states are committed by replay."""
    if vllm_config is None:
        return False
    override = (os.environ.get("NEUROMANCE_GDN_SPEC_REPLAY") or "1").strip().lower()
    if override in ("0", "false", "no", "off"):
        return False
    cache_cfg = getattr(vllm_config, "cache_config", None)
    if cache_cfg is None or getattr(cache_cfg, "use_replayssm", False):
        return False
    if envs.VLLM_BATCH_INVARIANT:
        return False
    mamba_cfg = getattr(vllm_config, "mamba_config", None)
    if mamba_cfg is not None and getattr(
        mamba_cfg, "enable_stochastic_rounding", False
    ):
        return False
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None or getattr(spec, "method", None) not in ("mtp", "dflash"):
        return False
    num_spec = int(getattr(vllm_config, "num_spec_tokens_for_verification", 0) or 0)
    if not (0 < num_spec < TMAX):
        return False

    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None or getattr(model_cfg, "dtype", None) != torch.float16:
        return False
    hf_text = getattr(model_cfg, "hf_text_config", None)
    if hf_text is None:
        return False
    if (
        getattr(hf_text, "linear_key_head_dim", None) != HEAD_DIM
        or getattr(hf_text, "linear_value_head_dim", None) != HEAD_DIM
        or getattr(hf_text, "linear_allow_neg_eigval", False)
    ):
        return False

    from vllm.platforms import current_platform
    from vllm.platforms.sm70_qsa import ensure_sm70_qsa_loaded, is_sm70_qsa_enabled
    from vllm.platforms.volta import is_volta_gpu

    if not (current_platform.is_cuda() and is_volta_gpu() and is_sm70_qsa_enabled()):
        return False
    try:
        ensure_sm70_qsa_loaded()
    except Exception:
        return False
    return hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "sm70_gdn_verify_out")


def get_spec_replay_state() -> SpecReplayState | None:
    return _STATE


def set_spec_replay_state(state: SpecReplayState | None) -> None:
    global _STATE
    _STATE = state


class SpecReplayState:
    """Per-request replay bookkeeping shared by every GDN layer."""

    def __init__(
        self, max_reqs: int, max_rows: int, num_groups: int, device: torch.device
    ):
        i32 = {"dtype": torch.int32, "device": device}
        self.max_reqs = max_reqs
        self.max_rows = max_rows
        self.num_groups = num_groups
        # Per request: accepted count of its last verification, whether its
        # last step verified, and its current buffer side.
        self.accepted = torch.ones(max_reqs, **i32)
        self.verified = torch.zeros(max_reqs, **i32)
        self.side = torch.zeros(max_reqs, **i32)
        # Per verification row (compacted like the GDN speculative rows).
        self.spec_replay = torch.zeros(max_rows, **i32)
        self.spec_map = torch.zeros(max_rows, **i32)
        self.spec_ckpt_token = torch.full((max_rows,), -1, **i32)
        self.spec_ckpt_slot = torch.full((num_groups, max_rows), -1, **i32)
        # Per non-speculative row (all ~spec rows in batch order): commit-only replay.
        self.plain_replay = torch.zeros(max_rows, **i32)
        self.plain_map = torch.zeros(max_rows, **i32)
        self.plain_ckpt_token = torch.full((max_rows,), -1, **i32)
        self.plain_ckpt_slot = torch.full((num_groups, max_rows), -1, **i32)
        self.empty_starts = torch.zeros(max_rows + 1, **i32)
        self._dummy_bt_ptrs = torch.zeros(1, dtype=torch.int64, device=device)
        self._rows_host_ring = [
            torch.empty(2 * max_rows, dtype=torch.int32, pin_memory=True)
            for _ in range(4)
        ]
        self._rows_ring_idx = 0
        self._rows = torch.empty(2 * max_rows, **i32)
        self.group_of: dict[str, int] = {}
        self._buffers: dict[str, torch.Tensor] = {}

    def layer_buffer(self, layer: str, k_heads: int, v_heads: int, device):
        buffer = self._buffers.get(layer)
        if buffer is None:
            seq = TMAX * (k_heads * HEAD_DIM + v_heads * HEAD_DIM + 2 * v_heads)
            buffer = torch.zeros(
                2 * self.max_reqs * seq, dtype=torch.float32, device=device
            )
            self._buffers[layer] = buffer
        return buffer

    def reset_request(self, req_index: int) -> None:
        self.verified[req_index] = 0
        self.accepted[req_index] = 1

    def clear_step_tables(self) -> None:
        """Reset per-step replay tables to neutral no-op values (e.g. graph capture)."""
        self.spec_replay.zero_()
        self.spec_map.zero_()
        self.spec_ckpt_token.fill_(-1)
        self.spec_ckpt_slot.fill_(-1)
        self.plain_replay.zero_()
        self.plain_map.zero_()
        self.plain_ckpt_token.fill_(-1)
        self.plain_ckpt_slot.fill_(-1)

    def prepare(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_computed_tokens: torch.Tensor,
        num_draft_tokens_per_req: np.ndarray | None,
        is_prefilling: np.ndarray | None,
        num_reqs: int,
        block_table_ptrs: torch.Tensor | None,
        block_table_stride: int,
        mamba_block_size: int,
        decode_ckpt_slots: torch.Tensor | None = None,
    ) -> None:
        """Fill this step's row tables before the forward pass (eager)."""
        if num_reqs == 0:
            return
        if mamba_block_size > 0 and mamba_block_size <= TMAX:
            raise ValueError(
                f"GDN speculative replay requires mamba_block_size > {TMAX}, "
                f"got {mamba_block_size}."
            )
        drafts = (
            np.zeros(num_reqs, dtype=np.int64)
            if num_draft_tokens_per_req is None
            else np.asarray(num_draft_tokens_per_req[:num_reqs])
        )
        spec = drafts > 0
        if is_prefilling is not None:
            spec &= ~np.asarray(is_prefilling[:num_reqs], dtype=bool)
        spec_rows = np.flatnonzero(spec)
        plain_rows = np.flatnonzero(~spec)
        num_spec, num_plain = spec_rows.size, plain_rows.size
        rows_host = self._rows_host_ring[self._rows_ring_idx]
        self._rows_ring_idx = (self._rows_ring_idx + 1) & 3
        rows_np = rows_host.numpy()
        rows_np[:num_spec] = spec_rows
        rows_np[self.max_rows : self.max_rows + num_plain] = plain_rows
        self._rows.copy_(rows_host, non_blocking=True)
        block = triton.next_power_of_2(max(self.max_rows, 16))
        bt_ptrs = (
            block_table_ptrs
            if (block_table_ptrs is not None and block_table_ptrs.numel() > 0)
            else self._dummy_bt_ptrs
        )
        num_groups = int(bt_ptrs.numel()) if mamba_block_size > 0 else 0
        has_decode_ckpt = decode_ckpt_slots is not None and mamba_block_size >= 128
        _prepare_replay_rows_kernel[(2,)](
            self._rows,
            idx_mapping,
            query_start_loc,
            num_computed_tokens,
            self.accepted,
            self.verified,
            self.side,
            self.spec_replay,
            self.spec_map,
            self.spec_ckpt_token,
            self.spec_ckpt_slot,
            self.plain_replay,
            self.plain_map,
            self.plain_ckpt_slot,
            bt_ptrs,
            block_table_stride,
            decode_ckpt_slots if has_decode_ckpt else self.spec_ckpt_slot,
            num_spec,
            num_plain,
            MAX_ROWS=self.max_rows,
            NUM_GROUPS=num_groups,
            MAMBA_BLOCK_SIZE=mamba_block_size,
            BLOCK=block,
            HAS_DECODE_CKPT=has_decode_ckpt,
            DECODE_CKPT_MAX_REQS=(
                int(decode_ckpt_slots.shape[1]) if decode_ckpt_slots is not None else 0
            ),
        )

    def record_accepted(self, idx_mapping: torch.Tensor, accepted: torch.Tensor):
        """Snapshot each request's accepted count before align bookkeeping
        rewrites it for the conv state."""
        num_reqs = idx_mapping.numel()
        if num_reqs:
            _record_accepted_kernel[(num_reqs,)](idx_mapping, accepted, self.accepted)


@triton.jit
def _record_accepted_kernel(idx_mapping_ptr, src_ptr, dst_ptr):
    row = tl.program_id(0)
    req = tl.load(idx_mapping_ptr + row)
    if req >= 0:
        tl.store(dst_ptr + req, tl.load(src_ptr + req))


@triton.jit(do_not_specialize_on_alignment=["num_spec"])
def _prepare_replay_rows_kernel(
    rows_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    num_computed_ptr,
    accepted_ptr,
    verified_ptr,
    side_ptr,
    spec_replay_ptr,
    spec_map_ptr,
    spec_ckpt_token_ptr,
    spec_ckpt_slot_ptr,
    plain_replay_ptr,
    plain_map_ptr,
    plain_ckpt_slot_ptr,
    block_table_ptrs_ptr,
    block_table_stride,
    decode_ckpt_slots_ptr,
    num_spec,
    num_plain,
    MAX_ROWS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DECODE_CKPT: tl.constexpr = False,
    DECODE_CKPT_MAX_REQS: tl.constexpr = 0,
):
    which = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    in_table = offsets < MAX_ROWS
    if which == 0:
        live = offsets < num_spec
        rows = tl.load(rows_ptr + offsets, mask=live, other=0)
        req = tl.load(idx_mapping_ptr + rows, mask=live, other=-1)
        valid = live & (req >= 0)
        safe_req = tl.where(valid, req, 0)
        verified = tl.load(verified_ptr + safe_req, mask=valid, other=0)
        accepted = tl.load(accepted_ptr + safe_req, mask=valid, other=0)
        replay = tl.where(valid & (verified != 0), accepted, 0)
        side = tl.load(side_ptr + safe_req, mask=valid, other=0) ^ 1
        tl.store(side_ptr + safe_req, side, mask=valid)
        tl.store(verified_ptr + safe_req, 1, mask=valid)
        tl.store(spec_replay_ptr + offsets, replay, mask=in_table)
        tl.store(
            spec_map_ptr + offsets,
            tl.where(valid, 2 * safe_req + side, 0),
            mask=in_table,
        )
        if MAMBA_BLOCK_SIZE > 0 and NUM_GROUPS > 0:
            computed = tl.load(num_computed_ptr + safe_req, mask=valid, other=0)
            start = tl.load(query_start_loc_ptr + rows, mask=valid, other=0)
            end = tl.load(query_start_loc_ptr + rows + 1, mask=valid, other=0)
            boundary = ((computed + end - start) // MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE
            ends_on_boundary = ((computed + end - start) % MAMBA_BLOCK_SIZE) == 0
            has_full_ckpt = valid & (boundary > computed) & (ends_on_boundary == 0)
            at_start = (
                valid
                & (replay > 0)
                & (computed > 0)
                & ((computed % MAMBA_BLOCK_SIZE) == 0)
            )
            has_ckpt = has_full_ckpt | at_start
            ckpt_token = tl.where(has_full_ckpt, boundary - 1 - computed, -1)
            tl.store(spec_ckpt_token_ptr + offsets, ckpt_token, mask=in_table)
            column = tl.where(
                has_full_ckpt,
                boundary // MAMBA_BLOCK_SIZE - 1,
                computed // MAMBA_BLOCK_SIZE - 1,
            )
            for group in tl.static_range(NUM_GROUPS):
                table = tl.load(block_table_ptrs_ptr + group).to(
                    tl.pointer_type(tl.int32)
                )
                slot = tl.load(
                    table + safe_req * block_table_stride + column,
                    mask=has_ckpt,
                    other=-1,
                )
                tl.store(
                    spec_ckpt_slot_ptr + group * MAX_ROWS + offsets,
                    tl.where(has_ckpt, slot, -1),
                    mask=in_table,
                )
        else:
            tl.store(spec_ckpt_token_ptr + offsets, -1, mask=in_table)
    else:
        live = offsets < num_plain
        rows = tl.load(rows_ptr + MAX_ROWS + offsets, mask=live, other=0)
        req = tl.load(idx_mapping_ptr + rows, mask=live, other=-1)
        valid = live & (req >= 0)
        safe_req = tl.where(valid, req, 0)
        verified = tl.load(verified_ptr + safe_req, mask=valid, other=0)
        accepted = tl.load(accepted_ptr + safe_req, mask=valid, other=0)
        replay = tl.where(valid & (verified != 0), accepted, 0)
        side = tl.load(side_ptr + safe_req, mask=valid, other=0)
        tl.store(verified_ptr + safe_req, 0, mask=valid)
        tl.store(plain_replay_ptr + offsets, replay, mask=in_table)
        # No current tokens: replay the side the last verification wrote.
        tl.store(
            plain_map_ptr + offsets,
            tl.where(valid, 2 * safe_req + (side ^ 1), 0),
            mask=in_table,
        )
        if MAMBA_BLOCK_SIZE > 0 and NUM_GROUPS > 0:
            computed = tl.load(num_computed_ptr + safe_req, mask=valid, other=0)
            at_start = (
                valid
                & (replay > 0)
                & (computed > 0)
                & ((computed % MAMBA_BLOCK_SIZE) == 0)
            )
            column = computed // MAMBA_BLOCK_SIZE - 1
            for group in tl.static_range(NUM_GROUPS):
                table = tl.load(block_table_ptrs_ptr + group).to(
                    tl.pointer_type(tl.int32)
                )
                slot = tl.load(
                    table + safe_req * block_table_stride + column,
                    mask=at_start,
                    other=-1,
                )
                tl.store(
                    plain_ckpt_slot_ptr + group * MAX_ROWS + offsets,
                    tl.where(at_start, slot, -1),
                    mask=in_table,
                )
