# SPDX-License-Identifier: Apache-2.0
"""Shard-local vocabulary argmax and Gumbel-max sampling for Inkling2 DFly2 (sm_70).

Avoids full-vocabulary TP all-gathers (201K logits) during greedy and probabilistic
drafting by reducing locally on each TP shard and exchanging only 8 exact-FP16-integer
words per request per step (64 bytes/req).
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

# FP16 words per (value, token) pair: 5 x 11 + 9 bits of FP64 value, 11 + 7 bits of token id.
WORDS = 8
ARGMAX_CHUNK = 1024


@triton.jit
def _winner(G, row, num_rows, WORLD: tl.constexpr, WP: tl.constexpr):
    """Token of the best pair over the ranks (ties: lowest rank / lowest token id)."""
    r = tl.arange(0, WP)
    m = r < WORLD
    p = G + (r * num_rows + row) * 8
    bits = tl.load(p, mask=m, other=0.0).to(tl.uint64)
    bits |= tl.load(p + 1, mask=m, other=0.0).to(tl.uint64) << 11
    bits |= tl.load(p + 2, mask=m, other=0.0).to(tl.uint64) << 22
    bits |= tl.load(p + 3, mask=m, other=0.0).to(tl.uint64) << 33
    bits |= tl.load(p + 4, mask=m, other=0.0).to(tl.uint64) << 44
    bits |= tl.load(p + 5, mask=m, other=0.0).to(tl.uint64) << 55
    value = tl.where(m, bits.to(tl.float64, bitcast=True), float("-inf"))
    token = tl.load(p + 6, mask=m, other=0.0).to(tl.int64)
    token |= tl.load(p + 7, mask=m, other=0.0).to(tl.int64) << 11
    _, best = tl.max(value, axis=0, return_indices=True)
    return tl.sum(tl.where(r == best, token, 0), axis=0)


@triton.jit
def _pick_pack_kernel(
    PART_V,
    PART_I,
    OUT,
    n_parts,
    num_rows,
    rank,
    NP: tl.constexpr,
    WORLD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, NP)
    m = c < n_parts
    v = tl.load(PART_V + row * n_parts + c, mask=m, other=float("-inf"))
    ids = tl.load(PART_I + row * n_parts + c, mask=m, other=0).to(tl.int64)
    best, j = tl.max(v, axis=0, return_indices=True)
    token = tl.sum(tl.where(c == j, ids, 0), axis=0).to(tl.uint64)
    bits = best.to(tl.float64).to(tl.uint64, bitcast=True)
    for r in tl.static_range(WORLD):
        dst = OUT + (r * num_rows + row) * 8
        mine = r == rank
        tl.store(dst, tl.where(mine, (bits & 0x7FF).to(tl.float16), 0.0))
        tl.store(dst + 1, tl.where(mine, ((bits >> 11) & 0x7FF).to(tl.float16), 0.0))
        tl.store(dst + 2, tl.where(mine, ((bits >> 22) & 0x7FF).to(tl.float16), 0.0))
        tl.store(dst + 3, tl.where(mine, ((bits >> 33) & 0x7FF).to(tl.float16), 0.0))
        tl.store(dst + 4, tl.where(mine, ((bits >> 44) & 0x7FF).to(tl.float16), 0.0))
        tl.store(dst + 5, tl.where(mine, (bits >> 55).to(tl.float16), 0.0))
        tl.store(dst + 6, tl.where(mine, (token & 0x7FF).to(tl.float16), 0.0))
        tl.store(dst + 7, tl.where(mine, (token >> 11).to(tl.float16), 0.0))


def pick_pack(
    part_v: torch.Tensor, part_i: torch.Tensor, rank: int, world: int
) -> torch.Tensor:
    """Pack per-shard best `(value, token)` into `(world, rows, 8)` exact FP16 integers."""
    rows, parts = part_v.shape
    assert part_v.is_contiguous() and part_i.is_contiguous() and part_i.dtype == torch.int32
    out = torch.empty((world, rows, WORDS), dtype=torch.float16, device=part_v.device)
    if rows:
        _pick_pack_kernel[(rows,)](
            part_v,
            part_i,
            out,
            parts,
            rows,
            rank,
            NP=triton.next_power_of_2(parts),
            WORLD=world,
            num_warps=8 if parts > 512 else 4,
        )
    return out


@triton.jit
def _unpack_kernel(G, OUT, num_rows, WORLD: tl.constexpr, WP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tl.store(OUT + row, _winner(G, row, num_rows, WORLD, WP))


def unpack_tokens(gathered: torch.Tensor) -> torch.Tensor:
    """Unpack `int64` winning token id per row from a reduced `(world, rows, 8)` stack."""
    world, rows, _ = gathered.shape
    assert gathered.is_contiguous() and gathered.dtype == torch.float16
    out = torch.empty(rows, dtype=torch.int64, device=gathered.device)
    if rows:
        _unpack_kernel[(rows,)](
            gathered,
            out,
            rows,
            WORLD=world,
            WP=triton.next_power_of_2(world),
            num_warps=1,
        )
    return out


@triton.jit
def _argmax_chunk_kernel(
    LOGITS,
    stride,
    PART_V,
    PART_I,
    num_valid,
    id_base,
    n_chunks,
    softcap,
    CHUNK: tl.constexpr,
    HAS_CAP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    cols = chunk * CHUNK + tl.arange(0, CHUNK)
    m = cols < num_valid
    x = tl.load(LOGITS + row * stride + cols, mask=m, other=0.0).to(tl.float32)
    if HAS_CAP:
        x = x / softcap
        x = tldevice.tanh(x)
        x = x * softcap
    x = tl.where(m, x, float("-inf"))
    value, idx = tl.max(x, axis=0, return_indices=True)
    tl.store(PART_V + row * n_chunks + chunk, value)
    tl.store(PART_I + row * n_chunks + chunk, id_base + chunk * CHUNK + idx)


def shard_argmax_parts(
    logits: torch.Tensor,
    softcap: float | None,
    num_valid: int,
    id_base: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local `(part_v, part_i)` chunks for greedy argmax over `(rows, shard)` logits."""
    rows, shard = logits.shape
    assert logits.stride(1) == 1 and id_base + shard < (1 << 18)
    n_chunks = triton.cdiv(shard, ARGMAX_CHUNK)
    part_v = torch.empty((rows, n_chunks), dtype=torch.float32, device=logits.device)
    part_i = torch.empty((rows, n_chunks), dtype=torch.int32, device=logits.device)
    if rows:
        _argmax_chunk_kernel[(rows, n_chunks)](
            logits,
            logits.stride(0),
            part_v,
            part_i,
            num_valid,
            id_base,
            n_chunks,
            softcap if softcap is not None else 1.0,
            CHUNK=ARGMAX_CHUNK,
            HAS_CAP=softcap is not None,
            num_warps=4,
        )
    return part_v, part_i


def shard_argmax(
    logits: torch.Tensor,
    softcap: float | None,
    num_valid: int,
    id_base: int,
    rank: int,
    world: int,
    all_reduce,
) -> torch.Tensor:
    """Shard-local greedy argmax over raw FP32 `(rows, shard)` logits without vocab all-gather."""
    part_v, part_i = shard_argmax_parts(logits, softcap, num_valid, id_base)
    packed = pick_pack(part_v, part_i, rank, world)
    if world > 1:
        packed = all_reduce(packed)
    return unpack_tokens(packed)


@triton.jit
def _sample_slot_chunk_kernel(
    LOGITS,
    stride,
    DENSE,
    dense_stride,
    REQ_SLOTS,
    ANCHOR_POS,
    TEMP,
    SEEDS,
    PART_V,
    PART_I,
    step,
    num_spec,
    num_valid,
    id_base,
    n_chunks,
    softcap,
    CHUNK: tl.constexpr,
    HAS_CAP: tl.constexpr,
    HAS_DENSE: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    cols = chunk * CHUNK + tl.arange(0, CHUNK)
    mask = cols < num_valid
    raw = tl.load(LOGITS + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    x = raw
    if HAS_CAP:
        x = tldevice.tanh(x / softcap) * softcap
    rs = tl.load(REQ_SLOTS + row).to(tl.int64)
    valid = rs >= 0
    temp = tl.load(TEMP + rs, mask=valid, other=0.0).to(tl.float32)
    if temp != 0.0:
        x = x / temp
    x = tl.where(mask, x, float("-inf"))
    if HAS_DENSE:
        tl.store(
            DENSE + (rs * num_spec + step) * dense_stride + cols,
            x,
            mask=mask & valid,
        )
    seed = tl.load(SEEDS + rs, mask=valid, other=0)
    pos = tl.load(ANCHOR_POS + row) + step
    keys = id_base + cols
    value, idx = gumbel_noised_argmax(
        x,
        keys,
        mask,
        seed,
        pos,
        temp,
        IS_DRAFTING=True,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    tl.store(PART_V + row * n_chunks + chunk, value)
    tl.store(PART_I + row * n_chunks + chunk, id_base + chunk * CHUNK + idx)


def shard_sample_slot_parts(
    logits: torch.Tensor,
    req_slots: torch.Tensor,
    anchor_pos: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    dense_local: torch.Tensor | None,
    step: int,
    num_spec: int,
    softcap: float | None,
    num_valid: int,
    id_base: int,
    use_fp64: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local `(part_v, part_i)` chunks + write `dense_local` for one DFly2 draft slot."""
    rows, shard = logits.shape
    assert logits.stride(1) == 1 and id_base + shard < (1 << 18)
    n_chunks = triton.cdiv(shard, ARGMAX_CHUNK)
    part_v = torch.empty(
        (rows, n_chunks),
        dtype=torch.float64 if use_fp64 else torch.float32,
        device=logits.device,
    )
    part_i = torch.empty((rows, n_chunks), dtype=torch.int32, device=logits.device)
    has_dense = dense_local is not None
    if rows:
        _sample_slot_chunk_kernel[(rows, n_chunks)](
            logits,
            logits.stride(0),
            dense_local if has_dense else logits,
            dense_local.stride(0) if has_dense else 0,
            req_slots,
            anchor_pos,
            temperature,
            seeds,
            part_v,
            part_i,
            int(step),
            int(num_spec),
            int(num_valid),
            int(id_base),
            n_chunks,
            float(softcap) if softcap is not None else 1.0,
            CHUNK=ARGMAX_CHUNK,
            HAS_CAP=softcap is not None,
            HAS_DENSE=has_dense,
            USE_FP64=use_fp64,
            num_warps=4,
        )
    return part_v, part_i


@triton.jit
def _silu_and_mul_kernel(X, Y, stride_x, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    gate = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X + row * stride_x + N + cols, mask=mask, other=0.0).to(tl.float32)
    silu = tl.div_rn(gate, 1.0 + tldevice.exp(-gate))
    tl.store(Y + row * N + cols, (silu * up).to(Y.dtype.element_ty), mask=mask)


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """`silu(gate) * up` in FP32, rounded once to `x.dtype`."""
    num_tokens, width = x.shape
    n = width // 2
    out = x.new_empty((num_tokens, n))
    if num_tokens:
        _silu_and_mul_kernel[(num_tokens, triton.cdiv(n, 1024))](
            x, out, x.stride(0), n, 1024, num_warps=4
        )
    return out
