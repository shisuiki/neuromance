# SPDX-License-Identifier: Apache-2.0
"""KV cache layout helper bridging vLLM 0.35.0 4D and 1Cat 5D paged KV layouts."""

from __future__ import annotations

import torch


def split_paged_kv_cache(kv_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return zero-copy `(k_cache, v_cache)` views of shape `[num_blocks, block_size, num_kv_heads, head_size]`."""
    if kv_cache.ndim == 5:
        # Legacy 1Cat 5D layout: [2, num_blocks, block_size, num_kv_heads, head_size]
        # or [num_blocks, 2, block_size, num_kv_heads, head_size]
        if kv_cache.shape[0] == 2:
            return kv_cache[0], kv_cache[1]
        if kv_cache.shape[1] == 2:
            return kv_cache[:, 0], kv_cache[:, 1]
    if kv_cache.ndim == 4:
        # vLLM 0.35.0 unified 4D layout: [num_blocks, num_kv_heads, block_size, 2 * head_size]
        # Reinterpret each block's contiguous storage as two contiguous [page, Hkv, hs] halves
        # separated by half_slab = page * Hkv * hs (preserving stride(0) >= 2 * half_slab),
        # matching 1Cat's 5D [num_blocks, 2, page, Hkv, hs] contract required by sm_70 KV plugins.
        num_blocks, nkv, page, two_hs = kv_cache.shape
        hs = two_hs // 2
        half_slab = page * nkv * hs
        s0 = kv_cache.stride(0)
        if s0 >= 2 * half_slab:
            base_off = kv_cache.storage_offset()
            strides = (s0, nkv * hs, hs, 1)
            shape = (num_blocks, page, nkv, hs)
            k_view = torch.as_strided(kv_cache, shape, strides, storage_offset=base_off)
            v_view = torch.as_strided(
                kv_cache, shape, strides, storage_offset=base_off + half_slab
            )
            return k_view, v_view
        return kv_cache.transpose(1, 2).split(hs, dim=-1)
    raise ValueError(f"Unsupported paged kv_cache shape: {tuple(kv_cache.shape)}")


def has_prefix_context(attn_metadata) -> bool:
    """Return True if any sequence has KV context before current query tokens."""
    query_start_loc_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    seq_lens_cpu = getattr(attn_metadata, "seq_lens_cpu", None)
    if query_start_loc_cpu is not None and seq_lens_cpu is not None:
        query_lens = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        return bool(torch.any(query_lens != seq_lens_cpu).item())

    query_lens = attn_metadata.query_start_loc[1:] - attn_metadata.query_start_loc[:-1]
    return not torch.equal(query_lens, attn_metadata.seq_lens)


def metadata_expects_more_query_tokens_than_available(
    attn_metadata,
    available_query_tokens: int,
) -> bool:
    """Return True when per-layer Q/K/V tensors are shorter than query metadata."""
    query_start_loc_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    query_start_loc = (
        query_start_loc_cpu
        if query_start_loc_cpu is not None
        else attn_metadata.query_start_loc
    )
    if len(query_start_loc) <= 1:
        return False
    expected_query_tokens = int(query_start_loc[-1].item())
    return available_query_tokens < expected_query_tokens


def normalize_query_start_loc_for_available_tokens(
    query_start_loc: torch.Tensor,
    available_query_tokens: int,
) -> torch.Tensor:
    """Project metadata query spans onto the tokens actually present in Q/K/V."""
    num_seqs = len(query_start_loc) - 1
    if num_seqs <= 0:
        return query_start_loc

    expected_query_tokens = int(query_start_loc[-1].item())
    if available_query_tokens >= expected_query_tokens:
        return query_start_loc

    if available_query_tokens <= 0:
        return query_start_loc.new_zeros(query_start_loc.shape)

    if num_seqs == 1:
        return query_start_loc.new_tensor([0, available_query_tokens])

    if available_query_tokens == num_seqs:
        return torch.arange(
            num_seqs + 1,
            dtype=query_start_loc.dtype,
            device=query_start_loc.device,
        )

    if available_query_tokens % num_seqs == 0:
        q_per_seq = available_query_tokens // num_seqs
        orig_query_lens = query_start_loc[1:] - query_start_loc[:-1]
        if int(orig_query_lens.min().item()) >= q_per_seq:
            return torch.arange(
                0,
                available_query_tokens + 1,
                q_per_seq,
                dtype=query_start_loc.dtype,
                device=query_start_loc.device,
            )

    raise RuntimeError(
        "FLASH_ATTN_V100 received fewer layer query tokens than query metadata "
        "describes, and the per-sequence live-token layout could not be "
        "reconstructed safely."
    )
