# SPDX-License-Identifier: Apache-2.0
"""Flash-V100 ops facade (`flash_v100.ops`) backed by `flash_attn_v100`."""

from __future__ import annotations


def get_flash_ops():
    import flash_attn_v100

    return (
        flash_attn_v100.flash_attn_func,
        flash_attn_v100.flash_attn_decode_paged,
        flash_attn_v100.flash_attn_prefill_paged,
    )
