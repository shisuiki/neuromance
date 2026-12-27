"""NEUROMANCE 3-tier hybrid KV cache offloading plugin (vLLM & 1Cat-vLLM).

Registers both canonical NEUROMANCE names and backward-compatible Honeycomb aliases:
  - OffloadingSpec:  ``NeuromanceTieredOffloadingSpec`` (alias ``HoneycombTieredOffloadingSpec``)
  - SecondaryTier:   ``neuromance_flash_ring`` / ``honeycomb_flash_ring`` (O_DIRECT NVMe ring)
  - SecondaryTier:   ``neuromance_shm_ring`` / ``honeycomb_shm_ring`` (zero-syscall /dev/shm mmap ring)
"""

from __future__ import annotations

import logging

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)

_REGISTERED = False


def register() -> None:
    """Register NEUROMANCE offloading spec and Flash/SHM Ring secondary tiers (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return

    try:
        from vllm.v1.kv_offload.factory import OffloadingSpecFactory
        from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
    except Exception as exc:
        logger.debug("neuromance_kv: vLLM kv_offload factories unavailable: %s", exc)
        return

    for spec_name, cls_name in (
        ("NeuromanceTieredOffloadingSpec", "NeuromanceTieredOffloadingSpec"),
        ("HoneycombTieredOffloadingSpec", "HoneycombTieredOffloadingSpec"),
    ):
        if spec_name not in OffloadingSpecFactory._registry:
            OffloadingSpecFactory.register_spec(
                spec_name,
                "neuromance_kv.offload_spec",
                cls_name,
            )

    for tier_name, cls_name in (
        ("neuromance_flash_ring", "NeuromanceFlashRingTier"),
        ("neuromance_shm_ring", "NeuromanceShmRingTier"),
        ("honeycomb_flash_ring", "HoneycombFlashRingTier"),
        ("honeycomb_shm_ring", "HoneycombShmRingTier"),
    ):
        if tier_name not in SecondaryTierFactory._registry:
            SecondaryTierFactory.register_tier(
                tier_name,
                "neuromance_kv.flash_ring",
                cls_name,
            )

    try:
        from .pd_api_hook import install_pd_decode_api_hook

        install_pd_decode_api_hook()
    except Exception as exc:
        logger.debug("neuromance_kv: pd_api_hook skipped: %s", exc)

    _REGISTERED = True
    logger.info(
        "neuromance_kv: registered NeuromanceTieredOffloadingSpec, "
        "neuromance_flash_ring, neuromance_shm_ring, and PD API hook (with honeycomb_* aliases)"
    )
