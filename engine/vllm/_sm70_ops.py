# SPDX-License-Identifier: Apache-2.0
"""Compatibility facade for SM70 QPN8/QPN2/QPN4 native ops (`vllm._sm70_ops`).

Plugins (`inkling-v100`, `q27fuse`) import `from vllm import _sm70_ops` to invoke
native Volta FP8 QPN8 / NVFP4 QPN2/QPN4 prepare and dequantize kernels. In
NEUROMANCE those kernels live in the standalone `_neuromance_sm70_qpn_C` Torch
extension loaded by `vllm.platforms.sm70_qpn.ensure_sm70_qpn_loaded()`.
"""

from __future__ import annotations

from typing import Any


def _qpn_ops() -> Any:
    from vllm.platforms.sm70_qpn import ensure_sm70_qpn_loaded

    return ensure_sm70_qpn_loaded()


def fp8_qpn8_prepare_sm70(qweight, scales):
    return _qpn_ops().fp8_qpn8_prepare_sm70(qweight, scales)


def fp8_qpn8_dequantize_sm70_out(out, codes, group_scales):
    return _qpn_ops().fp8_qpn8_dequantize_sm70_out(out, codes, group_scales)


def __getattr__(name: str) -> Any:
    ops = _qpn_ops()
    if hasattr(ops, name):
        return getattr(ops, name)
    raise AttributeError(f"module 'vllm._sm70_ops' has no attribute {name!r}")
