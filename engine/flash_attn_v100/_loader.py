# SPDX-License-Identifier: Apache-2.0
"""AOT sm_70 extension loader for vendored `flash_attn_v100`."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

_CUDA_EXT: ModuleType | None = None
_PAGED_EXT: ModuleType | None = None


def load_flash_attn_v100_cuda() -> ModuleType:
    """Compile/load `flash_attn_v100_cuda` as a native `sm_70` extension."""
    global _CUDA_EXT
    if _CUDA_EXT is not None:
        return _CUDA_EXT

    from vllm.platforms.volta import load_sm70_ext

    csrc = Path(__file__).resolve().parent / "_csrc"
    kernel = csrc / "kernel"
    sources = [
        str(kernel / "fused_mha_api.cpp"),
        str(kernel / "fused_mha_forward.cu"),
        str(kernel / "fused_mha_forward_paged.cu"),
        str(kernel / "fp8_kv_bridge.cu"),
        str(kernel / "flash_decode_paged.cu"),
        str(kernel / "flash_decode_turboquant.cu"),
        str(kernel / "fused_mha_backward.cu"),
    ]
    _CUDA_EXT = load_sm70_ext(
        name="flash_attn_v100_cuda",
        sources=sources,
        extra_include_paths=[str(csrc / "include"), str(kernel)],
        extra_cuda_cflags=[
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
        ],
        is_python_module=True,
    )
    return _CUDA_EXT


def load_paged_kv_utils() -> ModuleType:
    """Compile/load `paged_kv_utils` as a native `sm_70` extension."""
    global _PAGED_EXT
    if _PAGED_EXT is not None:
        return _PAGED_EXT

    from vllm.platforms.volta import load_sm70_ext

    csrc = Path(__file__).resolve().parent / "_csrc"
    kernel = csrc / "kernel"
    _PAGED_EXT = load_sm70_ext(
        name="paged_kv_utils",
        sources=[str(kernel / "paged_to_contiguous.cu")],
        extra_include_paths=[str(kernel)],
        extra_cuda_cflags=[
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "--use_fast_math",
        ],
        is_python_module=True,
    )
    return _PAGED_EXT
