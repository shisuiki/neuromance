# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AOT/JIT loader for NEUROMANCE native sm_70 GGML CUDA kernels."""

from __future__ import annotations

import threading
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms.volta import find_csrc_root, load_sm70_ext

logger = init_logger(__name__)

_LOAD_LOCK = threading.Lock()
_LOADED = False
_EXT_NAME = "_neuromance_sm70_gguf_C"


def ensure_sm70_gguf_loaded() -> Any:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_gguf_C`."""
    global _LOADED
    if _LOADED and hasattr(torch.ops._C, "ggml_dequantize"):
        return torch.ops._C

    with _LOAD_LOCK:
        if _LOADED and hasattr(torch.ops._C, "ggml_dequantize"):
            return torch.ops._C

        csrc = find_csrc_root()
        gguf_dir = csrc / "sm70_gguf"
        sources = [
            gguf_dir / "sm70_gguf_bindings.cpp",
            gguf_dir / "sm70_gguf_kernels.cu",
        ]
        watch_headers = [
            gguf_dir / "ggml-common.h",
            gguf_dir / "vecdotq.cuh",
            gguf_dir / "dequantize.cuh",
            gguf_dir / "mmvq.cuh",
            gguf_dir / "mmq.cuh",
            gguf_dir / "moe.cuh",
            gguf_dir / "moe_vec.cuh",
        ]
        logger.info_once(
            "Loading NEUROMANCE native sm_70 GGML extension (%s)",
            _EXT_NAME,
        )
        load_sm70_ext(
            name=_EXT_NAME,
            sources=sources,
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_70,code=sm_70",
                "--use_fast_math",
            ],
            extra_cflags=["-O3"],
            extra_include_paths=[gguf_dir, csrc],
            watch_headers=watch_headers,
            is_python_module=False,
        )
        _LOADED = True
        return torch.ops._C
