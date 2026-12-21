# SPDX-License-Identifier: Apache-2.0
"""Volta (`sm_70`) QSA (prep, dense, indexer, device history) AOT kernel loader."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms.volta import find_csrc_root, is_volta_gpu, load_sm70_ext

logger = init_logger(__name__)

_EXT_NAME = "_neuromance_sm70_qsa_C"
_LOAD_LOCK = threading.Lock()
_LOADED = False


def is_sm70_qsa_enabled() -> bool:
    flag = os.environ.get("NEUROMANCE_SM70_QSA", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_volta_gpu()


def ensure_sm70_qsa_loaded() -> Any:
    """Compile (AOT once per ABI) and load `_neuromance_sm70_qsa_C`."""
    global _LOADED
    if _LOADED and hasattr(torch.ops, "vllm_sm70_qsa_indexer"):
        return torch.ops._C

    with _LOAD_LOCK:
        if _LOADED and hasattr(torch.ops, "vllm_sm70_qsa_indexer"):
            return torch.ops._C

        csrc = find_csrc_root()
        qsa_dir = csrc / "sm70_qsa"
        sources = [
            qsa_dir / "sm70_qsa_bindings.cpp",
            qsa_dir / "qsa_prep_sm70.cu",
            qsa_dir / "qsa_dense_sm70.cu",
            qsa_dir / "qsa_indexer_sm70.cu",
            qsa_dir / "qsa_device_history_sm70.cu",
            qsa_dir / "qsa_lexicographic_topk_sm70.cu",
            qsa_dir / "gdn_verify_sm70.cu",
        ]
        watch_headers = [
            csrc / "sm70_volta_check.h",
            qsa_dir / "qsa_lexicographic_topk.cuh",
        ]
        logger.info_once(
            "Loading NEUROMANCE native sm_70 QSA extension (%s)",
            _EXT_NAME,
        )
        load_sm70_ext(
            name=_EXT_NAME,
            sources=sources,
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_70,code=sm_70",
                "-lineinfo",
                "--use_fast_math",
                "-DNEUROMANCE_SM70_QSA_COMBINED",
            ],
            extra_cflags=["-O3", "-DNEUROMANCE_SM70_QSA_COMBINED"],
            extra_include_paths=[qsa_dir, csrc],
            watch_headers=watch_headers,
            is_python_module=False,
        )
        _LOADED = True
        return torch.ops._C
