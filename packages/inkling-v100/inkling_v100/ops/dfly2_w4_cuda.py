# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 symmetric INT4-g32 HMMA.884 GEMM/GEMV loader for Inkling-2-Mini DFly2-KV V2."""

from __future__ import annotations

import importlib.util
import os
import pathlib
from typing import Any

_EXT: Any = None


def _ensure_cuda_in_path() -> None:
    if os.environ.get("CUDA_HOME"):
        return
    for cand in ("/usr/local/cuda-12.9", "/usr/local/cuda-12.8", "/usr/local/cuda-12", "/usr/local/cuda"):
        if (pathlib.Path(cand) / "bin" / "nvcc").exists():
            os.environ["CUDA_HOME"] = cand
            path = os.environ.get("PATH", "")
            bin_dir = str(pathlib.Path(cand) / "bin")
            if bin_dir not in path.split(os.pathsep):
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{path}" if path else bin_dir
            return


def _ext_dir() -> pathlib.Path:
    env_dir = os.environ.get("INKLING_V100_EXT_DIR")
    p = pathlib.Path(env_dir) if env_dir else (pathlib.Path(__file__).resolve().parents[1] / "_ext")
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_dfly2_w4_ext(verbose: bool = False) -> Any:
    global _EXT
    if _EXT is not None:
        return _EXT
    from ..sm70_build import load_sm70_cuda_ext

    csrc_dir = pathlib.Path(__file__).resolve().parents[1] / "csrc"
    csrc_path = csrc_dir / "dfly2_w4.cu"
    hdrs = [csrc_dir / "w4_g32_gemm.cuh", csrc_dir / "tp4_dp.cuh"]
    _EXT = load_sm70_cuda_ext(
        name="inkling_dfly2_w4",
        sources=[csrc_path],
        build_dir=_ext_dir() / "dfly2_w4",
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_70,code=sm_70",
            "-std=c++17",
            "--use_fast_math",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        watch_headers=hdrs,
        verbose=verbose,
    )
    return _EXT
