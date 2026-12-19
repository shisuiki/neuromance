# SPDX-License-Identifier: Apache-2.0
"""Volta (sm_70) native Marlin GEMM & weight-repack loader for NEUROMANCE.

On Tesla V100 (`sm_70`), upstream vLLM's prebuilt `_C` Marlin kernels target
`sm_75+` (`mma.sync`), which under `volta-forever` triggers heavy PTX/SASS
emulation on FP8 (~11.7k emulated instructions, -94% prefill throughput) and
exceeds Volta's 255-register limit on `M>=128` NVFP4 (`cudaErrorInvalidPtx`).

This module lazily compiles and loads the native `HMMA.884` `sm_70` Marlin
extension (`_neuromance_sm70_marlin_C`) via `vllm.platforms.volta.load_sm70_ext`
when running on Volta, while leaving non-Volta GPUs (`sm_75+`, e.g. RTX 4090)
completely on upstream `torch.ops._C`.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path

import torch

from vllm.platforms.volta import is_volta_gpu, load_sm70_ext

logger = logging.getLogger(__name__)

_EXT_NAME = "_neuromance_sm70_marlin_C"
_LOADED = False
_LOAD_FAILED = False


def is_sm70_marlin_enabled() -> bool:
    """Return True when native `sm_70` Marlin should handle Marlin ops."""
    disabled = (
        os.environ.get("NEUROMANCE_DISABLE_SM70_MARLIN") or ""
    ).strip().lower()
    if disabled in ("1", "true", "yes", "on"):
        return False
    return is_volta_gpu()


def _find_cutlass_include() -> list[str]:
    paths: list[str] = []
    env_inc = os.environ.get("CUTLASS_INCLUDE_DIR")
    if env_inc and os.path.isdir(env_inc):
        paths.append(env_inc)

    try:
        import flashinfer

        fi_cutlass = Path(flashinfer.__file__).resolve().parent / "data" / "cutlass" / "include"
        if fi_cutlass.is_dir():
            paths.append(str(fi_cutlass))
    except Exception:
        pass

    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "csrc" / "cutlass" / "include",
        repo_root / "third_party" / "cutlass" / "include",
        Path("/usr/include/cutlass"),
    ):
        if cand.is_dir():
            paths.append(str(cand))

    return paths


def _csrc_root() -> Path:
    # engine/vllm/platforms/sm70_marlin.py -> engine/csrc
    return Path(__file__).resolve().parents[2] / "csrc"


def ensure_sm70_marlin_loaded() -> bool:
    """Ensure `_neuromance_sm70_marlin_C` is compiled and registered in `torch.ops`."""
    global _LOADED, _LOAD_FAILED
    if _LOADED:
        return True
    if _LOAD_FAILED or not is_sm70_marlin_enabled():
        return False
    if hasattr(torch.ops, _EXT_NAME) and hasattr(
        getattr(torch.ops, _EXT_NAME), "marlin_gemm"
    ):
        _LOADED = True
        return True

    csrc = _csrc_root()
    marlin_dir = csrc / "quantization" / "marlin"
    bindings = marlin_dir / "sm70_marlin_bindings.cpp"
    cu_sources = sorted(marlin_dir.glob("sm70_*.cu"))
    if not bindings.is_file() or not cu_sources:
        logger.warning(
            "NEUROMANCE sm_70 Marlin sources not found under %s; falling back to _C.",
            marlin_dir,
        )
        _LOAD_FAILED = True
        return False

    sources = [str(bindings)] + [str(p) for p in cu_sources]
    include_paths = [
        str(marlin_dir / "sm70_inc"),
        str(csrc),
        str(marlin_dir),
        *_find_cutlass_include(),
    ]
    defines = ["-DMARLIN_NAMESPACE_NAME=marlin", "-DVLLM_SM70_MARLIN=1"]

    try:
        load_sm70_ext(
            name=_EXT_NAME,
            sources=sources,
            extra_include_paths=include_paths,
            extra_cflags=defines,
            extra_cuda_cflags=[
                *defines,
                "--expt-relaxed-constexpr",
                "--use_fast_math",
            ],
            is_python_module=False,
        )
        _LOADED = True
        logger.info("NEUROMANCE native sm_70 Marlin extension loaded.")
        return True
    except Exception:
        logger.exception("Failed to build/load %s; falling back to _C.", _EXT_NAME)
        _LOAD_FAILED = True
        return False


@functools.lru_cache(maxsize=8)
def _empty_perm(device_index: int) -> torch.Tensor:
    return torch.empty(0, dtype=torch.int32, device=torch.device("cuda", device_index))


def sm70_gptq_marlin_repack(
    b_q_weight: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
) -> torch.Tensor:
    if not ensure_sm70_marlin_loaded():
        return torch.ops._C.gptq_marlin_repack(b_q_weight, size_k, size_n, num_bits)
    perm = _empty_perm(b_q_weight.device.index or 0)
    return torch.ops._neuromance_sm70_marlin_C.gptq_marlin_repack(
        b_q_weight, perm, size_k, size_n, num_bits, False
    )


def sm70_awq_marlin_repack(
    b_q_weight: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
) -> torch.Tensor:
    if not ensure_sm70_marlin_loaded():
        return torch.ops._C.awq_marlin_repack(b_q_weight, size_k, size_n, num_bits)
    return torch.ops._neuromance_sm70_marlin_C.awq_marlin_repack(
        b_q_weight, size_k, size_n, num_bits, False
    )


def sm70_marlin_gemm(
    a: torch.Tensor,
    c: torch.Tensor | None,
    b_q_weight: torch.Tensor,
    b_bias: torch.Tensor | None,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    b_zeros: torch.Tensor | None,
    workspace: torch.Tensor,
    b_q_type_id: int,
    size_m: int,
    size_n: int,
    size_k: int,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
) -> torch.Tensor:
    if not ensure_sm70_marlin_loaded():
        return torch.ops._C.marlin_gemm(
            a,
            c,
            b_q_weight,
            b_bias,
            b_scales,
            global_scale,
            b_zeros,
            workspace,
            b_q_type_id,
            size_m,
            size_n,
            size_k,
            use_atomic_add,
            use_fp32_reduce,
            is_zp_float,
        )
    return torch.ops._neuromance_sm70_marlin_C.marlin_gemm(
        a,
        c,
        b_q_weight,
        b_bias,
        b_scales,
        None,  # a_scales
        global_scale,
        b_zeros,
        None,  # g_idx_or_none
        None,  # perm_or_none
        workspace,
        b_q_type_id,
        size_m,
        size_n,
        size_k,
        True,  # is_k_full
        use_atomic_add,
        use_fp32_reduce,
        is_zp_float,
    )
