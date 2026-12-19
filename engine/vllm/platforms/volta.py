# SPDX-License-Identifier: Apache-2.0
"""NEUROMANCE Volta (sm_70) & `volta-forever` (CUDA 13) platform helpers.

Under `nbald/volta-forever` (`vf >= 0.1.7`), Volta GPUs (`Tesla V100`, `TITAN V`)
report a spoofed compute capability `(7, 5)` (or `(8, 0)`) to PyTorch `cu130`
and upstream vLLM so CUDA 13 wheels load cleanly. This module provides the
canonical physical-architecture check (`is_volta_gpu`) and unified dual-toolkit
AOT `sm_70` CUDA extension builder (`load_sm70_ext`) so Volta-native `HMMA.884`
kernels dispatch with zero `vf` emulation while non-Volta GPUs (`sm_89+`, e.g.
RTX 4090 in heterogeneous PD clusters) remain completely untouched.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import importlib.util
import logging
import os
import re
import shutil
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

logger = logging.getLogger(__name__)

_VOLTA_NAME_TOKENS = ("V100", "GV100", "TITAN V", "QUADRO GV100")


def is_volta_forever_active() -> bool:
    """Return True when running inside the `nbald/volta-forever` CUDA 13 layer."""
    ld_audit = os.environ.get("LD_AUDIT", "")
    if "libvf_audit" in ld_audit:
        return True
    raw = (os.environ.get("VF_ACTIVE") or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


@functools.lru_cache(maxsize=8)
def is_volta_gpu(device_id: int = 0) -> bool:
    """Return True if the physical CUDA device is NVIDIA Volta (`sm_70`).

    Works both natively (CUDA 12, `cap == (7, 0)`) and under `volta-forever`
    (CUDA 13, where `cap` is spoofed to `(7, 5)` / `(8, 0)` while device name
    still identifies Tesla V100 / GV100 / TITAN V).
    """
    forced = (os.environ.get("NEUROMANCE_FORCE_VOLTA") or "").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False

    if not torch.cuda.is_available():
        return False
    try:
        cap = torch.cuda.get_device_capability(device_id)
        if cap == (7, 0):
            return True
        name = (torch.cuda.get_device_name(device_id) or "").upper()
        if any(tok in name for tok in _VOLTA_NAME_TOKENS):
            return True
    except Exception:
        return False
    return False


def find_cuda12_nccl_so() -> str | None:
    """Locate a CUDA 12 `libnccl.so.2` with native `sm_70` cubins under `vf`.

    Avoids the ~15-minute PTX JIT triggered when CUDA 13 `NCCL 2.30+` is loaded
    on Volta through `volta-forever`.
    """
    candidates = [
        os.environ.get("NEUROMANCE_NCCL_CU12_SO"),
        "/data/neuromance/nccl-cu12/nvidia/nccl/lib/libnccl.so.2",
        os.path.expanduser(
            "~/.local/share/volta-forever/cuda-12.9.2/lib/libnccl.so.2"
        ),
        "/data/neuromance/volta-forever/dist/lib/libnccl.so.2",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _nvcc_major_minor(cuda_home: str) -> tuple[int, int] | None:
    nvcc = Path(cuda_home) / "bin" / "nvcc"
    if not nvcc.is_file():
        return None
    m = re.search(r"cuda-(\d+)\.(\d+)", cuda_home)
    if m:
        return int(m.group(1)), int(m.group(2))
    ver_json = Path(cuda_home) / "version.json"
    if ver_json.is_file():
        try:
            m2 = re.search(r'"version"\s*:\s*"(\d+)\.(\d+)', ver_json.read_text())
            if m2:
                return int(m2.group(1)), int(m2.group(2))
        except OSError:
            pass
    return None


def find_sm70_cuda_home() -> str | None:
    """Locate a CUDA 12.x toolkit capable of native `compute_70`/`sm_70` codegen."""
    explicit = os.environ.get("NEUROMANCE_SM70_CUDA_HOME") or os.environ.get(
        "Q4S_SM70_CUDA_HOME"
    )
    if explicit and (Path(explicit) / "bin" / "nvcc").is_file():
        return explicit

    cur = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cur and (Path(cur) / "bin" / "nvcc").is_file():
        ver = _nvcc_major_minor(cur)
        if ver is None or ver[0] < 13:
            return cur

    for cand in (
        "/usr/local/cuda-12.9",
        "/usr/local/cuda-12.8",
        "/usr/local/cuda-12.6",
        "/usr/local/cuda-12.4",
        "/usr/local/cuda",
    ):
        if (Path(cand) / "bin" / "nvcc").is_file():
            resolved = str(Path(cand).resolve())
            ver = _nvcc_major_minor(resolved) or _nvcc_major_minor(cand)
            if ver is None or ver[0] < 13:
                return resolved
    return cur


def required_cpp_std() -> str:
    """Detect whether active PyTorch C++ headers require `-std=c++20` or `-std=c++17`."""
    try:
        from torch.utils.cpp_extension import include_paths

        for inc in include_paths():
            for hdr in ("c10/macros/Macros.h", "ATen/ATen.h", "torch/extension.h"):
                p = Path(inc) / hdr
                if p.is_file():
                    txt = p.read_text(errors="ignore")
                    if "202002L" in txt or "C++20" in txt:
                        return "-std=c++20"
    except Exception:
        pass
    m = re.match(r"(\d+)\.(\d+)", str(getattr(torch, "__version__", "")))
    if m and (int(m.group(1)), int(m.group(2))) >= (2, 11):
        return "-std=c++20"
    return "-std=c++17"


def find_csrc_root() -> Path:
    """Locate NEUROMANCE vendored `engine/csrc` for both editable and site-packages installs."""
    candidates: list[Path] = [
        Path(__file__).resolve().parents[2] / "csrc",
    ]
    env_root = (os.environ.get("NEUROMANCE_ENGINE_ROOT") or "").strip()
    if env_root:
        candidates.append(Path(env_root) / "csrc")
    candidates.append(Path("/data/neuromance/repo/engine/csrc"))
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def abi_cache_tag() -> str:
    """ABI-specific cache suffix separating CUDA 12 / CUDA 13 & PyTorch builds."""
    cu = (getattr(torch.version, "cuda", None) or "cpu").replace(".", "")
    tv = re.sub(r"[^0-9A-Za-z]+", "", str(torch.__version__).split("+")[0])
    py = f"py{sys.version_info.major}{sys.version_info.minor}"
    return f"cu{cu}_pt{tv}_{py}"


def _upgrade_std_flag(flags: Sequence[str], cpp_std: str) -> list[str]:
    out = list(flags)
    if cpp_std == "-std=c++20":
        out = [cpp_std if f == "-std=c++17" else f for f in out]
    if not any(f.startswith("-std=") for f in out):
        out.append(cpp_std)
    return out


def _torch_cuda_major() -> int:
    ver = str(getattr(torch.version, "cuda", None) or "")
    m = re.match(r"(\d+)", ver)
    return int(m.group(1)) if m else 0


@contextlib.contextmanager
def _sm70_toolchain_env(cuda_home: str) -> Iterator[None]:
    """Point `torch.utils.cpp_extension` at CUDA 12.x `nvcc` for `sm_70` builds."""
    import torch.utils.cpp_extension as _ce

    old_home = os.environ.get("CUDA_HOME")
    old_path = os.environ.get("PATH", "")
    old_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    old_ce_home = getattr(_ce, "CUDA_HOME", None)
    old_check = getattr(_ce, "_check_cuda_version", None)

    nvcc_bin = str(Path(cuda_home) / "bin")
    os.environ["CUDA_HOME"] = cuda_home
    os.environ["PATH"] = f"{nvcc_bin}:{old_path}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"
    _ce.CUDA_HOME = cuda_home
    if _torch_cuda_major() >= 13 and old_check is not None:
        _ce._check_cuda_version = lambda *_a, **_kw: None
    try:
        yield
    finally:
        if old_home is None:
            os.environ.pop("CUDA_HOME", None)
        else:
            os.environ["CUDA_HOME"] = old_home
        os.environ["PATH"] = old_path
        if old_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old_arch
        if old_ce_home is not None:
            _ce.CUDA_HOME = old_ce_home
        if old_check is not None:
            _ce._check_cuda_version = old_check


def _load_so(ext_name: str, so_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sm70_ext_cache_root() -> Path:
    """Persistent cache root for compiled NEUROMANCE `sm_70` engine extensions."""
    override = os.environ.get("NEUROMANCE_SM70_EXT_DIR")
    if override:
        p = Path(override)
    else:
        p = Path.home() / ".cache" / "neuromance" / "sm70_exts" / abi_cache_tag()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _normalize_build_flags(
    flags: Sequence[str] | None,
    cpp_std: str,
    *,
    is_cuda: bool,
) -> list[str]:
    """Ensure `-O3`, required C++ standard, and `sm_70` gencode are always set."""
    out = _upgrade_std_flag(list(flags) if flags else [], cpp_std)
    if not any(f.startswith("-O") for f in out):
        out.insert(0, "-O3")
    if is_cuda and not any(
        f.startswith(("-gencode", "--generate-code", "-arch", "--gpu-architecture"))
        for f in out
    ):
        out.append("-gencode=arch=compute_70,code=sm_70")
    return out


def load_sm70_ext(
    *,
    name: str,
    sources: Sequence[str | Path],
    build_dir: str | Path | None = None,
    extra_cuda_cflags: Sequence[str] | None = None,
    extra_cflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str | Path] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    watch_headers: Sequence[str | Path] | None = None,
    is_python_module: bool = True,
    force_rebuild: bool = False,
    verbose: bool = False,
) -> Any:
    """Compile (AOT once per ABI) and load a native `sm_70` CUDA extension.

    Uses `/usr/local/cuda-12.9/bin/nvcc` (targeting `compute_70,code=sm_70`)
    even when `torch` is a CUDA 13 wheel under `volta-forever`, ensuring zero
    PTX translation overhead and zero register-limit regressions.
    """
    from torch.utils.cpp_extension import load as _torch_load

    src_paths = [Path(s).resolve() for s in sources]
    watch = list(src_paths) + [
        Path(h).resolve() for h in (watch_headers or ()) if Path(h).is_file()
    ]
    newest_mtime = max((p.stat().st_mtime for p in watch), default=0.0)

    root = (
        Path(build_dir).resolve()
        if build_dir is not None
        else sm70_ext_cache_root() / name
    )
    root.mkdir(parents=True, exist_ok=True)
    so_path = root / f"{name}.so"
    lock_path = root / f".{name}.lock"

    def _import_built(path: Path) -> Any:
        if is_python_module:
            return _load_so(name, path)
        torch.ops.load_library(str(path))
        return getattr(torch.ops, name, None)

    if (
        not force_rebuild
        and so_path.is_file()
        and so_path.stat().st_mtime >= newest_mtime
    ):
        return _import_built(so_path)

    cpp_std = required_cpp_std()
    cuda_flags = _normalize_build_flags(extra_cuda_cflags, cpp_std, is_cuda=True)
    cflags = _normalize_build_flags(extra_cflags, cpp_std, is_cuda=False)
    inc_paths = [str(Path(p).resolve()) for p in (extra_include_paths or ())]
    ldflags = list(extra_ldflags) if extra_ldflags else None
    cuda_home = find_sm70_cuda_home()

    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if (
            not force_rebuild
            and so_path.is_file()
            and so_path.stat().st_mtime >= newest_mtime
        ):
            return _import_built(so_path)

        ninja_dir = root / "_ninja"
        ninja_dir.mkdir(parents=True, exist_ok=True)
        ctx = (
            _sm70_toolchain_env(cuda_home)
            if cuda_home
            else contextlib.nullcontext()
        )
        with ctx:
            mod = _torch_load(
                name=name,
                sources=[str(p) for p in src_paths],
                extra_cuda_cflags=cuda_flags,
                extra_cflags=cflags,
                extra_include_paths=inc_paths or None,
                extra_ldflags=ldflags,
                build_directory=str(ninja_dir),
                verbose=verbose,
                is_python_module=is_python_module,
            )
            built_so = ninja_dir / f"{name}.so"
            if built_so.is_file():
                tmp_so = so_path.with_suffix(".so.tmp")
                shutil.copy2(built_so, tmp_so)
                os.replace(tmp_so, so_path)
                if not is_python_module:
                    # torch.utils.cpp_extension.load(..., is_python_module=False)
                    # already called torch.ops.load_library() on built_so; calling
                    # load_library() a second time on so_path would re-execute
                    # TORCH_LIBRARY static initializers and abort the process.
                    return str(so_path)
                return _import_built(so_path)
            return mod
