"""q4sfuse.sm70_build - Dual-toolkit Volta (sm_70) CUDA extension builder for CUDA 12 & CUDA 13 + vf.

Under CUDA 13 + PyTorch 2.14+cu130 (`nbald/volta-forever`), CUDA 13's `nvcc` dropped
`-gencode=arch=compute_70,code=sm_70`, while `vf >= 0.1.7` loads native `sm_70` cubins
verbatim at zero translation overhead.

This module provides a single unified, multi-rank process-safe (`fcntl.flock`) builder that:
  1. Compiles Volta `sm_70` `HMMA.884` CUDA kernels AOT using the host's side-by-side
     CUDA 12.x `nvcc` (`/usr/local/cuda-12.9` by default, override via
     `NEUROMANCE_SM70_CUDA_HOME` / `Q4S_SM70_CUDA_HOME`) even when the active Python
     process runs PyTorch `cu130` + CUDA 13 runtime + `volta-forever`.
  2. Automatically selects `-std=c++20` vs `-std=c++17` to match PyTorch's `ATen/ATen.h`
     C++ standard requirement (PyTorch 2.10+ / 2.14+ requires C++20).
  3. Keys cached `.so` directories by `(torch_version, cuda_version, python_version)` so
     CUDA 12.x (`1Cat-vLLM v1.6.1`) and CUDA 13.x (`NEUROMANCE + vf`) builds never collide.
"""

from __future__ import annotations

import contextlib
import fcntl
import importlib.util
import os
import shutil
import sys
from collections.abc import Generator, Iterable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

_VOLTA_NAME_TOKENS = ("V100", "GV100", "TITAN V", "QUADRO GV100")
_PKG_EXT_CACHE: dict[tuple[str, str], ModuleType] = {}


def is_volta_device(device: torch.device | int | None = None) -> bool:
    """Return True if the physical GPU is Volta (`sm_70`), including under `volta-forever`."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        if device.type != "cuda":
            return False
        idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        from vllm.platforms.volta import is_volta_gpu

        return bool(is_volta_gpu(idx))
    except Exception:
        pass
    try:
        props = torch.cuda.get_device_properties(idx)
        if props.major == 7 and props.minor == 0:
            return True
        name = (props.name or "").upper()
        return any(tok in name for tok in _VOLTA_NAME_TOKENS)
    except Exception:
        return False


def is_volta_sm_at_least(min_sms: int, device: torch.device | int | None = None) -> bool:
    """Return True if the physical GPU is Volta (`sm_70`) with at least `min_sms` SMs."""
    if not is_volta_device(device):
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        return int(torch.cuda.get_device_properties(idx).multi_processor_count) >= int(min_sms)
    except Exception:
        return False


def detect_torch_cuda_major(cuda_ver: str | None = None) -> int:
    ver = torch.version.cuda if cuda_ver is None else cuda_ver
    if not ver:
        return 0
    try:
        return int(str(ver).split(".", 1)[0])
    except ValueError:
        return 0


def abi_cache_tag(
    *,
    torch_ver: str | None = None,
    cuda_ver: str | None = None,
    py_ver: tuple[int, int] | None = None,
) -> str:
    """Return a concise ABI cache tag separating CUDA 12.x and CUDA 13.x builds."""
    tv = (torch.__version__ if torch_ver is None else torch_ver).split("+", 1)[0]
    tv_parts = tv.split(".")
    pt_tag = f"pt{tv_parts[0]}{tv_parts[1]}" if len(tv_parts) >= 2 else f"pt{tv}"
    cv = (torch.version.cuda or "cpu") if cuda_ver is None else (cuda_ver or "cpu")
    cu_tag = "cu" + cv.replace(".", "") if cv != "cpu" else "cpu"
    pv = (sys.version_info.major, sys.version_info.minor) if py_ver is None else py_ver
    return f"{cu_tag}_{pt_tag}_py{pv[0]}{pv[1]}"


def find_sm70_cuda_home(
    *,
    candidates: Sequence[str] | None = None,
    torch_cuda_major: int | None = None,
) -> str | None:
    """Locate a CUDA 12.x toolkit directory whose `nvcc` still supports `sm_70`."""
    for env_key in ("NEUROMANCE_SM70_CUDA_HOME", "Q4S_SM70_CUDA_HOME"):
        val = (os.environ.get(env_key) or "").strip()
        if val and os.path.isfile(os.path.join(val, "bin", "nvcc")):
            return val

    major = detect_torch_cuda_major() if torch_cuda_major is None else torch_cuda_major
    default_cands: list[str] = []
    if major >= 13:
        # Under CUDA 13 + volta-forever, prefer side-by-side CUDA 12.x nvcc for native sm_70 cubins.
        default_cands.extend(
            [
                "/usr/local/cuda-12.9",
                "/usr/local/cuda-12.8",
                "/usr/local/cuda-12.6",
                "/usr/local/cuda-12",
            ]
        )
        cur_home = (os.environ.get("CUDA_HOME") or "").strip()
        if cur_home and "13" not in os.path.basename(os.path.realpath(cur_home)):
            default_cands.append(cur_home)
    else:
        cur_home = (os.environ.get("CUDA_HOME") or "").strip()
        if cur_home:
            default_cands.append(cur_home)
        default_cands.extend(
            [
                "/usr/local/cuda-12.9",
                "/usr/local/cuda-12.8",
                "/usr/local/cuda",
            ]
        )

    search = list(candidates) if candidates is not None else default_cands
    for cand in search:
        if cand and os.path.isfile(os.path.join(cand, "bin", "nvcc")):
            return cand
    nvcc = shutil.which("nvcc")
    if nvcc:
        return str(Path(nvcc).resolve().parent.parent)
    return None


def required_cpp_std(include_dirs: Iterable[str | Path] | None = None) -> str:
    """Return `-std=c++20` when PyTorch's ATen headers require C++20, else `-std=c++17`."""
    dirs: list[Path] = []
    if include_dirs is not None:
        dirs = [Path(d) for d in include_dirs]
    else:
        try:
            from torch.utils.cpp_extension import include_paths

            try:
                raw = include_paths(device_type="cuda")
            except TypeError:
                raw = include_paths(cuda=True)
            dirs = [Path(d) for d in raw]
        except Exception:
            dirs = []
    for d in dirs:
        aten_h = d / "ATen" / "ATen.h"
        if aten_h.is_file():
            try:
                if "C++20" in aten_h.read_text(errors="replace"):
                    return "-std=c++20"
            except OSError:
                pass
    return "-std=c++17"


def normalize_std_flags(flags: Sequence[str], target_std: str) -> list[str]:
    """Upgrade `-std=c++17` to `target_std` (e.g. `-std=c++20`) without duplicating flags."""
    out: list[str] = []
    has_std = False
    for f in flags:
        if f.startswith("-std=c++"):
            out.append(target_std if target_std == "-std=c++20" else f)
            has_std = True
        else:
            out.append(f)
    if not has_std:
        out.append(target_std)
    return out


def _load_so(ext_name: str, so_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed creating import spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _sm70_nvcc_env(sm70_cuda_home: str | None) -> Generator[None, None, None]:
    """Temporarily point PyTorch's cpp_extension at the side-by-side CUDA 12.x nvcc for sm_70."""
    import torch.utils.cpp_extension as _ce

    old_cuda_home_env = os.environ.get("CUDA_HOME")
    old_path = os.environ.get("PATH", "")
    old_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    old_ce_home = getattr(_ce, "CUDA_HOME", None)
    old_check = getattr(_ce, "_check_cuda_version", None)

    try:
        if sm70_cuda_home:
            os.environ["CUDA_HOME"] = sm70_cuda_home
            bin_dir = os.path.join(sm70_cuda_home, "bin")
            os.environ["PATH"] = f"{bin_dir}:{old_path}"
            _ce.CUDA_HOME = sm70_cuda_home
        os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"
        # Allow CUDA 12.9 nvcc (native sm_70 cubins) to compile against PyTorch cu130 headers
        if detect_torch_cuda_major() >= 13 and old_check is not None:
            _ce._check_cuda_version = lambda *a, **kw: None  # type: ignore[assignment]
        yield
    finally:
        if old_cuda_home_env is None:
            os.environ.pop("CUDA_HOME", None)
        else:
            os.environ["CUDA_HOME"] = old_cuda_home_env
        os.environ["PATH"] = old_path
        if old_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old_arch
        if old_ce_home is not None:
            _ce.CUDA_HOME = old_ce_home
        if old_check is not None:
            _ce._check_cuda_version = old_check


def load_sm70_cuda_ext(
    *,
    name: str,
    sources: Sequence[str | Path],
    build_dir: str | Path,
    extra_cuda_cflags: Sequence[str] | None = None,
    extra_cflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str | Path] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    watch_headers: Sequence[str | Path] = (),
    force_rebuild: bool = False,
    verbose: bool = False,
) -> Any:
    """Process-safe AOT/JIT Volta `sm_70` CUDA extension loader for CUDA 12 & CUDA 13 + vf."""
    src_paths = [Path(s) for s in sources]
    watch_paths = [*src_paths, *(Path(h) for h in watch_headers)]
    newest_mtime = max(p.stat().st_mtime for p in watch_paths if p.exists())

    bdir = Path(build_dir) / abi_cache_tag()
    bdir.mkdir(parents=True, exist_ok=True)
    so_path = bdir / f"{name}.so"
    rebuild = force_rebuild or os.environ.get("Q4S_REBUILD_EXT") == "1"

    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= newest_mtime:
        return _load_so(name, so_path)

    lock_path = bdir / ".build.lock"
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if not rebuild and so_path.exists() and so_path.stat().st_mtime >= newest_mtime:
                return _load_so(name, so_path)

            from torch.utils.cpp_extension import load as load_cpp_ext

            target_std = required_cpp_std()
            cuda_flags = normalize_std_flags(
                extra_cuda_cflags
                or ["-O3", "-gencode=arch=compute_70,code=sm_70", "--use_fast_math"],
                target_std,
            )
            cxx_flags = normalize_std_flags(extra_cflags or ["-O3"], target_std)
            sm70_home = find_sm70_cuda_home()
            if rebuild:
                for p in (*bdir.glob("*.o"), so_path):
                    if p.exists():
                        p.unlink()

            with _sm70_nvcc_env(sm70_home):
                return load_cpp_ext(
                    name=name,
                    sources=[str(p) for p in src_paths],
                    build_directory=str(bdir),
                    extra_include_paths=[str(p) for p in extra_include_paths]
                    if extra_include_paths
                    else None,
                    extra_cuda_cflags=cuda_flags,
                    extra_cflags=cxx_flags,
                    extra_ldflags=list(extra_ldflags) if extra_ldflags else None,
                    verbose=verbose,
                )
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def load_pkg_sm70_ext(
    name: str,
    rel_sources: Sequence[str] | str,
    *,
    extra_cflags: Sequence[str] | None = None,
    extra_cuda_cflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str | Path] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    watch_headers: Sequence[str] = (),
    dir_env: Sequence[str] = ("Q4S_EXT_DIR", "Q4S_FUSE_EXT_DIR"),
    rebuild_env: Sequence[str] = ("Q4S_REBUILD_EXT",),
    default_root: Path | None = None,
    default_subdir: str | None = None,
    build_dir: str | Path | None = None,
    csrc_dir: str | Path | None = None,
    force_rebuild: bool = False,
    verbose: bool = False,
) -> ModuleType:
    """Unified cached loader for `q4sfuse/csrc/*.cu` Volta `sm_70` extensions.

    Caches loaded modules by `(name, resolved_build_dir)` so shared sources such as
    `q4s_ep4_route.cu` are compiled and imported once across all `q4sfuse` submodules.
    """
    pkg_dir = Path(__file__).resolve().parent
    csrc_root = Path(csrc_dir) if csrc_dir is not None else (pkg_dir / "csrc")
    rel_list = [rel_sources] if isinstance(rel_sources, str) else list(rel_sources)
    src_paths = [csrc_root / s for s in rel_list]
    for sp in src_paths:
        if not sp.is_file():
            raise FileNotFoundError(f"q4sfuse: CUDA source not found: {sp}")

    hdr_paths = [csrc_root / h for h in watch_headers if (csrc_root / h).is_file()]

    if build_dir is not None:
        resolved_bdir = Path(build_dir)
    else:
        root_dir: Path | None = None
        for env_key in dir_env:
            val = (os.environ.get(env_key) or "").strip()
            if val:
                root_dir = Path(val)
                break
        if root_dir is None:
            root_dir = default_root if default_root is not None else (pkg_dir / "_ext")
        resolved_bdir = root_dir / (default_subdir if default_subdir is not None else name)

    rebuild = force_rebuild or any(
        (os.environ.get(k) or "").strip() == "1" for k in rebuild_env
    )
    cache_key = (name, str(resolved_bdir))
    if not rebuild:
        cached = _PKG_EXT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    resolved_bdir.mkdir(parents=True, exist_ok=True)
    inc_paths = list(extra_include_paths) if extra_include_paths is not None else [csrc_root]
    mod = load_sm70_cuda_ext(
        name=name,
        sources=src_paths,
        build_dir=resolved_bdir,
        extra_include_paths=inc_paths,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_cflags=extra_cflags,
        extra_ldflags=extra_ldflags,
        watch_headers=hdr_paths,
        force_rebuild=rebuild,
        verbose=verbose,
    )
    _PKG_EXT_CACHE[cache_key] = mod
    return mod
