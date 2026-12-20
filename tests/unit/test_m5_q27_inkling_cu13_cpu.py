"""CPU unit tests for Milestone 5: q27fuse & inkling-v100 CUDA 13 + vf 0.1.7 + vLLM 0.35.0 support."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

PKGS_ROOT = Path(__file__).resolve().parents[2] / "packages"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("pkg_rel", "env_key"),
    [
        ("q27fuse/q27fuse/sm70_build.py", "Q27_SM70_CUDA_HOME"),
        ("inkling-v100/inkling_v100/sm70_build.py", "INKLING_SM70_CUDA_HOME"),
    ],
)
def test_sm70_build_vf_detection_and_cu13_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pkg_rel: str, env_key: str
) -> None:
    sb = _load_mod(f"test_{env_key.lower()}", PKGS_ROOT / pkg_rel)

    class _Props:
        def __init__(self, major: int, minor: int, name: str, sms: int) -> None:
            self.major = major
            self.minor = minor
            self.name = name
            self.multi_processor_count = sms

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.delenv("NEUROMANCE_FORCE_VOLTA", raising=False)

    def _clear_volta_cache() -> None:
        try:
            from vllm.platforms import volta as _vllm_volta

            _vllm_volta.is_volta_gpu.cache_clear()
        except Exception:
            pass

    def _set_fake_gpu(major: int, minor: int, name: str, sms: int) -> None:
        _clear_volta_cache()
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _i=0: _Props(major, minor, name, sms),
        )
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (major, minor))
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: name)

    try:
        # Spoofed vf 0.1.7 (7.5) on physical Tesla V100-SXM2-16GB (80 SMs)
        _set_fake_gpu(7, 5, "Tesla V100-SXM2-16GB", 80)
        assert sb.is_volta_device(0) is True
        assert sb.is_volta_sm_at_least(80, 0) is True
        assert sb.is_volta_sm_at_least(108, 0) is False

        # Native CUDA 12 Volta (7.0)
        _set_fake_gpu(7, 0, "Tesla V100-PCIE-32GB", 80)
        assert sb.is_volta_device(0) is True

        # Non-Volta GPU (RTX 4090)
        _set_fake_gpu(8, 9, "NVIDIA GeForce RTX 4090", 128)
        assert sb.is_volta_device(0) is False
        assert sb.is_volta_sm_at_least(80, 0) is False
    finally:
        _clear_volta_cache()

    # ABI cache tag isolates CUDA 12 vs CUDA 13
    assert sb.abi_cache_tag(torch_ver="2.14.0+cu130", cuda_ver="13.0", py_ver=(3, 12)) == "cu130_pt214_py312"
    assert sb.abi_cache_tag(torch_ver="2.9.0+cu129", cuda_ver="12.9", py_ver=(3, 12)) == "cu129_pt29_py312"

    # C++20 upgrade normalization
    flags = sb.normalize_std_flags(["-O3", "-gencode=arch=compute_70,code=sm_70", "-std=c++17"], "-std=c++20")
    assert "-std=c++20" in flags and "-std=c++17" not in flags

    # Env override for side-by-side CUDA 12.x nvcc
    fake_cuda = tmp_path / "cuda-12.9"
    (fake_cuda / "bin").mkdir(parents=True)
    (fake_cuda / "bin" / "nvcc").write_text("#!/bin/sh\n")
    monkeypatch.delenv("NEUROMANCE_SM70_CUDA_HOME", raising=False)
    monkeypatch.setenv(env_key, str(fake_cuda))
    assert sb.find_sm70_cuda_home(torch_cuda_major=13) == str(fake_cuda)


def test_q27fuse_and_inkling_zero_legacy_cpp_extension_or_cap70_checks() -> None:
    """Every CUDA extension loader in q27fuse and inkling-v100 must route through sm70_build."""
    for pkg_dir in (PKGS_ROOT / "q27fuse" / "q27fuse", PKGS_ROOT / "inkling-v100" / "inkling_v100"):
        for py in sorted(pkg_dir.rglob("*.py")):
            if py.name == "sm70_build.py":
                continue
            src = py.read_text()
            assert "torch.utils.cpp_extension" not in src, f"raw cpp_extension import in {py}"
            assert "get_device_capability" not in src, f"raw (7,0) capability check in {py}"
            assert "props.major == 7" not in src, f"raw props.major==7 check in {py}"

    # Verify DFly2 stale profiling CUDA graph cleanup & v0.35 spec_k hooks exist in both packages
    for rel in (
        "q27fuse/q27fuse/dfly2.py",
        "inkling-v100/inkling_v100/dfly2.py",
    ):
        src = (PKGS_ROOT / rel).read_text()
        assert "def _clear_graphs(" in src

    for rel in (
        "q27fuse/q27fuse/spec_k.py",
        "inkling-v100/inkling_v100/spec_k.py",
    ):
        src = (PKGS_ROOT / rel).read_text()
        assert "num_spec_tokens_to_schedule" in src
        assert "decode_max_reqs" in src
