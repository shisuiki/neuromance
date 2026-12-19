"""CPU unit tests for q4sfuse.sm70_build (dual-toolkit CUDA 12 / CUDA 13 + vf builder)."""

from __future__ import annotations

from pathlib import Path

import pytest

from q4sfuse import sm70_build as sb


def test_detect_torch_cuda_major() -> None:
    assert sb.detect_torch_cuda_major("13.0") == 13
    assert sb.detect_torch_cuda_major("12.9") == 12
    assert sb.detect_torch_cuda_major("") == 0


def test_abi_cache_tag_separates_cuda12_and_cuda13() -> None:
    t12 = sb.abi_cache_tag(torch_ver="2.10.0+cu128", cuda_ver="12.8", py_ver=(3, 12))
    t13 = sb.abi_cache_tag(torch_ver="2.14.0+cu130", cuda_ver="13.0", py_ver=(3, 12))
    assert t12 == "cu128_pt210_py312"
    assert t13 == "cu130_pt214_py312"
    assert t12 != t13


def test_find_sm70_cuda_home_prefers_env_and_cuda12(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c12 = tmp_path / "cuda-12.9"
    (c12 / "bin").mkdir(parents=True)
    (c12 / "bin" / "nvcc").write_text("#!/bin/sh\n")

    monkeypatch.delenv("NEUROMANCE_SM70_CUDA_HOME", raising=False)
    monkeypatch.delenv("Q4S_SM70_CUDA_HOME", raising=False)
    found = sb.find_sm70_cuda_home(candidates=[str(tmp_path / "missing"), str(c12)], torch_cuda_major=13)
    assert found == str(c12)

    monkeypatch.setenv("NEUROMANCE_SM70_CUDA_HOME", str(c12))
    assert sb.find_sm70_cuda_home(candidates=[], torch_cuda_major=13) == str(c12)


def test_required_cpp_std_and_normalize_flags(tmp_path: Path) -> None:
    inc = tmp_path / "include"
    (inc / "ATen").mkdir(parents=True)
    (inc / "ATen" / "ATen.h").write_text("// PyTorch requires C++20\n")
    assert sb.required_cpp_std([inc]) == "-std=c++20"

    flags = sb.normalize_std_flags(["-O3", "-std=c++17", "-gencode=arch=compute_70,code=sm_70"], "-std=c++20")
    assert "-std=c++20" in flags
    assert "-std=c++17" not in flags

    (inc / "ATen" / "ATen.h").write_text("// legacy C++17\n")
    assert sb.required_cpp_std([inc]) == "-std=c++17"
    flags17 = sb.normalize_std_flags(["-O3"], "-std=c++17")
    assert flags17 == ["-O3", "-std=c++17"]
