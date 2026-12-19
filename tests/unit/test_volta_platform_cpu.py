"""CPU unit tests for `vllm.platforms.volta` (Volta sm_70 & volta-forever shim)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

VOLTA_MOD_PATH = (
    Path(__file__).resolve().parents[2]
    / "engine"
    / "vllm"
    / "platforms"
    / "volta.py"
)


def _load_volta_mod():
    spec = importlib.util.spec_from_file_location("test_vllm_volta", str(VOLTA_MOD_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_volta_detection_native_vf_and_non_volta(monkeypatch: pytest.MonkeyPatch) -> None:
    volta = _load_volta_mod()
    volta.is_volta_gpu.cache_clear()
    monkeypatch.delenv("NEUROMANCE_FORCE_VOLTA", raising=False)

    # 1. Native CUDA 12 Volta (cap 7.0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (7, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Tesla V100-SXM2-16GB")
    volta.is_volta_gpu.cache_clear()
    assert volta.is_volta_gpu(0) is True

    # 2. CUDA 13 + volta-forever (cap spoofed to 7.5, V100 device name preserved)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (7, 5))
    volta.is_volta_gpu.cache_clear()
    assert volta.is_volta_gpu(0) is True

    # 3. Non-Volta GPU (e.g. RTX 4090 in heterogeneous PD setup) -> False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "NVIDIA GeForce RTX 4090")
    volta.is_volta_gpu.cache_clear()
    assert volta.is_volta_gpu(0) is False

    # 4. Explicit env override
    monkeypatch.setenv("NEUROMANCE_FORCE_VOLTA", "1")
    volta.is_volta_gpu.cache_clear()
    assert volta.is_volta_gpu(0) is True
    monkeypatch.setenv("NEUROMANCE_FORCE_VOLTA", "0")
    volta.is_volta_gpu.cache_clear()
    assert volta.is_volta_gpu(0) is False


def test_volta_forever_detection_and_nccl_finder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    volta = _load_volta_mod()

    monkeypatch.delenv("LD_AUDIT", raising=False)
    monkeypatch.delenv("VF_ACTIVE", raising=False)
    assert volta.is_volta_forever_active() is False

    monkeypatch.setenv("LD_AUDIT", "/data/neuromance/volta-forever/dist/lib/libvf_audit.so")
    assert volta.is_volta_forever_active() is True

    fake_nccl = tmp_path / "libnccl.so.2"
    fake_nccl.write_bytes(b"ELF")
    monkeypatch.setenv("NEUROMANCE_NCCL_CU12_SO", str(fake_nccl))
    assert volta.find_cuda12_nccl_so() == str(fake_nccl)


def test_sm70_marlin_enable_switch_and_sources_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine_root = Path(__file__).resolve().parents[2] / "engine"
    marlin_dir = engine_root / "csrc" / "quantization" / "marlin"
    assert (marlin_dir / "sm70_marlin_bindings.cpp").is_file()
    assert (marlin_dir / "sm70_marlin_dispatch.cu").is_file()
    assert (marlin_dir / "sm70_marlin_fp8_gemm.cu").is_file()
    assert (marlin_dir / "sm70_marlin_nvfp4_gemm.cu").is_file()
    assert (engine_root / "flash_qla" / "ops" / "gated_delta_rule" / "chunk" / "sm70" / "csrc" / "gdn_forward.cu").is_file()
    assert (engine_root / "flash_attn_v100" / "_csrc" / "kernel" / "flash_decode_paged.cu").is_file()
    assert (engine_root / "vllm" / "v1" / "attention" / "backends" / "flash_attn_v100.py").is_file()

    reg_hdr = (engine_root / "csrc" / "core" / "registration.h").read_text()
    assert "TORCH_LIBRARY_IMPL_EXPAND" in reg_hdr

    # Verify Flash-V100 is registered in AttentionBackendEnum
    registry_src = (
        engine_root / "vllm" / "v1" / "attention" / "backends" / "registry.py"
    ).read_text()
    assert "FLASH_ATTN_V100" in registry_src

    # Verify GDN FP16->FP32 recurrent state safety guard is present
    mamba_src = (
        engine_root / "vllm" / "model_executor" / "layers" / "mamba" / "mamba_utils.py"
    ).read_text()
    assert "base_dtypes[1] == torch.float16" in mamba_src
    assert "torch.float32" in mamba_src

    # Verify FlashQLA-SM70 backend hook is wired into QwenGatedDeltaNetAttention
    gdn_src = (
        engine_root / "vllm" / "model_executor" / "layers" / "mamba" / "gdn" / "qwen_gdn_linear_attn.py"
    ).read_text()
    assert "forward_flashqla_sm70" in gdn_src
    assert "gdn_decode_mixed_qkv_global_state_sm70" in gdn_src

    # Verify SM70 QPN8/QPN2/QPN4 sources exist
    qpn_dir = engine_root / "csrc" / "sm70_qpn"
    for fn in (
        "sm70_qpn_bindings.cpp",
        "fp8_qpn8_sm70.cu",
        "nvfp4_qpn2_sm70.cu",
        "nvfp4_qpn4_sm70.cu",
        "nvfp4_qpn2_layout.cuh",
        "activation_pack_sm70.cuh",
        "qpn_pair_sm70.cuh",
        "sm70_tp4_mailbox.cuh",
    ):
        assert (qpn_dir / fn).is_file(), f"missing {fn}"


def test_normalize_build_flags_preserves_opt_and_arch() -> None:
    volta = _load_volta_mod()
    # Custom cuda flags without -O3 or -gencode must still get both injected.
    cuda_flags = volta._normalize_build_flags(["-lineinfo", "-std=c++17"], "-std=c++20", is_cuda=True)
    assert "-O3" in cuda_flags
    assert "-gencode=arch=compute_70,code=sm_70" in cuda_flags
    assert "-std=c++20" in cuda_flags
    assert "-std=c++17" not in cuda_flags

    # Custom cflags without -O3 must still get -O3 injected, without -gencode.
    cflags = volta._normalize_build_flags(["-DFOO=1"], "-std=c++20", is_cuda=False)
    assert cflags[0] == "-O3"
    assert "-std=c++20" in cflags
    assert not any("gencode" in f for f in cflags)

    # Explicit -O2 is respected (not duplicated with -O3).
    cflags_o2 = volta._normalize_build_flags(["-O2"], "-std=c++20", is_cuda=False)
    assert "-O2" in cflags_o2
    assert "-O3" not in cflags_o2

