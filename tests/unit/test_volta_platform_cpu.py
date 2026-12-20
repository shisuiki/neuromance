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


def test_milestone3_sm70_sources_and_hooks_exist() -> None:
    engine_root = Path(__file__).resolve().parents[2] / "engine"
    assert (engine_root / "csrc" / "sm70_volta_check.h").is_file()
    for rel in (
        "csrc/sm70_moe/sm70_moe_bindings.cpp",
        "csrc/sm70_comm/sm70_comm_bindings.cpp",
        "csrc/sm70_qsa/sm70_qsa_bindings.cpp",
        "vllm/platforms/sm70_moe.py",
        "vllm/platforms/sm70_comm.py",
        "vllm/platforms/sm70_qsa.py",
        "vllm/distributed/device_communicators/sm70_ring.py",
        "vllm/distributed/device_communicators/sm70_hc_ll.py",
        "vllm/model_executor/layers/sm70_compact_topk.py",
        "vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py",
        "vllm/models/qwen4_exp/nvidia/sm70_hcx.py",
        "vllm/models/qwen4_exp/nvidia/ops/qsa_shared_key.py",
    ):
        assert (engine_root / rel).is_file(), f"missing {rel}"

    # Verify Q4S padding-safe routing guard is in skinny_sm70_moe.py
    moe_src = (
        engine_root
        / "vllm"
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "experts"
        / "skinny_sm70_moe.py"
    ).read_text()
    assert "Zero-init y2 so skipped padding slots never introduce NaN * 0.0." in moe_src
    assert "eff_weights = torch.where(" in moe_src


def test_sm70_ring_find_peer_order() -> None:
    ring_path = (
        Path(__file__).resolve().parents[2]
        / "engine"
        / "vllm"
        / "distributed"
        / "device_communicators"
        / "sm70_ring.py"
    )
    import itertools

    src = ring_path.read_text()
    fn_src = src[src.index("def find_peer_order") : src.index("class Sm70RingCommunicator:")]
    ns: dict = {"itertools": itertools}
    exec(fn_src, ns)
    find_peer_order = ns["find_peer_order"]

    # Full mesh (4x Tesla V100 SXM2 NVLink quad) preserves full-mesh transport -> None
    full_mesh = [[i != j for j in range(4)] for i in range(4)]
    assert find_peer_order(full_mesh) is None

    # Pure 4-cycle (2-cube) 0-2-3-1-0: 0 connected to {2, 1}, 3 connected to {2, 1}
    cycle = [[False] * 4 for _ in range(4)]
    for a, b in ((0, 2), (2, 3), (3, 1), (1, 0)):
        cycle[a][b] = cycle[b][a] = True
    order_c = find_peer_order(cycle)
    assert order_c is not None and len(order_c) == 4 and set(order_c) == {0, 1, 2, 3}
    for i in range(4):
        assert cycle[order_c[i]][order_c[i ^ 1]]
        assert cycle[order_c[i]][order_c[i ^ 2]]

    # Disconnected -> None
    disc = [[False] * 4 for _ in range(4)]
    disc[0][1] = disc[1][0] = True
    assert find_peer_order(disc) is None


def test_sm70_hcx_pack_down_up_shapes() -> None:
    hcx_path = (
        Path(__file__).resolve().parents[2]
        / "engine"
        / "vllm"
        / "models"
        / "qwen4_exp"
        / "nvidia"
        / "sm70_hcx.py"
    )
    # Load helper functions directly without requiring full vllm import tree
    src = hcx_path.read_text()
    ns: dict = {"torch": torch}
    start = src.index("_LANE_R =")
    end = src.index("class Sm70HcxRuntime:")
    # Extract just _LANE_R, _LANE_Q, pack_down_1hop_fp16, pack_up_1hop_fp16
    lane_block = "\n".join(
        line for line in src[start : src.index("_H2048_1HOP_DEVICES")].splitlines()
    )
    pack_block = src[src.index("def pack_down_1hop_fp16") : end]
    exec(lane_block + "\n" + pack_block, ns)

    w_down = torch.randn((272, 8192), dtype=torch.float16)
    w_up = torch.randn((8192, 256), dtype=torch.float16)
    for r in range(4):
        wd, inj = ns["pack_down_1hop_fp16"](w_down, r)
        assert wd.shape == (64, 8, 4, 32, 8) and wd.dtype == torch.float16 and wd.is_contiguous()
        assert inj.shape == (64, 4, 32) and inj.dtype == torch.float16 and inj.is_contiguous()
        wu, empty = ns["pack_up_1hop_fp16"](w_up, r)
        assert wu.shape == (64, 8, 4, 32, 8) and wu.dtype == torch.float16 and wu.is_contiguous()
        assert empty.numel() == 0 and empty.dtype == torch.float16


def test_q4sfuse_sm70_build_vf_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    sb_path = (
        Path(__file__).resolve().parents[2]
        / "packages"
        / "q4sfuse"
        / "q4sfuse"
        / "sm70_build.py"
    )
    spec = importlib.util.spec_from_file_location("test_q4s_sm70_build", str(sb_path))
    assert spec is not None and spec.loader is not None
    sb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sb)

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
        # Spoofed vf 0.1.7 (7.5) on physical V100-SXM2-16GB (80 SMs)
        _set_fake_gpu(7, 5, "Tesla V100-SXM2-16GB", 80)
        assert sb.is_volta_device(0) is True
        assert sb.is_volta_sm_at_least(80, 0) is True
        assert sb.is_volta_sm_at_least(108, 0) is False

        # Non-Volta RTX 4090
        _set_fake_gpu(8, 9, "NVIDIA GeForce RTX 4090", 128)
        assert sb.is_volta_device(0) is False
        assert sb.is_volta_sm_at_least(80, 0) is False
    finally:
        _clear_volta_cache()


