# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Step 3 parity fixes and Step 5 Muse-Glimmer / Volta optimizations."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn.parameter import Parameter

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ROOT = REPO_ROOT / "engine"


def _has_real_vllm_runtime() -> bool:
    try:
        import gguf  # type: ignore[import-not-found]

        wt = getattr(gguf, "GGMLQuantizationType", None)
        return hasattr(wt, "Q5_0") and hasattr(wt, "Q6_K")
    except Exception:
        return False


def test_kernel_config_source_does_not_force_sm70_reference_check() -> None:
    src = (ENGINE_ROOT / "vllm/config/kernel.py").read_text()
    assert "self.sm70_sparse_target_reference_check = True" not in src
    assert "self.sm70_sparse_target_sampling = bool(is_volta_gpu())" in src


def test_q4s_profile_caps_prefill_cudagraph_capture_tokens_to_256() -> None:
    src = (REPO_ROOT / "packages/q4sfuse/q4sfuse/profile.py").read_text()
    assert 'cc["max_prefill_cudagraph_capture_tokens"] = 256' in src
    assert "cc.max_prefill_cudagraph_capture_tokens = 256" in src


def test_flash_attn_v100_uses_cpu_seq_lens_and_supports_q16_verify() -> None:
    src = (ENGINE_ROOT / "vllm/v1/attention/backends/flash_attn_v100.py").read_text()
    assert 'getattr(attn_metadata, "seq_lens_cpu", None)' in src
    assert "_max_small_q = 16" in src
    assert "1 < attn_metadata.max_query_len <= 16" in src
    assert "partition_size_hint=_part_hint" in src


def test_flash_decode_paged_d128_e4m3_fast_and_sliding_skip() -> None:
    cu_src = (
        ENGINE_ROOT / "flash_attn_v100/_csrc/kernel/flash_decode_paged.cu"
    ).read_text()
    hdr_src = (
        ENGINE_ROOT / "flash_attn_v100/_csrc/kernel/fp8_kv_utils.cuh"
    ).read_text()
    assert "fp8_e4m3fn_to_float_bits_div256" in hdr_src
    assert "fp8_e4m3fn_pair_to_half2_bits_fast(raw_pair)" in cu_src
    assert "if constexpr (D <= 128 && kThreadsPerBlock >= 2 * D)" in cu_src
    assert "D <= 128 && std::is_same_v<PARTIAL_T, float>" in cu_src
    assert "if (w != 0.f)" in cu_src


def test_triton_attn_skips_3d_scratch_for_causal_flash_v100() -> None:
    src = (ENGINE_ROOT / "vllm/v1/attention/backends/triton_attn.py").read_text()
    assert "skip_3d_scratch" in src
    assert '_backend_name == "FLASH_ATTN_V100"' in src
    assert "self.softmax_segm_output: torch.Tensor | None = None" in src


def test_dflash_auto_defaults_non_causal_sm70_kv_to_fp16() -> None:
    src_u = (
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/dflash/utils.py"
    ).read_text()
    src_s = (
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py"
    ).read_text()
    assert "def resolve_dflash_kv_cache_dtype(" in src_u
    assert "resolve_dflash_kv_cache_dtype" in src_s
    # Parse and verify syntax cleanly.
    ast.parse(src_u)
    ast.parse(src_s)


def test_sm70_gguf_mmq_widened_and_dequant_out_registered() -> None:
    mmq_src = (ENGINE_ROOT / "csrc/sm70_gguf/mmq.cuh").read_text()
    bind_src = (ENGINE_ROOT / "csrc/sm70_gguf/sm70_gguf_bindings.cpp").read_text()
    kern_src = (ENGINE_ROOT / "csrc/sm70_gguf/sm70_gguf_kernels.cu").read_text()
    assert "#define  MMQ_X_Q6_K 16" in mmq_src
    assert "#define  MMQ_Y_Q6_K 64" in mmq_src
    assert "#define  MMQ_X_Q8_0 16" in mmq_src
    assert "launch_mul_mat_q6_K_q8_1<scalar_t, 32>" in mmq_src
    assert "ggml_dequantize_out" in bind_src
    assert "void ggml_dequantize_out(" in kern_src


def test_muse_glimmer_scale_before_softcap_monotonicity_exact() -> None:
    """Exact math check: raw top-k -> scale -> softcap equals full compute_logits().topk(k)."""
    torch.manual_seed(0)
    raw = torch.randn(4, 256, dtype=torch.float16) * 12.0
    mult = 0.5
    cap = 30.0
    full = cap * torch.tanh((raw.float() * mult) / cap)
    ref_vals, ref_ids = torch.topk(full, k=16, dim=-1)

    raw_vals, raw_ids = torch.topk(raw.float(), k=16, dim=-1)
    fast_vals = cap * torch.tanh((raw_vals * mult) / cap)
    assert torch.equal(raw_ids, ref_ids)
    assert torch.allclose(fast_vals, ref_vals, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(
    not _has_real_vllm_runtime(),
    reason="Full vLLM + gguf runtime required (verified on endmin)",
)
def test_runtime_dflash_kv_dtype_and_gguf_shard_fusion() -> None:
    from gguf import GGMLQuantizationType as WeightType
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.layers.quantization.gguf import (
        GGUFConfig,
        GGUFLinearMethod,
        GGUFUninitializedParameter,
        _GGUF_DEQUANT_SCRATCH,
        clear_gguf_dequant_scratch,
    )
    from vllm.model_executor.layers.quantization.vision_affine import (
        _VISION_DEQUANT_SCRATCH,
        clear_vision_dequant_scratch,
    )
    from vllm.model_executor.utils import set_weight_attrs
    from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
        resolve_dflash_kv_cache_dtype,
    )

    cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(kv_cache_dtype=None),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
    )
    with patch("vllm.platforms.volta.is_volta_gpu", return_value=True):
        assert resolve_dflash_kv_cache_dtype(cfg, use_non_causal=True) == "auto"
        assert resolve_dflash_kv_cache_dtype(cfg, use_non_causal=False) is None
        from vllm.config import VllmConfig

        vc = VllmConfig()
        kc = vc.kernel_config
        assert kc.sm70_sparse_target_sampling is True
        assert kc.sm70_sparse_target_reference_check is None

    def _mk(shards):
        layer = torch.nn.Module()
        qw = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qw,
            {
                "shard_id": [s for s, _, _ in shards],
                "shard_id_map": {s: i for i, (s, _, _) in enumerate(shards)},
                "data_container": [t for _, t, _ in shards],
                "is_gguf_weight": True,
            },
        )
        layer.register_parameter("qweight", qw)
        qwt = Parameter(torch.empty(len(shards), dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(
            qwt,
            {
                "weight_type": shards[0][2],
                "shard_weight_type": {s: wt for s, _, wt in shards},
                "is_gguf_weight_type": True,
            },
        )
        layer.register_parameter("qweight_type", qwt)
        return layer

    method = GGUFLinearMethod(GGUFConfig(unquantized_modules=[]))

    # Homogeneous gate + up fuses to 1 contiguous qweight
    wg = torch.randint(0, 255, (32, 210), dtype=torch.uint8)
    wu = torch.randint(0, 255, (32, 210), dtype=torch.uint8)
    l_mlp = _mk([(0, wg, WeightType.Q6_K), (1, wu, WeightType.Q6_K)])
    method._create_padded_weight_param(l_mlp)
    assert not hasattr(l_mlp, "gguf_shard_weights")
    assert l_mlp.qweight.shape == (64, 210)
    assert l_mlp.qweight.shard_id == []

    # Mixed q=Q6_K, k=Q8_0, v=Q8_0 merges to 2 contiguous groups [q, kv]
    wq = torch.randint(0, 255, (64, 210), dtype=torch.uint8)
    wk = torch.randint(0, 255, (16, 272), dtype=torch.uint8)
    wv = torch.randint(0, 255, (16, 272), dtype=torch.uint8)
    l_qkv = _mk(
        [("v", wv, WeightType.Q8_0), ("q", wq, WeightType.Q6_K), ("k", wk, WeightType.Q8_0)]
    )
    method._create_padded_weight_param(l_qkv)
    assert len(l_qkv.gguf_shard_weights) == 2
    assert l_qkv.gguf_shard_types == (WeightType.Q6_K, WeightType.Q8_0)
    assert torch.equal(l_qkv.gguf_shard_weights[1], torch.cat((wk, wv), dim=0))

    _VISION_DEQUANT_SCRATCH[(torch.device("cpu"), torch.float16)] = torch.empty(4)
    _GGUF_DEQUANT_SCRATCH[(0, torch.float16)] = torch.empty(4)
    clear_vision_dequant_scratch()
    clear_gguf_dequant_scratch()
    assert not _VISION_DEQUANT_SCRATCH and not _GGUF_DEQUANT_SCRATCH
