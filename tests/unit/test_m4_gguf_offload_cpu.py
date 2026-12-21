"""CPU unit tests for Milestone 4: native Volta sm_70 GGUF stack & v0.35.0 TieringOffloadingSpec."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ROOT = REPO_ROOT / "engine"
PKGS_ROOT = REPO_ROOT / "packages"


def _load_module_from_path(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_m4_sm70_gguf_sources_and_engine_hooks_exist() -> None:
    """Verify native Volta sm_70 GGML CUDA sources, loader, and vLLM 0.35.0 GGUF hooks exist."""
    gguf_csrc = ENGINE_ROOT / "csrc" / "sm70_gguf"
    for fn in (
        "ggml-common.h",
        "vecdotq.cuh",
        "dequantize.cuh",
        "mmvq.cuh",
        "mmq.cuh",
        "moe.cuh",
        "moe_vec.cuh",
        "sm70_gguf_kernels.cu",
        "sm70_gguf_bindings.cpp",
    ):
        assert (gguf_csrc / fn).is_file(), f"missing sm70_gguf source {fn}"

    for rel in (
        "vllm/platforms/sm70_gguf.py",
        "vllm/transformers_utils/gguf_fast_fields.py",
        "vllm/transformers_utils/gguf_tensor_reader.py",
        "vllm/transformers_utils/gguf_files.py",
        "vllm/transformers_utils/gguf_utils.py",
        "vllm/transformers_utils/gguf_config.py",
        "vllm/tokenizers/gguf.py",
        "vllm/model_executor/layers/quantization/gguf_layout.py",
        "vllm/model_executor/layers/quantization/gguf.py",
        "vllm/model_executor/model_loader/gguf_multimodal.py",
        "vllm/model_executor/model_loader/gguf_loader.py",
        "vllm/model_executor/model_loader/gguf_adapters/__init__.py",
        "vllm/model_executor/model_loader/gguf_adapters/qwen35.py",
        "vllm/model_executor/model_loader/gguf_adapters/qwen35_moe.py",
        "vllm/model_executor/model_loader/gguf_adapters/qwen4exp.py",
    ):
        assert (ENGINE_ROOT / rel).is_file(), f"missing {rel}"

    # Verify _custom_ops registers all 6 GGML ops via ensure_sm70_gguf_loaded
    custom_ops_src = (ENGINE_ROOT / "vllm" / "_custom_ops.py").read_text()
    for sym in (
        "ensure_sm70_gguf_loaded",
        "def ggml_dequantize",
        "def ggml_mul_mat_vec_a8",
        "def ggml_mul_mat_a8",
        "def ggml_moe_a8",
        "def ggml_moe_a8_vec",
        "def ggml_moe_get_block_size",
    ):
        assert sym in custom_ops_src

    # Verify Qwen4Exp QSA disables fuse_indexer_projection for gguf (mixed uint8/fp16 guard)
    qsa_src = (ENGINE_ROOT / "vllm" / "models" / "qwen4_exp" / "nvidia" / "qsa.py").read_text()
    assert '"gguf"' in qsa_src

    # Verify Qwen4Exp PLE GGUF method & pinned host routing
    ple_common_src = (
        ENGINE_ROOT / "vllm" / "models" / "qwen4_exp" / "common" / "ngram_embedding.py"
    ).read_text()
    assert "class Qwen4ExpPLEGGUFEmbeddingMethod" in ple_common_src
    assert "ple_uva_gather_ex" in ple_common_src
    assert 'register_buffer("weight"' in ple_common_src

    # Verify q4sfuse EP4 GGUF partial custom op for sm70_hcx 1-hop fusion
    ep4_gguf_src = (PKGS_ROOT / "q4sfuse" / "q4sfuse" / "ep4_moe_gguf.py").read_text()
    assert "q4s_ep4_gguf_partial" in ep4_gguf_src
    assert "_sm70_partial_output" in ep4_gguf_src


def test_gguf_head_tiling_layout_roundtrip_and_tp4_sharding() -> None:
    """Verify GGUFHeadTilingLayout input/weight roundtrip and TP4 block-aligned sharding."""
    mod = _load_module_from_path(
        "test_m4_gguf_layout",
        ENGINE_ROOT / "vllm" / "model_executor" / "layers" / "quantization" / "gguf_layout.py",
    )
    layout = mod.GGUFHeadTilingLayout(heads_per_group=4, head_dim=128)

    # 8 groups * 4 heads_per_group * 128 = 4096 logical dim
    x = torch.arange(2 * 4096, dtype=torch.float32).reshape(2, 4096)
    x_gguf = layout.input_to_gguf(x)
    assert x_gguf.shape == x.shape
    assert not torch.equal(x_gguf, x)

    # weight_to_vllm is the exact inverse of input_to_gguf along dim=-1
    x_restored = layout.weight_to_vllm(x_gguf, dim=-1)
    assert torch.equal(x_restored, x)

    # Dot product invariance: x_gguf @ w_gguf.T == x @ w_vllm.T
    # Use float64 with deterministic unit-scale inputs so BLAS reduction-order
    # differences across Apple Accelerate and x86 MKL/OpenBLAS cannot dominate.
    gen = torch.Generator().manual_seed(0)
    x_dot = torch.randn(2, 4096, generator=gen, dtype=torch.float64)
    w_gguf = torch.randn(16, 4096, generator=gen, dtype=torch.float64)
    w_vllm = layout.weight_to_vllm(w_gguf, dim=1)
    assert torch.allclose(
        layout.input_to_gguf(x_dot) @ w_gguf.T,
        x_dot @ w_vllm.T,
        atol=1e-10,
        rtol=1e-10,
    )

    # TP4 shard_weight selects each rank's 2 groups across all 4 head tiles (Q8_0 block_size=32)
    # 8 groups * 4 heads_per_group = 32 head-groups; 128 cols per head -> packed dim = 4096 bytes
    packed = torch.arange(16 * 4096, dtype=torch.uint8).reshape(16, 4096)
    shards = [
        layout.shard_weight(
            packed,
            dim=1,
            logical_size=4096,
            block_size=32,
            tp_rank=r,
            tp_size=4,
        )
        for r in range(4)
    ]
    assert all(s.shape == (16, 1024) for s in shards)
    # Reassembling each head tile across ranks recovers the exact packed tensor
    rebuilt = torch.cat(
        [s.reshape(16, 4, 2, 128) for s in shards],
        dim=2,
    ).reshape(16, 4096)
    assert torch.equal(rebuilt, packed)

    # Block alignment violation must raise ValueError
    with pytest.raises(ValueError, match="not aligned to GGML block size"):
        layout.shard_weight(
            packed,
            dim=1,
            logical_size=4096,
            block_size=512,  # local_groups(2) * head_dim(128) = 256 % 512 != 0
            tp_rank=0,
            tp_size=4,
        )


def _sample_qwen4exp_metadata() -> dict[str, Any]:
    return {
        "general.architecture": "qwen4exp",
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.block_count": 5,  # 4 backbone + 1 MTP
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.vocab_size": 248320,
        "qwen4exp.context_length": 262144,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.rope.freq_base": 10000000.0,
        "qwen4exp.rope.dimension_count": 64,
        "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.time_step_rank": 32,
        "qwen4exp.ssm.inner_size": 4096,
        "qwen4exp.attention.recurrent_layers": [True, True, True, False, False],
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
        "qwen4exp.expert_feed_forward_length": 512,
        "qwen4exp.expert_shared_feed_forward_length": 512,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.hyper_connection.low_rank": 256,
        "qwen4exp.attention.indexer.head_count": 8,
        "qwen4exp.attention.indexer.key_length": 64,
        "qwen4exp.attention.indexer.top_k": 512,
        "qwen4exp.attention.compress_ratios": [0, 0, 0, 16, 16],
        "qwen4exp.ple.layers": [1],
        "qwen4exp.ple.ngram_size": 4,
        "qwen4exp.ple.heads_per_ngram": 4,
        "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.embedding_length_per_layer_input": 256,
        "qwen4exp.ple.layer_multipliers": [1, 3, 5, 7],
        "qwen4exp.ple.head_offsets": [i * 1024 for i in range(12)],
        "qwen4exp.ple.head_vocab_sizes": [1024] * 12,
        "qwen4exp.ple.eos_token_id": 248044,
    }


def test_gguf_config_dict_qwen4exp_indexed_attention_and_ple(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify gguf_config_dict emits indexed_attention, PLE metadata, and MTP count for qwen4exp."""
    # Stub transformers & FastFieldsReader if running in minimal local CPU env
    if "transformers" not in sys.modules:
        tf_stub = types.ModuleType("transformers")
        tf_stub.AutoConfig = object  # type: ignore[attr-defined]
        tf_stub.PretrainedConfig = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", tf_stub)
    if "vllm.transformers_utils.gguf_fast_fields" not in sys.modules:
        for pkg in ("vllm", "vllm.transformers_utils"):
            if pkg not in sys.modules:
                m = types.ModuleType(pkg)
                m.__path__ = []  # type: ignore[attr-defined]
                monkeypatch.setitem(sys.modules, pkg, m)
        ff_stub = types.ModuleType("vllm.transformers_utils.gguf_fast_fields")
        ff_stub.FastFieldsReader = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm.transformers_utils.gguf_fast_fields", ff_stub)

    mod = _load_module_from_path(
        "test_m4_gguf_config",
        ENGINE_ROOT / "vllm" / "transformers_utils" / "gguf_config.py",
    )
    cfg = mod.gguf_config_dict(_sample_qwen4exp_metadata())
    assert cfg["model_type"] == "qwen4_exp_text"
    assert cfg["architectures"] == ["Qwen4ExpForCausalLM"]
    assert cfg["num_hidden_layers"] == 4
    assert cfg["num_nextn_predict_layers"] == 1
    assert cfg["layer_types"] == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "indexed_attention",
    ]
    assert cfg["hc_count"] == 4
    assert cfg["hc_lowrank"] == 256
    assert cfg["indexer_compress_ratio"] == 16
    assert cfg["ple_layer_ids"] == [2]  # 1-based layer id for GGUF layer index 1
    assert cfg["ple_embed_dim"] == 256 * 12
    assert cfg["gguf_ple_eos_token_id"] == 248044
    assert cfg["rope_parameters"]["mrope_section"] == [11, 11, 10]
    assert cfg["rope_parameters"]["mrope_interleaved"] is True


def test_qwen4exp_adapter_expand_and_ple_mapping() -> None:
    """Verify Qwen4ExpAdapter splits merged HC/GDN tensors and maps PLE ngram table (when gguf installed)."""
    pytest.importorskip("gguf")
    # Ensure repo engine is importable (without shadowing installed vllm with compiled _C)
    if importlib.util.find_spec("vllm") is None and str(ENGINE_ROOT) not in sys.path:
        sys.path.append(str(ENGINE_ROOT))
    from collections import namedtuple
    from types import SimpleNamespace

    from vllm.model_executor.model_loader.gguf_adapters.qwen4exp import Qwen4ExpAdapter

    FakeTensor = namedtuple(
        "FakeTensor",
        ["name", "shape", "n_elements", "n_bytes", "data_offset", "data", "tensor_type"],
    )
    cfg = SimpleNamespace(
        num_hidden_layers=4,
        hidden_size=2048,
        hc_count=4,
        hc_lowrank=256,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        ple_layer_ids=[2],
        tie_word_embeddings=False,
    )
    adapter = Qwen4ExpAdapter(cfg)

    # Test expand_shared_inputs on hc_attn_down_inject (rows = 256 + 4 = 260, cols = 2048*4 = 8192)
    arr = np.zeros((260, 8192), dtype=np.float16)
    t_hc = FakeTensor(
        name="blk.0.hc_attn_down_inject.weight",
        shape=np.array([8192, 260]),
        n_elements=8192 * 260,
        n_bytes=arr.nbytes,
        data_offset=1024,
        data=arr,
        tensor_type=1,
    )
    # Test ssm_beta_alpha (rows = 32 + 32 = 64, cols = 2048)
    arr_ba = np.zeros((64, 2048), dtype=np.float16)
    t_ba = FakeTensor(
        name="blk.0.ssm_beta_alpha.weight",
        shape=np.array([2048, 64]),
        n_elements=2048 * 64,
        n_bytes=arr_ba.nbytes,
        data_offset=4096,
        data=arr_ba,
        tensor_type=1,
    )
    expanded = adapter.expand_shared_inputs(
        {t_hc.name: t_hc, t_ba.name: t_ba, "per_layer_token_embd.weight": t_ba}
    )
    assert "blk.0.hc_attn_down.weight" in expanded
    assert "blk.0.hc_attn_inject.weight" in expanded
    assert tuple(expanded["blk.0.hc_attn_down.weight"].shape) == (8192, 256)
    assert tuple(expanded["blk.0.hc_attn_inject.weight"].shape) == (8192, 4)
    assert "blk.0.ssm_beta.weight" in expanded
    assert "blk.0.ssm_alpha.weight" in expanded

    nmap = adapter.build_name_map(expanded)
    assert (
        nmap["per_layer_token_embd.weight"]
        == "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    )
    assert adapter.is_linear("model.layers.0.self_attn.qkv_proj.weight") is True
    assert adapter.is_linear("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight") is False
    assert adapter.is_linear("model.layers.1.ple.ple_embedding.ngram_embedding.weight") is False
    assert adapter.is_linear("model.layers.0.mlp.gate.weight") is False


def test_neuromance_offload_spec_v035_compat_and_tier_config() -> None:
    """Verify NeuromanceTieredOffloadingSpec exposes v0.35.0 1-arg init & injects ring layout_hash."""
    src = (PKGS_ROOT / "neuromance-kv" / "neuromance_kv" / "offload_spec.py").read_text()
    assert "NeuromanceTieredOffloadingSpec = HoneycombTieredOffloadingSpec" in src
    assert "extra_config_keys = TieringOffloadingSpec.extra_config_keys" in src
    assert "if kv_cache_config is None:" in src
    assert '"neuromance_shm_ring"' in src
    assert '"neuromance_flash_ring"' in src
    assert "def get_manager(self, *args: Any, **kwargs: Any)" in src
