"""CPU unit tests for the 4 vLLM 0.35.0 parity ports and plugin compat shims.

Covers:
  1. `q4sfuse.qsa_nvfp4`: zero-copy carving of vLLM 0.35.0 4D `[B, 1, BS, 296]`
     and legacy 5D `[B, 2, BS, 1, 148]` KV buffers, plus `copy_kv_cache_blocks_inplace`
     CoW hook registration.
  2. `q4sfuse.ple_bf16`: `_Q4SV035PinnedPLEMethod` detection & `ngram_embedding.py`
     `prefer_pinned_host` gate.
  3. `sm70_sparse_target`: Volta `vf 0.1.7` spoofed-capability detection and
     `KernelConfig` / `LogitsProcessor` / `Qwen4Exp` / `Qwen3_5` wiring.
  4. `--partial-prefix-cache`: `CacheConfig`, `EngineArgs`, and
     `resolve_kv_cache_block_sizes` resolving fine-grained `hash_block_size=64`
     for hybrid 2048-token Mamba + Attention + QSA Indexer layouts.
  5. `vllm._sm70_ops`, `flash_v100.kv_layout`, `inkling_v100`, and `q27fuse`
     vLLM 0.35.0 compatibility shims.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ROOT = REPO_ROOT / "engine"
PKGS_ROOT = REPO_ROOT / "packages"


def _load_mod(name: str, path: Path):
    import sys

    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_qsa_nvfp4_carves_v035_4d_and_legacy_5d_views() -> None:
    qsa = _load_mod("test_qsa_nvfp4_carve", PKGS_ROOT / "q4sfuse/q4sfuse/qsa_nvfp4.py")

    # 1. vLLM 0.35.0 4D unified layout [num_blocks, 1, block_size, 296] uint8
    raw4 = torch.zeros((4, 1, 64, 296), dtype=torch.uint8)
    kv_nvfp4, kv_gs, num_blocks, bs = qsa._carve_vllm_device_nvfp4_views(raw4, allow_cpu=True)
    assert num_blocks == 4
    assert bs == 64
    assert tuple(kv_nvfp4.shape) == (4, 2, 64, 144)
    assert tuple(kv_gs.shape) == (4, 64, 2)
    assert kv_nvfp4.dtype == torch.uint8
    assert kv_gs.dtype == torch.float32
    assert kv_nvfp4.data_ptr() == raw4.data_ptr()
    assert kv_gs.data_ptr() == raw4.data_ptr() + 2 * 64 * 144
    # Mutating carved views writes strictly inside the corresponding block of raw4.
    kv_nvfp4[2, 1, 5, 7] = 0x5A
    kv_gs[2, 5, 1] = 1.5
    assert kv_nvfp4[2, 1, 5, 7].item() == 0x5A
    assert kv_gs[2, 5, 1].item() == pytest.approx(1.5)
    assert raw4[1].sum().item() == 0 and raw4[3].sum().item() == 0

    # 2. Padded hybrid block stride (e.g. BLHNC or padded page > 296*BS)
    backing = torch.zeros((4, 64 * 296 + 512), dtype=torch.uint8)
    raw4_padded = torch.as_strided(
        backing,
        size=(4, 1, 64, 296),
        stride=(64 * 296 + 512, 64 * 296, 296, 1),
    )
    kv_p, gs_p, nb_p, bs_p = qsa._carve_vllm_device_nvfp4_views(raw4_padded, allow_cpu=True)
    assert (nb_p, bs_p) == (4, 64)
    assert kv_p.stride(0) == 64 * 296 + 512
    assert gs_p.stride(0) == (64 * 296 + 512) // 4

    # 3. Legacy 1Cat 5D layout [num_blocks, 2, block_size, 1, 148] uint8
    raw5 = torch.zeros((3, 2, 32, 1, 148), dtype=torch.uint8)
    kv5, gs5, nb5, bs5 = qsa._carve_vllm_device_nvfp4_views(raw5, allow_cpu=True)
    assert (nb5, bs5) == (3, 32)
    assert tuple(kv5.shape) == (3, 2, 32, 144)
    assert tuple(gs5.shape) == (3, 32, 2)


def test_flash_v100_kv_layout_split_4d_and_5d() -> None:
    kl = _load_mod(
        "test_flash_v100_kv_layout",
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_v100/kv_layout.py",
    )

    kv4 = torch.arange(2 * 1 * 4 * 16, dtype=torch.uint8).reshape(2, 1, 4, 16)
    k4, v4 = kl.split_paged_kv_cache(kv4)
    assert tuple(k4.shape) == (2, 4, 1, 8)
    assert tuple(v4.shape) == (2, 4, 1, 8)
    assert k4.data_ptr() == kv4.data_ptr()
    assert k4.stride(0) == kv4.stride(0)

    kv5 = torch.zeros((2, 2, 4, 1, 8), dtype=torch.uint8)
    k5, v5 = kl.split_paged_kv_cache(kv5)
    assert tuple(k5.shape) == (2, 4, 1, 8)
    assert tuple(v5.shape) == (2, 4, 1, 8)


def test_parity_sources_ast_and_key_hooks() -> None:
    """Verify all newly ported vLLM/plugin files parse cleanly and expose expected hooks."""
    paths = [
        ENGINE_ROOT / "vllm/_sm70_ops.py",
        ENGINE_ROOT / "vllm/config/cache.py",
        ENGINE_ROOT / "vllm/config/kernel.py",
        ENGINE_ROOT / "vllm/engine/arg_utils.py",
        ENGINE_ROOT / "vllm/model_executor/kernels/linear/qpn/fp8.py",
        ENGINE_ROOT / "vllm/model_executor/layers/logits_processor.py",
        ENGINE_ROOT / "vllm/model_executor/layers/sm70_topk_gather.py",
        ENGINE_ROOT / "vllm/model_executor/models/qwen3_5.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/model.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/ngram_embedding.py",
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_v100/kv_layout.py",
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_v100/dense_prefill.py",
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_v100/ops.py",
        ENGINE_ROOT / "vllm/v1/core/kv_cache_utils.py",
        ENGINE_ROOT / "vllm/v1/worker/utils.py",
        ENGINE_ROOT / "vllm/v1/worker/gpu/model_runner.py",
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/target_sampling.py",
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/sm70_sparse_target.py",
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/dflash2/sparse_rejection.py",
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        PKGS_ROOT / "q4sfuse/q4sfuse/qsa_nvfp4.py",
        PKGS_ROOT / "q4sfuse/q4sfuse/ple_bf16.py",
        PKGS_ROOT / "inkling-v100/inkling_v100/attention.py",
        PKGS_ROOT / "inkling-v100/inkling_v100/conv_state.py",
        PKGS_ROOT / "q27fuse/q27fuse/__init__.py",
        PKGS_ROOT / "q27fuse/q27fuse/patch.py",
        PKGS_ROOT / "q27fuse/q27fuse/ops.py",
        PKGS_ROOT / "q27fuse/q27fuse/smallrows.py",
        PKGS_ROOT / "q27fuse/q27fuse/spec_k.py",
        PKGS_ROOT / "q27fuse/q27fuse/ts_qjl2.py",
        PKGS_ROOT / "q27fuse/q27fuse/k6v4.py",
        PKGS_ROOT / "q27fuse/q27fuse/k8v4.py",
        PKGS_ROOT / "q27fuse/q27fuse/dfly2.py",
    ]
    for p in paths:
        assert p.is_file(), f"Missing expected file: {p}"
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    # Key parity anchors
    cache_src = (ENGINE_ROOT / "vllm/config/cache.py").read_text(encoding="utf-8")
    assert "partial_prefix_cache: bool = False" in cache_src
    arg_src = (ENGINE_ROOT / "vllm/engine/arg_utils.py").read_text(encoding="utf-8")
    assert '"--partial-prefix-cache"' in arg_src
    kvu_src = (ENGINE_ROOT / "vllm/v1/core/kv_cache_utils.py").read_text(encoding="utf-8")
    assert "partial_prefix_cache" in kvu_src
    wu_src = (ENGINE_ROOT / "vllm/v1/worker/utils.py").read_text(encoding="utf-8")
    assert "def register_kv_cache_block_copy_hook" in wu_src
    ple_src = (ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/ngram_embedding.py").read_text(
        encoding="utf-8"
    )
    assert "prefer_pinned_host" in ple_src
    st_src = (
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/sm70_sparse_target.py"
    ).read_text(encoding="utf-8")
    assert "is_volta_gpu" in st_src and "num_rejected=num_rejected" in st_src


def test_partial_prefix_cache_resolves_hash_block_size_64() -> None:
    """When vLLM is importable, verify --partial-prefix-cache resolves hash_block_size=64."""
    try:
        from vllm.config.cache import CacheConfig
        from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
        from vllm.v1.core.single_type_kv_cache_manager import (
            CircularBufferManager,
            FullAttentionManager,
            MambaManager,
        )
        from vllm.v1.kv_cache_interface import (
            AttentionSpec,
            KVCacheConfig,
            KVCacheGroup,
            MambaSpec,
            MLAAttentionSpec,
        )
    except Exception:
        pytest.skip("vllm package not importable in this host Python environment")

    attn_spec = AttentionSpec(
        block_size=2048, num_kv_heads=1, head_size=148, head_size_v=148, dtype=torch.uint8
    )
    idx_spec = MLAAttentionSpec(
        block_size=2048, num_kv_heads=1, head_size=64, dtype=torch.float16, tokens_per_state=4
    )
    raw_spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, head_size_v=0, dtype=torch.float16
    )
    mamba_spec = MambaSpec(
        shapes=((32, 128, 128), (128, 4)),
        dtypes=(torch.float32, torch.float16),
        block_size=2048,
    )
    groups = [
        KVCacheGroup(
            manager_config=FullAttentionManager.config(),
            kv_cache_specs={"layers.3.attn": attn_spec, "layers.3.idx": idx_spec},
            block_size=2048,
        ),
        KVCacheGroup(
            manager_config=CircularBufferManager.config(),
            kv_cache_specs={"layers.3.raw": raw_spec},
            block_size=16,
        ),
        KVCacheGroup(
            manager_config=MambaManager.config(enable_prefix_caching=True),
            kv_cache_specs={"layers.0.mamba": mamba_spec},
            block_size=2048,
        ),
    ]
    kv_cfg = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)

    class _ParallelCfg:
        decode_context_parallel_size = 1

    class _VllmCfg:
        def __init__(self, partial: bool) -> None:
            self.cache_config = CacheConfig(
                block_size=2048,
                mamba_block_size=2048,
                enable_prefix_caching=True,
                partial_prefix_cache=partial,
            )
            self.parallel_config = _ParallelCfg()
            self.kv_transfer_config = None

    sched_bs_off, hash_bs_off = resolve_kv_cache_block_sizes(kv_cfg, _VllmCfg(False))
    assert (sched_bs_off, hash_bs_off) == (2048, 2048)

    sched_bs_on, hash_bs_on = resolve_kv_cache_block_sizes(kv_cfg, _VllmCfg(True))
    assert (sched_bs_on, hash_bs_on) == (2048, 64)


def test_sm70_cuda_sources_avoid_cuda12_13_device_prop_abi_fields() -> None:
    """Guard against CUDA 12 nvcc vs CUDA 13 libcudart cudaDeviceProp layout mismatch.

    nvcc 12.9 compiles native sm_70 cubins with CUDA 12's cudaDeviceProp struct
    offsets, while CUDA 13 libcudart removes deprecated fields and shifts
    major, minor, multiProcessorCount, and sharedMemPerBlockOptin. All sm_70
    sources must query scalar attributes via ABI-invariant cudaDeviceGetAttribute.
    """
    forbidden_tokens = (
        "->sharedMemPerBlockOptin",
        ".sharedMemPerBlockOptin",
        "->multiProcessorCount",
        ".multiProcessorCount",
    )
    roots = [
        ENGINE_ROOT / "flash_attn_v100/_csrc",
        ENGINE_ROOT / "csrc/sm70_comm",
        ENGINE_ROOT / "csrc/sm70_qsa",
        ENGINE_ROOT / "csrc/sm70_qpn",
        PKGS_ROOT / "q4sfuse/q4sfuse/csrc",
        PKGS_ROOT / "inkling-v100/inkling_v100/csrc",
    ]
    violations: list[str] = []
    for root in roots:
        for path in sorted(root.rglob("*.cu")):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden_tokens:
                if tok in text:
                    violations.append(f"{path.relative_to(REPO_ROOT)} contains {tok}")
    assert not violations, "CUDA 12/13 ABI-unsafe cudaDeviceProp reads:\n" + "\n".join(violations)

    for hdr in (
        ENGINE_ROOT / "flash_attn_v100/_csrc/include/flash_v100_volta.h",
        ENGINE_ROOT / "csrc/sm70_volta_check.h",
    ):
        txt = hdr.read_text(encoding="utf-8")
        assert "cudaDeviceGetAttribute" in txt
        assert "cudaDevAttrMaxSharedMemoryPerBlockOptin" in txt
        assert "cudaDevAttrMultiProcessorCount" in txt


def test_volta_runtime_guards_and_defaults() -> None:
    """Verify Volta runtime guards in cuda.py, mm_input_norm.py, qsa_indexer.py, and qsa_nvfp4.py."""
    cuda_py = (ENGINE_ROOT / "vllm/platforms/cuda.py").read_text(encoding="utf-8")
    assert "def apply_config_platform_defaults" in cuda_py
    assert "CUDAGraphMode.FULL_DECODE_ONLY" in cuda_py
    assert "enable_extensible_kv_cache = False" in cuda_py

    mm_norm = (ENGINE_ROOT / "vllm/model_executor/layers/fusion/mm_input_norm.py").read_text(
        encoding="utf-8"
    )
    assert "hf_config_path" in mm_norm

    qsa_idx = (ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py").read_text(
        encoding="utf-8"
    )
    assert "min(max_logits_mb, 64)" in qsa_idx

    qsa_nvfp4 = (PKGS_ROOT / "q4sfuse/q4sfuse/qsa_nvfp4.py").read_text(encoding="utf-8")
    assert "_nvfp4_align_hybrid_block_size" in qsa_nvfp4
    assert "mamba_page_size_padded = nvfp4_page" in qsa_nvfp4


def test_regression_guards_ipc_sm70_q27_and_refine_v035() -> None:
    """Guard key regression fixes verified during the 1Cat vs NEUROMANCE A/B suite."""
    # 1. CustomAllreduce expandable_segments CUDA-IPC guard (eliminates OOM retries)
    car = (
        ENGINE_ROOT / "vllm/distributed/device_communicators/custom_all_reduce.py"
    ).read_text(encoding="utf-8")
    assert "_LegacyCudaIpcProbe" in car
    assert "_disable_expandable_segments_for_cuda_ipc" in car
    assert "def _ipc_graph_input" in car

    # 2. CompressedTensors Volta sm_70 capability floor for NVFP4 & W8A16 FP8
    ct_fp4 = (
        ENGINE_ROOT
        / "vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py"
    ).read_text(encoding="utf-8")
    assert "return 70" in ct_fp4
    ct_fp8 = (
        ENGINE_ROOT
        / "vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a16_fp8.py"
    ).read_text(encoding="utf-8")
    assert "return 70" in ct_fp8

    # 3. Native sm_70 QSA lexicographic topk + GDN verify hooks
    qsa_bindings = (ENGINE_ROOT / "csrc/sm70_qsa/sm70_qsa_bindings.cpp").read_text(
        encoding="utf-8"
    )
    assert "qsa_lexicographic_topk" in qsa_bindings
    assert "sm70_gdn_verify_out" in qsa_bindings

    # 4. q27fuse vLLM 0.35 dual-compat guards
    q27_patch = (PKGS_ROOT / "q27fuse/q27fuse/patch.py").read_text(encoding="utf-8")
    assert "Qwen3MoeMLP" in q27_patch
    assert 'getattr(self, "layer_scale", None)' in q27_patch
    assert 'hasattr(torch.ops.vllm, "sm70_tp4_all_reduce_gemma_rms_norm")' in q27_patch
    for kv_mod in ("ts_qjl2.py", "k6v4.py", "k8v4.py"):
        src = (PKGS_ROOT / "q27fuse/q27fuse" / kv_mod).read_text(encoding="utf-8")
        assert "_orig_fwd_has_output" in src
        assert "**kwargs" in src

    # 5. Atomic Host-UVA refinement slab offloading on vLLM 0.35+
    refine = (PKGS_ROOT / "neuromance-kv/neuromance_kv/refine_hooks.py").read_text(
        encoding="utf-8"
    )
    assert "def discover_refine_plan_v035" in refine
    assert "libcudart.so.13" in refine
    offload = (PKGS_ROOT / "neuromance-kv/neuromance_kv/offload_spec.py").read_text(
        encoding="utf-8"
    )
    assert "_NeuromanceV035CPUOffloadingWorker" in offload

    # 6. GGUFLMHeadMethod inheritance fix in q4sfuse.gguf_dense
    gguf_dense = (PKGS_ROOT / "q4sfuse/q4sfuse/gguf_dense.py").read_text(encoding="utf-8")
    assert "GGUFLMHeadMethod" in gguf_dense

    # 7. flash_v100 4D->5D zero-copy KV split, prefix helpers, and SM70 FP8 KV opt-in
    kv_layout = (
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_v100/kv_layout.py"
    ).read_text(encoding="utf-8")
    assert "torch.as_strided" in kv_layout
    assert "def has_prefix_context" in kv_layout
    assert "def normalize_query_start_loc_for_available_tokens" in kv_layout
    ops_py = (
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_v100/ops.py"
    ).read_text(encoding="utf-8")
    assert "flash_attn_varlen_func" not in ops_py
    dense_pf = (
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_v100/dense_prefill.py"
    ).read_text(encoding="utf-8")
    assert "flash_attn_varlen_func" not in dense_pf
    fa_v100 = (
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_attn_v100.py"
    ).read_text(encoding="utf-8")
    assert "_allow_sm70_fp8_kv: ClassVar[bool] = True" in fa_v100

    # 8. parallel_state.graph_capture optional context kwarg for DFly2 / breakable_cg
    pstate = (ENGINE_ROOT / "vllm/distributed/parallel_state.py").read_text(encoding="utf-8")
    assert "context: GraphCaptureContext | None = None" in pstate

    # 9. q27fuse & inkling-v100 vLLM 0.35 speculator, backend, logits & RingAPC guards
    for dfly_path in (
        PKGS_ROOT / "q27fuse/q27fuse/dfly2.py",
        PKGS_ROOT / "inkling-v100/inkling_v100/dfly2.py",
    ):
        src = dfly_path.read_text(encoding="utf-8")
        assert "DraftModelSpeculator" in src
        assert "torch.int32" in src
    ink_dfly = (PKGS_ROOT / "inkling-v100/inkling_v100/dfly2.py").read_text(encoding="utf-8")
    assert "def _no_logits_processors" in ink_dfly
    assert "def _make_sampler_output" in ink_dfly
    assert "get_num_sampled_and_rejected" in ink_dfly
    ink_conv = (PKGS_ROOT / "inkling-v100/inkling_v100/conv_state.py").read_text(
        encoding="utf-8"
    )
    assert "req_index_or_id" in ink_conv
    assert "for_capture: bool = False," in ink_conv and "*args," in ink_conv
    assert "def get_supported_kernel_block_sizes(kv_cache_spec=None)" in ink_conv
    assert "cache_hit_alignment_tokens" in ink_conv
    assert "self.coordinator.retention_interval = retention" in ink_conv
    ink_attn = (PKGS_ROOT / "inkling-v100/inkling_v100/attention.py").read_text(encoding="utf-8")
    assert "def get_supported_kernel_block_sizes(kv_cache_spec=None)" in ink_attn
    ink_model = (PKGS_ROOT / "inkling-v100/inkling_v100/model.py").read_text(encoding="utf-8")
    assert "skip_gather: bool = False" in ink_model
    ink_speck = (PKGS_ROOT / "inkling-v100/inkling_v100/spec_k.py").read_text(encoding="utf-8")
    assert "uniform_token_count, *args, **kwargs" in ink_speck
    cfg_model = (ENGINE_ROOT / "vllm/config/model.py").read_text(encoding="utf-8")
    assert '"inkling2",' in cfg_model


def test_m7_m8_full_exercised_parity_ports_ast_and_contracts() -> None:
    """Verify Step 1-5 + M8 exercised fast-path parity ports parse cleanly and keep invariants."""
    new_and_updated = [
        ENGINE_ROOT / "vllm/distributed/device_communicators/sm70_tp4_arn.py",
        ENGINE_ROOT / "vllm/distributed/device_communicators/cuda_communicator.py",
        ENGINE_ROOT / "vllm/distributed/parallel_state.py",
        ENGINE_ROOT / "vllm/model_executor/layers/fused_moe/sm70/mtp_projection.py",
        ENGINE_ROOT / "vllm/model_executor/layers/logits_processor.py",
        ENGINE_ROOT / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
        ENGINE_ROOT / "vllm/model_executor/layers/sm70_compact_topk.py",
        ENGINE_ROOT / "vllm/model_executor/layers/sm70_topk_gather.py",
        ENGINE_ROOT / "vllm/models/qwen3_5/nvidia/model.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/hyperconnection.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/model.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/ops/qsa_shared_key.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/qsa_indexer.py",
        ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/sm70_hcx.py",
        ENGINE_ROOT / "vllm/platforms/cuda.py",
        ENGINE_ROOT / "vllm/platforms/sm70_comm.py",
        ENGINE_ROOT / "vllm/platforms/sm70_qpn.py",
        ENGINE_ROOT / "vllm/v1/sample/ops/topk_topp_triton.py",
        ENGINE_ROOT / "vllm/v1/worker/gpu/model_runner.py",
        ENGINE_ROOT / "vllm/v1/worker/gpu/sample/sampler.py",
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/sm70_greedy_verify.py",
        PKGS_ROOT / "q27fuse/q27fuse/draftscreen.py",
        PKGS_ROOT / "q27fuse/q27fuse/head.py",
        PKGS_ROOT / "q27fuse/q27fuse/patch.py",
        PKGS_ROOT / "q27fuse/q27fuse/smallrows.py",
        PKGS_ROOT / "q27fuse/q27fuse/tail.py",
        PKGS_ROOT / "q4sfuse/q4sfuse/breakable_cg.py",
        PKGS_ROOT / "q4sfuse/q4sfuse/ep4_moe.py",
        PKGS_ROOT / "q4sfuse/q4sfuse/pp_fastpath.py",
        PKGS_ROOT / "q4sfuse/q4sfuse/spec_k.py",
    ]
    for p in new_and_updated:
        assert p.is_file(), f"Missing file: {p}"
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    # 1. Single-call SM70 GDN spec-verify + sigmoid -eps + FlashQLA internal checkpoints
    gdn_src = (
        ENGINE_ROOT / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    ).read_text(encoding="utf-8")
    assert 'self.norm.activation in ("silu", "swish", "sigmoid")' in gdn_src
    assert 'self.gdn_prefill_backend in ("triton", "aiter_flydsl", "flashqla_sm70")' in gdn_src
    assert "def _forward_flashqla_prefill_with_checkpoints(" in gdn_src
    assert "sm70_gdn_verify_gated_norm_out" in gdn_src
    assert "sm70_gdn_causal_conv1d_spec_out" in gdn_src
    assert "sm70_gdn_rmsnorm_gated_out" in gdn_src

    # 2. Compact top-k tie-preserving sort + M<=256 chunking (HCX, compact_topk, topk_gather)
    tt_src = (ENGINE_ROOT / "vllm/v1/sample/ops/topk_topp_triton.py").read_text(
        encoding="utf-8"
    )
    assert "def sort_topk_with_vocab_ties(" in tt_src
    assert "def _sort_topk_with_vocab_ties_kernel(" in tt_src
    assert "256" in (ENGINE_ROOT / "vllm/model_executor/layers/sm70_compact_topk.py").read_text(
        encoding="utf-8"
    )
    assert "256" in (ENGINE_ROOT / "vllm/model_executor/layers/sm70_topk_gather.py").read_text(
        encoding="utf-8"
    )
    assert "256" in (ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/sm70_hcx.py").read_text(
        encoding="utf-8"
    )

    # 3. Greedy verify & compact top-k target sampling wired cleanly into MRv2 + models
    gv_src = (
        ENGINE_ROOT / "vllm/v1/worker/gpu/spec_decode/sm70_greedy_verify.py"
    ).read_text(encoding="utf-8")
    assert "def maybe_sample_greedy(" in gv_src
    assert "def greedy_capability(" in gv_src
    sampler_src = (ENGINE_ROOT / "vllm/v1/worker/gpu/sample/sampler.py").read_text(
        encoding="utf-8"
    )
    assert "def can_use_sm70_greedy_token_fastpath(" in sampler_src
    q4_model_src = (ENGINE_ROOT / "vllm/models/qwen4_exp/nvidia/model.py").read_text(
        encoding="utf-8"
    )
    assert q4_model_src.count("def get_top_tokens(") == 2  # CausalLM + ConditionalGeneration

    # 4. Native SM70 TP4 fused AR+GemmaRMSNorm (CUDA 12/13 ABI-safe) & QPN8 1Cat bridge
    arn_cu = (ENGINE_ROOT / "csrc/sm70_comm/sm70_tp4_arn.cu").read_text(encoding="utf-8")
    assert "sm70_tp4_arn_run" in arn_cu
    assert ".sharedMemPerBlockOptin" not in arn_cu
    assert ".multiProcessorCount" not in arn_cu
    arn_py = (
        ENGINE_ROOT / "vllm/distributed/device_communicators/sm70_tp4_arn.py"
    ).read_text(encoding="utf-8")
    assert "class Sm70Tp4ArnCommunicator" in arn_py
    pstate_src = (ENGINE_ROOT / "vllm/distributed/parallel_state.py").read_text(
        encoding="utf-8"
    )
    assert "sm70_tp4_all_reduce_gemma_rms_norm" in pstate_src
    qpn_src = (ENGINE_ROOT / "vllm/platforms/sm70_qpn.py").read_text(encoding="utf-8")
    assert "sm70_fp8_qpn8" in qpn_src and "weight_scale_inv" in qpn_src

    # 5. Volta capability guards (vf 0.1.7 spoofed-capability safe) + breakable_cg TLS bridge
    for p in (
        ENGINE_ROOT / "vllm/model_executor/layers/fused_moe/sm70/mtp_projection.py",
        PKGS_ROOT / "q27fuse/q27fuse/tail.py",
        PKGS_ROOT / "q27fuse/q27fuse/smallrows.py",
    ):
        txt = p.read_text(encoding="utf-8")
        assert "is_volta_device" in txt or "is_volta_gpu" in txt

    bcg_src = (PKGS_ROOT / "q4sfuse/q4sfuse/breakable_cg.py").read_text(encoding="utf-8")
    assert "BreakableCUDAGraphCapture" in bcg_src
    assert "_tls.active" in bcg_src
    ep4_src = (PKGS_ROOT / "q4sfuse/q4sfuse/ep4_moe.py").read_text(encoding="utf-8")
    assert '"Q4S_EP4_PREALLOC_TOKENS", "1024"' in ep4_src
    ds_src = (PKGS_ROOT / "q27fuse/q27fuse/draftscreen.py").read_text(encoding="utf-8")
    assert "def _reconstruct_dense_rows(" in ds_src
    assert "def __getattr__(self, name: str)" in ds_src


def test_sort_topk_with_vocab_ties_cpu_reference() -> None:
    """Verify CPU fallback of sort_topk_with_vocab_ties preserves descending score + vocab-ID tie order."""
    try:
        from vllm.v1.sample.ops.topk_topp_triton import sort_topk_with_vocab_ties
    except Exception:
        pytest.skip("vllm package not importable in this host Python environment")

    vals = torch.tensor(
        [[1.0, 2.5, 2.5, 0.0, -0.0, -1.0], [3.0, 3.0, 3.0, 1.0, 1.0, 0.5]],
        dtype=torch.float32,
    )
    idxs = torch.tensor(
        [[50, 12, 99, 7, 3, 200], [10, 40, 20, 5, 1, 9]],
        dtype=torch.int64,
    )
    out_v, out_i = sort_topk_with_vocab_ties(
        vals, idxs, vocab_size=248320, descending=True, top_k=4
    )
    assert out_v.shape == (2, 4)
    assert out_i.shape == (2, 4)
    # Descending score, ties broken by larger vocab ID when descending=True
    assert out_v[0].tolist() == pytest.approx([2.5, 2.5, 1.0, 0.0])
    assert out_i[0, :3].tolist() == [99, 12, 50]
    assert out_v[1].tolist() == pytest.approx([3.0, 3.0, 3.0, 1.0])
    assert out_i[1].tolist() == [40, 20, 10, 5]
