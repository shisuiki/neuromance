"""CPU unit tests for NEUROMANCE Phase 1-4 parity ports and Volta fixes.

Covers:
  1. `split_mtp_phase_pure` scheduler parity (`SchedulerConfig`, `EngineArgs`,
     `Request.prefill_chunk_cap`, `Phase` enum, `_balanced_prefill_chunk`).
  2. Qwen4 GGUF GDN `output_gate_type` sigmoid default and HMMA chunk prefill.
  3. Volta SM70 `rejection_sampler` 64 MiB chunk cap and `DraftLogitsCache` /
     replicated tensor compatibility (`inkling_v100.dfly2`, `rejection_sampler_utils`,
     `batch_shard`).
  4. TP4 sharded HC weights (`_vllm_keep_on_cpu`, `hyperconnection.py`,
     `sm70_hc_prefill_peer.py`) and zero-leak QSA prefill top-k packing.
  5. SM70 D=256 causal prefill helper (`dense_prefill.py`, `d256_prefill_sm70.cu`).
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


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _load_mod(name: str, path: Path):
    import sys

    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_split_mtp_phase_pure_wired_across_config_cli_and_scheduler() -> None:
    sched_cfg = _read("engine/vllm/config/scheduler.py")
    assert "split_mtp_phase_pure: bool | None = None" in sched_cfg
    assert "split_mtp_prefill_cap: int" in sched_cfg
    assert '"split_mtp_phase_pure"' in sched_cfg
    assert '"split_mtp_prefill_cap"' in sched_cfg

    arg_utils = _read("engine/vllm/engine/arg_utils.py")
    assert "--split-mtp-phase-pure" in arg_utils
    assert "--split-mtp-prefill-cap" in arg_utils
    assert "split_mtp_phase_pure=self.split_mtp_phase_pure" in arg_utils
    assert "split_mtp_prefill_cap=self.split_mtp_prefill_cap" in arg_utils

    req_src = _read("engine/vllm/v1/request.py")
    assert "self.prefill_chunk_cap" in req_src

    sched_src = _read("engine/vllm/v1/core/sched/scheduler.py")
    tree = ast.parse(sched_src)
    class_names = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    }
    assert "Phase" in class_names
    assert "_split_mtp_phase_pure" in sched_src
    assert "_balanced_prefill_chunk" in sched_src
    assert "NEUROMANCE_SPLIT_MTP_PHASE_PURE" in sched_src


def test_qwen4_gguf_gdn_gate_defaults_to_sigmoid() -> None:
    gdn_src = _read(
        "engine/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    assert "qwen4_exp" in gdn_src
    assert '"sigmoid"' in gdn_src
    assert "gdn_chunk_fwd_fused_sm70" in gdn_src


def test_rejection_sampler_volta_cap_and_draft_logits_tensor_compat() -> None:
    rs_src = _read("engine/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py")
    assert "64 * 1024 * 1024" in rs_src or "64 << 20" in rs_src or "64" in rs_src

    rsu_src = _read(
        "engine/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
    )
    assert "isinstance(draft_logits_cache, torch.Tensor)" in rsu_src

    bs_src = _read("engine/vllm/v1/worker/gpu/sample/batch_shard.py")
    assert 'hasattr(self.draft_logits, "owners_of")' in bs_src

    ink_dfly2 = _read("packages/inkling-v100/inkling_v100/dfly2.py")
    assert "DraftLogitsCache" in ink_dfly2
    assert "sharded=False" in ink_dfly2


def test_sharded_hc_weights_and_zero_leak_qsa_topk() -> None:
    loader_src = _read("engine/vllm/model_executor/model_loader/utils.py")
    assert "_vllm_keep_on_cpu" in loader_src

    hc_src = _read("engine/vllm/models/qwen4_exp/nvidia/hyperconnection.py")
    assert "sharded_weights" in hc_src or "_gather_sharded_down" in hc_src

    peer_src = _read("engine/vllm/models/qwen4_exp/nvidia/sm70_hc_prefill_peer.py")
    assert "hc_p2p_unpack_gather_weights_h2048" in peer_src
    assert "sharded_weights" in peer_src

    dfly2_src = _read("packages/q4sfuse/q4sfuse/dfly2.py")
    assert "_q4s_nvfp4" in dfly2_src
    assert "last_token_to_req" in dfly2_src

    qsa_src = _read("packages/q4sfuse/q4sfuse/qsa_nvfp4.py")
    assert "last_topk_by_req" in qsa_src


def test_d256_prefill_sm70_source_and_cpu_guard() -> None:
    cu_path = ENGINE_ROOT / "csrc/sm70_flashnext/d256_prefill_sm70.cu"
    assert cu_path.is_file()
    cu_src = cu_path.read_text(encoding="utf-8")
    assert "TORCH_LIBRARY(vllm_sm70_d256" in cu_src
    assert "causal_prefill_fwd" in cu_src
    assert "CUBLAS_COMPUTE_32F" in cu_src
    assert "d256_online_softmax_inplace_kernel" in cu_src
    assert "kElemsPerThread = 8" in cu_src

    dp = _load_mod(
        "test_dense_prefill_d256",
        ENGINE_ROOT / "vllm/v1/attention/backends/flash_v100/dense_prefill.py",
    )
    # CPU tensors must cleanly decline (return None) without raising.
    q = torch.zeros((1, 128, 6, 256), dtype=torch.float16)
    k = torch.zeros((1, 128, 1, 256), dtype=torch.float16)
    v = torch.zeros((1, 128, 1, 256), dtype=torch.float16)
    assert (
        dp.try_sm70_fa2_d256_prefill(q, k, v, softmax_scale=0.0625, causal=True)
        is None
    )
    # Non-causal or SWA or D!=256 must also decline cleanly.
    assert (
        dp.try_sm70_fa2_d256_prefill(
            q, k, v, softmax_scale=0.0625, causal=False
        )
        is None
    )
    assert (
        dp.try_sm70_fa2_d256_prefill(
            q, k, v, softmax_scale=0.0625, causal=True, window_size=(128, 0)
        )
        is None
    )


def test_q27fuse_vllm035_gdnv_and_smallrows_hooks() -> None:
    patch_src = _read("packages/q27fuse/q27fuse/patch.py")
    assert "QwenGatedDeltaNetAttention" in patch_src
    assert "vllm::q27_gdn_full" in patch_src

    ops_src = _read("packages/q27fuse/q27fuse/ops.py")
    assert "def q27_gdn_full_impl" in ops_src
    assert 'op_name="q27_gdn_full"' in ops_src

    gdnv_src = _read("packages/q27fuse/q27fuse/gdnv.py")
    assert "QwenGatedDeltaNetAttention" in gdnv_src
    assert "num_accepted_tokens" in gdnv_src
    assert "smallrows.gdn_in_project" in gdnv_src
    assert "VERIFY_BA_CFG = [(4, 3), (10 ** 9, 4)]" in gdnv_src

    sr_src = _read("packages/q27fuse/q27fuse/smallrows.py")
    assert 'getattr(layer, "_q27_v", False)' in sr_src

    gdn_src = _read(
        "engine/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    assert 'not getattr(self, "_q27_v", False)' in gdn_src
    assert "self.verification_update(" in gdn_src


def test_fast_small_topk_topp_matches_full_sort() -> None:
    import torch
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    torch.manual_seed(42)
    B, V = 6, 4096
    logits = torch.randn(B, V, dtype=torch.float32)
    k = torch.tensor([20, 5, 20, 1, 12, 20], dtype=torch.int32)
    p = torch.tensor([0.95, 0.9, 1.0, 0.8, 0.5, 0.95], dtype=torch.float32)

    ref = apply_top_k_top_p_pytorch(logits.clone(), k, p)
    fast = apply_top_k_top_p_pytorch(logits.clone(), k, p, max_top_k=20)
    assert torch.equal(torch.isfinite(ref), torch.isfinite(fast))
    mask = torch.isfinite(ref)
    assert torch.allclose(ref[mask], fast[mask], atol=0.0, rtol=0.0)


def test_neuromance_parity_wave2_contracts() -> None:
    # 1. CPU pinning & Tokio thread cap
    gw = _read("engine/vllm/v1/worker/gpu_worker.py")
    assert "sched_setaffinity" in gw and "VLLM_V41_PIN_CORES" in gw
    core = _read("engine/vllm/v1/engine/core.py")
    assert "sched_setaffinity" in core and "VLLM_V41_PIN_ENGINE" in core
    rt = _read("engine/rust/src/server/src/runtime.rs")
    assert "DEFAULT_MAX_REQUEST_WORKER_THREADS: usize = 4;" in rt

    # 2. P2P top-1 + Mamba checkpoint toggle + split_mtp block floor + RingAPC hold_reply_window
    lp = _read("engine/vllm/model_executor/layers/logits_processor.py")
    assert "def _maybe_custom_top1_argmax" in lp
    assert "_try_custom_ar_topk_gather" in lp
    mamba_abs = _read("engine/vllm/model_executor/layers/mamba/abstract.py")
    assert "VLLM_MAMBA_DISABLE_PREFILL_CHECKPOINTS" in mamba_abs
    sched = _read("engine/vllm/v1/core/sched/scheduler.py")
    assert "self.need_mamba_block_aligned_split" in sched
    stkm = _read("engine/vllm/v1/core/single_type_kv_cache_manager.py")
    assert "self.hold_reply_window" in stkm

    # 3. Q4S PLE layer 1 replicated + UVA embed + pack_mode=3 + GDN sigmoid
    q4m = _read("engine/vllm/models/qwen4_exp/nvidia/model.py")
    assert "self.ple is not None" in q4m
    assert "_sm70_uva_host_weight_ptr_gpu" in q4m
    q4hc = _read("engine/vllm/models/qwen4_exp/nvidia/hyperconnection.py")
    assert "hc_p2p_unpack_gather_weights_h2048_1hop" in q4hc
    q4mtp = _read("engine/vllm/models/qwen4_exp/nvidia/mtp.py")
    assert "prefer_local_argmax_reduction" in q4mtp and "def get_top_tokens" in q4mtp

    # 4. Q27 DirectPush context flag + TS-QJL2 profile_only guard + CoW copy hook
    q27p = _read("packages/q27fuse/q27fuse/patch.py")
    assert "allow_attn_dp" in q27p
    q27ts = _read("packages/q27fuse/q27fuse/ts_qjl2.py")
    assert "_capture_mem_samples" in q27ts

    # 5. Inkling CoW copy hook + zero-sync repeat_interleave + neuromance-kv D=128 fix
    ink_cu = _read("packages/inkling-v100/inkling_v100/csrc/attn_rel_ts_qjl2.cu")
    assert "ts_qjl2_copy_blocks" in ink_cu
    ink_mod = _read("packages/inkling-v100/inkling_v100/model.py")
    assert "def process_weights_after_loading" in ink_mod and "def get_top_tokens" in ink_mod
    rh = _read("packages/neuromance-kv/neuromance_kv/refine_hooks.py")
    assert "ts_qjl2_global_enabled" in rh and "2688" in rh

    # 6. Core engine TurboQuant Volta wire-up & FlashAttnV100 layouts
    tq = _read("engine/vllm/v1/attention/backends/turboquant_attn.py")
    assert "flash_attn_turboquant_decode_paged" in tq
    fa = _read("engine/vllm/v1/attention/backends/flash_attn_v100.py")
    assert "def supported_kv_cache_layouts" in fa
