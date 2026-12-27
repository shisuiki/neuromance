"""Native GPU-resident NVFP4 QSA KV cache & Volta (sm_70) sparse/dense attention for Qwen4-35B-A3B.

Replaces 1Cat-vLLM's HostQSAKV (`int8_per_token_head` + 1,040 MiB/GPU hot cache + PCIe miss
staging + `H4->H6` padding) on Q4S target QSA layers (`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`)
with Qwen4-35B-A3B's native OCP NVFP4 (FP4 E2M1 + group-16 FP8 E4M3FN scales + FP32 token gscale)
GPU-resident paged KV cache and zero-spill native `H=4` (DCP=1) / `H=8` (DCP=2) CUDA kernels:

  - Exact NVFP4 layout per layer:
      * `kv_nvfp4`:  `[gpu_blocks, 2, block_size, 144]` uint8 (128B E2M1 codes + 16B E4M3FN scales,
                     16-byte aligned per token for coalesced 128B warp loads).
      * `kv_gscale`: `[gpu_blocks, block_size, 2]` float32 (`[0]=K, [1]=V` global token scale).
      * Total: `296 B/tok/layer` -> **`740.0 MiB/GPU`** for `256K` tokens across all 10 QSA layers
        (`~742 MiB` incl. 1.5 MiB shared split-KV scratch vs `>1,150 MiB` in HostQSAKV for 192K).
  - Dual residency mode (automatic, 100% CUDA-graph safe, zero host sync):
      * **Direct Mode** (`num_blocks * block_size <= Q4S_NVFP4_KV_MAX_TOKENS`): 1-to-1 physical
        block mapping with zero indirection and zero host-RAM traffic.
      * **Block-Resident Pool Mode** (`num_blocks * block_size > Q4S_NVFP4_KV_MAX_TOKENS`, e.g.
        Q4S's 832 x 2048 = 1.7M host block pool): keeps `gpu_blocks = max_tokens // block_size`
        blocks (`256K` tokens default) hot in GPU HBM with an O(1) GPU `phys_to_gpu` CLOCK map,
        reusing vLLM's already-pinned `host_kv.history` / `scales` (0 extra host RAM) as a
        transparent zero-copy NVFP4 eviction mirror (no `M > 20` FP16 miss-staging cliff!).
  - Zero-copy `Q4S_NVFP4_REGISTRY` tap for `Q4S DFly2-KV` (`dfly2.py`):
      * Exposes every QSA layer's `Q4SNvFp4LayerState` (`kv_nvfp4`, `kv_gscale`, `block_size`,
        `direct_mode`, `phys_to_gpu`, `host_nvfp4`, `host_gscale`, `last_dense_flag`,
        `last_block_table`, `last_seq_lens`, `last_token_to_req`, `last_positions`, and per-layer
        captured `last_topk_indices` / `last_topk_active` for tapped layers `[27, 31, 35, 39]`).
  - QSA indexer `M = 65..511` medium-batch fix (opt-out `Q4S_QSA_INDEXER_CHUNK64=0`):
      * Chunks `maybe_shared_key_topk` into `<= 64`-row slices when `contiguous_keys is None`,
        eliminating the `SM70 QSA shared-key scorer fallback: requires_M2_64_H4_D128` Triton
        fallback on `M = 65..511` prefill / mixed batches.

Opt out with `Q4S_NVFP4_KV=0`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

try:
    from ._utils import env_bool, env_int, get_logger, is_q4s_config as _is_q4s_config
    from .sm70_build import load_pkg_sm70_ext
except ImportError:
    from q4sfuse._utils import env_bool, env_int, get_logger, is_q4s_config as _is_q4s_config
    from q4sfuse.sm70_build import load_pkg_sm70_ext

log = get_logger("qsa_nvfp4")

_INSTALLED = False
_EXT: Any = None
_LOGGED_SUMMARY = False

# Default target layers whose selected top-k indices are copied into persistent per-layer GPU
# tap buffers for Q4S DFly2-KV (`dfly2.py`). Overridable via `Q4S_NVFP4_TAP_LAYERS`.
Q4S_DEFAULT_TAP_LAYERS: tuple[int, ...] = (27, 31, 35, 39)
Q4S_ALL_QSA_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)

# Shared split-KV scratch per device: (part_o [128*12*256] fp32, part_ml [128*12*2] fp32) = 1.51 MiB.
_SPLIT_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
# Shared selective Host-UVA FP16 V/KV refinement workspace per (device, num_heads, max_k):
# (lse_buf [cap, H], ref_meta [cap, max_k, 4], ref_p [cap, max_k, H], ref_cnt [2*cap]) (~0.5 MiB/GPU).
_REFINE_WS: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_REFINE_DEDUP_WS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_REFINE_SCORES_WS: dict[tuple[int, int], torch.Tensor] = {}
# Per-device persistent async Host-UVA stream + fork/join events (CUDA-graph safe, 0 runtime allocs).
_UVA_ASYNC_STATE: dict[int, dict[str, Any]] = {}
_REFINE_DEDUP_HT_SIZE = 32768
_REFINE_DEDUP_MAX_UNIQUE = 6144
_REFINE_SCORES_MAX_M = 512
_REFINE_SCORES_MAX_W = 2051
# Per-device static DCP=2 FP32 partial buffers (H_q=8) when vLLM's shared buffer is FP16 or H=12.
_DCP_H8_BUFS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

# Module-level registry: layer_id -> Q4SNvFp4LayerState (read by dfly2.py via get_q4s_qsa_nvfp4_state).
Q4S_NVFP4_REGISTRY: dict[int, "Q4SNvFp4LayerState"] = {}


HOST_PREC_NONE = 0
HOST_PREC_INT8 = 1  # 288 B/tok (256B sym int8 + 32B 8xFP32 group-32 scales)
HOST_PREC_FP16 = 2  # 512 B/tok (256 x FP16)

_HOST_PREC_NAMES = {
    HOST_PREC_NONE: "none",
    HOST_PREC_INT8: "int8",
    HOST_PREC_FP16: "fp16",
}


def host_plane_bytes(prec: int) -> int:
    return 512 if prec == HOST_PREC_FP16 else (288 if prec == HOST_PREC_INT8 else 0)


_HOST_KV_PRESETS: dict[str, tuple[int, int]] = {
    "0": (HOST_PREC_NONE, HOST_PREC_NONE),
    "none": (HOST_PREC_NONE, HOST_PREC_NONE),
    "off": (HOST_PREC_NONE, HOST_PREC_NONE),
    "v8": (HOST_PREC_NONE, HOST_PREC_INT8),
    "v_int8": (HOST_PREC_NONE, HOST_PREC_INT8),
    "none_int8": (HOST_PREC_NONE, HOST_PREC_INT8),
    "v16": (HOST_PREC_NONE, HOST_PREC_FP16),
    "v_fp16": (HOST_PREC_NONE, HOST_PREC_FP16),
    "none_fp16": (HOST_PREC_NONE, HOST_PREC_FP16),
    "int8": (HOST_PREC_INT8, HOST_PREC_INT8),
    "i8": (HOST_PREC_INT8, HOST_PREC_INT8),
    "i8i8": (HOST_PREC_INT8, HOST_PREC_INT8),
    "q8": (HOST_PREC_INT8, HOST_PREC_INT8),
    "i8f16": (HOST_PREC_INT8, HOST_PREC_FP16),
    "k8v16": (HOST_PREC_INT8, HOST_PREC_FP16),
    "int8_fp16": (HOST_PREC_INT8, HOST_PREC_FP16),
    "f16i8": (HOST_PREC_FP16, HOST_PREC_INT8),
    "k16v8": (HOST_PREC_FP16, HOST_PREC_INT8),
    "fp16_int8": (HOST_PREC_FP16, HOST_PREC_INT8),
    "fp16": (HOST_PREC_FP16, HOST_PREC_FP16),
    "f16": (HOST_PREC_FP16, HOST_PREC_FP16),
    "f16f16": (HOST_PREC_FP16, HOST_PREC_FP16),
    "half": (HOST_PREC_FP16, HOST_PREC_FP16),
}


def enabled() -> bool:
    return env_bool("Q4S_NVFP4_KV", True)


def host_refine_mode() -> str:
    """Return Host-UVA precision-recovery mode: 'off', 'v', or 'kv'."""
    raw = (
        os.environ.get("Q4S_NVFP4_HOST_REFINE", "")
        or os.environ.get("Q4S_REFINE", "")
        or ""
    ).strip().lower()
    if not raw:
        v_alias = (os.environ.get("Q4S_NVFP4_HOST_FP16V", "") or "").strip().lower()
        if v_alias in ("1", "true", "yes", "on", "v", "fp16v"):
            return "v"
        if v_alias in ("kv", "fp16kv", "both"):
            return "kv"
        return "off"
    if raw in ("0", "false", "no", "off", "none"):
        return "off"
    if raw in ("v", "fp16v", "v_only"):
        return "v"
    if raw in ("1", "true", "yes", "on", "kv", "fp16kv", "both"):
        return "kv"
    raise ValueError(f"q4sfuse.qsa_nvfp4: unsupported Q4S_NVFP4_HOST_REFINE={raw!r} (expected off|v|kv)")


def _parse_q4s_single_prec(raw: str, is_k: bool) -> int:
    s = raw.strip().lower()
    if s in ("", "0", "none", "off", "false"):
        return HOST_PREC_NONE
    if s in ("int8", "i8", "q8", "8"):
        return HOST_PREC_INT8
    if s in ("fp16", "f16", "half", "16"):
        return HOST_PREC_FP16
    raise ValueError(
        f"q4sfuse.qsa_nvfp4: unsupported host {'K' if is_k else 'V'} precision {raw!r} (expected none|int8|fp16)"
    )


def host_prec_cfg() -> tuple[int, int]:
    """Return (host_k_prec, host_v_prec) for Q4S's single non-duplicated Host-UVA slab."""
    rmode = host_refine_mode()
    kv_raw = (os.environ.get("Q4S_HOST_KV", "") or "").strip().lower()
    k_raw = (os.environ.get("Q4S_HOST_K", "") or "").strip().lower()
    v_raw = (os.environ.get("Q4S_HOST_V", "") or "").strip().lower()

    if kv_raw:
        pair = _HOST_KV_PRESETS.get(kv_raw)
        if pair is None:
            raise ValueError(
                f"q4sfuse.qsa_nvfp4: unsupported Q4S_HOST_KV={kv_raw!r} "
                "(expected none|v8|v16|int8|i8f16|f16i8|fp16)"
            )
        kp, vp = pair
    elif k_raw or v_raw:
        kp = _parse_q4s_single_prec(k_raw, True) if k_raw else (HOST_PREC_FP16 if rmode == "kv" else HOST_PREC_NONE)
        vp = _parse_q4s_single_prec(v_raw, False) if v_raw else (HOST_PREC_FP16 if rmode != "off" else HOST_PREC_NONE)
    else:
        kp = HOST_PREC_FP16 if rmode == "kv" else HOST_PREC_NONE
        vp = HOST_PREC_FP16 if rmode != "off" else HOST_PREC_NONE

    if rmode == "v" and vp == HOST_PREC_NONE:
        raise ValueError("q4sfuse.qsa_nvfp4: refine='v' requires host_v_prec in {int8, fp16}")
    if rmode == "kv" and (kp == HOST_PREC_NONE or vp == HOST_PREC_NONE):
        raise ValueError("q4sfuse.qsa_nvfp4: refine='kv' requires both host_k_prec and host_v_prec in {int8, fp16}")
    return kp, vp


def host_refine_planes() -> int:
    kp, vp = host_prec_cfg()
    return (1 if kp > 0 else 0) + (1 if vp > 0 else 0)


def host_refine_eps() -> float:
    raw = (
        os.environ.get("Q4S_NVFP4_REFINE_EPS", "")
        or os.environ.get("Q4S_REFINE_EPS", "")
        or "0.001"
    ).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.001


def host_refine_max_k() -> int:
    raw = (
        os.environ.get("Q4S_NVFP4_REFINE_MAX_K", "")
        or os.environ.get("Q4S_REFINE_MAX_K", "")
        or "256"
    ).strip()
    try:
        return max(16, int(raw))
    except ValueError:
        return 256


def _tap_layers_set() -> frozenset[int]:
    raw = (os.environ.get("Q4S_NVFP4_TAP_LAYERS", "") or "").strip().lower()
    if not raw:
        ckpt = (os.environ.get("Q4S_DFLY2_CKPT", "") or "").strip()
        if not ckpt and not env_bool("Q4S_DFLY2_SYNTHETIC_TEST", False):
            return frozenset()
        if ckpt:
            try:
                p = Path(ckpt)
                cfg_p = (p / "config.json") if p.is_dir() else (p.parent / "config.json")
                if cfg_p.is_file():
                    cfg = json.loads(cfg_p.read_text())
                    taps = {int(lid) for lid in (cfg.get("target_kv_layers") or ())}
                    if cfg.get("correction_kv_layer") is not None:
                        taps.add(int(cfg["correction_kv_layer"]))
                    if taps:
                        return frozenset(taps)
            except Exception:
                pass
        return frozenset(Q4S_DEFAULT_TAP_LAYERS)
    if raw == "all":
        return frozenset(Q4S_ALL_QSA_LAYERS)
    if raw in ("none", "0", "off"):
        return frozenset()
    return frozenset(int(p.strip()) for p in raw.split(",") if p.strip())


def _prefill_dequant_max_tokens() -> int:
    return env_int("Q4S_NVFP4_PREFILL_DEQUANT_MAX_TOKENS", 98304, min_val=0)


_ARANGE_I32: dict[int, torch.Tensor] = {}


def _get_arange_i32(device: torch.device, n: int) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    buf = _ARANGE_I32.get(idx)
    if buf is None or int(buf.numel()) < n:
        cap = max(2048, n)
        buf = torch.arange(cap, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _ARANGE_I32[idx] = buf
    return buf[:n]


def _max_gpu_tokens_budget() -> int:
    # Default 262,144 tokens -> 740.0 MiB/GPU across all 10 QSA layers (saving ~400 MiB vs HostQSAKV).
    return env_int("Q4S_NVFP4_KV_MAX_TOKENS", 262144, min_val=16384)


def nvfp4_ext() -> Any:
    """JIT-compile (once, process-safe across TP4 workers) and load `csrc/q4s_qsa_nvfp4.cu`."""
    global _EXT
    if _EXT is not None:
        return _EXT

    here = Path(__file__).resolve().parent
    csrc_dir = Path(os.environ.get("Q4S_CSRC_DIR", str(here / "csrc")))
    src_path = csrc_dir / "q4s_qsa_nvfp4.cu"
    if not src_path.is_file():
        raise FileNotFoundError(f"q4sfuse.qsa_nvfp4: CUDA source not found at {src_path}")

    src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:8]
    arch = (os.environ.get("Q4S_CUDA_ARCH", "70") or "70").strip()
    tag = f"qsa_nvfp4_sm{arch}_{src_hash}"
    base = os.environ.get("Q4S_FUSE_BUILD", "").strip()
    explicit_bdir = Path(f"{base}_{tag}") if base else None

    _EXT = load_pkg_sm70_ext(
        f"q4sfuse_{tag}",
        "q4s_qsa_nvfp4.cu",
        csrc_dir=csrc_dir,
        build_dir=explicit_bdir,
        default_root=Path.home() / ".cache" / "q4sfuse",
        default_subdir=f"build_{tag}",
        extra_cuda_cflags=[
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "-std=c++17",
            "--use_fast_math",
        ],
        verbose=False,
    )
    return _EXT


def _get_split_workspace(
    device: torch.device, num_heads: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return shared `(part_o, part_ml)` split-KV scratch (`4.0 MiB` for H=4, `8.0 MiB` for H=8)."""
    idx = device.index if device.index is not None else 0
    need_h = max(4, int(num_heads))
    need_o = 1024 * need_h * 256
    need_ml = 1024 * need_h * 2
    ws = _SPLIT_WS.get(idx)
    if ws is not None and ws[0].numel() >= need_o and ws[1].numel() >= need_ml:
        return ws
    # Across all M = 1..64, max(M * num_splits) == 1024 (M=64 x S=16); D == 256.
    part_o = torch.empty((need_o,), dtype=torch.float32, device=device)
    part_ml = torch.empty((need_ml,), dtype=torch.float32, device=device)
    new_ws = (part_o, part_ml)
    if ws is None and not torch.cuda.is_current_stream_capturing():
        _SPLIT_WS[idx] = new_ws
    return new_ws


def _get_refine_workspace(
    device: torch.device,
    rows: int,
    num_heads: int,
    max_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shared `(lse_buf, ref_meta, ref_p, ref_cnt)` buffers for Host-UVA FP16 V/KV refine."""
    idx = device.index if device.index is not None else 0
    key = (idx, int(num_heads), int(max_k))
    ws = _REFINE_WS.get(key)
    if ws is not None and int(ws[0].shape[0]) >= rows:
        return ws
    cap = max(64, int(rows))
    with torch.cuda.device(device):
        lse_buf = torch.empty((cap, int(num_heads)), dtype=torch.float32, device=device)
        ref_meta = torch.empty((cap, int(max_k), 4), dtype=torch.int32, device=device)
        ref_p = torch.empty((cap, int(max_k), int(num_heads)), dtype=torch.float32, device=device)
        ref_cnt = torch.zeros((2 * cap,), dtype=torch.int32, device=device)
    new_ws = (lse_buf, ref_meta, ref_p, ref_cnt)
    if ws is None and not torch.cuda.is_current_stream_capturing():
        _REFINE_WS[key] = new_ws
    return new_ws


def _refine_dedup_enabled() -> bool:
    return env_bool("Q4S_REFINE_DEDUP", True)


def _refine_score_sieve_enabled() -> bool:
    return env_bool("Q4S_QSA_SCORE_SIEVE", True)


def uva_sm_split_enabled() -> bool:
    """Master toggle for Volta SM-split async Host-UVA prefetch/writeback (default ON)."""
    return env_bool("Q4S_UVA_SM_SPLIT", True)


def async_host_write_enabled() -> bool:
    """Overlap Host-UVA INT8/FP16 KV slab writes on a 4-8 SM aux stream with QSA indexer + attn."""
    return env_bool("Q4S_QSA_ASYNC_HOST_WRITE", uva_sm_split_enabled())


def pipe_refine_enabled() -> bool:
    """Half-batch pipeline Stage-B Host-UVA prefetch on aux stream behind Stage-A NVFP4 attn."""
    return env_bool("Q4S_QSA_PIPE_REFINE", False)


def qsa_aux_sms() -> int:
    """Persistent CTA cap for async QSA Host-UVA write/prefetch stream (default 8 SMs)."""
    return env_int("Q4S_QSA_AUX_SMS", 8, min_val=1)


def async_host_write_min_tokens() -> int:
    """Min token count to split Host-UVA KV slab write onto aux SM-split stream (default 256: prefill)."""
    return env_int("Q4S_QSA_ASYNC_WRITE_MIN_TOKENS", 256, min_val=1)


def uva_aux_smem_bytes() -> int:
    """Dynamic SMEM per aux UVA CTA (default 53248 B = 52 KiB -> 1 CTA/SM Volta SM-splitting)."""
    return min(53248, env_int("Q4S_UVA_AUX_SMEM", 53248, min_val=0))


def refine_prefetch_ctas() -> int:
    """Grid CTA count for synchronous k_q4s_refine_prefetch_host (default 256)."""
    return env_int("Q4S_REFINE_PREFETCH_CTAS", 256, min_val=1)


def _get_uva_async_state(device: torch.device) -> dict[str, Any] | None:
    """Return persistent per-device aux UVA stream & events (None if uninitialized during capture)."""
    idx = device.index if device.index is not None else 0
    st = _UVA_ASYNC_STATE.get(idx)
    if st is not None:
        return st
    if torch.cuda.is_current_stream_capturing():
        return None
    with torch.cuda.device(device):
        st = {
            "stream": torch.cuda.Stream(device=device),
            "ev_wr_start": torch.cuda.Event(),
            "ev_wr_done": torch.cuda.Event(),
            "ev_pf0_start": torch.cuda.Event(),
            "ev_pf0_done": torch.cuda.Event(),
            "ev_pf1_start": torch.cuda.Event(),
            "ev_pf1_done": torch.cuda.Event(),
        }
    _UVA_ASYNC_STATE[idx] = st
    return st


def _get_refine_scores_workspace(
    device: torch.device,
    rows: int,
    width: int,
    num_heads: int,
) -> torch.Tensor | None:
    """Return compact contiguous L2-resident Stage-A score view `[rows, width, H_q]` (~0.5 MiB at M=64 W=512)."""
    if not _refine_score_sieve_enabled():
        return None
    if rows <= 0 or rows > _REFINE_SCORES_MAX_M or width <= 0 or width > _REFINE_SCORES_MAX_W:
        return None
    # At tiny M<=8 & narrow W<=512, Stage-A score-write overhead (+0.7us) exceeds narrow sieve savings.
    if rows <= 8 and width <= 512:
        return None
    h = int(num_heads)
    need = int(rows) * int(width) * h
    idx = device.index if device.index is not None else 0
    key = (idx, h)
    ws = _REFINE_SCORES_WS.get(key)
    if ws is not None:
        return ws[:need].view(int(rows), int(width), h) if int(ws.numel()) >= need else None
    if torch.cuda.is_current_stream_capturing():
        return None
    cap_elems = _REFINE_SCORES_MAX_M * _REFINE_SCORES_MAX_W * h
    with torch.cuda.device(device):
        ws = torch.empty((cap_elems,), dtype=torch.float32, device=device)
    _REFINE_SCORES_WS[key] = ws
    return ws[:need].view(int(rows), int(width), h)


def _get_refine_dedup_workspace(
    device: torch.device,
    slot_bytes: int,
    slot_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shared per-device GPU-HBM deduplication scratch (~3.6 MiB for INT8/INT8, 0 per-layer VRAM)."""
    idx = device.index if device.index is not None else 0
    key = (idx, int(slot_id))
    need_bytes = _REFINE_DEDUP_MAX_UNIQUE * max(16, int(slot_bytes))
    ws = _REFINE_DEDUP_WS.get(key)
    if ws is not None and int(ws[4].numel()) >= need_bytes:
        return ws
    with torch.cuda.device(device):
        ht_keys = torch.full((_REFINE_DEDUP_HT_SIZE,), -1, dtype=torch.int32, device=device)
        ht_vals = torch.empty((_REFINE_DEDUP_HT_SIZE,), dtype=torch.int32, device=device)
        uniq_idx = torch.empty((_REFINE_DEDUP_MAX_UNIQUE,), dtype=torch.int32, device=device)
        uniq_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        gpu_cache = torch.empty((need_bytes,), dtype=torch.uint8, device=device)
    new_ws = (ht_keys, ht_vals, uniq_idx, uniq_cnt, gpu_cache)
    if ws is None and not torch.cuda.is_current_stream_capturing():
        _REFINE_DEDUP_WS[key] = new_ws
    return new_ws


def _get_dcp_h8_buffers(
    device: torch.device, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return persistent FP32 `(partial_output [rows, 8, 256], partial_lse [rows, 8])` for DCP=2."""
    if torch.cuda.is_current_stream_capturing():
        # Reuse the pre-allocated decode buffer whenever possible.
        idx = device.index if device.index is not None else 0
        for (d_idx, cap), pair in _DCP_H8_BUFS.items():
            if d_idx == idx and cap >= rows:
                return pair[0][:rows], pair[1][:rows]
        return (
            torch.empty((rows, 8, 256), dtype=torch.float32, device=device),
            torch.empty((rows, 8), dtype=torch.float32, device=device),
        )
    idx = device.index if device.index is not None else 0
    cap = max(rows, 64)
    key = (idx, cap)
    # Reuse any existing buffer with >= rows on this device.
    for (d_idx, existing_cap), pair in _DCP_H8_BUFS.items():
        if d_idx == idx and existing_cap >= rows:
            return pair[0][:rows], pair[1][:rows]
    pair = (
        torch.empty((cap, 8, 256), dtype=torch.float32, device=device),
        torch.empty((cap, 8), dtype=torch.float32, device=device),
    )
    _DCP_H8_BUFS[key] = pair
    return pair[0][:rows], pair[1][:rows]


@dataclass
class Q4SNvFp4LayerState:
    """Per-layer GPU-resident NVFP4 QSA KV cache + DFly2-KV zero-copy tap state.

    Public fields consumed by `dfly2.py` (Workstream 4):
      - `layer_id`: target model layer index (`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`).
      - `kv_nvfp4`: `[gpu_blocks, 2, block_size, 144]` uint8 on GPU (`0=K, 1=V`, 128B E2M1 + 16B E4M3FN).
      - `kv_gscale`: `[gpu_blocks, block_size, 2]` float32 on GPU (`0=K, 1=V` token global scale).
      - `block_size`: local tokens per physical block (`2048` for DCP=1, `1024` for DCP=2).
      - `direct_mode`: True iff `gpu_blocks == num_phys_blocks` (1-to-1 physical block mapping).
      - `phys_to_gpu`, `host_nvfp4`, `host_gscale`: non-None only in Pool Mode (`not direct_mode`).
      - `last_topk_indices`: `[tap_cap, topk_width]` int32 GPU buffer (for tapped layers `[27, 31, 35, 39]`).
      - `last_topk_active`: active `[last_num_tokens, topk_width]` int32 GPU view from the most recent step.
      - `last_num_tokens`: active token count of the most recent step.
      - `last_dense_flag`: True if the most recent step ran in dense short-context mode.
      - `last_block_table`: `[num_reqs, max_blocks]` int32 GPU block table from the most recent step.
      - `last_seq_lens`: `[num_reqs]` int32 GPU sequence lengths from the most recent step.
      - `last_token_to_req`: `[last_num_tokens]` int32 GPU request IDs from the most recent step.
      - `last_positions`: `[last_num_tokens]` int64 GPU logical positions from the most recent step.
    """

    layer_id: int
    layer_name: str
    num_heads: int
    head_dim: int
    block_size: int
    num_phys_blocks: int
    gpu_blocks: int
    direct_mode: bool
    topk_width: int
    kv_nvfp4: torch.Tensor
    kv_gscale: torch.Tensor
    # Format & indexing contract metadata (consumed by dfly2.py)
    gscale_is_inv: bool = False
    topk_indexed_by: str = "token"
    vllm_pool_backed: bool = False
    _kv_keepalive: Any = None
    # Pool-mode residency & host-mirror tensors (all None in Direct Mode)
    phys_to_gpu: torch.Tensor | None = None
    gpu_to_phys: torch.Tensor | None = None
    gpu_epoch: torch.Tensor | None = None
    clock_epoch: torch.Tensor | None = None
    promote_queue: torch.Tensor | None = None
    host_nvfp4: torch.Tensor | None = None
    host_gscale: torch.Tensor | None = None
    _host_keepalive: Any = None
    # Selective Host-UVA INT8/FP16 V or K+V precision-recovery slab (single slab, 0 B GPU VRAM!)
    host_kv16: torch.Tensor | None = None
    host_kv16_planes: int = 0
    host_k_prec: int = 0
    host_v_prec: int = 0
    host_slot_bytes: int = 0
    host_refine_mode: str = "off"
    host_refine_k: bool = False
    host_refine_eps: float = 0.001
    host_refine_max_k: int = 256
    host_refine_stats: torch.Tensor | None = None
    kv_group_id: int = -1
    kv_spec_bs: int = 0
    # DFly2-KV per-step zero-copy tap state
    tap_enabled: bool = False
    last_topk_indices: torch.Tensor | None = None
    last_topk_active: torch.Tensor | None = None
    _dense_row_template: torch.Tensor | None = None
    last_num_tokens: int = 0
    last_dense_flag: bool = False
    last_block_table: torch.Tensor | None = None
    last_seq_lens: torch.Tensor | None = None
    last_token_to_req: torch.Tensor | None = None
    last_positions: torch.Tensor | None = None
    # Internal flag passed from `_run_qsa` into `host_kv_forward`
    _step_dense: bool = False
    # Pending async Host-UVA slab write completion event (joined before Stage-B refine or layer exit)
    _pending_host_write_ev: Any = None

    def vram_bytes(self) -> int:
        total = self.extra_vram_bytes()
        if self.vllm_pool_backed:
            total += self.kv_nvfp4.numel() * self.kv_nvfp4.element_size()
            total += self.kv_gscale.numel() * self.kv_gscale.element_size()
        return total

    def extra_vram_bytes(self) -> int:
        """VRAM allocated outside vLLM's managed KV pool."""
        total = 0
        if not self.vllm_pool_backed:
            total += self.kv_nvfp4.numel() * self.kv_nvfp4.element_size()
            total += self.kv_gscale.numel() * self.kv_gscale.element_size()
        for t in (
            self.phys_to_gpu,
            self.gpu_to_phys,
            self.gpu_epoch,
            self.clock_epoch,
            self.promote_queue,
            self.last_topk_indices,
        ):
            if t is not None and t.is_cuda:
                total += t.numel() * t.element_size()
        return total

    def ensure_blocks(
        self,
        slot_mapping: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        *,
        promote_from_host: bool = True,
    ) -> None:
        if self.direct_mode:
            return
        assert self.phys_to_gpu is not None
        assert self.gpu_to_phys is not None
        assert self.gpu_epoch is not None
        assert self.clock_epoch is not None
        assert self.promote_queue is not None
        assert self.host_nvfp4 is not None
        assert self.host_gscale is not None
        slots = (
            slot_mapping.contiguous()
            if slot_mapping is not None and not slot_mapping.is_contiguous()
            else slot_mapping
        )
        lens = (
            lengths.contiguous()
            if lengths is not None and not lengths.is_contiguous()
            else lengths
        )
        nvfp4_ext().q4s_nvfp4_ensure_blocks(
            slots,
            block_table,
            lens,
            self.phys_to_gpu,
            self.gpu_to_phys,
            self.gpu_epoch,
            self.clock_epoch,
            self.promote_queue,
            self.kv_nvfp4,
            self.kv_gscale,
            self.host_nvfp4,
            self.host_gscale,
            promote_from_host,
        )

    def write(
        self,
        k_fp16: torch.Tensor,
        v_fp16: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        block_table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        skip_host_slab: bool = False,
    ) -> None:
        if slot_mapping.numel() == 0:
            return
        slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        if not self.direct_mode:
            self.ensure_blocks(slots, block_table, lengths, promote_from_host=True)
        k_in = k_fp16 if k_fp16.stride(-1) == 1 else k_fp16.contiguous()
        v_in = v_fp16 if v_fp16.stride(-1) == 1 else v_fp16.contiguous()
        nvfp4_ext().q4s_nvfp4_kv_write(
            k_in,
            v_in,
            slots,
            self.kv_nvfp4,
            self.kv_gscale,
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
            None if skip_host_slab else self.host_kv16,
            0 if skip_host_slab else self.host_kv16_planes,
            HOST_PREC_NONE if skip_host_slab else self.host_k_prec,
            HOST_PREC_NONE if skip_host_slab else self.host_v_prec,
        )

    def prep_write(
        self,
        raw_qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        eps: float,
        out_q: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        block_table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        skip_host_slab: bool = False,
    ) -> None:
        if raw_qkv.shape[0] == 0:
            return
        pos_c = positions if positions.is_contiguous() else positions.contiguous()
        slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        if not self.direct_mode:
            self.ensure_blocks(slots, block_table, lengths, promote_from_host=True)
        qkv_in = raw_qkv if raw_qkv.stride(1) == 1 else raw_qkv.contiguous()
        cs = cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
        qw = q_norm_w if q_norm_w.dtype == torch.float16 else q_norm_w.half()
        kw = k_norm_w if k_norm_w.dtype == torch.float16 else k_norm_w.half()
        nvfp4_ext().q4s_nvfp4_prep_write(
            qkv_in,
            pos_c,
            cs,
            qw if qw.is_contiguous() else qw.contiguous(),
            kw if kw.is_contiguous() else kw.contiguous(),
            float(eps),
            out_q,
            slots,
            self.kv_nvfp4,
            self.kv_gscale,
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
            None if skip_host_slab else self.host_kv16,
            0 if skip_host_slab else self.host_kv16_planes,
            HOST_PREC_NONE if skip_host_slab else self.host_k_prec,
            HOST_PREC_NONE if skip_host_slab else self.host_v_prec,
        )

    def _prepare_async_host_write(
        self, n_tokens: int, device: torch.device
    ) -> dict[str, Any] | None:
        if (
            n_tokens == 0
            or self.host_kv16 is None
            or self.host_slot_bytes <= 0
            or (self.host_k_prec <= HOST_PREC_NONE and self.host_v_prec <= HOST_PREC_NONE)
        ):
            return None
        return _get_uva_async_state(device)

    def start_async_host_write_kv(
        self,
        k_fp16: torch.Tensor,
        v_fp16: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> Any:
        """Launch SM-capped Host-UVA slab write on persistent aux stream; returns ev_done or None."""
        uva = self._prepare_async_host_write(int(slot_mapping.numel()), k_fp16.device)
        if uva is None:
            return None
        slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        k_in = k_fp16 if k_fp16.stride(-1) == 1 else k_fp16.contiguous()
        v_in = v_fp16 if v_fp16.stride(-1) == 1 else v_fp16.contiguous()
        cur_st = torch.cuda.current_stream(k_fp16.device)
        aux_st = uva["stream"]
        uva["ev_wr_start"].record(cur_st)
        with torch.cuda.stream(aux_st):
            aux_st.wait_event(uva["ev_wr_start"])
            nvfp4_ext().q4s_nvfp4_host_slab_write(
                k_in,
                v_in,
                slots,
                self.host_kv16,
                int(self.block_size),
                int(self.num_phys_blocks),
                int(self.host_k_prec),
                int(self.host_v_prec),
                qsa_aux_sms(),
                uva_aux_smem_bytes(),
            )
            uva["ev_wr_done"].record(aux_st)
        return uva["ev_wr_done"]

    def start_async_host_write_prep(
        self,
        raw_qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        k_norm_w: torch.Tensor,
        eps: float,
        slot_mapping: torch.Tensor,
    ) -> Any:
        """Launch SM-capped Host-UVA prep+write on persistent aux stream (CUDA-graph safe)."""
        uva = self._prepare_async_host_write(int(raw_qkv.shape[0]), raw_qkv.device)
        if uva is None:
            return None
        pos_c = positions if positions.is_contiguous() else positions.contiguous()
        slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        qkv_in = raw_qkv if raw_qkv.stride(1) == 1 else raw_qkv.contiguous()
        cs = cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
        kw = k_norm_w if k_norm_w.dtype == torch.float16 else k_norm_w.half()
        kw_c = kw if kw.is_contiguous() else kw.contiguous()
        cur_st = torch.cuda.current_stream(raw_qkv.device)
        aux_st = uva["stream"]
        uva["ev_wr_start"].record(cur_st)
        with torch.cuda.stream(aux_st):
            aux_st.wait_event(uva["ev_wr_start"])
            nvfp4_ext().q4s_nvfp4_host_slab_prep_write(
                qkv_in,
                pos_c,
                cs,
                kw_c,
                float(eps),
                int(self.num_heads),
                slots,
                self.host_kv16,
                int(self.block_size),
                int(self.num_phys_blocks),
                int(self.host_k_prec),
                int(self.host_v_prec),
                qsa_aux_sms(),
                uva_aux_smem_bytes(),
            )
            uva["ev_wr_done"].record(aux_st)
        return uva["ev_wr_done"]

    def _call_qsa_attn(
        self,
        q: torch.Tensor,
        idx: torch.Tensor | None,
        bt: torch.Tensor,
        req: torch.Tensor,
        pos: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        gate: torch.Tensor | None,
        lse: torch.Tensor | None,
        scale: float,
        dense: bool,
        lse_base2: bool,
        part_o: torch.Tensor,
        part_ml: torch.Tensor,
        scores_ws: torch.Tensor | None = None,
    ) -> None:
        args: tuple[Any, ...] = (
            q,
            idx,
            bt,
            req,
            pos,
            lengths,
            self.kv_nvfp4,
            self.kv_gscale,
            out,
            gate,
            lse,
            float(scale),
            bool(dense),
            bool(lse_base2),
            part_o,
            part_ml,
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
        )
        if scores_ws is not None:
            nvfp4_ext().q4s_nvfp4_qsa_attn(*args, scores_ws)
        else:
            nvfp4_ext().q4s_nvfp4_qsa_attn(*args)

    def _call_host_refine(
        self,
        q: torch.Tensor,
        idx: torch.Tensor | None,
        bt: torch.Tensor,
        req: torch.Tensor,
        pos: torch.Tensor,
        lengths: torch.Tensor,
        use_lse: torch.Tensor,
        out: torch.Tensor,
        ref_meta: torch.Tensor,
        ref_p: torch.Tensor,
        ref_cnt: torch.Tensor,
        gate: torch.Tensor | None,
        scale: float,
        dense: bool,
        want_lse: bool,
        lse_base2: bool,
        dedup_args: tuple[Any, ...],
        scores_ws: torch.Tensor | None,
        pf_ctas: int,
        pf_smem: int,
        stage_mask: int,
    ) -> None:
        nvfp4_ext().q4s_nvfp4_host_refine(
            q,
            idx,
            bt,
            req,
            pos,
            lengths,
            self.kv_nvfp4,
            self.kv_gscale,
            self.host_kv16,
            self.host_kv16_planes,
            use_lse,
            out,
            ref_meta,
            ref_p,
            ref_cnt,
            self.host_refine_stats,
            gate,
            float(scale),
            float(self.host_refine_eps),
            bool(dense),
            bool(self.host_refine_k),
            bool(want_lse),
            bool(lse_base2),
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
            self.host_k_prec,
            self.host_v_prec,
            *dedup_args,
            scores_ws,
            pf_ctas,
            pf_smem,
            stage_mask,
        )

    def _attend_pipelined(
        self,
        q_in: torch.Tensor,
        idx_c: torch.Tensor | None,
        bt_c: torch.Tensor,
        req_c: torch.Tensor,
        pos_c: torch.Tensor,
        len_c: torch.Tensor,
        out: torch.Tensor,
        gate: torch.Tensor | None,
        lse: torch.Tensor | None,
        use_lse: torch.Tensor,
        scale: float,
        dense_short_context: bool,
        lse_base2: bool,
        part_o: torch.Tensor,
        part_ml: torch.Tensor,
        ref_meta: torch.Tensor,
        ref_p: torch.Tensor,
        ref_cnt: torch.Tensor,
        scores_ws: torch.Tensor | None,
        uva_pipe: dict[str, Any],
    ) -> torch.Tensor:
        """Half-batch pipelined Stage-A || Stage-B Host-UVA prefetch (`Q4S_QSA_PIPE_REFINE=1`)."""
        m_rows = int(q_in.shape[0])
        m0 = m_rows // 2
        cur_st = torch.cuda.current_stream(q_in.device)
        aux_st = uva_pipe["stream"]
        dedups = (
            _get_refine_dedup_workspace(q_in.device, self.host_slot_bytes, slot_id=0),
            _get_refine_dedup_workspace(q_in.device, self.host_slot_bytes, slot_id=1),
        )
        pf_ctas, pf_smem = qsa_aux_sms(), uva_aux_smem_bytes()
        ext = nvfp4_ext()
        want_lse = lse is not None
        slices = (slice(0, m0), slice(m0, m_rows))
        cnt_slices = (slice(0, 2 * m0), slice(2 * m0, 2 * m_rows))

        def _stage_a_and_sieve(half: int) -> None:
            sl, csl = slices[half], cnt_slices[half]
            sc_sl = None if scores_ws is None else scores_ws[sl]
            idx_sl = None if idx_c is None else idx_c[sl]
            self._call_qsa_attn(
                q_in[sl], idx_sl, bt_c, req_c[sl], pos_c[sl], len_c, out[sl],
                None, use_lse[sl], scale, dense_short_context, True, part_o, part_ml, sc_sl,
            )
            self._call_host_refine(
                q_in[sl], idx_sl, bt_c, req_c[sl], pos_c[sl], len_c, use_lse[sl], out[sl],
                ref_meta[sl], ref_p[sl], ref_cnt[csl], None if gate is None else gate[sl],
                scale, dense_short_context, want_lse, lse_base2, dedups[half], sc_sl,
                pf_ctas, pf_smem, 1,
            )

        def _fork_prefetch(half: int) -> None:
            ev_s, ev_d = uva_pipe[f"ev_pf{half}_start"], uva_pipe[f"ev_pf{half}_done"]
            ev_s.record(cur_st)
            with torch.cuda.stream(aux_st):
                aux_st.wait_event(ev_s)
                ext.q4s_nvfp4_host_refine_prefetch(
                    self.host_kv16, dedups[half][4], dedups[half][2], dedups[half][3],
                    int(self.host_slot_bytes), pf_ctas, pf_smem,
                )
                ev_d.record(aux_st)

        def _join_and_apply(half: int) -> None:
            cur_st.wait_event(uva_pipe[f"ev_pf{half}_done"])
            sl, csl = slices[half], cnt_slices[half]
            self._call_host_refine(
                q_in[sl], None if idx_c is None else idx_c[sl], bt_c, req_c[sl], pos_c[sl],
                len_c, use_lse[sl], out[sl], ref_meta[sl], ref_p[sl], ref_cnt[csl],
                None if gate is None else gate[sl], scale, dense_short_context, want_lse,
                lse_base2, dedups[half], None if scores_ws is None else scores_ws[sl],
                pf_ctas, pf_smem, 4,
            )

        _stage_a_and_sieve(0)
        # aux_st FIFO ordering guarantees any pending host write finishes before Half-0 prefetch.
        self._pending_host_write_ev = None
        _fork_prefetch(0)
        _stage_a_and_sieve(1)
        _fork_prefetch(1)
        _join_and_apply(0)
        _join_and_apply(1)
        if lse is not None and not self.host_refine_k and not lse_base2:
            lse[:m_rows].mul_(math.log(2.0))
        return out

    def attend(
        self,
        q_fp16: torch.Tensor,
        indices: torch.Tensor | None,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        positions: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        gate: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
        scale: float = 0.0625,
        dense_short_context: bool = False,
        lse_base2: bool = True,
    ) -> torch.Tensor:
        if q_fp16.shape[0] == 0:
            return out
        part_o, part_ml = _get_split_workspace(q_fp16.device, int(q_fp16.shape[1]))
        q_in = q_fp16 if q_fp16.stride(2) == 1 else q_fp16.contiguous()
        req_c = token_to_req if token_to_req.is_contiguous() else token_to_req.contiguous()
        pos_c = positions if positions.is_contiguous() else positions.contiguous()
        len_c = lengths if lengths.is_contiguous() else lengths.contiguous()
        bt_c = block_table if block_table.stride(1) == 1 else block_table.contiguous()
        idx_c = (
            None
            if dense_short_context or indices is None
            else (indices if indices.stride(1) == 1 else indices.contiguous())
        )
        use_host_refine = (
            self.host_kv16 is not None and self.host_refine_mode != "off" and self.host_slot_bytes > 0
        )
        if not use_host_refine:
            self._call_qsa_attn(
                q_in, idx_c, bt_c, req_c, pos_c, len_c, out, gate, lse,
                scale, dense_short_context, lse_base2, part_o, part_ml,
            )
            return out

        m_rows, h_q = int(q_in.shape[0]), int(q_in.shape[1])
        lse_ws, ref_meta, ref_p, ref_cnt = _get_refine_workspace(
            q_in.device, m_rows, h_q, self.host_refine_max_k
        )
        use_lse = lse if lse is not None else lse_ws[:m_rows]
        eff_w = (
            _REFINE_SCORES_MAX_W
            if dense_short_context
            else (int(idx_c.shape[1]) if idx_c is not None else 0)
        )
        scores_ws = _get_refine_scores_workspace(q_in.device, m_rows, eff_w, h_q)

        use_pipe = (
            pipe_refine_enabled()
            and m_rows >= 16
            and _refine_dedup_enabled()
            and (self.host_slot_bytes & 15) == 0
        )
        uva_pipe = _get_uva_async_state(q_in.device) if use_pipe else None
        if use_pipe and uva_pipe is not None:
            return self._attend_pipelined(
                q_in, idx_c, bt_c, req_c, pos_c, len_c, out, gate, lse, use_lse,
                scale, dense_short_context, lse_base2, part_o, part_ml,
                ref_meta, ref_p, ref_cnt, scores_ws, uva_pipe,
            )

        # Stage A: emit ungated NVFP4 output + exact base-2 LSE (+ optional L2 score buffer).
        self._call_qsa_attn(
            q_in, idx_c, bt_c, req_c, pos_c, len_c, out, None, use_lse,
            scale, dense_short_context, True, part_o, part_ml, scores_ws,
        )
        _finish_pending_host_write(self, q_in.device)
        # Stage B: O(1) L2-score sieve + deduplicated Host-UVA INT8/FP16 V/KV residual + gate.
        dedup_args: tuple[Any, ...] = (None, None, None, None, None)
        if m_rows >= 2 and _refine_dedup_enabled() and (self.host_slot_bytes & 15) == 0:
            dedup_args = _get_refine_dedup_workspace(q_in.device, self.host_slot_bytes, slot_id=0)
        self._call_host_refine(
            q_in, idx_c, bt_c, req_c, pos_c, len_c, use_lse, out,
            ref_meta[:m_rows], ref_p[:m_rows], ref_cnt[: 2 * m_rows], gate,
            scale, dense_short_context, lse is not None, lse_base2,
            dedup_args, scores_ws, refine_prefetch_ctas(), 0, 7,
        )
        if lse is not None and not self.host_refine_k and not lse_base2:
            lse[:m_rows].mul_(math.log(2.0))
        return out

    def gather_kv_fp16(
        self,
        indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        positions: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather and dequantize selected KV tokens `[M, W, 256]` FP16 (testing/fallback)."""
        m, w = int(indices.shape[0]), int(indices.shape[1])
        out_k = torch.empty((m, w, 256), dtype=torch.float16, device=self.kv_nvfp4.device)
        out_v = torch.empty((m, w, 256), dtype=torch.float16, device=self.kv_nvfp4.device)
        if m == 0 or w == 0:
            return out_k, out_v
        nvfp4_ext().q4s_nvfp4_gather_kv_fp16(
            indices if indices.stride(1) == 1 else indices.contiguous(),
            block_table if block_table.stride(1) == 1 else block_table.contiguous(),
            token_to_req if token_to_req.is_contiguous() else token_to_req.contiguous(),
            positions if positions.is_contiguous() else positions.contiguous(),
            lengths if lengths.is_contiguous() else lengths.contiguous(),
            self.kv_nvfp4,
            self.kv_gscale,
            out_k,
            out_v,
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
        )
        return out_k, out_v

    def dequant_blocks_fp16(
        self,
        phys_block_ids: torch.Tensor,
        out_kv_fp16: torch.Tensor,
    ) -> None:
        """Fast transient dequant of `U` physical NVFP4 blocks into `[U, 2, block_size, 1, 256]` FP16."""
        if phys_block_ids.numel() == 0:
            return
        ids_c = phys_block_ids if phys_block_ids.is_contiguous() else phys_block_ids.contiguous()
        nvfp4_ext().q4s_nvfp4_dequant_blocks_fp16(
            ids_c,
            self.kv_nvfp4,
            self.kv_gscale,
            out_kv_fp16,
        )

    def record_step(
        self,
        selected: torch.Tensor,
        dense: bool,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        token_to_req: torch.Tensor,
        positions: torch.Tensor,
        num_tokens: int,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        """Capture per-step QSA selection & metadata for DFly2-KV with zero CPU sync."""
        self.last_num_tokens = int(num_tokens)
        self.last_dense_flag = bool(dense)
        self.last_block_table = block_table
        self.last_seq_lens = seq_lens
        self.last_token_to_req = token_to_req
        self.last_positions = positions
        self.last_topk_by_req = False
        if not self.tap_enabled or self.last_topk_indices is None:
            self.last_topk_active = None
            return
        if num_tokens <= 0:
            self.last_topk_active = self.last_topk_indices[:0]
            return
        cap = int(self.last_topk_indices.shape[0])
        if dense:
            # In dense short-context mode, populate 0..2047 (+ -1 tail) so direct-index readers
            # (e.g., dfly2.py's stage_b_attn_nvfp4, which clamps tok < ctx_len) attend densely.
            rows_w = min(num_tokens, cap)
            if self._dense_row_template is not None:
                self.last_topk_indices[:rows_w].copy_(
                    self._dense_row_template.unsqueeze(0).expand(rows_w, -1)
                )
            self.last_topk_active = self.last_topk_indices[:rows_w]
            return
        if num_tokens <= cap:
            dst = self.last_topk_indices[:num_tokens]
            dst.copy_(selected[:num_tokens])
            self.last_topk_active = dst
        elif not torch.cuda.is_current_stream_capturing():
            # Eager large prefill exceeding tap_cap (e.g., M=8192): DFly2 only ever drafts
            # from the last token of each request. Pack only those <=B rows into static
            # last_topk_indices[:B] (0 B heap alloc; eliminates 5x 64 MiB = 320 MiB retention
            # across non-final prefill chunks where skip_drafts=True skips propose()).
            num_reqs = int(seq_lens.shape[0]) if seq_lens is not None else 0
            if (
                query_start_loc is not None
                and num_reqs > 0
                and num_reqs <= cap
                and int(query_start_loc.shape[0]) > num_reqs
            ):
                last_rows = (query_start_loc[1 : num_reqs + 1] - 1).clamp(
                    0, num_tokens - 1
                )
                dst = self.last_topk_indices[:num_reqs]
                dst.copy_(selected.index_select(0, last_rows.to(torch.int64)))
                self.last_topk_active = dst
                self.last_topk_by_req = True
            else:
                self.last_topk_active = selected[:num_tokens].clone()
        else:
            # Should never occur inside graph capture (tap_cap >= max capture size), keep safe.
            dst = self.last_topk_indices
            dst.copy_(selected[:cap])
            self.last_topk_active = dst


class Q4SNvFp4DirectView:
    """Direct physical-block-indexed view over a Pool-Mode `Q4SNvFp4LayerState`.

    External consumers (such as `dfly2.py`'s `stage_b_attn_nvfp4` / `stage_c_attn_nvfp4`) index
    `kv_nvfp4[phys_blk]` directly without a `phys_to_gpu` map. In Direct Mode, `state` itself is
    returned (100% GPU HBM). In Pool Mode, this lightweight view exposes the coherent direct-indexed
    `host_nvfp4` / `host_gscale` as `.kv_nvfp4` / `.kv_gscale` while retaining `.gpu_kv_nvfp4`,
    `.gpu_kv_gscale`, `.phys_to_gpu`, and `.state` for map-aware callers.
    """

    def __init__(self, state: Q4SNvFp4LayerState) -> None:
        self._state = state
        self.state = state
        self.layer_id = state.layer_id
        self.layer_name = state.layer_name
        self.num_heads = state.num_heads
        self.head_dim = state.head_dim
        self.block_size = state.block_size
        self.num_phys_blocks = state.num_phys_blocks
        self.gpu_blocks = state.gpu_blocks
        self.direct_mode = False
        self.gscale_is_inv = state.gscale_is_inv
        self.topk_indexed_by = state.topk_indexed_by
        self.topk_width = state.topk_width
        self.kv_nvfp4 = state.host_nvfp4
        self.kv_gscale = state.host_gscale
        self.gpu_kv_nvfp4 = state.kv_nvfp4
        self.gpu_kv_gscale = state.kv_gscale
        self.phys_to_gpu = state.phys_to_gpu
        self.tap_enabled = state.tap_enabled

    @property
    def last_topk_indices(self) -> torch.Tensor | None:
        return self._state.last_topk_indices

    @property
    def last_topk_active(self) -> torch.Tensor | None:
        return self._state.last_topk_active

    @property
    def last_num_tokens(self) -> int:
        return self._state.last_num_tokens

    @property
    def last_dense_flag(self) -> bool:
        return self._state.last_dense_flag

    @property
    def last_block_table(self) -> torch.Tensor | None:
        return self._state.last_block_table

    @property
    def last_seq_lens(self) -> torch.Tensor | None:
        return self._state.last_seq_lens

    @property
    def last_token_to_req(self) -> torch.Tensor | None:
        return self._state.last_token_to_req

    @property
    def last_positions(self) -> torch.Tensor | None:
        return self._state.last_positions


def get_q4s_qsa_nvfp4_state(
    layer_id: int, *, raw_pool_state: bool = False
) -> Q4SNvFp4LayerState | Q4SNvFp4DirectView | None:
    """Return the NVFP4 KV & tap state for QSA target layer `layer_id`.

    By default returns a direct `phys_blk`-indexed state (the GPU HBM `Q4SNvFp4LayerState` directly
    in Direct Mode, or a coherent `Q4SNvFp4DirectView` in Pool Mode) so callers without a
    `phys_to_gpu` indirection (like `dfly2.py`) always read exact physical blocks. Pass
    `raw_pool_state=True` to always retrieve the underlying `Q4SNvFp4LayerState`.
    """
    st = Q4S_NVFP4_REGISTRY.get(int(layer_id))
    if st is None or raw_pool_state or st.direct_mode:
        return st
    return Q4SNvFp4DirectView(st)


def _is_target_q4s_qsa_layer(layer: Any) -> bool:
    if getattr(layer, "host_kv_is_draft", False):
        return False
    if getattr(layer, "head_dim", 0) != 256 or getattr(layer, "num_kv_heads", 0) != 1:
        return False
    if _is_q4s_config(getattr(layer, "config", None)):
        return True
    return (
        getattr(layer, "num_heads", 0) == 4
        and getattr(layer, "hidden_size", 0) == 2048
    )


def _carve_vllm_device_nvfp4_views(
    kv_cache: torch.Tensor,
    *,
    allow_cpu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Zero-copy carve `(kv_nvfp4, kv_gscale, num_blocks, block_size)` from vLLM's uint8 KV pool.

    Supports both:
      - 1Cat-vLLM v1.6.x 5D layout `[num_blocks, 2, block_size, 1, >=148]`
      - vLLM 0.35.0+ standardized 4D layout `[num_blocks, 1, block_size, >=296]`

    Each physical block `pb` is self-contained (`2 * block_size * 148 = 606,208 B` for
    `block_size = 2048`), keeping both `kv_nvfp4[pb]` (first `2 * block_size * 144` bytes,
    16B-aligned per token) and `kv_gscale[pb]` (trailing `block_size * 8` bytes, 8B-aligned FP32
    pairs) strictly inside block `pb` so hybrid block sharing, OffloadingConnector, SHM ring,
    and PartialPrefixCache CoW moves stay 100% transparent.
    """
    if not ((kv_cache.is_cuda or allow_cpu) and kv_cache.dtype == torch.uint8):
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: expected CUDA uint8 kv_cache, got "
            f"shape={tuple(kv_cache.shape)} dtype={kv_cache.dtype} dev={kv_cache.device}"
        )

    if (
        kv_cache.ndim == 5
        and kv_cache.shape[1] == 2
        and kv_cache.shape[3] == 1
        and kv_cache.shape[4] >= 148
    ):
        num_blocks = int(kv_cache.shape[0])
        block_size = int(kv_cache.shape[2])
        hs_u8 = int(kv_cache.shape[4])
        blk_stride_bytes = int(kv_cache.stride(0))
        if not (
            kv_cache.stride(4) == 1
            and (kv_cache.shape[3] == 1 or kv_cache.stride(3) == hs_u8)
            and kv_cache.stride(2) == hs_u8
            and kv_cache.stride(1) == block_size * hs_u8
        ):
            raise RuntimeError(
                f"q4sfuse.qsa_nvfp4: non-contiguous 5D inner kv_cache strides "
                f"{tuple(kv_cache.stride())} for shape {tuple(kv_cache.shape)}"
            )
    elif (
        kv_cache.ndim == 4
        and kv_cache.shape[1] == 1
        and kv_cache.shape[3] >= 296
    ):
        num_blocks = int(kv_cache.shape[0])
        block_size = int(kv_cache.shape[2])
        hs2_u8 = int(kv_cache.shape[3])
        blk_stride_bytes = int(kv_cache.stride(0))
        if not (kv_cache.stride(3) == 1 and kv_cache.stride(2) == hs2_u8):
            raise RuntimeError(
                f"q4sfuse.qsa_nvfp4: non-contiguous 4D inner kv_cache strides "
                f"{tuple(kv_cache.stride())} for shape {tuple(kv_cache.shape)}"
            )
    else:
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: expected CUDA uint8 [num_blocks, 2, block_size, 1, >=148] or "
            f"[num_blocks, 1, block_size, >=296] kv_cache, got shape={tuple(kv_cache.shape)} "
            f"dtype={kv_cache.dtype} dev={kv_cache.device}"
        )

    min_blk_bytes = 2 * block_size * 148
    if num_blocks > 1 and (blk_stride_bytes < min_blk_bytes or (blk_stride_bytes & 15) != 0):
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: kv_cache block stride {blk_stride_bytes} must be >= {min_blk_bytes} "
            f"and 16B-aligned (shape={tuple(kv_cache.shape)}, strides={tuple(kv_cache.stride())})"
        )
    if num_blocks <= 1:
        blk_stride_bytes = max(blk_stride_bytes, min_blk_bytes)

    base_off_bytes = int(kv_cache.storage_offset())
    if (base_off_bytes & 15) != 0:
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: kv_cache storage_offset {base_off_bytes} is not 16B-aligned"
        )
    gs_off_bytes = base_off_bytes + 2 * block_size * 144
    if (gs_off_bytes & 3) != 0 or (blk_stride_bytes & 3) != 0:
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: unaligned gscale offset/stride ({gs_off_bytes}, {blk_stride_bytes})"
        )

    storage = kv_cache.untyped_storage()
    dev = kv_cache.device
    kv_nvfp4 = torch.empty(0, dtype=torch.uint8, device=dev).set_(
        storage,
        base_off_bytes,
        (num_blocks, 2, block_size, 144),
        (blk_stride_bytes, block_size * 144, 144, 1),
    )
    kv_gscale = torch.empty(0, dtype=torch.float32, device=dev).set_(
        storage,
        gs_off_bytes // 4,
        (num_blocks, block_size, 2),
        (blk_stride_bytes // 4, 2, 1),
    )
    return kv_nvfp4, kv_gscale, num_blocks, block_size


def _allocate_layer_state(layer: Any, kv_cache: torch.Tensor) -> Q4SNvFp4LayerState:
    device = kv_cache.device
    layer_id = int(getattr(layer.indexer, "layer_id", -1))
    topk_width = int(getattr(layer.indexer, "output_width", 2051))

    phys_to_gpu = gpu_to_phys = gpu_epoch = clock_epoch = promote_queue = None
    host_nvfp4 = host_gscale = None
    host_keepalive: Any = None
    kv_keepalive: Any = None
    vllm_pool_backed = False

    if not getattr(layer, "host_kv_enabled", False):
        # 1Cat-vLLM v1.6.0 device-KV path: zero-copy self-contained NVFP4 directly inside vLLM's
        # GPU KV pool (0.0 MiB extra KV VRAM, 3.02x more GPU KV tokens than FP16!).
        kv_nvfp4, kv_gscale, num_phys_blocks, block_size = _carve_vllm_device_nvfp4_views(kv_cache)
        direct_mode = True
        gpu_blocks = num_phys_blocks
        vllm_pool_backed = True
        kv_keepalive = kv_cache
    else:
        host_kv = layer.host_kv
        num_phys_blocks = int(host_kv.blocks)
        block_size = int(host_kv.page_size)
        total_slots = num_phys_blocks * block_size
        max_gpu_tokens = _max_gpu_tokens_budget()

        if total_slots <= max_gpu_tokens:
            direct_mode = True
            gpu_blocks = num_phys_blocks
        else:
            direct_mode = False
            gpu_blocks = max(1, min(num_phys_blocks, max_gpu_tokens // block_size))
            if gpu_blocks >= num_phys_blocks:
                direct_mode = True
                gpu_blocks = num_phys_blocks

        kv_nvfp4 = torch.empty(
            (gpu_blocks, 2, block_size, 144), dtype=torch.uint8, device=device
        )
        kv_gscale = torch.ones(
            (gpu_blocks, block_size, 2), dtype=torch.float32, device=device
        )

        if not direct_mode:
            phys_to_gpu = torch.full((num_phys_blocks,), -1, dtype=torch.int32, device=device)
            gpu_to_phys = torch.full((gpu_blocks,), -1, dtype=torch.int32, device=device)
            gpu_epoch = torch.zeros((gpu_blocks,), dtype=torch.int32, device=device)
            clock_epoch = torch.zeros((2,), dtype=torch.int32, device=device)
            promote_queue = torch.zeros((2 * gpu_blocks + 1,), dtype=torch.int32, device=device)

            # Reuse vLLM's already-pinned zero-copy mapped host_kv.history & scales -> 0 extra host RAM!
            need_bytes = num_phys_blocks * 2 * block_size * 144
            hist_u8 = host_kv.history.view(torch.uint8).reshape(-1)
            if hist_u8.numel() >= need_bytes and hist_u8.is_contiguous():
                host_nvfp4 = hist_u8[:need_bytes].view(num_phys_blocks, 2, block_size, 144)
                host_keepalive = (host_kv, host_kv.host, host_kv.host_scales)
            else:
                from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

                cpu_nv = torch.empty(
                    (num_phys_blocks, 2, block_size, 144), dtype=torch.uint8, pin_memory=True
                )
                with torch.cuda.device(device):
                    host_nvfp4 = get_accelerator_view_from_cpu_tensor(cpu_nv)
                host_keepalive = (host_kv, cpu_nv)

            need_scales = num_phys_blocks * block_size * 2
            if (
                host_kv.scales is not None
                and host_kv.scales.dtype == torch.float32
                and host_kv.scales.is_contiguous()
                and host_kv.scales.numel() == need_scales
            ):
                host_gscale = host_kv.scales.view(num_phys_blocks, block_size, 2)
            else:
                from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

                cpu_gs = torch.ones(
                    (num_phys_blocks, block_size, 2), dtype=torch.float32, pin_memory=True
                )
                with torch.cuda.device(device):
                    host_gscale = get_accelerator_view_from_cpu_tensor(cpu_gs)
                host_keepalive = (host_keepalive, cpu_gs)

    tap_layers = _tap_layers_set()
    tap_enabled = layer_id in tap_layers
    last_topk_indices: torch.Tensor | None = None
    dense_row_template: torch.Tensor | None = None
    if tap_enabled:
        max_toks = int(getattr(layer.topk_indices_buffer, "shape", (4096,))[0])
        tap_cap_env = os.environ.get("Q4S_NVFP4_TAP_CAP", "").strip()
        if tap_cap_env:
            tap_cap = max(64, int(tap_cap_env))
        elif vllm_pool_backed:
            # 512 rows covers every decode/verify CUDA graph (`<= 64*8`) at only 4.2 MiB/layer
            # (16.8 MiB total across 4 tapped layers); larger eager prefills use `last_topk_active`.
            tap_cap = max(256, min(512, max_toks))
        else:
            tap_cap = max(256, max_toks)
        last_topk_indices = torch.full(
            (tap_cap, topk_width), -1, dtype=torch.int32, device=device
        )
        dense_row_template = torch.full((topk_width,), -1, dtype=torch.int32, device=device)
        n_dense = min(int(getattr(layer.indexer, "token_topk", 2048)), topk_width)
        dense_row_template[:n_dense] = torch.arange(n_dense, dtype=torch.int32, device=device)

    h_rmode = host_refine_mode()
    h_k_prec, h_v_prec = host_prec_cfg()
    h_slot_bytes = host_plane_bytes(h_k_prec) + host_plane_bytes(h_v_prec)
    h_planes = (1 if h_k_prec > 0 else 0) + (1 if h_v_prec > 0 else 0)
    h_refine_k = (h_rmode == "kv")
    h_refine_eps = host_refine_eps()
    h_refine_max_k = host_refine_max_k()
    host_kv16: torch.Tensor | None = None
    host_refine_stats: torch.Tensor | None = None
    if h_slot_bytes > 0:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        host_kv16 = nvfp4_ext().alloc_mapped_pinned_u8(
            int(num_phys_blocks) * int(block_size) * int(h_slot_bytes),
            dev_idx,
        )
        host_refine_stats = torch.zeros((2,), dtype=torch.int64, device=device)

    return Q4SNvFp4LayerState(
        layer_id=layer_id,
        layer_name=str(getattr(layer, "layer_name", f"layer_{layer_id}")),
        num_heads=int(layer.num_heads),
        head_dim=int(layer.head_dim),
        block_size=block_size,
        num_phys_blocks=num_phys_blocks,
        gpu_blocks=gpu_blocks,
        direct_mode=direct_mode,
        topk_width=topk_width,
        kv_nvfp4=kv_nvfp4,
        kv_gscale=kv_gscale,
        gscale_is_inv=False,
        topk_indexed_by="token",
        vllm_pool_backed=vllm_pool_backed,
        _kv_keepalive=kv_keepalive,
        phys_to_gpu=phys_to_gpu,
        gpu_to_phys=gpu_to_phys,
        gpu_epoch=gpu_epoch,
        clock_epoch=clock_epoch,
        promote_queue=promote_queue,
        host_nvfp4=host_nvfp4,
        host_gscale=host_gscale,
        _host_keepalive=host_keepalive,
        host_kv16=host_kv16,
        host_kv16_planes=h_planes,
        host_k_prec=h_k_prec,
        host_v_prec=h_v_prec,
        host_slot_bytes=h_slot_bytes,
        host_refine_mode=h_rmode,
        host_refine_k=h_refine_k,
        host_refine_eps=h_refine_eps,
        host_refine_max_k=h_refine_max_k,
        host_refine_stats=host_refine_stats,
        tap_enabled=tap_enabled,
        last_topk_indices=last_topk_indices,
        _dense_row_template=dense_row_template,
    )


def _expand_cow_pairs(
    raw_pairs: list[tuple[int, int]],
    ratio: int,
    device: torch.device,
    *,
    max_blocks: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    srcs: list[int] = []
    dsts: list[int] = []
    for s_blk, d_blk in raw_pairs:
        if s_blk < 0 or d_blk < 0 or s_blk == d_blk:
            continue
        for r in range(ratio):
            sp, dp = s_blk * ratio + r, d_blk * ratio + r
            if max_blocks is not None and (sp >= max_blocks or dp >= max_blocks):
                continue
            srcs.append(sp)
            dsts.append(dp)
    if not srcs:
        return None, None
    return (
        torch.tensor(srcs, dtype=torch.int32, device=device),
        torch.tensor(dsts, dtype=torch.int32, device=device),
    )


def _mirror_host_kv16_pairs(
    st: Q4SNvFp4LayerState,
    src_t: torch.Tensor | None,
    dst_t: torch.Tensor | None,
    ext: Any,
    logged_flag: list[bool],
    log_prefix: str,
    meta_str: str,
) -> Any:
    if src_t is None or dst_t is None:
        return ext
    if ext is None:
        ext = nvfp4_ext()
    if not logged_flag[0]:
        logged_flag[0] = True
        log.info(
            "%s (%s, pairs=%d, host=%s/%s, slot_bytes=%d)",
            log_prefix,
            meta_str,
            int(src_t.numel()),
            _HOST_PREC_NAMES.get(st.host_k_prec, str(st.host_k_prec)),
            _HOST_PREC_NAMES.get(st.host_v_prec, str(st.host_v_prec)),
            st.host_slot_bytes,
        )
    ext.q4s_copy_host_kv16_blocks(
        st.host_kv16,
        src_t,
        dst_t,
        st.block_size,
        st.host_kv16_planes,
        st.num_phys_blocks,
        st.host_slot_bytes,
    )
    return ext


def _register_v035_copy_hook(_wu: Any) -> None:
    reg_fn = getattr(_wu, "register_kv_cache_block_copy_hook", None)
    if not callable(reg_fn) or getattr(_wu, "_q4s_v035_kv16_copy_registered", False):
        return
    logged = [False]

    def _mirror_v035_cow_blocks(copies: Any, num_blocks: int, storage_ptrs: Any = None) -> None:
        if not copies or not Q4S_NVFP4_REGISTRY:
            return
        raw_pairs = [
            (int(getattr(it, "src_block_id", it[0])), int(getattr(it, "dst_block_id", it[1])))
            for it in copies
        ]
        ext = None
        by_ratio: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
        for st in Q4S_NVFP4_REGISTRY.values():
            if st.host_kv16 is None or st.host_slot_bytes <= 0:
                continue
            if storage_ptrs is not None and st.kv_nvfp4.untyped_storage().data_ptr() not in storage_ptrs:
                continue
            ratio = (
                st.num_phys_blocks // num_blocks
                if (num_blocks > 0 and st.num_phys_blocks > 0 and st.num_phys_blocks % num_blocks == 0)
                else 1
            )
            if ratio not in by_ratio:
                by_ratio[ratio] = _expand_cow_pairs(
                    raw_pairs, ratio, st.kv_nvfp4.device, max_blocks=st.num_phys_blocks
                )
            src_t, dst_t = by_ratio[ratio]
            ext = _mirror_host_kv16_pairs(
                st,
                src_t,
                dst_t,
                ext,
                logged,
                "q4sfuse.qsa_nvfp4[v0.35]: partial-prefix CoW host slab mirror active",
                f"ratio={ratio}",
            )

    reg_fn(_mirror_v035_cow_blocks)
    _wu._q4s_v035_kv16_copy_registered = True


def _bind_kv_group_meta(groups: list[Any]) -> None:
    name_to_gid: dict[str, int] = {}
    name_to_bs: dict[str, int] = {}
    for grp in groups:
        gid = int(getattr(grp, "kv_cache_group_id", -1))
        spec = getattr(grp, "kv_cache_spec", None)
        sbs = int(getattr(spec, "storage_block_size", 0) or getattr(spec, "block_size", 0) or 0)
        for lname in getattr(grp, "layer_names", ()):
            name_to_gid[lname] = gid
            name_to_bs[lname] = sbs
    for st in Q4S_NVFP4_REGISTRY.values():
        if st.layer_name in name_to_gid:
            st.kv_group_id = name_to_gid[st.layer_name]
            st.kv_spec_bs = name_to_bs[st.layer_name]


def _patch_kv_block_zeroer(_wu: Any) -> None:
    Z = getattr(_wu, "KVBlockZeroer", None)
    if Z is None or getattr(Z, "_q4s_kv16_copy_patched", False) or not hasattr(Z, "copy_block_ids"):
        return

    orig_init_meta = getattr(Z, "init_meta", None)
    orig_init = Z.__init__
    orig_copy = Z.copy_block_ids
    logged = [False]

    def init_meta(self, attn_groups_iter, *a, **kw):
        groups = list(attn_groups_iter)
        _bind_kv_group_meta(groups)
        return orig_init_meta(self, groups, *a, **kw)

    def _wrapped_init(self, device, attn_groups_iter, *a, **kw):
        groups = list(attn_groups_iter)
        _bind_kv_group_meta(groups)
        return orig_init(self, device, groups, *a, **kw)

    def copy_block_ids(self, pairs, group_ids=None):
        orig_copy(self, pairs, group_ids)
        if not pairs or not Q4S_NVFP4_REGISTRY:
            return
        has_groups = group_ids is not None and len(group_ids) == len(pairs)
        ext = None
        by_key: dict[tuple[int, int], tuple[torch.Tensor | None, torch.Tensor | None]] = {}
        for st in Q4S_NVFP4_REGISTRY.values():
            if st.host_kv16 is None or st.host_slot_bytes <= 0:
                continue
            ogid, bs, sbs = int(st.kv_group_id), int(st.block_size), int(st.kv_spec_bs or 0)
            ratio = max(1, sbs // bs) if (sbs > bs and (sbs % bs) == 0) else 1
            key = (ogid, ratio)
            if key not in by_key:
                filtered = [
                    (int(s), int(d))
                    for (s, d), g in (zip(pairs, group_ids) if has_groups else ((p, -1) for p in pairs))
                    if not (has_groups and ogid >= 0 and g >= 0 and g != ogid)
                ]
                by_key[key] = _expand_cow_pairs(filtered, ratio, st.kv_nvfp4.device)
            src_t, dst_t = by_key[key]
            ext = _mirror_host_kv16_pairs(
                st,
                src_t,
                dst_t,
                ext,
                logged,
                "q4sfuse.qsa_nvfp4: PartialPrefixCache CoW host slab mirror active",
                f"gid={ogid}, ratio={ratio}",
            )

    if orig_init_meta is not None:
        Z.init_meta = init_meta
    else:
        Z.__init__ = _wrapped_init
    Z.copy_block_ids = copy_block_ids
    Z._q4s_kv16_copy_patched = True


def _install_copy_blocks_hook() -> None:
    """Mirror PartialPrefixCache CoW block copies into mapped pinned `host_kv16` for all QSA layers."""
    try:
        from vllm.v1.worker import utils as _wu
    except Exception:
        return
    _register_v035_copy_hook(_wu)
    _patch_kv_block_zeroer(_wu)


def _install_indexer_chunk64_fix() -> bool:
    """Chunk `maybe_shared_key_topk` across `<= 64`-row slices for `M = 65..511` medium batches.

    1Cat-vLLM's `qsa_shared_key.maybe_shared_key_topk` enforces `1 <= M <= 64`. When `65 <= M < 512`
    (e.g. short/medium prefill prompts like `L=200` or mixed batches where `contiguous_keys` is not
    built), `qsa_select_paged_tokens` skips `maybe_shared_key_topk` and falls back to the generic
    Triton `_qsa_mqa_paged_kernel` + separate `qsa_lexicographic_topk`, logging:
      `SM70 QSA shared-key scorer fallback: requires_M2_64_H4_D128.`
    Chunking `M > 64` into 64-row slices routes those batches onto the native SM70 `run_topk` kernel.
    """
    if (os.environ.get("Q4S_QSA_INDEXER_CHUNK64", "1") or "1").strip() == "0":
        return False
    try:
        import vllm.models.qwen4_exp.nvidia.ops.qsa_shared_key as qsk
    except Exception as exc:
        log.debug("q4sfuse.qsa_nvfp4: qsa_shared_key unavailable (%s)", exc)
        return False

    if getattr(qsk.maybe_shared_key_topk, "_q4s_chunk64_wrapped", False):
        return False

    orig_topk = qsk.maybe_shared_key_topk
    max_rows = int(getattr(qsk, "_MAX_ROWS", 64))

    def _chunked_maybe_shared_key_topk(
        q,
        cache,
        table,
        requests,
        positions,
        lengths,
        compress,
        columns,
        divisor,
        out_blocks,
    ) -> bool:
        m = int(q.shape[0])
        if m <= max_rows:
            return orig_topk(
                q,
                cache,
                table,
                requests,
                positions,
                lengths,
                compress,
                columns,
                divisor,
                out_blocks,
            )
        if (
            out_blocks.ndim != 2
            or out_blocks.shape != (m, 512)
            or out_blocks.dtype != torch.int32
            or not out_blocks.is_contiguous()
            or q.shape[1:] != (4, 128)
            or q.dtype != torch.float16
            or cache.dtype != torch.float16
        ):
            return False
        for start in range(0, m, max_rows):
            stop = min(start + max_rows, m)
            ok = orig_topk(
                q[start:stop],
                cache,
                table,
                requests[start:stop],
                positions[start:stop],
                lengths,
                compress,
                columns,
                divisor,
                out_blocks[start:stop],
            )
            if not ok:
                return False
        return True

    _chunked_maybe_shared_key_topk._q4s_chunk64_wrapped = True  # type: ignore[attr-defined]
    qsk.maybe_shared_key_topk = _chunked_maybe_shared_key_topk  # type: ignore[assignment]
    return True


# =============================================================================
# Shared 1Cat-vLLM & vLLM 0.35+ Runtime Helpers
# =============================================================================


def _nvfp4_do_kv_update(
    state: Q4SNvFp4LayerState,
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    n = int(slot_mapping.shape[0])
    if n > 0:
        state.write(key[:n], value[:n], slot_mapping[:n])


def _prealloc_nvfp4_workspaces(
    device: torch.device,
    state: Q4SNvFp4LayerState,
    h_eff: int,
    max_cap: int,
    *,
    dcp_sharded: bool = False,
) -> None:
    _get_split_workspace(device, h_eff)
    if state.host_kv16 is not None and state.host_kv16_planes > 0:
        _get_refine_workspace(device, max_cap, h_eff, state.host_refine_max_k)
        if _refine_score_sieve_enabled():
            _get_refine_scores_workspace(
                device,
                min(_REFINE_SCORES_MAX_M, max_cap),
                min(_REFINE_SCORES_MAX_W, state.topk_width),
                h_eff,
            )
        if _refine_dedup_enabled() and state.host_slot_bytes > 0 and (state.host_slot_bytes & 15) == 0:
            _get_refine_dedup_workspace(device, state.host_slot_bytes, slot_id=0)
            if pipe_refine_enabled():
                _get_refine_dedup_workspace(device, state.host_slot_bytes, slot_id=1)
        if async_host_write_enabled() or pipe_refine_enabled():
            _get_uva_async_state(device)
    if dcp_sharded:
        _get_dcp_h8_buffers(device, max_cap)


def _format_host_refine_summary(state: Q4SNvFp4LayerState) -> str:
    if state.host_kv16 is None or state.host_slot_bytes <= 0:
        return "off"
    h_mib = state.host_kv16.numel() / (1024.0 * 1024.0)
    hk_n = _HOST_PREC_NAMES.get(state.host_k_prec, str(state.host_k_prec))
    hv_n = _HOST_PREC_NAMES.get(state.host_v_prec, str(state.host_v_prec))
    return (
        f"{state.host_refine_mode}[host={hk_n}/{hv_n}({state.host_slot_bytes}B/tok),"
        f"eps={state.host_refine_eps:g},max_k={state.host_refine_max_k},"
        f"{h_mib:.1f}MiB/L pinned,0B VRAM]"
    )


def _get_step_attn_metadata() -> tuple[Any, dict[str, Any] | None]:
    from vllm.forward_context import get_forward_context

    fc = get_forward_context()
    metadata = fc.attn_metadata
    if isinstance(metadata, list):
        metadata = metadata[0]
    return fc, (metadata if isinstance(metadata, dict) else None)


def _contiguous_pos_slice(positions: torch.Tensor, num_tokens: int) -> torch.Tensor:
    text_positions = positions[0] if positions.ndim == 2 else positions
    pos_slice = text_positions[:num_tokens]
    return pos_slice if pos_slice.is_contiguous() else pos_slice.contiguous()


def _maybe_start_async_host_write(
    layer: Any,
    state: Q4SNvFp4LayerState,
    num_tokens: int,
    raw_qkv: torch.Tensor | None,
    positions: torch.Tensor,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    slot_slice: torch.Tensor | None,
) -> tuple[Any, torch.Tensor | None]:
    """Launch SM-capped async Host-UVA slab write before indexer when eligible."""
    pos_slice_cached: torch.Tensor | None = None
    if (
        num_tokens <= 0
        or slot_slice is None
        or not async_host_write_enabled()
        or num_tokens < async_host_write_min_tokens()
        or not state.direct_mode
        or state.host_kv16 is None
        or state.host_slot_bytes <= 0
    ):
        state._pending_host_write_ev = None
        return None, None
    if raw_qkv is not None:
        pos_slice_cached = _contiguous_pos_slice(positions, num_tokens)
        ev = state.start_async_host_write_prep(
            raw_qkv[:num_tokens],
            pos_slice_cached,
            layer.rotary_emb.cos_sin_cache,
            layer.k_norm.weight,
            float(layer.q_norm.variance_epsilon),
            slot_slice,
        )
    else:
        assert key is not None and value is not None
        ev = state.start_async_host_write_kv(key[:num_tokens], value[:num_tokens], slot_slice)
    state._pending_host_write_ev = ev
    return ev, pos_slice_cached


def _write_step_kv(
    layer: Any,
    state: Q4SNvFp4LayerState,
    num_tokens: int,
    raw_qkv: torch.Tensor | None,
    pos_slice_cached: torch.Tensor | None,
    positions: torch.Tensor,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    slot_slice: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    skip_host_slab: bool,
) -> torch.Tensor | None:
    """Write active tokens to GPU NVFP4 cache (fused prep_write or K/V write); returns prepared_q if fused."""
    if raw_qkv is not None:
        qkv_slice = raw_qkv[:num_tokens]
        prepared_q = qkv_slice.new_empty((num_tokens, layer.num_heads, layer.head_dim))
        pos_c = pos_slice_cached if pos_slice_cached is not None else _contiguous_pos_slice(positions, num_tokens)
        state.prep_write(
            qkv_slice,
            pos_c,
            layer.rotary_emb.cos_sin_cache,
            layer.q_norm.weight,
            layer.k_norm.weight,
            float(layer.q_norm.variance_epsilon),
            prepared_q,
            slot_slice,
            block_table=block_table,
            lengths=seq_lens,
            skip_host_slab=skip_host_slab,
        )
        return prepared_q
    assert key is not None and value is not None
    state.write(
        key[:num_tokens],
        value[:num_tokens],
        slot_slice,
        block_table=block_table,
        lengths=seq_lens,
        skip_host_slab=skip_host_slab,
    )
    return None


def _finish_pending_host_write(state: Q4SNvFp4LayerState, device: torch.device) -> None:
    if state._pending_host_write_ev is not None:
        torch.cuda.current_stream(device).wait_event(state._pending_host_write_ev)
        state._pending_host_write_ev = None


def _maybe_dequant_prefill_blocks(
    fc: Any,
    state: Q4SNvFp4LayerState,
    bt_full: torch.Tensor,
    seq_lens: torch.Tensor,
    max_sl: int,
    num_tokens: int,
    max_q_len: int,
    is_capturing: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compact unique active blocks and transiently dequantize NVFP4 -> FP16 for HMMA prefill."""
    max_deq_blks = _prefill_dequant_max_tokens() // state.block_size
    if (
        num_tokens <= 64
        or (max_q_len != 0 and max_q_len <= 32)
        or is_capturing
        or max_deq_blks <= 0
    ):
        return None
    num_reqs = min(int(bt_full.shape[0]), int(seq_lens.shape[0]))
    n_cols = (
        min(int(bt_full.shape[1]), (max_sl + state.block_size - 1) // state.block_size)
        if max_sl > 0
        else int(bt_full.shape[1])
    )
    if num_reqs <= 0 or n_cols <= 0:
        return None

    uniq_blks: torch.Tensor | None = None
    compact_bt: torch.Tensor | None = None
    u_cnt = 0
    if num_reqs == 1 and 1 <= n_cols <= max_deq_blks:
        # Single-request fast path: blocks within one sequence are already distinct (0 D2H sync).
        uniq_blks = bt_full[0, :n_cols]
        compact_bt = _get_arange_i32(bt_full.device, n_cols).unsqueeze(0)
        u_cnt = n_cols
    else:
        step_key = (
            int(bt_full.data_ptr()),
            int(seq_lens.data_ptr()),
            num_reqs,
            n_cols,
            max_sl,
            state.gpu_blocks,
            max_deq_blks,
        )
        step_cache = getattr(fc, "_q4s_qsa_uniq_blk_cache", None)
        if step_cache is not None and step_cache[0] == step_key:
            _, uniq_blks, compact_bt, u_cnt = step_cache
        else:
            bt_sub = bt_full[:num_reqs, :n_cols]
            req_blks = (seq_lens[:num_reqs] + (state.block_size - 1)) // state.block_size
            col_ids = _get_arange_i32(bt_sub.device, n_cols).unsqueeze(0)
            valid_mask = (col_ids < req_blks.unsqueeze(1)) & (bt_sub >= 0) & (bt_sub < state.gpu_blocks)
            valid_vals = bt_sub[valid_mask]
            if valid_vals.numel() > 0:
                uniq_blks, inv = torch.unique(valid_vals, sorted=False, return_inverse=True)
                u_cnt = int(uniq_blks.numel())
                if 1 <= u_cnt <= max_deq_blks:
                    compact_bt = torch.zeros((num_reqs, n_cols), dtype=torch.int32, device=bt_sub.device)
                    compact_bt[valid_mask] = inv.to(torch.int32)
                else:
                    uniq_blks = compact_bt = None
            try:
                fc._q4s_qsa_uniq_blk_cache = (step_key, uniq_blks, compact_bt, u_cnt)
            except Exception:
                pass

    if uniq_blks is None or compact_bt is None or not (1 <= u_cnt <= max_deq_blks):
        return None
    tmp_kv = torch.empty((u_cnt, 2, state.block_size, 1, 256), dtype=torch.float16, device=device)
    state.dequant_blocks_fp16(
        uniq_blks if uniq_blks.dtype == torch.int32 else uniq_blks.to(torch.int32),
        tmp_kv,
    )
    return tmp_kv, compact_bt


# =============================================================================
# 1Cat-vLLM Installation Helpers
# =============================================================================


def _resolve_1cat_dense_flags(
    layer: Any,
    fc: Any,
    main_metadata: Any,
    side_metadata: Any,
    num_tokens: int,
    is_capturing: bool,
    dcp_sharded: bool,
) -> tuple[bool, bool]:
    if not layer.host_kv_enabled:
        dense_decode = False
        if getattr(layer, "_dense_short_context", False) and not layer.indexer.skip_topk and not dcp_sharded:
            bucket = getattr(getattr(fc, "batch_descriptor", None), "attention_context_bucket", None)
            if bucket is not None and bucket <= layer.indexer.token_topk:
                dense_decode = True
        dense_prefill = bool(
            not dense_decode
            and not layer.indexer.skip_topk
            and not dcp_sharded
            and not is_capturing
            and num_tokens > 64
            and getattr(main_metadata, "max_seq_len", 0) > 0
            and main_metadata.max_seq_len <= layer.indexer.token_topk
            and layer.head_dim == 256
        )
        return (dense_decode or dense_prefill), dense_prefill

    dense_decode = bool(layer._use_dense_short_context(num_tokens, side_metadata))
    if (
        not dense_decode
        and env_bool("Q4S_NVFP4_DENSE_SHORT", False)
        and not dcp_sharded
        and not layer.indexer.skip_topk
    ):
        bucket = getattr(getattr(fc, "batch_descriptor", None), "attention_context_bucket", None)
        if bucket is not None and bucket <= layer.indexer.token_topk:
            dense_decode = True
        elif (
            not is_capturing
            and side_metadata.max_seq_len is not None
            and side_metadata.max_seq_len <= layer.indexer.token_topk
        ):
            dense_decode = True
    return dense_decode, False


def _log_1cat_bind_summary(state: Q4SNvFp4LayerState, chunk64_ok: bool) -> None:
    global _LOGGED_SUMMARY
    if _LOGGED_SUMMARY:
        return
    _LOGGED_SUMMARY = True
    per_layer_mib = state.vram_bytes() / (1024.0 * 1024.0)
    extra_mib = state.extra_vram_bytes() / (1024.0 * 1024.0)
    if state.vllm_pool_backed:
        max_deq_toks = _prefill_dequant_max_tokens()
        mode_str = (
            f"device-pool ({state.gpu_blocks}x{state.block_size}="
            f"{state.gpu_blocks * state.block_size} tok, 0.0 MiB extra KV VRAM, "
            f"prefill_dequant_max_tokens={max_deq_toks} [{max_deq_toks // state.block_size} blks])"
        )
    elif state.direct_mode:
        mode_str = f"direct ({state.gpu_blocks}x{state.block_size}={state.gpu_blocks * state.block_size} tok)"
    else:
        mode_str = (
            f"pool ({state.gpu_blocks}/{state.num_phys_blocks} blks x {state.block_size} = "
            f"{state.gpu_blocks * state.block_size} GPU tok + zero-copy pinned mirror)"
        )
    log.info(
        "q4sfuse.qsa_nvfp4: enabled GPU-resident NVFP4 QSA KV (%s, %.1f MiB/layer "
        "[extra=%.1f MiB/layer], native H=%d/H=8; host_refine=%s; tap_layers=%s; "
        "indexer_chunk64=%s; uva_sm_split=%s[async_wr=%s,pipe_ref=%s,aux_sms=%d,aux_smem=%d])",
        mode_str,
        per_layer_mib,
        extra_mib,
        state.num_heads,
        _format_host_refine_summary(state),
        sorted(_tap_layers_set()),
        chunk64_ok,
        uva_sm_split_enabled(),
        async_host_write_enabled(),
        pipe_refine_enabled(),
        qsa_aux_sms(),
        uva_aux_smem_bytes(),
    )


def _bind_kv_cache_1cat_impl(
    layer: Any, kv_cache: torch.Tensor, orig_bind_kv_cache: Any, chunk64_ok: bool
) -> None:
    if not _is_target_q4s_qsa_layer(layer):
        orig_bind_kv_cache(layer, kv_cache)
        return
    nvfp4_ext()
    if getattr(layer, "host_kv_enabled", False):
        layer._prealloc_gpu_page_cache = None
        layer.host_kv_hot_tokens = 16
        layer.host_kv_prefill_stage_tokens = 0
        layer.host_kv_staging_rows = 1
        layer.host_kv_direct_device = False

    orig_bind_kv_cache(layer, kv_cache)

    hk = getattr(layer, "host_kv", None)
    if hk is not None:
        hk._gpu_page_cache_hist = None
        hk._gpu_page_cache_scales = None
        hk._gpu_cache_cap = 0
        hk._cpu_page_pairs = None
        hk._cpu_page_pairs_np = None
        hk._gpu_page_pairs = None

    state = _allocate_layer_state(layer, kv_cache)
    layer._q4s_nvfp4 = state
    Q4S_NVFP4_REGISTRY[state.layer_id] = state

    dcp_sharded = bool(getattr(layer, "qsa_dcp_sharded", False))
    h_eff = 8 if dcp_sharded else state.num_heads
    max_cap = max(256, int(getattr(layer, "host_kv_decode_rows", 64)))
    _prealloc_nvfp4_workspaces(kv_cache.device, state, h_eff, max_cap, dcp_sharded=dcp_sharded)

    if hk is not None:
        hk.write = lambda key, value, slots: state.write(key, value, slots)  # type: ignore[method-assign]
        hk.sync_pending_d2h = lambda: None  # type: ignore[method-assign]
    _log_1cat_bind_summary(state, chunk64_ok)


def _run_1cat_dcp_host_kv(
    layer: Any,
    state: Q4SNvFp4LayerState,
    query: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    gate: torch.Tensor | None,
    metadata: Any,
) -> None:
    from vllm.distributed import get_dcp_group
    from vllm.models.qwen4_exp.nvidia.ops.qsa import _qsa_output_gate
    from vllm.models.qwen4_exp.nvidia.ops.qsa_dcp import (
        qsa_dcp_local_selection_width,
        qsa_localize_dcp_indices,
    )

    if gate is None:
        raise RuntimeError("Host QSA DCP requires its output gate")
    dcp_world_size = int(layer.impl.dcp_world_size)
    dcp_rank = int(layer.impl.dcp_rank)
    if metadata is not None:
        metadata._qsa_global_seq_lens = lengths
    m_q = int(query.shape[0])
    local_buf = layer.dcp_local_indices_buffer
    local_idx_out = (
        local_buf[:m_q]
        if local_buf is not None and m_q <= local_buf.shape[0]
        else torch.empty((m_q, indices.shape[1]), dtype=torch.int32, device=indices.device)
    )
    hk = getattr(layer, "host_kv", None)
    local_w = (
        int(hk.width)
        if hk is not None
        else qsa_dcp_local_selection_width(
            layer.indexer.token_topk,
            layer.indexer.compress_ratio,
            dcp_world_size,
            layer.cp_kv_cache_interleave_size,
            int(indices.shape[1]),
        )
    )
    local_indices = qsa_localize_dcp_indices(
        indices,
        local_idx_out,
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
        interleave_size=layer.cp_kv_cache_interleave_size,
        local_block_size=state.block_size,
    )[:, :local_w]
    local_positions, local_lengths = layer._dcp_local_positions_and_lengths(
        positions, lengths, dcp_world_size, dcp_rank, layer.cp_kv_cache_interleave_size
    )
    group = get_dcp_group()
    gathered_query = group.all_gather(query.contiguous(), dim=1)
    h_gathered = int(gathered_query.shape[1])
    if h_gathered == 8:
        partial_output, partial_lse = _get_dcp_h8_buffers(query.device, m_q)
    else:
        partial_output = torch.empty((m_q, h_gathered, state.head_dim), dtype=torch.float32, device=query.device)
        partial_lse = torch.empty((m_q, h_gathered), dtype=torch.float32, device=query.device)

    state.attend(
        gathered_query,
        local_indices,
        table,
        requests,
        local_positions,
        local_lengths,
        partial_output,
        gate=None,
        lse=partial_lse,
        scale=float(layer.scaling),
        dense_short_context=False,
        lse_base2=True,
    )
    output.copy_(layer.impl.dcp_combine(partial_output, partial_lse, group, is_lse_base_on_e=False))
    _qsa_output_gate(output, gate.view_as(output))


def _run_qsa_1cat_impl(
    layer: Any,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    orig_run_qsa: Any,
    dump_fn: Any,
) -> None:
    state: Q4SNvFp4LayerState | None = getattr(layer, "_q4s_nvfp4", None)
    if state is None:
        orig_run_qsa(layer, hidden_states, positions, query, key, value, output, output_gate)
        return
    if not layer._qsa_kv_scales_finalized:
        raise RuntimeError(f"QSA E4M3 scales were not finalized for {layer.layer_name}")

    fc, metadata = _get_step_attn_metadata()
    if metadata is None:
        output.zero_()
        return
    main_metadata = metadata[layer.layer_name]
    if layer.kv_cache.numel() == 0:
        raise RuntimeError("QSA main K/V cache is not bound")

    num_tokens = int(main_metadata.num_actual_tokens)
    side_metadata = metadata[layer.indexer.raw_key_cache.prefix]
    if side_metadata.num_actual_tokens != num_tokens:
        raise RuntimeError("QSA main and side metadata token counts disagree")

    from vllm.diagnostics import diagnostic_channel

    if diagnostic_channel("qsa_calibration").policy.directory:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_kv_calibration import observe_qsa_kv

        observe_qsa_kv(layer.indexer.layer_id, key[:num_tokens], value[:num_tokens])

    is_capturing = torch.cuda.is_current_stream_capturing()
    dense, dense_prefill = _resolve_1cat_dense_flags(
        layer, fc, main_metadata, side_metadata, num_tokens, is_capturing, bool(getattr(layer, "qsa_dcp_sharded", False))
    )

    slot_slice = None
    if num_tokens > 0:
        slot_slice = main_metadata.slot_mapping[:num_tokens]
        if not slot_slice.is_contiguous():
            slot_slice = slot_slice.contiguous()
    raw_qkv = query if query.dim() == 2 else None
    pending_host_ev, pos_slice_cached = _maybe_start_async_host_write(
        layer, state, num_tokens, raw_qkv, positions, key, value, slot_slice
    )

    try:
        selected = layer.indexer(
            hidden_states, positions, layer.topk_indices_buffer[:num_tokens], select=not dense
        )
        if selected.shape != (num_tokens, layer.indexer.output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        selected = dump_fn("qsa_selected_indices", layer.indexer.layer_id, "qsa", selected)
        if not dense and num_tokens > 0 and selected.data_ptr() != layer.topk_indices_buffer.data_ptr():
            layer.topk_indices_buffer[:num_tokens].copy_(selected)
        if layer._round_cost_selection is not None and not dense:
            layer._round_cost_selection.capture(
                selected, side_metadata.token_to_req[:num_tokens], side_metadata.logical_positions[:num_tokens]
            )

        tok_to_req = side_metadata.token_to_req[:num_tokens]
        log_pos = side_metadata.logical_positions[:num_tokens]
        state.record_step(
            selected, dense, main_metadata.block_table, side_metadata.seq_lens, tok_to_req, log_pos, num_tokens
        )

        if num_tokens > 0:
            assert slot_slice is not None
            prepared_q = _write_step_kv(
                layer, state, num_tokens, raw_qkv, pos_slice_cached, positions, key, value,
                slot_slice, main_metadata.block_table, side_metadata.seq_lens,
                skip_host_slab=(pending_host_ev is not None),
            )
            if prepared_q is not None:
                query = prepared_q

        if num_tokens == 0:
            output.zero_()
            return

        if (
            not layer.host_kv_enabled
            and layer.kv_cache_dtype in ("auto", "float16")
            and query.dtype == torch.float16
        ):
            deq = _maybe_dequant_prefill_blocks(
                fc, state, main_metadata.block_table, side_metadata.seq_lens,
                int(getattr(main_metadata, "max_seq_len", 0) or 0),
                num_tokens, int(getattr(main_metadata, "max_query_len", 0) or 0),
                is_capturing, query.device,
            )
            if deq is not None:
                tmp_kv, compact_bt = deq
                compact_meta = copy.copy(main_metadata)
                compact_meta.block_table = compact_bt
                layer.impl.forward_qsa(
                    layer, query, key, value, tmp_kv, compact_meta, output,
                    token_to_req=side_metadata.token_to_req,
                    output_gate=output_gate,
                    query_positions=side_metadata.logical_positions,
                    sequence_lengths=side_metadata.seq_lens,
                    dense_short_context=False,
                    dense_short_prefill=dense_prefill,
                )
                dump_fn("qsa_core_out", layer.indexer.layer_id, "qsa", output[:num_tokens])
                return

        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()

        state._step_dense = dense
        try:
            layer.host_kv_forward(
                query[:num_tokens], selected, main_metadata.block_table, tok_to_req, log_pos,
                side_metadata.seq_lens, output[:num_tokens],
                output_gate[:num_tokens] if output_gate is not None else None,
                metadata=main_metadata,
            )
        finally:
            state._step_dense = False
        dump_fn("qsa_core_out", layer.indexer.layer_id, "qsa", output[:num_tokens])
    finally:
        _finish_pending_host_write(state, query.device)


def install() -> None:
    """Install Q4S QSA indexer chunk64 fix and optional GPU-resident NVFP4 QSA KV hooks (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    chunk64_ok = _install_indexer_chunk64_fix()
    if not enabled():
        if chunk64_ok:
            log.info("q4sfuse.qsa_nvfp4: installed QSA indexer chunk64 fix (Q4S_NVFP4_KV=0, using FP16 QSA KV)")
        return

    try:
        from vllm.models.qwen4_exp.nvidia.qsa import (
            Qwen4ExpQSAAttention,
            Qwen4ExpQSAFlashAttentionImpl,
            _sm70_dump_qwen_layer_tensor,
        )
        from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode
    except Exception as exc:
        log.debug(
            "q4sfuse.qsa_nvfp4: 1Cat Qwen4ExpQSAFlashAttentionImpl unavailable (%s); trying vLLM 0.35+ hook",
            exc,
        )
        _install_v035(chunk64_ok)
        return

    if getattr(Qwen4ExpQSAAttention.bind_kv_cache, "_q4s_nvfp4_wrapped", False):
        return

    orig_get_kv_cache_spec = Qwen4ExpQSAAttention.get_kv_cache_spec
    orig_bind_kv_cache = Qwen4ExpQSAAttention.bind_kv_cache
    orig_run_qsa = Qwen4ExpQSAAttention._run_qsa
    orig_host_kv_forward = Qwen4ExpQSAAttention.host_kv_forward
    orig_do_kv_update = Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update

    def _nvfp4_get_kv_cache_spec(self: Any, vllm_config: Any) -> Any:
        spec = orig_get_kv_cache_spec(self, vllm_config)
        if (
            not getattr(self, "host_kv_enabled", False)
            and _is_target_q4s_qsa_layer(self)
            and isinstance(spec, FullAttentionSpec)
        ):
            from dataclasses import replace

            return replace(spec, head_size=148, head_size_v=148, dtype=torch.uint8, kv_quant_mode=KVQuantMode.NONE)
        return spec

    def _nvfp4_do_kv_cache_update(
        self: Any, layer: Any, key: torch.Tensor, value: torch.Tensor,
        kv_cache: torch.Tensor, slot_mapping: torch.Tensor,
    ) -> None:
        state: Q4SNvFp4LayerState | None = getattr(layer, "_q4s_nvfp4", None)
        if state is not None and not getattr(layer, "host_kv_enabled", False):
            _nvfp4_do_kv_update(state, key, value, slot_mapping)
            return
        orig_do_kv_update(self, layer, key, value, kv_cache, slot_mapping)

    def _nvfp4_bind_kv_cache(self: Any, kv_cache: torch.Tensor) -> None:
        _bind_kv_cache_1cat_impl(self, kv_cache, orig_bind_kv_cache, chunk64_ok)

    def _nvfp4_run_qsa(
        self: Any, hidden_states: torch.Tensor, positions: torch.Tensor, query: torch.Tensor,
        key: torch.Tensor, value: torch.Tensor, output: torch.Tensor,
        output_gate: torch.Tensor | None = None,
    ) -> None:
        _run_qsa_1cat_impl(
            self, hidden_states, positions, query, key, value, output, output_gate,
            orig_run_qsa, _sm70_dump_qwen_layer_tensor,
        )

    def _nvfp4_host_kv_forward(
        self: Any, query: torch.Tensor, indices: torch.Tensor, table: torch.Tensor,
        requests: torch.Tensor, positions: torch.Tensor, lengths: torch.Tensor,
        output: torch.Tensor, gate: torch.Tensor | None, metadata: Any = None,
    ) -> None:
        state: Q4SNvFp4LayerState | None = getattr(self, "_q4s_nvfp4", None)
        if state is None:
            orig_host_kv_forward(
                self, query, indices, table, requests, positions, lengths, output, gate, metadata=metadata
            )
            return
        if query.shape[0] == 0:
            return
        if getattr(self, "qsa_dcp_sharded", False):
            _run_1cat_dcp_host_kv(
                self, state, query, indices, table, requests, positions, lengths, output, gate, metadata
            )
            return
        dense = bool(getattr(state, "_step_dense", False))
        state.attend(
            query, None if dense else indices, table, requests, positions, lengths,
            output, gate=gate, lse=None, scale=float(self.scaling), dense_short_context=dense,
        )

    for fn in (_nvfp4_get_kv_cache_spec, _nvfp4_do_kv_cache_update, _nvfp4_bind_kv_cache, _nvfp4_run_qsa, _nvfp4_host_kv_forward):
        fn._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]

    Qwen4ExpQSAAttention.get_kv_cache_spec = _nvfp4_get_kv_cache_spec  # type: ignore[method-assign]
    Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update = _nvfp4_do_kv_cache_update  # type: ignore[method-assign]
    Qwen4ExpQSAAttention.bind_kv_cache = _nvfp4_bind_kv_cache  # type: ignore[method-assign]
    Qwen4ExpQSAAttention._run_qsa = _nvfp4_run_qsa  # type: ignore[method-assign]
    Qwen4ExpQSAAttention.host_kv_forward = _nvfp4_host_kv_forward  # type: ignore[method-assign]
    if host_refine_planes() > 0:
        _install_copy_blocks_hook()
    log.info(
        "q4sfuse.qsa_nvfp4: installed native GPU-resident NVFP4 QSA KV (device-pool "
        "hs=148 u8 + transient HMMA prefill + H4/H8 decode; host_refine=%s; opt out with Q4S_NVFP4_KV=0; "
        "indexer_chunk64=%s)",
        host_refine_mode(),
        chunk64_ok,
    )


_EXPAND_TOPK_KERNEL_CACHE: Any = None


def _get_expand_block_topk_kernel() -> Any:
    global _EXPAND_TOPK_KERNEL_CACHE
    if _EXPAND_TOPK_KERNEL_CACHE is not None:
        return _EXPAND_TOPK_KERNEL_CACHE
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _expand_block_topk_to_tokens_kernel(
        block_ids_ptr,
        positions_ptr,
        out_ptr,
        stride_b_row,
        stride_o_row,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        OUT_W: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        row = tl.program_id(0)
        pos = tl.load(positions_ptr + row).to(tl.int32)
        seq_len = tl.maximum(pos + 1, 0)
        visible = seq_len // COMPRESS_RATIO
        expanded_count = tl.minimum(visible, BLOCK_TOPK) * COMPRESS_RATIO
        tail_start = visible * COMPRESS_RATIO
        tail_count = seq_len - tail_start
        cols = tl.arange(0, BLOCK_W)
        in_w = cols < OUT_W
        is_expanded = in_w & (cols < expanded_count)
        blk_col = tl.minimum(cols // COMPRESS_RATIO, BLOCK_TOPK - 1)
        blk = tl.load(
            block_ids_ptr + row * stride_b_row + blk_col,
            mask=is_expanded,
            other=-1,
        )
        tail_off = cols - expanded_count
        is_tail = in_w & (cols >= expanded_count) & (tail_off < tail_count)
        tok = tl.where(
            is_expanded,
            tl.where(blk >= 0, blk * COMPRESS_RATIO + (cols % COMPRESS_RATIO), -1),
            tail_start + tail_off,
        )
        val = tl.where((is_expanded | is_tail) & (tok >= 0), tok, -1)
        tl.store(out_ptr + row * stride_o_row + cols, val, mask=in_w)

    _EXPAND_TOPK_KERNEL_CACHE = _expand_block_topk_to_tokens_kernel
    return _EXPAND_TOPK_KERNEL_CACHE


def _expand_block_topk_to_tokens(
    block_indices: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand vLLM 0.35.0 `[M, block_topk]` compressed block IDs + open-group tail -> `[M, W]` tokens.

    Exact match to `qsa_indexer.qsa_selected_tokens`; 1 CTA/row, zero CPU sync, CUDA-graph safe.
    """
    m, block_topk = int(block_indices.shape[0]), int(block_indices.shape[1])
    out_w = block_topk * compress_ratio + compress_ratio - 1
    if out_buf is not None and out_buf.shape[0] >= m and out_buf.shape[1] == out_w:
        out = out_buf[:m]
    elif block_indices.is_cuda and not torch.cuda.is_current_stream_capturing():
        dev_idx = block_indices.device.index if block_indices.device.index is not None else 0
        key = (dev_idx, out_w)
        ws = _V035_SPARSE_PREFILL_TOK_WS.get(key)
        if ws is None or ws.shape[0] < m:
            ws = torch.empty((m, out_w), dtype=torch.int32, device=block_indices.device)
            _V035_SPARSE_PREFILL_TOK_WS[key] = ws
        out = ws[:m]
    else:
        out = torch.empty((m, out_w), dtype=torch.int32, device=block_indices.device)
    if m == 0:
        return out
    block_w = 1 << (out_w - 1).bit_length()
    kernel = _get_expand_block_topk_kernel()
    kernel[(m,)](
        block_indices,
        positions,
        out,
        block_indices.stride(0),
        out.stride(0),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        OUT_W=out_w,
        BLOCK_W=block_w,
    )
    return out


_V035_PAGE4_WS_CACHE: dict[tuple[int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_V035_FN_PAGE4_WS_CACHE: dict[tuple[int, int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_V035_SPARSE_PREFILL_TOK_WS: dict[tuple[int, int], torch.Tensor] = {}
_V035_QSA_GATE_KERNEL_CACHE: Any = None


def _qsa_output_gate_inplace(output: torch.Tensor, output_gate: torch.Tensor) -> None:
    """In-place `output *= sigmoid(output_gate)` without FP32 temporary allocations."""
    global _V035_QSA_GATE_KERNEL_CACHE
    n_rows = int(output.shape[0])
    if n_rows == 0:
        return
    g = output_gate.reshape_as(output)
    if output.is_cuda and output.is_contiguous() and g.stride(-1) == 1 and output.shape[-1] == 256:
        if _V035_QSA_GATE_KERNEL_CACHE is None:
            from vllm.triton_utils import tl, triton

            @triton.jit
            def _qsa_gate_mul_kernel(
                out_ptr,
                gate_ptr,
                stride_o0,
                stride_o1,
                stride_g0,
                stride_g1,
                H: tl.constexpr,
                D: tl.constexpr,
            ):
                pid = tl.program_id(0)
                row = pid // H
                head = pid % H
                offs = tl.arange(0, D)
                o_off = row * stride_o0 + head * stride_o1 + offs
                g_off = row * stride_g0 + head * stride_g1 + offs
                ov = tl.load(out_ptr + o_off).to(tl.float32)
                gv = tl.load(gate_ptr + g_off).to(tl.float32)
                tl.store(out_ptr + o_off, (ov * tl.sigmoid(gv)).to(out_ptr.dtype.element_ty))

            _V035_QSA_GATE_KERNEL_CACHE = _qsa_gate_mul_kernel
        h_cnt = int(output.shape[1])
        _V035_QSA_GATE_KERNEL_CACHE[(n_rows * h_cnt,)](
            output,
            g,
            output.stride(0),
            output.stride(1),
            g.stride(0),
            g.stride(1),
            H=h_cnt,
            D=256,
            num_warps=4,
        )
        return
    output.mul_(torch.sigmoid(g.float()).to(output.dtype))


def _get_v035_fn_page4_ws(
    num_groups: int,
    max_pages: int,
    device: torch.device,
    q_group: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = int(device.index) if device.index is not None else -1
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    mask_dtype = torch.int64 if q_group == 16 else torch.uint32
    key = (dev_idx, stream_id, q_group)
    needed = num_groups * max_pages
    ent = _V035_FN_PAGE4_WS_CACHE.get(key)
    if ent is None or ent[0] < num_groups or ent[1].numel() < needed:
        cap_g = max(1 << (num_groups - 1).bit_length(), ent[0] if ent is not None else 0)
        cap_e = max(cap_g * max_pages, ent[1].numel() if ent is not None else 0)
        pages = torch.empty((cap_e,), dtype=torch.int32, device=device)
        masks = torch.empty((cap_e,), dtype=mask_dtype, device=device)
        lens = torch.empty((cap_g,), dtype=torch.int32, device=device)
        ent = (cap_g, pages, masks, lens)
        _V035_FN_PAGE4_WS_CACHE[key] = ent
    return (
        ent[1][:needed].view(num_groups, max_pages),
        ent[2][:needed].view(num_groups, max_pages),
        ent[3][:num_groups],
    )


_V035_LOGGED_PAGE4 = False
_V035_LOGGED_FN_PAGE4 = False
_V035_PAGE4_OUTPUT_PAGES = 4160


def _resolve_v035_q_starts(
    main_metadata: Any,
    tok_to_req: torch.Tensor,
    num_tokens: int,
    n_reqs: int,
) -> list[int]:
    qsl = getattr(main_metadata, "query_start_loc_cpu", None)
    if qsl is not None:
        return [int(x) for x in qsl[: n_reqs + 1].tolist()]
    if hasattr(main_metadata, "query_start_loc"):
        return [int(x) for x in main_metadata.query_start_loc[: n_reqs + 1].tolist()]
    counts = torch.bincount(tok_to_req[:num_tokens].to(torch.int64), minlength=n_reqs).tolist()
    q_starts = [0]
    for c in counts:
        q_starts.append(q_starts[-1] + int(c))
    return q_starts


def _try_v035_dense_prefill(
    layer: Any,
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    compact_bt: torch.Tensor,
    tok_to_req: torch.Tensor,
    seq_lens: torch.Tensor,
    main_metadata: Any,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
) -> bool:
    """SM70 D=256 cuBLAS HMMA (cold >=128) or Flash-V100 paged dense short prefill."""
    try:
        from flash_attn_v100 import flash_attn_prefill_paged
        from vllm.v1.attention.backends.flash_v100.dense_prefill import try_sm70_fa2_d256_prefill

        n_reqs = int(seq_lens.shape[0])
        q_starts = _resolve_v035_q_starts(main_metadata, tok_to_req, int(query.shape[0]), n_reqs)
        sl_cpu = getattr(main_metadata, "seq_lens_cpu", None)
        sl_list = sl_cpu[:n_reqs].tolist() if (sl_cpu is not None and sl_cpu.numel() >= n_reqs) else None
        bs_d = int(k_cache.shape[1])
        cbt0_list: list[int] | None = None
        if n_reqs == 1:
            cbt0_list = [0]
        elif int(compact_bt.shape[1]) == 1 and n_reqs <= 16:
            cbt0_list = compact_bt[:n_reqs, 0].tolist()

        scale = float(layer.scaling)
        for req_i in range(len(q_starts) - 1):
            st, ed = q_starts[req_i], q_starts[req_i + 1]
            if ed <= st:
                continue
            ql_i = ed - st
            sl_i = int(sl_list[req_i]) if sl_list is not None else -1
            blk0 = cbt0_list[req_i] if cbt0_list is not None else -1
            if (
                ql_i >= 128
                and sl_i == ql_i
                and sl_i <= bs_d
                and 0 <= blk0 < int(k_cache.shape[0])
                and try_sm70_fa2_d256_prefill(
                    query[st:ed], k_cache[blk0, :sl_i], v_cache[blk0, :sl_i],
                    softmax_scale=scale, causal=True, out=output[st:ed],
                )
                is not None
            ):
                continue
            out_seq = output[st:ed].unsqueeze(0)
            res = flash_attn_prefill_paged(
                query[st:ed].unsqueeze(0), k_cache, v_cache,
                compact_bt[req_i : req_i + 1], seq_lens[req_i : req_i + 1],
                softmax_scale=scale, out=out_seq, kv_cache_dtype="auto", causal=True,
            )
            if res is not out_seq:
                out_seq.copy_(res)
        if output_gate is not None:
            _qsa_output_gate_inplace(output, output_gate)
        return True
    except Exception as exc:
        log.warning("q4sfuse.qsa_nvfp4[v0.35]: dense Flash-V100 prefill fallback (%s)", exc)
        return False


def _attend_v035_prefill_tail(
    layer: Any,
    state: Q4SNvFp4LayerState,
    query: torch.Tensor,
    tok_indices: torch.Tensor,
    orig_bt: torch.Tensor,
    tok_to_req: torch.Tensor,
    log_pos: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    n_grp: int,
    num_tokens: int,
) -> None:
    if n_grp >= num_tokens:
        return
    state.attend(
        query[n_grp:num_tokens],
        tok_indices[n_grp:num_tokens],
        orig_bt,
        tok_to_req[n_grp:num_tokens],
        log_pos[n_grp:num_tokens],
        seq_lens,
        output[n_grp:num_tokens],
        gate=output_gate[n_grp:num_tokens] if output_gate is not None else None,
        lse=None,
        scale=float(layer.scaling),
        dense_short_context=False,
    )


def _try_v035_fn_page4_prefill(
    layer: Any,
    state: Q4SNvFp4LayerState,
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    tok_indices: torch.Tensor,
    compact_bt: torch.Tensor,
    orig_bt: torch.Tensor,
    tok_to_req: torch.Tensor,
    log_pos: torch.Tensor,
    seq_lens: torch.Tensor,
    main_metadata: Any,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
) -> bool:
    """Native SM70 HMMA D=256 QSA sparse page4 prefill (G=4/8, Q_GROUP=16/8, zero H4->H6 pad)."""
    global _V035_LOGGED_FN_PAGE4
    num_tokens = int(query.shape[0])
    h_orig = int(query.shape[1])
    bs_k = int(k_cache.shape[1])
    pages_per_blk = bs_k // 4
    if not (
        h_orig in (4, 8)
        and bs_k >= 4
        and (bs_k % 4) == 0
        and (pages_per_blk & (pages_per_blk - 1)) == 0
        and num_tokens >= (16 if h_orig == 4 else 8)
    ):
        return False
    try:
        from vllm.platforms.sm70_flashnext import ensure_sm70_flashnext_loaded

        fn_ns = ensure_sm70_flashnext_loaded()
        if fn_ns is None or not (
            hasattr(fn_ns, "qsa_sparse_page4_plan_sm70")
            and hasattr(fn_ns, "qsa_sparse_page4_fwd_d256_sm70")
        ):
            return False

        use_q16 = h_orig == 4 and num_tokens >= 16
        q_group = 16 if use_q16 else 8
        n_grp = (num_tokens // q_group) * q_group
        u_cnt = int(k_cache.shape[0])
        max_ctx_tokens = int(getattr(main_metadata, "max_seq_len", 0) or (int(compact_bt.shape[1]) * bs_k))
        use_small_hash = bool(use_q16 and max_ctx_tokens <= 14336)
        out_pages = 4096 if (not use_q16 or use_small_hash) else 8192
        # Chunk at 4096 rows (256 Q16 groups = 3.2 full V100 waves) to cap workspace <=24 MiB.
        chunk_q = 4096
        bt_c = compact_bt.contiguous()
        sl_c = seq_lens.contiguous()
        scale = float(layer.scaling)
        for q_st in range(0, n_grp, chunk_q):
            q_ed = min(q_st + chunk_q, n_grp)
            c_grp = (q_ed - q_st) // q_group
            pages, masks, g_lens = _get_v035_fn_page4_ws(c_grp, out_pages, query.device, q_group)
            fn_ns.qsa_sparse_page4_plan_sm70(
                tok_indices[q_st:q_ed].contiguous(), bt_c, tok_to_req[q_st:q_ed].contiguous(),
                log_pos[q_st:q_ed].to(torch.int64).contiguous(), sl_c,
                pages, masks, g_lens, bs_k, pages_per_blk, u_cnt, q_group, use_small_hash,
            )
            q_in = query[q_st:q_ed]
            if not q_in.is_contiguous():
                q_in = q_in.contiguous()
            out_slice = output[q_st:q_ed]
            out_in = out_slice if out_slice.is_contiguous() else torch.empty_like(q_in)
            fn_ns.qsa_sparse_page4_fwd_d256_sm70(out_in, q_in, k_cache, v_cache, pages, masks, g_lens, scale)
            if out_in is not out_slice:
                out_slice.copy_(out_in)
        if output_gate is not None:
            _qsa_output_gate_inplace(output[:n_grp], output_gate[:n_grp])
        if not _V035_LOGGED_FN_PAGE4:
            _V035_LOGGED_FN_PAGE4 = True
            log.info(
                "q4sfuse.qsa_nvfp4[v0.35]: native SM70 HMMA D=256 QSA sparse page4 prefill active "
                "(n_grp=%d, tail=%d, G=%d, Q_GROUP=%d, small_hash=%s, U=%d, BS=%d)",
                n_grp, num_tokens - n_grp, h_orig, q_group, use_small_hash, u_cnt, bs_k,
            )
        _attend_v035_prefill_tail(
            layer, state, query, tok_indices, orig_bt, tok_to_req, log_pos, seq_lens,
            output, output_gate, n_grp, num_tokens,
        )
        return True
    except Exception as exc:
        log.warning("q4sfuse.qsa_nvfp4[v0.35]: native SM70 QSA Page4 prefill fallback (%s)", exc)
        return False


def _get_v035_grouped_page4_ws(
    max_chunk_groups: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else -1
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    ws_key = (dev_idx, stream_id)
    ws = _V035_PAGE4_WS_CACHE.get(ws_key)
    if ws is None or ws[0] < max_chunk_groups:
        cap = 1 << (max_chunk_groups - 1).bit_length()
        ws = (
            cap,
            torch.empty((cap, _V035_PAGE4_OUTPUT_PAGES), dtype=torch.int32, device=device),
            torch.empty((cap, _V035_PAGE4_OUTPUT_PAGES), dtype=torch.uint32, device=device),
            torch.empty((cap,), dtype=torch.int32, device=device),
            torch.empty((cap * 8, 6), dtype=torch.float32, device=device),
        )
        _V035_PAGE4_WS_CACHE[ws_key] = ws
    return ws[1], ws[2], ws[3], ws[4]


def _try_v035_grouped_page4_prefill(
    layer: Any,
    state: Q4SNvFp4LayerState,
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    tok_indices: torch.Tensor,
    compact_bt: torch.Tensor,
    orig_bt: torch.Tensor,
    tok_to_req: torch.Tensor,
    log_pos: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
) -> bool:
    """Fallback sparse prefill: Flash-V100 HMMA D=256 Grouped-Page4 (8-query groups, H=4->6)."""
    global _V035_LOGGED_PAGE4
    num_tokens = int(query.shape[0])
    h_orig = int(query.shape[1])
    n_grp = (num_tokens // 8) * 8
    if not (n_grp >= 64 and 1 <= h_orig <= 6 and k_cache.shape[1] >= 4 and (k_cache.shape[1] % 4) == 0):
        return False
    try:
        from flash_attn_v100._loader import load_flash_attn_v100_cuda

        fac = load_flash_attn_v100_cuda()
        if not (hasattr(fac, "grouped_sparse_page4_plan_fwd") and hasattr(fac, "grouped_sparse_page4_fwd")):
            return False

        u_cnt, bs = int(k_cache.shape[0]), int(k_cache.shape[1])
        tok_stride = int(k_cache.stride(1))
        phys_page_stride = int(k_cache.stride(0)) // (4 * tok_stride)
        if tok_stride == 256 and int(k_cache.stride(0)) == bs * tok_stride:
            pk = k_cache.view(u_cnt * (bs // 4), 4, 1, 256)
            pv = v_cache.view_as(pk)
        else:
            phys_shape = (u_cnt, 4, 1, 256)
            phys_strides = (4 * tok_stride, tok_stride, 256, 1)
            pk = k_cache.as_strided(phys_shape, phys_strides)
            pv = v_cache.as_strided(phys_shape, phys_strides)

        # Chunk query tokens to <=2048 (256 groups = 3.2 waves on 80-SM V100) so workspaces stay <25 MiB.
        chunk_q = 2048
        g_pages_all, t_masks_all, g_slens_all, lse_all = _get_v035_grouped_page4_ws(
            min(n_grp, chunk_q) // 8, query.device
        )
        bt_c = compact_bt.contiguous()
        sl_c = seq_lens.contiguous()
        abi_v = int(fac.grouped_sparse_page4_abi_version()) if hasattr(fac, "grouped_sparse_page4_abi_version") else 1
        q_pad = torch.zeros((min(n_grp, chunk_q), 6, 256), dtype=query.dtype, device=query.device) if h_orig != 6 else None
        out_pad = torch.empty((min(n_grp, chunk_q), 6, 256), dtype=output.dtype, device=output.device) if h_orig != 6 else None
        scale = float(layer.scaling)

        for q_st in range(0, n_grp, chunk_q):
            q_ed = min(q_st + chunk_q, n_grp)
            c_len = q_ed - q_st
            c_grp = c_len // 8
            g_pages, t_masks, g_slens, lse = g_pages_all[:c_grp], t_masks_all[:c_grp], g_slens_all[:c_grp], lse_all[:c_len]
            fac.grouped_sparse_page4_plan_fwd(
                tok_indices[q_st:q_ed].contiguous(), bt_c, tok_to_req[q_st:q_ed].contiguous(),
                log_pos[q_st:q_ed].to(torch.int64).contiguous(), sl_c,
                g_pages, t_masks, g_slens, bs, phys_page_stride, u_cnt,
            )
            # W12 pad safety: repoint mask==0 padding entries at column 0
            g_pages.copy_(torch.where(t_masks == 0, g_pages[:, :1], g_pages))
            if h_orig == 6:
                q_in, out_in = query[q_st:q_ed].contiguous(), output[q_st:q_ed]
            else:
                assert q_pad is not None and out_pad is not None
                q_in, out_in = q_pad[:c_len], out_pad[:c_len]
                q_in[:, :h_orig].copy_(query[q_st:q_ed])
            if abi_v >= 2:
                fac.grouped_sparse_page4_fwd(q_in, pk, pv, out_in, g_pages, t_masks, g_slens, lse, scale, "auto", 1.0, 1.0)
            else:
                fac.grouped_sparse_page4_fwd(q_in, pk, pv, out_in, g_pages, t_masks, g_slens, lse, scale)
            if h_orig != 6:
                output[q_st:q_ed].copy_(out_in[:, :h_orig])
        del q_pad, out_pad
        if output_gate is not None:
            _qsa_output_gate_inplace(output[:n_grp], output_gate[:n_grp])
        if not _V035_LOGGED_PAGE4:
            _V035_LOGGED_PAGE4 = True
            log.info(
                "q4sfuse.qsa_nvfp4[v0.35]: SM70 HMMA D=256 Grouped-Page4 sparse prefill active "
                "(n_grp=%d, tail=%d, H=%d->6, U=%d, BS=%d, abi=v%d)",
                n_grp, num_tokens - n_grp, h_orig, u_cnt, bs, abi_v,
            )
        _attend_v035_prefill_tail(
            layer, state, query, tok_indices, orig_bt, tok_to_req, log_pos, seq_lens,
            output, output_gate, n_grp, num_tokens,
        )
        return True
    except Exception as exc:
        log.warning("q4sfuse.qsa_nvfp4[v0.35]: Grouped-Page4 prefill fallback (%s)", exc)
        return False


def _run_v035_hmma_prefill(
    layer: Any,
    state: Q4SNvFp4LayerState,
    query: torch.Tensor,
    tmp_kv: torch.Tensor,
    selected_blocks: torch.Tensor,
    tok_indices: torch.Tensor,
    compact_bt: torch.Tensor,
    orig_bt: torch.Tensor,
    tok_to_req: torch.Tensor,
    log_pos: torch.Tensor,
    seq_lens: torch.Tensor,
    main_metadata: Any,
    output: torch.Tensor,
    output_gate: torch.Tensor,
    dense_prefill: bool,
) -> None:
    """Run SM70 HMMA D=256 prefill over transiently dequantized FP16 `tmp_kv` (`[U, 2, BS, 1, 256]`)."""
    del selected_blocks
    k_cache = tmp_kv[:, 0]  # [U, block_size, 1, 256]
    v_cache = tmp_kv[:, 1]  # [U, block_size, 1, 256]

    if dense_prefill:
        if _try_v035_dense_prefill(
            layer, query, k_cache, v_cache, compact_bt, tok_to_req, seq_lens, main_metadata, output, output_gate
        ):
            return
    else:
        if _try_v035_fn_page4_prefill(
            layer, state, query, k_cache, v_cache, tok_indices, compact_bt, orig_bt,
            tok_to_req, log_pos, seq_lens, main_metadata, output, output_gate,
        ):
            return
        if _try_v035_grouped_page4_prefill(
            layer, state, query, k_cache, v_cache, tok_indices, compact_bt, orig_bt,
            tok_to_req, log_pos, seq_lens, output, output_gate,
        ):
            return

    # Clean Volta fallback: native 0-spill sm_70 NVFP4 + Host-UVA kernel (never Triton >96KB SMEM).
    state.attend(
        query,
        None if dense_prefill else tok_indices,
        orig_bt,
        tok_to_req,
        log_pos,
        seq_lens,
        output,
        gate=output_gate,
        lse=None,
        scale=float(layer.scaling),
        dense_short_context=dense_prefill,
    )


# =============================================================================
# vLLM 0.35+ Installation Helpers
# =============================================================================


def _init_v035_layer_impl(layer: Any, orig_init: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    orig_init(layer, *args, **kwargs)
    if not _is_target_q4s_qsa_layer(layer):
        return
    # Prevent fused qsa_prepare from writing FP16 K/V into our uint8 NVFP4 buffer.
    layer.use_fused_qsa_prepare = False
    layer.host_kv_enabled = False
    layer._qsa_kv_scales_finalized = True
    vcfg = kwargs.get("vllm_config") or (args[0] if args else None)
    if vcfg is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vcfg = get_current_vllm_config_or_none()
        except Exception:
            vcfg = None
    if vcfg is not None:
        sc_cfg = getattr(vcfg, "scheduler_config", None)
        sp_cfg = getattr(vcfg, "speculative_config", None)
        mc_cfg = getattr(vcfg, "model_config", None)
        mm_cfg = getattr(mc_cfg, "multimodal_config", None)
        layer._q4s_max_num_seqs = int(getattr(sc_cfg, "max_num_seqs", 16) or 16)
        layer._q4s_num_spec_tokens = int(getattr(sp_cfg, "num_speculative_tokens", 0) or 0)
        layer._q4s_language_model_only = bool(mm_cfg is None or getattr(mm_cfg, "language_model_only", False))


def _bind_kv_cache_v035_impl(
    layer: Any, kv_cache: torch.Tensor, orig_bind_kv_cache: Any, chunk64_ok: bool
) -> None:
    global _LOGGED_SUMMARY
    if not _is_target_q4s_qsa_layer(layer):
        orig_bind_kv_cache(layer, kv_cache)
        return

    # Release any prior profiling/dummy state cleanly before binding real KV pool.
    old_state = getattr(layer, "_q4s_nvfp4", None)
    if old_state is not None:
        old_state.host_kv16 = None
        Q4S_NVFP4_REGISTRY.pop(old_state.layer_id, None)
        layer._q4s_nvfp4 = None

    nvfp4_ext()
    orig_bind_kv_cache(layer, kv_cache)
    if kv_cache.numel() == 0:
        return

    state = _allocate_layer_state(layer, kv_cache)
    layer._q4s_nvfp4 = state
    Q4S_NVFP4_REGISTRY[state.layer_id] = state

    max_num_seqs = int(getattr(layer, "_q4s_max_num_seqs", 16) or 16)
    num_spec_tokens = int(getattr(layer, "_q4s_num_spec_tokens", 0) or 0)
    max_cap = max(256, max_num_seqs * (1 + num_spec_tokens))
    layer._v035_tok_indices_buf = torch.full(
        (max_cap, state.topk_width), -1, dtype=torch.int32, device=kv_cache.device
    )
    _prealloc_nvfp4_workspaces(kv_cache.device, state, state.num_heads, max_cap, dcp_sharded=False)

    # Log summary once the real KV cache (not profiling dummy pool) binds.
    if (not _LOGGED_SUMMARY or state.num_phys_blocks > 32) and state.num_phys_blocks > 16:
        _LOGGED_SUMMARY = True
        per_layer_mib = state.vram_bytes() / (1024.0 * 1024.0)
        extra_mib = state.extra_vram_bytes() / (1024.0 * 1024.0)
        log.info(
            "q4sfuse.qsa_nvfp4[v0.35]: enabled GPU-resident NVFP4 QSA KV (%dx%d=%d tok, "
            "%.1f MiB/layer [extra=%.1f MiB/layer], prefill_dequant_max_tokens=%d, native H=%d; "
            "host_refine=%s; tap_layers=%s; indexer_chunk64=%s)",
            state.gpu_blocks,
            state.block_size,
            state.gpu_blocks * state.block_size,
            per_layer_mib,
            extra_mib,
            _prefill_dequant_max_tokens(),
            state.num_heads,
            _format_host_refine_summary(state),
            sorted(_tap_layers_set()),
            chunk64_ok,
        )


def _v035_positions_supported(layer: Any, positions: torch.Tensor) -> bool:
    if positions.ndim == 1:
        return True
    if positions.ndim != 2 or positions.shape[0] not in (1, 3):
        return False
    if (
        bool(getattr(layer, "_q4s_language_model_only", False))
        or positions.shape[0] == 1
        or positions.stride(0) == 0
        or not bool(getattr(layer.rotary_emb, "mrope_section", None))
    ):
        return True
    if torch.cuda.is_current_stream_capturing():
        try:
            from vllm.config.compilation import CUDAGraphMode
            from vllm.forward_context import get_forward_context

            return get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        except Exception:
            return False
    return False


def _forward_v035_impl(
    layer: Any, positions: torch.Tensor, hidden_states: torch.Tensor, orig_forward: Any
) -> torch.Tensor:
    state: Q4SNvFp4LayerState | None = getattr(layer, "_q4s_nvfp4", None)
    if (
        state is None
        or hidden_states.dtype != torch.float16
        or layer.head_dim != 256
        or layer.num_kv_heads != 1
        or not _v035_positions_supported(layer, positions)
    ):
        return orig_forward(layer, positions, hidden_states)

    qkv, _ = layer.qkv_proj(hidden_states)
    if layer.fuse_indexer_projection:
        qkv, projected_qk = qkv.split([2 * layer.q_size + 2 * layer.kv_size, layer.index_qk_size], dim=-1)
    else:
        projected_qk, _ = layer.indexer.index_qk_proj(hidden_states)
    num_tokens = hidden_states.shape[0]
    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    # Zero-copy strided gate view; Q/K norm, RoPE, and NVFP4 KV store happen inside `_run_qsa`.
    gate = qkv[:, : 2 * layer.q_size].unflatten(-1, (layer.num_heads, 2, layer.head_dim))[:, :, 1, :]
    attn_output = qkv.new_empty(num_tokens, layer.num_heads, layer.head_dim)
    layer._run_qsa(projected_qk, positions, None, None, None, attn_output, gate, qkv)
    output, _ = layer.o_proj(attn_output.view(num_tokens, -1))
    return output


def _run_qsa_v035_impl(
    layer: Any,
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    qkv: torch.Tensor,
    orig_run_qsa: Any,
) -> None:
    state: Q4SNvFp4LayerState | None = getattr(layer, "_q4s_nvfp4", None)
    if state is None:
        orig_run_qsa(layer, projected_qk, positions, query, key, value, output, output_gate, qkv)
        return

    fc, metadata = _get_step_attn_metadata()
    if metadata is None:
        # Profiling / dummy run: let upstream reserve indexer scratch and zero output.
        orig_run_qsa(layer, projected_qk, positions, query, key, value, output, output_gate, qkv)
        return

    main_metadata = metadata[layer.layer_name]
    if layer.kv_cache.numel() == 0:
        raise RuntimeError("QSA main K/V cache is not bound")

    num_tokens = int(main_metadata.num_actual_tokens)
    if num_tokens == 0:
        output.zero_()
        return

    indexer_metadata = metadata[layer.indexer.raw_key_cache.prefix]
    raw_qkv = qkv if query is None else None
    assert output_gate is not None
    if raw_qkv is None:
        assert key is not None and value is not None
    slot_slice = main_metadata.slot_mapping[:num_tokens]
    if not slot_slice.is_contiguous():
        slot_slice = slot_slice.contiguous()

    is_capturing = torch.cuda.is_current_stream_capturing()
    max_sl = int(getattr(main_metadata, "max_seq_len", 0) or 0)
    max_dense_tokens = int(layer.indexer.token_topk) + int(layer.indexer.compress_ratio) - 1
    dense = (not is_capturing) and (0 < max_sl <= max_dense_tokens)
    dense_prefill = bool(dense and num_tokens > 64 and layer.head_dim == 256)

    pending_host_ev, pos_slice_cached = _maybe_start_async_host_write(
        layer, state, num_tokens, raw_qkv, positions, key, value, slot_slice
    )

    try:
        orig_skip_topk = bool(layer.indexer.skip_topk)
        if dense and not orig_skip_topk:
            layer.indexer.skip_topk = True
        try:
            selected, _ = layer.indexer(projected_qk, positions, layer.topk_indices_buffer[:num_tokens], attn=layer)
        finally:
            layer.indexer.skip_topk = orig_skip_topk
        if selected.shape != (num_tokens, layer.indexer.block_topk):
            raise RuntimeError("QSA indexer returned an invalid selection shape")

        tok_to_req = indexer_metadata.token_to_req[:num_tokens]
        log_pos = indexer_metadata.logical_positions[:num_tokens]
        seq_lens = indexer_metadata.seq_lens

        if dense:
            buf = getattr(layer, "_v035_tok_indices_buf", None)
            tok_indices = selected if (buf is None or buf.shape[0] < num_tokens) else buf[:num_tokens]
        else:
            tok_indices = _expand_block_topk_to_tokens(
                selected, log_pos, int(layer.indexer.compress_ratio),
                out_buf=getattr(layer, "_v035_tok_indices_buf", None),
            )
        state.record_step(
            tok_indices, dense, main_metadata.block_table, seq_lens, tok_to_req, log_pos, num_tokens,
            query_start_loc=getattr(main_metadata, "query_start_loc", None),
        )

        prepared_q = _write_step_kv(
            layer, state, num_tokens, raw_qkv, pos_slice_cached, positions, key, value,
            slot_slice, main_metadata.block_table, seq_lens,
            skip_host_slab=(pending_host_ev is not None),
        )
        assert prepared_q is not None or query is not None
        query_act = prepared_q if prepared_q is not None else query[:num_tokens]  # type: ignore[index]

        if query_act.dtype == torch.float16:
            deq = _maybe_dequant_prefill_blocks(
                fc, state, main_metadata.block_table, seq_lens, max_sl, num_tokens,
                int(getattr(main_metadata, "max_query_len", 0) or 0), is_capturing, query_act.device,
            )
            if deq is not None:
                tmp_kv, compact_bt = deq
                if num_tokens < output.shape[0]:
                    output[num_tokens:].zero_()
                _run_v035_hmma_prefill(
                    layer, state, query_act, tmp_kv, selected, tok_indices, compact_bt,
                    main_metadata.block_table, tok_to_req, log_pos, seq_lens, main_metadata,
                    output[:num_tokens], output_gate[:num_tokens], dense_prefill,
                )
                return

        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()

        state.attend(
            query_act,
            None if dense else tok_indices,
            main_metadata.block_table,
            tok_to_req,
            log_pos,
            seq_lens,
            output[:num_tokens],
            gate=output_gate[:num_tokens],
            lse=None,
            scale=float(layer.scaling),
            dense_short_context=dense,
        )
    finally:
        _finish_pending_host_write(state, output.device)


def _compute_mamba_page_size(vllm_config: Any, mc: Any) -> int:
    try:
        from vllm.model_executor.models import ModelRegistry
        from vllm.v1.kv_cache_interface import MambaSpec

        mcls, _ = ModelRegistry.resolve_model_cls(mc.architecture, model_config=mc)
        if hasattr(mcls, "get_mamba_specs_from_config"):
            return max(int(s.page_size_bytes) for s in mcls.get_mamba_specs_from_config(vllm_config))
        if hasattr(mcls, "get_mamba_state_shape_from_config"):
            return int(
                MambaSpec(
                    shapes=mcls.get_mamba_state_shape_from_config(vllm_config),
                    dtypes=mcls.get_mamba_state_dtype_from_config(vllm_config),
                    block_size=-1,
                ).page_size_bytes
            )
    except Exception:
        pass
    return 0


def _install_v035_align_hybrid_hook() -> None:
    """Align Mamba page_size_padded to NVFP4 QSA page size (2 * block_size * 148 B)."""
    try:
        from vllm.platforms.interface import Platform as _Platform

        if getattr(_Platform._align_hybrid_block_size, "_q4s_nvfp4_wrapped", False):
            return
        _orig_align_hybrid = _Platform._align_hybrid_block_size.__func__  # type: ignore[attr-defined]

        @classmethod  # type: ignore[misc]
        def _nvfp4_align_hybrid_block_size(cls: Any, vllm_config: Any, backend_cls: Any) -> None:
            mc = getattr(vllm_config, "model_config", None)
            cc = getattr(vllm_config, "cache_config", None)
            if mc is None or cc is None or not _is_q4s_config(getattr(mc, "hf_config", None)):
                _orig_align_hybrid(cls, vllm_config, backend_cls)
                return

            # Override head size temporarily so _orig_align_hybrid computes NVFP4 2*148 B/tok
            # without altering mc.dtype (which Mamba state sizing reads).
            from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

            cache_dt_str = getattr(cc, "cache_dtype", "auto")
            kv_dt = mc.dtype if cache_dt_str == "auto" else STR_DTYPE_TO_TORCH_DTYPE.get(cache_dt_str, mc.dtype)
            eff_hs = 148 // max(1, int(kv_dt.itemsize))
            orig_get_hs = mc.get_head_size
            spec_cfg = getattr(vllm_config, "speculative_config", None)
            draft_mc = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
            orig_draft_hs = getattr(draft_mc, "get_head_size", None) if draft_mc is not None else None
            mc.get_head_size = lambda: eff_hs
            if draft_mc is not None and orig_draft_hs is not None:
                draft_mc.get_head_size = lambda: eff_hs
            try:
                _orig_align_hybrid(cls, vllm_config, backend_cls)
            finally:
                mc.get_head_size = orig_get_hs
                if draft_mc is not None and orig_draft_hs is not None:
                    draft_mc.get_head_size = orig_draft_hs

            bs = int(getattr(cc, "block_size", 0) or 0)
            if bs <= 0:
                return
            nvfp4_page = 2 * bs * 148
            cur_padded = getattr(cc, "mamba_page_size_padded", None)
            if cur_padded is not None and int(cur_padded) > nvfp4_page:
                mamba_page = _compute_mamba_page_size(vllm_config, mc)
                if mamba_page > 0 and nvfp4_page >= mamba_page:
                    cc.mamba_page_size_padded = nvfp4_page
                    log.info(
                        "q4sfuse.qsa_nvfp4[v0.35]: aligned mamba_page_size_padded=%d B "
                        "(matching NVFP4 QSA 2x%dx148, down from FP16 %d B; mamba=%d B)",
                        nvfp4_page, bs, int(cur_padded), mamba_page,
                    )
                elif mamba_page > 0:
                    cc.mamba_page_size_padded = None
                    log.info(
                        "q4sfuse.qsa_nvfp4[v0.35]: cleared FP16 mamba_page_size_padded=%d B "
                        "(using unpadded mamba=%d B for packed BLHNC layout)",
                        int(cur_padded), mamba_page,
                    )

        _nvfp4_align_hybrid_block_size.__func__._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]
        _Platform._align_hybrid_block_size = _nvfp4_align_hybrid_block_size  # type: ignore[method-assign]
    except Exception as exc:
        log.debug("q4sfuse.qsa_nvfp4: _align_hybrid_block_size hook skipped (%s)", exc)


def _install_v035_teardown_hook() -> None:
    """Clear profiling-time NVFP4 KV views & registry during profiling teardown."""
    try:
        from vllm.v1.worker.gpu import cudagraph_utils as _cgu

        if not hasattr(_cgu, "_teardown_profiling_state") or getattr(
            _cgu._teardown_profiling_state, "_q4s_nvfp4_wrapped", False
        ):
            return
        _orig_teardown = _cgu._teardown_profiling_state

        def _nvfp4_teardown_profiling_state(runner: Any) -> None:
            layers_iter: list[Any] = []
            sfc = getattr(getattr(runner, "compilation_config", None), "static_forward_context", None)
            if isinstance(sfc, dict):
                layers_iter.extend(sfc.values())
            model = getattr(runner, "model", None)
            if model is not None:
                layers_iter.extend(model.modules())
            for layer in layers_iter:
                st = getattr(layer, "_q4s_nvfp4", None)
                if st is not None:
                    st.host_kv16 = None
                    Q4S_NVFP4_REGISTRY.pop(st.layer_id, None)
                    layer._q4s_nvfp4 = None
                if hasattr(layer, "_v035_tok_indices_buf"):
                    layer._v035_tok_indices_buf = None
            Q4S_NVFP4_REGISTRY.clear()
            _V035_SPARSE_PREFILL_TOK_WS.clear()
            _orig_teardown(runner)

        _nvfp4_teardown_profiling_state._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]
        _cgu._teardown_profiling_state = _nvfp4_teardown_profiling_state  # type: ignore[assignment]
    except Exception as exc:
        log.debug("q4sfuse.qsa_nvfp4: _teardown_profiling_state hook skipped (%s)", exc)


def _install_v035(chunk64_ok: bool) -> None:
    """Install GPU-resident NVFP4 QSA KV + Host-UVA INT8 refinement for vendored vLLM 0.35.0+."""
    try:
        from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention, Qwen4ExpQSAImpl
        from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
    except Exception as exc:
        log.debug("q4sfuse.qsa_nvfp4: vLLM 0.35+ Qwen4ExpQSAAttention unavailable (%s)", exc)
        return

    if getattr(Qwen4ExpQSAAttention.bind_kv_cache, "_q4s_nvfp4_wrapped", False):
        return

    orig_init = Qwen4ExpQSAAttention.__init__
    orig_get_kv_cfg = Qwen4ExpQSAAttention.get_kv_cache_config
    orig_bind_kv_cache = Qwen4ExpQSAAttention.bind_kv_cache
    orig_forward = Qwen4ExpQSAAttention.forward
    orig_run_qsa = Qwen4ExpQSAAttention._run_qsa
    orig_do_kv_update = Qwen4ExpQSAImpl.do_kv_cache_update

    def _nvfp4_init_v035(self: Any, *args: Any, **kwargs: Any) -> None:
        _init_v035_layer_impl(self, orig_init, args, kwargs)

    def _nvfp4_get_kv_cfg_v035(self: Any, vllm_config: Any) -> Any:
        cfg = orig_get_kv_cfg(self, vllm_config)
        if _is_target_q4s_qsa_layer(self) and isinstance(cfg.spec, AttentionSpec):
            from dataclasses import replace

            new_spec = replace(
                cfg.spec, head_size=148, head_size_v=148, dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.NONE, state_content_bytes=None,
            )
            return replace(cfg, spec=new_spec)
        return cfg

    def _nvfp4_do_kv_update_v035(
        self: Any, layer: Any, key: torch.Tensor, value: torch.Tensor,
        kv_cache: torch.Tensor, slot_mapping: torch.Tensor,
    ) -> None:
        state: Q4SNvFp4LayerState | None = getattr(layer, "_q4s_nvfp4", None)
        if state is not None:
            _nvfp4_do_kv_update(state, key, value, slot_mapping)
            return
        orig_do_kv_update(self, layer, key, value, kv_cache, slot_mapping)

    def _nvfp4_bind_kv_cache_v035(self: Any, kv_cache: torch.Tensor) -> None:
        _bind_kv_cache_v035_impl(self, kv_cache, orig_bind_kv_cache, chunk64_ok)

    def _nvfp4_forward_v035(self: Any, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return _forward_v035_impl(self, positions, hidden_states, orig_forward)

    def _nvfp4_run_qsa_v035(
        self: Any, projected_qk: torch.Tensor, positions: torch.Tensor,
        query: torch.Tensor | None, key: torch.Tensor | None, value: torch.Tensor | None,
        output: torch.Tensor, output_gate: torch.Tensor | None, qkv: torch.Tensor,
    ) -> None:
        _run_qsa_v035_impl(
            self, projected_qk, positions, query, key, value, output, output_gate, qkv, orig_run_qsa
        )

    try:
        from . import breakable_cg as _q4s_bcg

        _use_q4s_bcg = _q4s_bcg.breakable_cg_enabled()
    except Exception:
        _use_q4s_bcg = False
    if not _use_q4s_bcg:
        try:
            from vllm.compilation.breakable_cudagraph import eager_break_during_capture

            _nvfp4_run_qsa_v035 = eager_break_during_capture(_nvfp4_run_qsa_v035)
        except Exception:
            pass

    for fn in (
        _nvfp4_init_v035, _nvfp4_get_kv_cfg_v035, _nvfp4_do_kv_update_v035,
        _nvfp4_bind_kv_cache_v035, _nvfp4_forward_v035, _nvfp4_run_qsa_v035,
    ):
        fn._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]

    Qwen4ExpQSAAttention.__init__ = _nvfp4_init_v035  # type: ignore[method-assign]
    Qwen4ExpQSAAttention.get_kv_cache_config = _nvfp4_get_kv_cfg_v035  # type: ignore[method-assign]
    Qwen4ExpQSAImpl.do_kv_cache_update = _nvfp4_do_kv_update_v035  # type: ignore[method-assign]
    Qwen4ExpQSAAttention.bind_kv_cache = _nvfp4_bind_kv_cache_v035  # type: ignore[method-assign]
    Qwen4ExpQSAAttention.forward = _nvfp4_forward_v035  # type: ignore[method-assign]
    Qwen4ExpQSAAttention._run_qsa = _nvfp4_run_qsa_v035  # type: ignore[method-assign]

    _install_v035_align_hybrid_hook()
    _install_v035_teardown_hook()
    if host_refine_planes() > 0:
        _install_copy_blocks_hook()
    log.info(
        "q4sfuse.qsa_nvfp4: installed vLLM 0.35+ GPU-resident NVFP4 QSA KV (device-pool "
        "hs=148 u8 + transient HMMA/Page4 prefill + H4 decode; host_refine=%s; "
        "indexer_chunk64=%s)",
        host_refine_mode(),
        chunk64_ok,
    )


# =============================================================================
# Standalone Verification & Parity Unit Test Suite (lazy forwarders)
# =============================================================================


def _ref_sparse_attention_fp32(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    from ._selftest import _ref_sparse_attention_fp32 as _impl

    return _impl(*args, **kwargs)


def verify_parity_unit_test(*args: Any, **kwargs: Any) -> dict[str, Any]:
    from ._selftest import verify_qsa_nvfp4_parity

    return verify_qsa_nvfp4_parity(*args, **kwargs)
