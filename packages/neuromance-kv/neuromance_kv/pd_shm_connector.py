"""HoneycombPDConnector: Cross-topology chunk-pipelined /dev/shm PD KV+GDN connector.

Connects a lean SM89 Prefill node (`P`: RTX 4090-48G, TP=1, PP=1, neuromance_cu13 / vLLM 0.35+)
to a symmetric 8x V100 Decode pool (`PP2-D`: PP=2 x TP=4, 1Cat-vLLM 1.6.1 + q4sfuse) over
same-host `/dev/shm` with zero edits to site-packages:

  1. **Chunk-Pipelined Async Export on `P` (`kv_producer`)**:
     - As each 2048-token prefill chunk completes on GPU 8, packs completed QSA blocks directly
       from FP16 into V100 `q4sfuse` wire format (`hs=148 u8` NVFP4 + `576 B/tok` group-32
       `int8/int8` Host-UVA refine) via `q4sfuse.sm89_prefill.pack_qsa_block_to_v100` (`0.15 ms`
       total across all 10 QSA layers!), copies replicated QSA indexer `compressed_key_cache`
       and (for full 2048-token blocks) TP=4 pre-sliced GDN+PLE aligned snapshots so `PP2-D`'s
       local prefix cache remains 100% valid at every 2048-token boundary, and DMAs
       asynchronously to `/dev/shm/honeycomb_pd/<pd_id>/blk_<b>.bin` overlapped behind the next
       prefill chunk.
     - On the final prefill step, exports the final block + `state.bin` (all 30 GDN layers'
       final `conv` & `ssm` states pre-sliced into 4 TP shards across all Mamba KV groups,
       layer-1 PLE `conv` state, and open-group QSA indexer `raw_key_cache` tail rows),
       atomically writes `meta.json`.
     - On `request_finished_all_groups` / `request_finished`, atomically writes `tokens.json`
       (`prompt_token_ids`, `first_token_id`) and returns `kv_transfer_params` to the router.

  2. **Zero-Unpack Parallel Load on `PP2-D` (`kv_consumer`, `PP=2 x TP=4`)**:
     - `pd_api_hook.py` reads `tokens.json` and feeds `[T_0 .. T_{L-1}, first_token_id]` (`L+1`
       tokens, zero Vision/re-tokenization!) into `PP2-D`.
     - `PP2-D` scheduler matches `L` external tokens (skipping any prefix blocks already resident
       in local V100 prefix cache), scheduling ONLY 1 decode token (`first_token_id`) so `PP2-D`
       enters FULL decode CUDA graphs + `DFly2-KV` immediately on step 1 with zero V100 prefill!
     - All 8 V100 workers read ONLY their `(pp_rank, tp_rank)` slices from `/dev/shm` in parallel:
       * `PP0` loads layers `0..19` (`5` QSA + `15` GDN + `1` PLE); `PP1` loads layers `20..39`.
       * `TP0, TP1` load QSA `kv_head 0`; `TP2, TP3` load QSA `kv_head 1` (single contiguous
         606 KB GPU H2D + 1.18 MB Host-UVA copy per 2048-token block!).
       * `TP0..3` load their exact `(Q_tp, K_tp, V_tp)` GDN conv slice and `8` SSM v-heads.
       * QSA `raw_key_cache` open-group tail (`0..3` rows) is remapped `pos % cap_P -> pos % cap_D`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import mmap
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

# Fixed Qwen4-35B-A3B block wire geometry (block_size=2048, sub_block_size=64, D=256).
DEFAULT_PD_SHM_DIR = "/dev/shm/honeycomb_pd"
DEFAULT_SUB_BLOCK_SIZE = 64
DEFAULT_COMPRESS_RATIO = 4
NVFP4_BYTES_PER_TOK = 2 * 148  # 296 B/tok (K+V E2M1+E4M3FN+FP32 gscale)
REFINE_INT8_BYTES_PER_TOK = 576  # 288 B K + 288 B V (group-32 int8 + 8xFP32 scales)


def extract_layer_id(name: str) -> int:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else -1


def classify_kv_layer(name: str) -> tuple[str, int]:
    """Classify a vLLM kv_caches key into `(kind, layer_id)`."""
    lid = extract_layer_id(name)
    if lid < 0:
        return "unknown", -1
    if "indexer.compressed_key_cache" in name or name.endswith("compressed_key_cache"):
        return "idx_comp", lid
    if "indexer.raw_key_cache" in name or name.endswith("raw_key_cache"):
        return "idx_raw", lid
    if ".self_attn" in name and "indexer" not in name:
        return "qsa_kv", lid
    if name.endswith(".linear_attn") or ".linear_attn." in name:
        return "gdn", lid
    if name.endswith(".ple") or ".ple." in name:
        return "ple", lid
    return "unknown", lid


def slice_gdn_conv_tp1_to_tp4(conv_tp1: torch.Tensor, tp_size: int = 4) -> torch.Tensor:
    """Split TP=1 GDN conv state `[conv_len, Q+K+V]` (SD layout) into `[tp_size, conv_len, local_dim]`."""
    assert conv_tp1.ndim == 2, f"Expected 2D [conv_len, conv_dim], got {tuple(conv_tp1.shape)}"
    total_dim = int(conv_tp1.shape[1])
    assert total_dim % (4 * tp_size) == 0, f"conv_dim={total_dim} incompatible with tp={tp_size}"
    q_dim = total_dim // 4
    k_dim = total_dim // 4
    v_dim = total_dim // 2
    q_s = q_dim // tp_size
    k_s = k_dim // tp_size
    v_s = v_dim // tp_size
    parts = []
    for r in range(tp_size):
        q_part = conv_tp1[:, r * q_s : (r + 1) * q_s]
        k_part = conv_tp1[:, q_dim + r * k_s : q_dim + (r + 1) * k_s]
        v_part = conv_tp1[:, q_dim + k_dim + r * v_s : q_dim + k_dim + (r + 1) * v_s]
        parts.append(torch.cat((q_part, k_part, v_part), dim=-1))
    return torch.stack(parts, dim=0).contiguous()


def extract_qsa_kv_block_fp16(
    kv_tensor: torch.Tensor, block_id: int, block_size: int, num_kv_heads: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract contiguous `(k_fp16, v_fp16)` each `[block_size, num_kv_heads, 256]` from `P`'s KV cache."""
    if kv_tensor.ndim == 4:
        blk = kv_tensor[block_id]
        if int(blk.shape[0]) == num_kv_heads and int(blk.shape[1]) == block_size:
            blk = blk.transpose(0, 1)  # -> [block_size, H_kv, 2*D]
        assert int(blk.shape[0]) == block_size and int(blk.shape[1]) == num_kv_heads
        d = int(blk.shape[2]) // 2
        k, v = blk.split(d, dim=-1)
        return k.contiguous(), v.contiguous()
    if kv_tensor.ndim == 5:
        if int(kv_tensor.shape[1]) == 2 and int(kv_tensor.shape[2]) == block_size:
            return kv_tensor[block_id, 0].contiguous(), kv_tensor[block_id, 1].contiguous()
        if int(kv_tensor.shape[0]) == 2 and int(kv_tensor.shape[2]) == block_size:
            return kv_tensor[0, block_id].contiguous(), kv_tensor[1, block_id].contiguous()
    raise ValueError(
        f"Unsupported P QSA KV tensor shape {tuple(kv_tensor.shape)} "
        f"(expected block_size={block_size}, num_kv_heads={num_kv_heads})"
    )


def _atomic_write_bytes(path: Path, data: bytes | memoryview) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    _atomic_write_bytes(path, json.dumps(obj, separators=(",", ":")).encode("utf-8"))


def get_pd_shm_dir(override: str | None = None) -> Path:
    return Path(
        str(override or os.environ.get("HONEYCOMB_PD_SHM_DIR") or DEFAULT_PD_SHM_DIR)
    )


def read_pd_tokens(
    pd_id: str,
    shm_dir: str | Path | None = None,
    wait_ms: int = 100,
) -> dict[str, Any] | None:
    """Read `tokens.json` for `pd_id` with brief wait for atomic rename completion."""
    base = Path(shm_dir) if shm_dir is not None else get_pd_shm_dir()
    tok_path = base / pd_id / "tokens.json"
    if not tok_path.is_file():
        for _ in range(max(1, wait_ms)):
            if tok_path.is_file():
                break
            time.sleep(0.001)
    if not tok_path.is_file():
        return None
    return json.loads(tok_path.read_text(encoding="utf-8"))


def cleanup_pd_slot(pd_id: str, shm_dir: str | Path | None = None) -> None:
    if not pd_id:
        return
    base = Path(shm_dir) if shm_dir is not None else get_pd_shm_dir()
    sdir = base / pd_id
    if sdir.is_dir():
        shutil.rmtree(sdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Metadata passed from Scheduler -> Workers each step
# ---------------------------------------------------------------------------


@dataclass
class SaveBlockTask:
    req_id: str
    pd_id: str
    logical_block_idx: int
    phys_by_gid: dict[int, int]  # gid -> physical block ID for logical_block_idx
    include_mamba_snap: bool = False


@dataclass
class SaveFinalStateTask:
    req_id: str
    pd_id: str
    prompt_len: int
    num_blocks: int
    last_phys_by_gid: dict[int, int]  # gid -> final running physical block ID


@dataclass
class LoadRequestTask:
    req_id: str
    pd_id: str
    prompt_len: int
    start_block_idx: int
    num_blocks: int
    phys_blocks_by_gid: dict[int, list[int]]  # gid -> full list of physical block IDs


@dataclass
class HoneycombPDMetadata(KVConnectorMetadata):
    save_blocks: list[SaveBlockTask] = field(default_factory=list)
    save_finals: list[SaveFinalStateTask] = field(default_factory=list)
    load_reqs: list[LoadRequestTask] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Per-request scheduler tracking
# ---------------------------------------------------------------------------


@dataclass
class _ProducerReqState:
    req_id: str
    pd_id: str
    prompt_len: int
    blocks_by_gid: dict[int, list[int]] = field(default_factory=dict)
    saved_blocks: set[int] = field(default_factory=set)
    final_scheduled: bool = False


class HoneycombPDConnector(KVConnectorBase_V1, SupportsHMA):
    """Cross-topology chunk-pipelined /dev/shm PD connector (`TP1/PP1 -> PP2xTP4`)."""

    def __init__(
        self,
        vllm_config: Any,
        role: KVConnectorRole,
        kv_cache_config: Any,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        cfg = self._kv_transfer_config
        extra = getattr(cfg, "kv_connector_extra_config", None) or {}
        self._shm_dir = get_pd_shm_dir(extra.get("pd_shm_dir"))
        self._shm_dir.mkdir(parents=True, exist_ok=True)
        self._block_size = int(vllm_config.cache_config.block_size or 2048)
        self._sub_block_size = int(extra.get("sub_block_size", DEFAULT_SUB_BLOCK_SIZE))
        self._compress_ratio = int(
            getattr(vllm_config.model_config.hf_text_config, "indexer_compress_ratio", DEFAULT_COMPRESS_RATIO)
        )
        self._include_refine = bool(extra.get("include_refine", True))
        self._include_mamba_snaps = bool(extra.get("include_mamba_snapshots", True))
        self._target_tp = int(extra.get("decode_tp_size", 4))
        self._total_kv_heads = int(
            getattr(vllm_config.model_config.hf_text_config, "num_key_value_heads", 2)
        )
        self._slot_ttl_s = float(extra.get("slot_ttl_s", 120.0))

        self._is_producer = bool(getattr(cfg, "is_kv_producer", False))
        self._is_consumer = bool(getattr(cfg, "is_kv_consumer", False))

        # Exact per-layer KV cache group IDs (handles multi-group Mamba in vLLM 0.35 & 1Cat 1.6.1).
        self._layer_to_gid: dict[tuple[str, int], int] = {}
        self._qsa_gids: set[int] = set()
        if kv_cache_config is not None:
            for gid, grp in enumerate(getattr(kv_cache_config, "kv_cache_groups", ())):
                for ln in getattr(grp, "layer_names", ()):
                    kind, lid = classify_kv_layer(str(ln))
                    if kind != "unknown" and lid >= 0:
                        self._layer_to_gid[(kind, lid)] = gid
                        if kind == "qsa_kv":
                            self._qsa_gids.add(gid)

        # Scheduler state
        self._prod_reqs: dict[str, _ProducerReqState] = {}
        self._pending_loads: list[LoadRequestTask] = []
        self._load_meta_cache: dict[str, dict[str, Any]] = {}

        # Worker state
        self._qsa_kv: dict[int, torch.Tensor] = {}
        self._idx_comp: dict[int, torch.Tensor] = {}
        self._idx_raw: dict[int, torch.Tensor] = {}
        self._gdn: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._ple: dict[int, torch.Tensor] = {}
        self._xfer_stream: torch.cuda.Stream | None = None
        self._writer_pool: ThreadPoolExecutor | None = None
        self._inflight_writes: dict[str, list[Future[None]]] = {}
        self._inflight_lock = threading.Lock()
        self._tp_rank: int = 0
        self._tp_size: int = 1
        self._pp_rank: int = 0
        self._pp_size: int = 1
        self._last_gc_t: float = time.monotonic()

        gid_summary: dict[str, list[int]] = {}
        for (k, _), g in self._layer_to_gid.items():
            gid_summary.setdefault(k, [])
            if g not in gid_summary[k]:
                gid_summary[k].append(g)

        logger.info(
            "HoneycombPDConnector init: role=%s producer=%s consumer=%s shm=%s bs=%d sb=%d "
            "gids=%s refine=%s mamba_snaps=%s target_tp=%d",
            role,
            self._is_producer,
            self._is_consumer,
            self._shm_dir,
            self._block_size,
            self._sub_block_size,
            {k: sorted(v) for k, v in gid_summary.items()},
            self._include_refine,
            self._include_mamba_snaps,
            self._target_tp,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def supports_transfer_polling(self) -> bool:
        """All HoneycombPDConnector transfers complete synchronously in wait_for_save / start_load_kv,
        so polling is trivially supported (preserves OffloadingConnector async polling inside MultiConnector).
        """
        return True

    def _slot_dir(self, pd_id: str) -> Path:
        return self._shm_dir / pd_id

    def _maybe_gc_old_slots(self) -> None:
        now = time.monotonic()
        if now - self._last_gc_t < 30.0:
            return
        self._last_gc_t = now
        cutoff = time.time() - self._slot_ttl_s
        try:
            for entry in self._shm_dir.iterdir():
                if entry.is_dir() and entry.name.startswith("pd_"):
                    try:
                        if entry.stat().st_mtime < cutoff:
                            shutil.rmtree(entry, ignore_errors=True)
                    except OSError:
                        pass
        except OSError:
            pass

    @staticmethod
    def _blocks_to_gid_map(blocks: Any) -> dict[int, list[int]]:
        """Extract `{gid: list[int]}` from vLLM's `KVCacheBlocks` across v1.6.1 and v0.35."""
        if hasattr(blocks, "get_block_ids"):
            raw = blocks.get_block_ids()
        elif hasattr(blocks, "blocks"):
            raw = tuple([b.block_id for b in grp] for grp in blocks.blocks)
        else:
            return {}
        if not raw:
            return {}
        if isinstance(raw, (list, tuple)) and isinstance(raw[0], int):
            return {0: list(raw)}
        return {gid: list(b_list) for gid, b_list in enumerate(raw)}

    # ------------------------------------------------------------------
    # Scheduler-side hooks
    # ------------------------------------------------------------------

    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if not self._is_consumer:
            return 0, False
        params = getattr(request, "kv_transfer_params", None)
        if not params or not params.get("do_remote_prefill"):
            return 0, False
        pd_id = str(params.get("pd_id") or "")
        if not pd_id:
            return 0, False

        meta_path = self._slot_dir(pd_id) / "meta.json"
        if not meta_path.is_file():
            for _ in range(100):
                if meta_path.is_file():
                    break
                time.sleep(0.001)
            if not meta_path.is_file():
                logger.warning("HoneycombPDConnector: missing meta.json for pd_id=%s", pd_id)
                return 0, False

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prompt_len = int(meta["prompt_len"])
        req_prompt_len = int(getattr(request, "num_prompt_tokens", prompt_len + 1))
        # Must leave at least 1 token for D to compute (the first generated token T[L]!).
        max_match = min(prompt_len, req_prompt_len - 1)
        if max_match <= num_computed_tokens:
            return 0, False
        self._load_meta_cache[request.request_id] = meta
        return max_match - num_computed_tokens, False

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
    ) -> None:
        req_id = request.request_id
        params = getattr(request, "kv_transfer_params", None) or {}
        gid_map = self._blocks_to_gid_map(blocks)

        if self._is_producer and params.get("do_remote_decode"):
            pd_id = str(params.get("pd_id") or f"pd_{uuid.uuid4().hex[:16]}")
            st = self._prod_reqs.get(req_id)
            if st is None:
                st = _ProducerReqState(
                    req_id=req_id,
                    pd_id=pd_id,
                    prompt_len=int(getattr(request, "num_prompt_tokens", 0)),
                    blocks_by_gid=gid_map,
                )
                self._prod_reqs[req_id] = st
            else:
                for gid, blks in gid_map.items():
                    st.blocks_by_gid[gid] = list(blks)
            return

        if self._is_consumer and num_external_tokens > 0 and params.get("do_remote_prefill"):
            pd_id = str(params.get("pd_id") or "")
            meta = self._load_meta_cache.pop(req_id, None)
            if meta is None:
                meta_path = self._slot_dir(pd_id) / "meta.json"
                if meta_path.is_file():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta is None:
                return
            prompt_len = int(meta["prompt_len"])
            num_blocks = int(meta["num_blocks"])
            num_local_computed = int(getattr(request, "num_computed_tokens", 0))
            start_blk = num_local_computed // self._block_size
            self._pending_loads.append(
                LoadRequestTask(
                    req_id=req_id,
                    pd_id=pd_id,
                    prompt_len=prompt_len,
                    start_block_idx=start_blk,
                    num_blocks=num_blocks,
                    phys_blocks_by_gid={g: list(blks) for g, blks in gid_map.items()},
                )
            )

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        meta = HoneycombPDMetadata()
        self._maybe_gc_old_slots()

        # Consumer side: hand off pending load jobs to all PP2-D workers for this step.
        if self._is_consumer and self._pending_loads:
            meta.load_reqs = self._pending_loads
            self._pending_loads = []

        # Producer side: chunk-pipelined block export + final GDN/PLE/raw-tail state export.
        if self._is_producer and self._prod_reqs:
            num_sched_map: dict[str, int] = getattr(
                scheduler_output, "num_scheduled_tokens", None
            ) or {}

            computed_before: dict[str, int] = {}
            for nr in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
                rid = nr.req_id
                computed_before[rid] = int(getattr(nr, "num_computed_tokens", 0))
                st = self._prod_reqs.get(rid)
                if st is not None:
                    b_ids = getattr(nr, "block_ids", None)
                    if b_ids:
                        if isinstance(b_ids[0], int):
                            st.blocks_by_gid[0] = list(b_ids)
                        else:
                            for gid, blks in enumerate(b_ids):
                                st.blocks_by_gid[gid] = list(blks)

            cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
            if cached is not None:
                c_rids = getattr(cached, "req_ids", ()) or ()
                c_comp = getattr(cached, "num_computed_tokens", ()) or ()
                c_new_blks = getattr(cached, "new_block_ids", ()) or ()
                for i, rid in enumerate(c_rids):
                    if i < len(c_comp):
                        computed_before[rid] = int(c_comp[i])
                    st = self._prod_reqs.get(rid)
                    if st is not None and i < len(c_new_blks) and c_new_blks[i] is not None:
                        nb = c_new_blks[i]
                        if nb and isinstance(nb[0], int):
                            st.blocks_by_gid.setdefault(0, []).extend(nb)
                        else:
                            for gid, blks in enumerate(nb):
                                if blks:
                                    st.blocks_by_gid.setdefault(gid, []).extend(blks)

            bs = self._block_size
            qsa_gid0 = next(iter(self._qsa_gids), 0)
            for rid, n_sched in num_sched_map.items():
                st = self._prod_reqs.get(rid)
                if st is None or st.final_scheduled or n_sched <= 0:
                    continue
                prev_comp = computed_before.get(rid, 0)
                new_comp = prev_comp + int(n_sched)
                qsa_blks = st.blocks_by_gid.get(qsa_gid0, [])

                # Schedule every newly completed full block (chunk-pipelined!).
                full_blocks = min(new_comp, st.prompt_len) // bs
                for b_idx in range(full_blocks):
                    if b_idx not in st.saved_blocks and b_idx < len(qsa_blks):
                        st.saved_blocks.add(b_idx)
                        phys_by_gid = {
                            g: int(blks[b_idx])
                            for g, blks in st.blocks_by_gid.items()
                            if b_idx < len(blks)
                        }
                        meta.save_blocks.append(
                            SaveBlockTask(
                                req_id=rid,
                                pd_id=st.pd_id,
                                logical_block_idx=b_idx,
                                phys_by_gid=phys_by_gid,
                                include_mamba_snap=self._include_mamba_snaps,
                            )
                        )

                # On final prefill chunk: export trailing partial block (if any) + final state.
                if new_comp >= st.prompt_len:
                    total_blks = (st.prompt_len + bs - 1) // bs
                    for b_idx in range(total_blks):
                        if b_idx not in st.saved_blocks and b_idx < len(qsa_blks):
                            st.saved_blocks.add(b_idx)
                            phys_by_gid = {
                                g: int(blks[b_idx])
                                for g, blks in st.blocks_by_gid.items()
                                if b_idx < len(blks)
                            }
                            meta.save_blocks.append(
                                SaveBlockTask(
                                    req_id=rid,
                                    pd_id=st.pd_id,
                                    logical_block_idx=b_idx,
                                    phys_by_gid=phys_by_gid,
                                    include_mamba_snap=False,
                                )
                            )
                    last_phys = {
                        g: int(blks[-1])
                        for g, blks in st.blocks_by_gid.items()
                        if blks
                    }
                    meta.save_finals.append(
                        SaveFinalStateTask(
                            req_id=rid,
                            pd_id=st.pd_id,
                            prompt_len=st.prompt_len,
                            num_blocks=total_blks,
                            last_phys_by_gid=last_phys,
                        )
                    )
                    st.final_scheduled = True

        return meta

    def request_finished_all_groups(
        self,
        request: Any,
        block_ids: Any,
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished(request, block_ids)

    def request_finished(
        self,
        request: Any,
        block_ids: Any,
    ) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        st = self._prod_reqs.pop(req_id, None)
        if st is not None:
            raw_ptids = getattr(request, "prompt_token_ids", None)
            if raw_ptids is None:
                all_tids = getattr(request, "all_token_ids", None)
                raw_ptids = list(all_tids[: st.prompt_len]) if all_tids is not None else []
            else:
                raw_ptids = [int(t) for t in raw_ptids]

            out_tids = getattr(request, "output_token_ids", None)
            first_tok: int | None = None
            if out_tids:
                first_tok = int(out_tids[0])
            else:
                all_tids = getattr(request, "all_token_ids", None)
                if all_tids is not None and len(all_tids) > st.prompt_len:
                    first_tok = int(all_tids[st.prompt_len])

            sdir = self._slot_dir(st.pd_id)
            sdir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(
                sdir / "tokens.json",
                {
                    "pd_id": st.pd_id,
                    "prompt_len": st.prompt_len,
                    "prompt_token_ids": raw_ptids,
                    "first_token_id": first_tok,
                },
            )
            return False, {
                "pd_id": st.pd_id,
                "num_prefilled_tokens": st.prompt_len,
                "first_token_id": first_tok,
                "block_size": self._block_size,
                "has_refine": self._include_refine,
            }
        return False, None

    # ------------------------------------------------------------------
    # Worker-side hooks
    # ------------------------------------------------------------------

    def register_kv_caches(self, kv_caches: Any) -> None:
        from vllm.distributed import (
            get_pp_group,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        self._tp_rank = int(get_tensor_model_parallel_rank())
        self._tp_size = int(get_tensor_model_parallel_world_size())
        pp = get_pp_group()
        self._pp_rank = int(pp.rank_in_group)
        self._pp_size = int(pp.world_size)

        self._qsa_kv.clear()
        self._idx_comp.clear()
        self._idx_raw.clear()
        self._gdn.clear()
        self._ple.clear()

        # In vLLM 0.35, `kv_caches` holds raw flat byte views for Mamba/PLE layers, while
        # `static_forward_context[name].kv_cache` holds the exact split `(conv_state, ssm_state)`
        # tuples bound by `bind_kv_cache()`. Prefer bound layer views when available!
        sfc: dict[str, Any] = {}
        try:
            sfc = dict(self._vllm_config.compilation_config.static_forward_context or {})
        except Exception:
            sfc = {}

        def _bound_cache(name: str, fallback: Any) -> Any:
            layer_obj = sfc.get(name)
            if layer_obj is not None:
                kc = getattr(layer_obj, "kv_cache", None)
                if kc is not None:
                    # 1Cat-vLLM wraps single-dp caches in a 1-element list [tensor_or_tuple].
                    if isinstance(kc, list) and len(kc) == 1:
                        kc = kc[0]
                    if isinstance(kc, tuple) and kc and isinstance(kc[0], torch.Tensor) and kc[0].numel() > 0:
                        return kc
                    if isinstance(kc, torch.Tensor) and kc.numel() > 0:
                        return kc
            return fallback

        items = kv_caches.items() if hasattr(kv_caches, "items") else list(kv_caches)
        for name, tensor in items:
            sname = str(name)
            kind, lid = classify_kv_layer(sname)
            if kind == "qsa_kv":
                # Keep kv_caches view (has exact [B, H, N, 2D] on P and [B, 2, sb, 1, 148] on D).
                self._qsa_kv[lid] = tensor
            elif kind == "idx_comp":
                self._idx_comp[lid] = tensor
            elif kind == "idx_raw":
                self._idx_raw[lid] = tensor
            elif kind == "gdn":
                bound = _bound_cache(sname, tensor)
                if isinstance(bound, (tuple, list)) and len(bound) >= 2:
                    self._gdn[lid] = (bound[0], bound[1])
            elif kind == "ple":
                bound = _bound_cache(sname, tensor)
                if isinstance(bound, (tuple, list)) and bound:
                    self._ple[lid] = bound[0]
                elif isinstance(bound, torch.Tensor):
                    self._ple[lid] = bound

        if torch.cuda.is_available():
            self._xfer_stream = torch.cuda.Stream()
        if self._is_producer and self._writer_pool is None:
            self._writer_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pd-shm-wr")

        sample_shapes = {}
        if self._qsa_kv:
            l0 = sorted(self._qsa_kv)[0]
            sample_shapes["qsa"] = (tuple(self._qsa_kv[l0].shape), str(self._qsa_kv[l0].dtype))
        if self._gdn:
            l0 = sorted(self._gdn)[0]
            sample_shapes["gdn"] = (
                tuple(self._gdn[l0][0].shape),
                str(self._gdn[l0][0].dtype),
                tuple(self._gdn[l0][1].shape),
                str(self._gdn[l0][1].dtype),
            )
        if self._ple:
            l0 = sorted(self._ple)[0]
            sample_shapes["ple"] = (tuple(self._ple[l0].shape), str(self._ple[l0].dtype))
        if self._idx_comp:
            l0 = sorted(self._idx_comp)[0]
            sample_shapes["idx_comp"] = (tuple(self._idx_comp[l0].shape), str(self._idx_comp[l0].dtype))
        if self._idx_raw:
            l0 = sorted(self._idx_raw)[0]
            sample_shapes["idx_raw"] = (tuple(self._idx_raw[l0].shape), str(self._idx_raw[l0].dtype))

        logger.info(
            "HoneycombPDConnector worker[pp=%d/%d tp=%d/%d] registered: "
            "qsa=%d idx_comp=%d idx_raw=%d gdn=%d ple=%d shapes=%s",
            self._pp_rank,
            self._pp_size,
            self._tp_rank,
            self._tp_size,
            len(self._qsa_kv),
            len(self._idx_comp),
            len(self._idx_raw),
            len(self._gdn),
            len(self._ple),
            sample_shapes,
        )

    def _phys_for(self, kind: str, lid: int, phys_by_gid: dict[int, int]) -> int:
        gid = self._layer_to_gid.get((kind, lid), -1)
        return int(phys_by_gid.get(gid, -1))

    def _save_qsa_block_async(self, task: SaveBlockTask) -> None:
        from q4sfuse import sm89_prefill

        sdir = self._slot_dir(task.pd_id)
        sdir.mkdir(parents=True, exist_ok=True)

        qsa_layers = sorted(self._qsa_kv.keys())
        gdn_layers = sorted(self._gdn.keys())
        ple_layers = sorted(self._ple.keys())
        bs = self._block_size
        sb = self._sub_block_size
        h_kv = self._total_kv_heads

        compute_stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        stream = self._xfer_stream or compute_stream
        if stream is not None and compute_stream is not None:
            stream.wait_stream(compute_stream)

        cpu_chunks: list[torch.Tensor] = []
        with torch.cuda.stream(stream):
            for lid in qsa_layers:
                qsa_pb = self._phys_for("qsa_kv", lid, task.phys_by_gid)
                k_fp16, v_fp16 = extract_qsa_kv_block_fp16(
                    self._qsa_kv[lid], qsa_pb, bs, h_kv
                )
                kv_u8, host_i8 = sm89_prefill.pack_qsa_block_to_v100(
                    k_fp16, v_fp16, sub_block_size=sb, include_host_int8=self._include_refine
                )
                cpu_kv = torch.empty_like(kv_u8, device="cpu", pin_memory=True)
                cpu_kv.copy_(kv_u8, non_blocking=True)
                cpu_chunks.append(cpu_kv)
                if self._include_refine and host_i8 is not None:
                    cpu_ref = torch.empty_like(host_i8, device="cpu", pin_memory=True)
                    cpu_ref.copy_(host_i8, non_blocking=True)
                    cpu_chunks.append(cpu_ref)
                if lid in self._idx_comp:
                    ic_pb = self._phys_for("idx_comp", lid, task.phys_by_gid)
                    if ic_pb < 0:
                        ic_pb = qsa_pb
                    ic_blk = self._idx_comp[lid][ic_pb].contiguous()
                    cpu_ic = torch.empty_like(ic_blk, device="cpu", pin_memory=True)
                    cpu_ic.copy_(ic_blk, non_blocking=True)
                    cpu_chunks.append(cpu_ic)

            # Full-block aligned Mamba+PLE snapshot appended to blk_<b>.bin for D prefix cache!
            if task.include_mamba_snap and gdn_layers:
                gdn_ok = all(self._phys_for("gdn", lid, task.phys_by_gid) >= 0 for lid in gdn_layers)
                if gdn_ok:
                    for lid in gdn_layers:
                        mpb = self._phys_for("gdn", lid, task.phys_by_gid)
                        c_t, _ = self._gdn[lid]
                        c_sh = slice_gdn_conv_tp1_to_tp4(c_t[mpb], self._target_tp)
                        c_pin = torch.empty_like(c_sh, device="cpu", pin_memory=True)
                        c_pin.copy_(c_sh, non_blocking=True)
                        cpu_chunks.append(c_pin)
                    for lid in gdn_layers:
                        mpb = self._phys_for("gdn", lid, task.phys_by_gid)
                        _, s_t = self._gdn[lid]
                        s_blk = s_t[mpb].contiguous()
                        s_pin = torch.empty_like(s_blk, device="cpu", pin_memory=True)
                        s_pin.copy_(s_blk, non_blocking=True)
                        cpu_chunks.append(s_pin)
                    for lid in ple_layers:
                        ppb = self._phys_for("ple", lid, task.phys_by_gid)
                        if ppb >= 0:
                            p_blk = self._ple[lid][ppb].contiguous()
                            p_pin = torch.empty_like(p_blk, device="cpu", pin_memory=True)
                            p_pin.copy_(p_blk, non_blocking=True)
                            cpu_chunks.append(p_pin)

        ev = torch.cuda.Event()
        ev.record(stream)
        out_path = sdir / f"blk_{task.logical_block_idx:04d}.bin"

        def _finish_block_write(
            _ev: torch.cuda.Event = ev,
            _chunks: list[torch.Tensor] = cpu_chunks,
            _path: Path = out_path,
        ) -> None:
            _ev.synchronize()
            tmp = _path.with_suffix(".bin.tmp")
            with open(tmp, "wb") as f:
                for t in _chunks:
                    f.write(t.view(torch.uint8).numpy().tobytes())
            os.replace(tmp, _path)

        assert self._writer_pool is not None
        fut = self._writer_pool.submit(_finish_block_write)
        with self._inflight_lock:
            self._inflight_writes.setdefault(task.pd_id, []).append(fut)

    def _save_final_state_sync(self, task: SaveFinalStateTask) -> None:
        sdir = self._slot_dir(task.pd_id)
        sdir.mkdir(parents=True, exist_ok=True)

        gdn_layers = sorted(self._gdn.keys())
        qsa_layers = sorted(self._qsa_kv.keys())
        ple_layers = sorted(self._ple.keys())

        stream = self._xfer_stream or torch.cuda.current_stream()
        stream.wait_stream(torch.cuda.current_stream())

        gdn_conv_cpu: list[torch.Tensor] = []
        gdn_ssm_cpu: list[torch.Tensor] = []
        ple_cpu: list[torch.Tensor] = []
        raw_cpu: list[torch.Tensor] = []
        raw_width = 0
        raw_rem = task.prompt_len % self._compress_ratio
        raw_start_pos = task.prompt_len - raw_rem

        with torch.cuda.stream(stream):
            for lid in gdn_layers:
                mpb = self._phys_for("gdn", lid, task.last_phys_by_gid)
                c_t, s_t = self._gdn[lid]
                c_sharded = slice_gdn_conv_tp1_to_tp4(c_t[mpb], self._target_tp)
                c_pin = torch.empty_like(c_sharded, device="cpu", pin_memory=True)
                c_pin.copy_(c_sharded, non_blocking=True)
                gdn_conv_cpu.append(c_pin)

                s_blk = s_t[mpb].contiguous()
                s_pin = torch.empty_like(s_blk, device="cpu", pin_memory=True)
                s_pin.copy_(s_blk, non_blocking=True)
                gdn_ssm_cpu.append(s_pin)

            for lid in ple_layers:
                ppb = self._phys_for("ple", lid, task.last_phys_by_gid)
                p_blk = self._ple[lid][ppb].contiguous()
                p_pin = torch.empty_like(p_blk, device="cpu", pin_memory=True)
                p_pin.copy_(p_blk, non_blocking=True)
                ple_cpu.append(p_pin)

            if raw_rem > 0:
                for lid in qsa_layers:
                    if lid not in self._idx_raw:
                        continue
                    rpb = self._phys_for("idx_raw", lid, task.last_phys_by_gid)
                    if rpb < 0:
                        continue
                    r_t = self._idx_raw[lid][rpb]
                    if r_t.ndim == 3:
                        r_2d = r_t.squeeze(1) if int(r_t.shape[1]) == 1 else r_t.squeeze(0)
                    else:
                        r_2d = r_t
                    cap_p = int(r_2d.shape[0])
                    raw_width = int(r_2d.shape[1])
                    idx_rows = [(raw_start_pos + k) % cap_p for k in range(raw_rem)]
                    sel = r_2d[idx_rows].contiguous()
                    r_pin = torch.empty_like(sel, device="cpu", pin_memory=True)
                    r_pin.copy_(sel, non_blocking=True)
                    raw_cpu.append(r_pin)

        stream.synchronize()

        state_path = sdir / "state.bin"
        tmp_state = state_path.with_suffix(".bin.tmp")
        conv_bytes_per_layer = int(gdn_conv_cpu[0].nbytes) if gdn_conv_cpu else 0
        ssm_bytes_per_layer = int(gdn_ssm_cpu[0].nbytes) if gdn_ssm_cpu else 0
        ple_bytes = int(ple_cpu[0].nbytes) if ple_cpu else 0
        raw_bytes_per_layer = int(raw_cpu[0].nbytes) if raw_cpu else 0
        idx_comp_bytes = (
            int(self._idx_comp[qsa_layers[0]][0].nbytes)
            if (qsa_layers and qsa_layers[0] in self._idx_comp)
            else 0
        )

        with open(tmp_state, "wb") as f:
            for t in gdn_conv_cpu:
                f.write(t.view(torch.uint8).numpy().tobytes())
            for t in gdn_ssm_cpu:
                f.write(t.view(torch.uint8).numpy().tobytes())
            for t in ple_cpu:
                f.write(t.view(torch.uint8).numpy().tobytes())
            for t in raw_cpu:
                f.write(t.view(torch.uint8).numpy().tobytes())
        os.replace(tmp_state, state_path)

        # Wait for all chunk-pipelined block writes of this pd_id BEFORE publishing meta.json!
        with self._inflight_lock:
            futs = self._inflight_writes.pop(task.pd_id, [])
        for fut in futs:
            fut.result()

        meta_obj = {
            "version": 3,
            "pd_id": task.pd_id,
            "prompt_len": task.prompt_len,
            "num_blocks": task.num_blocks,
            "block_size": self._block_size,
            "sub_block_size": self._sub_block_size,
            "compress_ratio": self._compress_ratio,
            "total_kv_heads": self._total_kv_heads,
            "target_tp": self._target_tp,
            "include_refine": self._include_refine,
            "include_mamba_snapshots": self._include_mamba_snaps,
            "qsa_layers": qsa_layers,
            "gdn_layers": gdn_layers,
            "ple_layers": ple_layers,
            "idx_comp_bytes_per_block": idx_comp_bytes,
            "gdn_conv_bytes_per_layer": conv_bytes_per_layer,
            "gdn_ssm_bytes_per_layer": ssm_bytes_per_layer,
            "ple_bytes": ple_bytes,
            "raw_rem": raw_rem,
            "raw_width": raw_width,
            "raw_bytes_per_layer": raw_bytes_per_layer,
        }
        _atomic_write_json(sdir / "meta.json", meta_obj)

    def wait_for_save(self) -> None:
        if not self._is_producer:
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, HoneycombPDMetadata):
            return
        for blk_task in meta.save_blocks:
            self._save_qsa_block_async(blk_task)
        for fin_task in meta.save_finals:
            self._save_final_state_sync(fin_task)

    def _load_mamba_ple_slice(
        self,
        buf: np.ndarray,
        base_off: int,
        gdn_all: list[int],
        ple_all: list[int],
        conv_bpl: int,
        ssm_bpl: int,
        ple_b: int,
        target_tp: int,
        gdn_targets_fn: Any,
        ple_targets_fn: Any,
    ) -> None:
        conv_per_tp = conv_bpl // target_tp
        ssm_per_tp = ssm_bpl // target_tp
        conv_section_end = base_off + len(gdn_all) * conv_bpl
        ssm_section_end = conv_section_end + len(gdn_all) * ssm_bpl

        if conv_per_tp > 0 and ssm_per_tp > 0:
            for g_i, lid in enumerate(gdn_all):
                if lid not in self._gdn:
                    continue
                targets = gdn_targets_fn(lid)
                if not targets:
                    continue
                c_t, s_t = self._gdn[lid]
                c_off = base_off + g_i * conv_bpl + self._tp_rank * conv_per_tp
                s_off = conv_section_end + g_i * ssm_bpl + self._tp_rank * ssm_per_tp
                c_src = torch.from_numpy(buf[c_off : c_off + conv_per_tp].copy())
                s_src = torch.from_numpy(buf[s_off : s_off + ssm_per_tp].copy())
                if c_t.is_cuda:
                    c_src = c_src.pin_memory()
                if s_t.is_cuda:
                    s_src = s_src.pin_memory()
                for mb in targets:
                    c_dst_flat = c_t[mb].view(torch.uint8).reshape(-1)
                    c_dst_flat[:conv_per_tp].copy_(c_src, non_blocking=c_t.is_cuda)
                    if c_dst_flat.numel() > conv_per_tp:
                        c_dst_flat[conv_per_tp:].zero_()
                    s_t[mb].view(torch.uint8).reshape(-1)[:ssm_per_tp].copy_(
                        s_src, non_blocking=s_t.is_cuda
                    )

        if ple_b > 0:
            for p_i, lid in enumerate(ple_all):
                if lid not in self._ple:
                    continue
                targets = ple_targets_fn(lid)
                if not targets:
                    continue
                p_off = ssm_section_end + p_i * ple_b
                p_t = self._ple[lid]
                p_src = torch.from_numpy(buf[p_off : p_off + ple_b].copy())
                if p_t.is_cuda:
                    p_src = p_src.pin_memory()
                for pb in targets:
                    p_dst_flat = p_t[pb].view(torch.uint8).reshape(-1)
                    p_dst_flat[:ple_b].copy_(p_src, non_blocking=p_t.is_cuda)
                    if p_dst_flat.numel() > ple_b:
                        p_dst_flat[ple_b:].zero_()

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        if not self._is_consumer:
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, HoneycombPDMetadata) or not meta.load_reqs:
            return

        nvfp4_reg: dict[int, Any] = {}
        try:
            from q4sfuse.qsa_nvfp4 import Q4S_NVFP4_REGISTRY

            nvfp4_reg = Q4S_NVFP4_REGISTRY
        except Exception:
            pass

        compute_stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        stream = self._xfer_stream or compute_stream
        if stream is not None and compute_stream is not None:
            stream.wait_stream(compute_stream)

        for job in meta.load_reqs:
            sdir = self._slot_dir(job.pd_id)
            meta_json = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
            qsa_all: list[int] = list(meta_json["qsa_layers"])
            gdn_all: list[int] = list(meta_json["gdn_layers"])
            ple_all: list[int] = list(meta_json["ple_layers"])
            bs = int(meta_json["block_size"])
            sb = int(meta_json["sub_block_size"])
            h_kv = int(meta_json["total_kv_heads"])
            include_ref = bool(meta_json["include_refine"])
            include_snaps = bool(meta_json.get("include_mamba_snapshots", False))
            idx_comp_bytes = int(meta_json["idx_comp_bytes_per_block"])
            conv_bpl = int(meta_json["gdn_conv_bytes_per_layer"])
            ssm_bpl = int(meta_json["gdn_ssm_bytes_per_layer"])
            ple_b = int(meta_json["ple_bytes"])
            raw_rem = int(meta_json["raw_rem"])
            raw_bpl = int(meta_json["raw_bytes_per_layer"])
            target_tp = int(meta_json["target_tp"])

            assert self._tp_size == target_tp, (
                f"HoneycombPDConnector: decode TP={self._tp_size} != target_tp={target_tp}"
            )
            kv_head_idx = self._tp_rank // max(1, self._tp_size // h_kv)
            num_sb = bs // sb
            kv_per_head = num_sb * 2 * sb * 148
            ref_per_head = (bs * REFINE_INT8_BYTES_PER_TOK) if include_ref else 0
            layer_stride_blk = h_kv * kv_per_head + h_kv * ref_per_head + idx_comp_bytes
            qsa_section_bytes = len(qsa_all) * layer_stride_blk

            def _blks_for(kind: str, lid: int) -> list[int]:
                gid = self._layer_to_gid.get((kind, lid), -1)
                return job.phys_blocks_by_gid.get(gid, [])

            local_qsa_indices = [
                (i, lid) for i, lid in enumerate(qsa_all) if lid in self._qsa_kv
            ]
            with (torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()):
                # 1. Load uncached QSA blocks + optional aligned Mamba/PLE block snapshots.
                for b_idx in range(job.start_block_idx, job.num_blocks):
                    blk_path = sdir / f"blk_{b_idx:04d}.bin"
                    with open(blk_path, "rb") as f:
                        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                        buf: np.ndarray | None = None
                        try:
                            buf = np.frombuffer(mm, dtype=np.uint8)
                            for q_i, lid in local_qsa_indices:
                                qsa_blks = _blks_for("qsa_kv", lid)
                                if b_idx >= len(qsa_blks):
                                    continue
                                d_qsa_blk = int(qsa_blks[b_idx])
                                ic_blks = _blks_for("idx_comp", lid)
                                d_ic_blk = int(ic_blks[b_idx]) if b_idx < len(ic_blks) else d_qsa_blk
                                base = q_i * layer_stride_blk

                                # 1a. GPU NVFP4 QSA block (`606,208 B` contiguous H2D!)
                                kv_off = base + kv_head_idx * kv_per_head
                                kv_src = torch.from_numpy(
                                    buf[kv_off : kv_off + kv_per_head].copy()
                                )
                                dst_t = self._qsa_kv[lid]
                                if dst_t.is_cuda:
                                    kv_src = kv_src.pin_memory()
                                dst_sub_bs = int(dst_t.shape[2])
                                assert dst_sub_bs == sb, (
                                    f"HoneycombPDConnector sub_block_size mismatch: "
                                    f"P packed sb={sb} != D dst_t.shape[2]={dst_sub_bs}"
                                )
                                ratio = max(1, bs // dst_sub_bs)
                                dst_slice = dst_t[
                                    d_qsa_blk * ratio : (d_qsa_blk + 1) * ratio
                                ].view(torch.uint8).reshape(-1)
                                dst_slice[:kv_per_head].copy_(kv_src, non_blocking=dst_t.is_cuda)

                                # 1b. Host-UVA int8/int8 refine slab (`host_kv16` is 1D flat u8!)
                                if include_ref and lid in nvfp4_reg:
                                    st_nv = nvfp4_reg[lid]
                                    hk = getattr(st_nv, "host_kv16", None)
                                    if (
                                        hk is not None
                                        and int(getattr(st_nv, "host_slot_bytes", 0))
                                        == REFINE_INT8_BYTES_PER_TOK
                                    ):
                                        ref_off = (
                                            base + h_kv * kv_per_head + kv_head_idx * ref_per_head
                                        )
                                        blk_byte_off = d_qsa_blk * bs * REFINE_INT8_BYTES_PER_TOK
                                        hk_flat = hk.view(torch.uint8).reshape(-1)
                                        hk_src = torch.from_numpy(
                                            buf[ref_off : ref_off + ref_per_head].copy()
                                        )
                                        if hk_flat.is_cuda:
                                            hk_src = hk_src.pin_memory()
                                        hk_flat[blk_byte_off : blk_byte_off + ref_per_head].copy_(
                                            hk_src, non_blocking=hk_flat.is_cuda
                                        )

                                # 1c. Replicated QSA indexer compressed_key_cache (`131,072 B`)
                                if idx_comp_bytes > 0 and lid in self._idx_comp:
                                    ic_off = base + h_kv * kv_per_head + h_kv * ref_per_head
                                    ic_src = torch.from_numpy(
                                        buf[ic_off : ic_off + idx_comp_bytes].copy()
                                    )
                                    ic_dst_t = self._idx_comp[lid]
                                    if ic_dst_t.is_cuda:
                                        ic_src = ic_src.pin_memory()
                                    ic_dst = ic_dst_t[d_ic_blk].view(torch.uint8).reshape(-1)
                                    ic_dst[:idx_comp_bytes].copy_(
                                        ic_src, non_blocking=ic_dst_t.is_cuda
                                    )

                            # 1d. Aligned Mamba/PLE snapshot for full 2048-token block `b_idx`
                            if include_snaps and buf.size > qsa_section_bytes:
                                self._load_mamba_ple_slice(
                                    buf,
                                    qsa_section_bytes,
                                    gdn_all,
                                    ple_all,
                                    conv_bpl,
                                    ssm_bpl,
                                    ple_b,
                                    target_tp,
                                    lambda lid, _b=b_idx: (
                                        [int(_blks_for("gdn", lid)[_b])]
                                        if _b < len(_blks_for("gdn", lid))
                                        else []
                                    ),
                                    lambda lid, _b=b_idx: (
                                        [int(_blks_for("ple", lid)[_b])]
                                        if _b < len(_blks_for("ple", lid))
                                        else []
                                    ),
                                )
                        finally:
                            buf = None
                            mm.close()

                # 2. Load final GDN (conv + ssm), PLE conv, and QSA open-group raw_key_cache tail!
                state_path = sdir / "state.bin"
                ple_section_end = (
                    len(gdn_all) * (conv_bpl + ssm_bpl) + len(ple_all) * ple_b
                )

                def _final_targets(kind: str, lid: int) -> list[int]:
                    blks = _blks_for(kind, lid)
                    if not blks:
                        return []
                    # Under `mamba_cache_mode=align` + speculative decoding, `blks` has trailing
                    # speculative state blocks after the running block! Step 1 on PP2-D has
                    # `seq_len = prompt_len + 1`, so `mamba_get_block_table_tensor` selects
                    # `first_state_slot = ((prompt_len + 1) - 1) // bs = prompt_len // bs`.
                    # When `prompt_len % bs == 0` (e.g. 2048, 4096), `run_idx` is strictly
                    # between `prev_idx = (prompt_len - 1) // bs` and `blks[-1]` (spec block)!
                    idxs: set[int] = {len(blks) - 1}
                    run_idx = job.prompt_len // bs
                    if run_idx < len(blks):
                        idxs.add(run_idx)
                    prev_idx = max(0, (job.prompt_len - 1) // bs)
                    if prev_idx < len(blks):
                        idxs.add(prev_idx)
                    if run_idx >= len(blks):
                        # `mamba_cache_mode=none` with speculative blocks: running block is col 0.
                        idxs.add(0)
                    out: list[int] = []
                    seen: set[int] = set()
                    for idx in sorted(idxs):
                        b = int(blks[idx])
                        if b not in seen:
                            seen.add(b)
                            out.append(b)
                    return out

                with open(state_path, "rb") as f:
                    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                    buf = None
                    try:
                        buf = np.frombuffer(mm, dtype=np.uint8)
                        self._load_mamba_ple_slice(
                            buf,
                            0,
                            gdn_all,
                            ple_all,
                            conv_bpl,
                            ssm_bpl,
                            ple_b,
                            target_tp,
                            lambda lid: _final_targets("gdn", lid),
                            lambda lid: _final_targets("ple", lid),
                        )

                        # 2c. QSA open-group raw_key_cache tail (`pos % cap_P -> pos % cap_D`)
                        if raw_rem > 0 and raw_bpl > 0:
                            raw_start_pos = job.prompt_len - raw_rem
                            src_row_bytes = raw_bpl // raw_rem
                            for q_i, lid in local_qsa_indices:
                                if lid not in self._idx_raw:
                                    continue
                                raw_blks = _blks_for("idx_raw", lid)
                                if not raw_blks:
                                    continue
                                d_raw_blk = int(raw_blks[-1])
                                r_off = ple_section_end + q_i * raw_bpl
                                r_t = self._idx_raw[lid][d_raw_blk]
                                r_2d = (
                                    r_t.squeeze(1)
                                    if (r_t.ndim == 3 and int(r_t.shape[1]) == 1)
                                    else (r_t.squeeze(0) if r_t.ndim == 3 else r_t)
                                )
                                cap_d = int(r_2d.shape[0])
                                dst_row_bytes = int(r_2d[0].nbytes)
                                copy_bytes = min(src_row_bytes, dst_row_bytes)
                                r_src = torch.from_numpy(
                                    buf[r_off : r_off + raw_bpl].copy()
                                )
                                if r_2d.is_cuda:
                                    r_src = r_src.pin_memory()
                                for k in range(raw_rem):
                                    dst_row = (raw_start_pos + k) % cap_d
                                    r_2d[dst_row].view(torch.uint8).reshape(-1)[:copy_bytes].copy_(
                                        r_src[k * src_row_bytes : k * src_row_bytes + copy_bytes],
                                        non_blocking=r_2d.is_cuda,
                                    )
                    finally:
                        buf = None
                        mm.close()

        if compute_stream is not None and stream is not None:
            compute_stream.wait_stream(stream)

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        return

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        # wait_for_save() completes synchronously before request_finished returns False.
        return None, None

    def shutdown(self) -> None:
        if self._writer_pool is not None:
            self._writer_pool.shutdown(wait=True)
            self._writer_pool = None
