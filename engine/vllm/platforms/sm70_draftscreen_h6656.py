# SPDX-License-Identifier: Apache-2.0
"""Volta SM70 1-bit Hadamard Draft Screen + Exact VQ8 Top-K Rerank for H=6656 (Muse-Glimmer DFlash2)."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms.sm70_vq import vq8_dequant_to_fp16
from vllm.platforms.volta import find_csrc_root, is_volta_gpu, load_sm70_ext

logger = init_logger(__name__)

HD = 6656
N_BLK = 13
BLK_DIM = 512
N_WORDS = 208
SEED = 202612
VERSION = 1

_EXT_NAME = "_neuromance_sm70_ds6656_C"
_LOAD_LOCK = threading.Lock()
_EXT: Any = None
_FAILED = False
_CACHE_DIR = os.environ.get("NEUROMANCE_DS_CACHE", "").strip() or os.path.expanduser(
    "~/.cache/neuromance/draftscreen_h6656"
)


def is_draftscreen_h6656_enabled() -> bool:
    # Default off: popcount screen beats HMMA only for R<=2; for DFlash2 R=15..64,
    # Track 1A tuned VQ8 cfg-2 HMMA.884 is 2.3x faster (746us vs 1710us) and exact.
    flag = os.environ.get("NEUROMANCE_MUSE_DRAFTSCREEN", "0").strip().lower()
    if flag not in ("1", "true", "yes", "on"):
        return False
    return is_volta_gpu()


def ensure_ds6656_loaded(*, force_rebuild: bool = False) -> Any | None:
    global _EXT, _FAILED
    if _EXT is not None and not force_rebuild:
        return _EXT
    if (_FAILED and not force_rebuild) or not is_draftscreen_h6656_enabled():
        return None
    with _LOAD_LOCK:
        if _EXT is not None and not force_rebuild:
            return _EXT
        try:
            csrc = find_csrc_root()
            src = csrc / "sm70_muse" / "sm70_draftscreen_h6656.cu"
            if not src.is_file():
                _FAILED = True
                return None
            _EXT = load_sm70_ext(
                name=_EXT_NAME,
                sources=[src],
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_70,code=sm_70",
                    "--use_fast_math",
                ],
                extra_cflags=["-O3"],
                extra_include_paths=[csrc],
                watch_headers=[csrc / "sm70_volta_check.h"],
                is_python_module=True,
                force_rebuild=force_rebuild,
            )
            return _EXT
        except Exception as exc:
            logger.warning_once("Failed to load %s: %s", _EXT_NAME, exc)
            _FAILED = True
            return None


def _hadamard(n: int = BLK_DIM) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def _rotation_signs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED)
    d = (torch.randint(0, 2, (HD,), generator=g) * 2 - 1).float().to(device)
    neg = (d < 0).view(N_WORDS, 32).to(torch.int64)
    shifts = torch.arange(32, device=device, dtype=torch.int64).view(1, 32)
    w = (neg << shifts).sum(dim=1)
    d_bits = torch.where(w >= (1 << 31), w - (1 << 32), w).to(torch.int32).contiguous()
    return d, d_bits


def build_codes_from_vq8(
    vq_q8: torch.Tensor,
    vq_d: torch.Tensor,
    group_size: int = 64,
    cache_key: str | None = None,
) -> dict[str, Any]:
    """Build (or load cached) 1-bit rotated sign codes for a VQ8 [V, 6656] shard."""
    dev = vq_q8.device
    v_orig = int(vq_q8.shape[0])
    v_pad = ((v_orig + 31) // 32) * 32
    d_signs, d_bits = _rotation_signs(dev)

    cfile = os.path.join(_CACHE_DIR, f"{cache_key}.pt") if cache_key else None
    if cfile and os.path.exists(cfile):
        blob = torch.load(cfile, map_location=dev, weights_only=True)
        if blob.get("version") == VERSION and blob.get("v_orig") == v_orig:
            return {
                "codes": blob["codes"],
                "rowf": blob["rowf"],
                "row_popc": blob["row_popc"],
                "d_bits": d_bits,
                "v_orig": v_orig,
            }

    t0 = time.time()
    h_mat = (_hadamard(BLK_DIM) / (BLK_DIM**0.5)).to(dev)
    codes = torch.zeros((v_pad // 32, N_WORDS, 32), dtype=torch.int32, device=dev)
    rowf = torch.zeros((v_pad,), dtype=torch.float32, device=dev)
    row_popc = torch.zeros((v_pad,), dtype=torch.float32, device=dev)
    shifts = torch.arange(32, device=dev, dtype=torch.int64).view(1, 1, 32)

    chunk = 4096
    for b in range(0, v_orig, chunk):
        e = min(v_orig, b + chunk)
        w16 = vq8_dequant_to_fp16(vq_q8[b:e], vq_d[b:e], group_size=group_size)
        n_c = e - b
        r = (
            (w16.float().view(n_c, N_BLK, BLK_DIM) * d_signs.view(1, N_BLK, BLK_DIM))
            @ h_mat.T
        ).reshape(n_c, HD)
        rowf[b:e] = r.pow(2).sum(dim=1) / r.abs().sum(dim=1).clamp_min(1e-30)
        pos = r >= 0.0
        row_popc[b:e] = pos.sum(dim=1).float()
        bits = pos.view(n_c, N_WORDS, 32).to(torch.int64)
        words = (bits << shifts).sum(dim=2)
        words_i32 = torch.where(words >= (1 << 31), words - (1 << 32), words).to(
            torch.int32
        )
        # Pad tail if chunk isn't a multiple of 32 (only last chunk)
        rem = n_c % 32
        if rem:
            pad = torch.zeros((32 - rem, N_WORDS), dtype=torch.int32, device=dev)
            words_i32 = torch.cat([words_i32, pad], dim=0)
        t_start = b // 32
        t_cnt = words_i32.shape[0] // 32
        # Store transposed [t_cnt, N_WORDS, 32] for 100% coalesced warp reads!
        codes[t_start : t_start + t_cnt] = (
            words_i32.view(t_cnt, 32, N_WORDS).permute(0, 2, 1).contiguous()
        )

    if cfile:
        try:
            os.makedirs(os.path.dirname(cfile), exist_ok=True)
            tmp = f"{cfile}.tmp{os.getpid()}"
            torch.save(
                {
                    "version": VERSION,
                    "v_orig": v_orig,
                    "codes": codes.cpu(),
                    "rowf": rowf.cpu(),
                    "row_popc": row_popc.cpu(),
                },
                tmp,
            )
            os.replace(tmp, cfile)
        except OSError:
            pass
    logger.info_once(
        "NEUROMANCE H=6656 draftscreen built for V=%d in %.2fs (42 MB codes).",
        v_orig,
        time.time() - t0,
    )
    return {
        "codes": codes,
        "rowf": rowf,
        "row_popc": row_popc,
        "d_bits": d_bits,
        "v_orig": v_orig,
    }


class MuseDraftScreenH6656:
    """Fast 1-bit Hadamard top-K candidate selector over a TP-sharded VQ8 lm_head."""

    def __init__(
        self,
        lm_head: torch.nn.Module,
        *,
        keep: int = 96,
        grid_x: int = 80,
        nc: int = 4,
        max_rows: int = 64,
    ) -> None:
        self.lm_head = lm_head
        self.keep = int(os.environ.get("NEUROMANCE_DS_KEEP", str(keep)))
        self.grid_x = grid_x
        self.nc = nc
        self.max_rows = max_rows
        self.vq_q8 = lm_head.vq_q8
        self.vq_d = lm_head.vq_d
        self.group_size = int(getattr(lm_head, "_volta_q68_group_size", 64))
        self.shard_start = int(lm_head.shard_indices.org_vocab_start_index)
        self.shard_end = int(lm_head.shard_indices.org_vocab_end_index)
        # Deterministic content key from first/last 64 rows of vq_q8 + shape
        sig = (
            self.vq_q8[:32, :64].detach().cpu().numpy().tobytes()
            + self.vq_q8[-32:, :64].detach().cpu().numpy().tobytes()
            + f"|{tuple(self.vq_q8.shape)}|{self.shard_start}|{self.shard_end}|v{VERSION}".encode()
        )
        ckey = hashlib.sha1(sig).hexdigest()[:16]
        state = build_codes_from_vq8(
            self.vq_q8, self.vq_d, group_size=self.group_size, cache_key=ckey
        )
        self.codes = state["codes"]
        self.rowf = state["rowf"]
        self.row_popc = state["row_popc"]
        self.d_bits = state["d_bits"]
        self.v_orig = state["v_orig"]
        dev = self.vq_q8.device
        # Preallocated CUDA-graph-safe scratch buffers.
        self._q_planes = torch.empty((max_rows, 4, N_WORDS), dtype=torch.int32, device=dev)
        self._q_scale = torch.empty((max_rows,), dtype=torch.float32, device=dev)
        self._q_sum_qi = torch.empty((max_rows,), dtype=torch.float32, device=dev)
        self._cand_ids = torch.empty((max_rows, grid_x, nc), dtype=torch.int32, device=dev)
        self._cand_scores = torch.empty((max_rows, grid_x, nc), dtype=torch.float32, device=dev)
        self._rerank_logits = torch.empty((max_rows, self.keep), dtype=torch.float32, device=dev)

    def local_topk(
        self, hidden_states: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return `(global_token_ids [R, top_k] int64, exact_logits [R, top_k] fp32)` on this rank."""
        ext = ensure_ds6656_loaded()
        if ext is None:
            return None
        r = int(hidden_states.shape[0])
        if r == 0 or r > self.max_rows or hidden_states.dtype != torch.float16:
            return None
        xc = hidden_states.contiguous()
        c_ids = self._cand_ids[:r]
        c_scores = self._cand_scores[:r]
        ext.screen_h6656(
            xc,
            self.codes,
            self.rowf,
            self.row_popc,
            self.d_bits,
            self._q_planes[:r],
            self._q_scale[:r],
            self._q_sum_qi[:r],
            c_ids,
            c_scores,
            self.grid_x,
            self.nc,
        )
        flat_scores = c_scores.view(r, -1)
        flat_ids = c_ids.view(r, -1)
        keep_k = min(self.keep, flat_scores.shape[1])
        _, sel_idx = torch.topk(flat_scores, k=keep_k, dim=-1, sorted=False)
        keep_ids = torch.gather(flat_ids, 1, sel_idx).contiguous()
        out_logits = self._rerank_logits[:r, :keep_k]
        ext.rerank_vq8_h6656(xc, self.vq_q8, self.vq_d, keep_ids, out_logits)
        k_out = min(top_k, keep_k)
        top_vals, top_pos = torch.topk(out_logits, k=k_out, dim=-1)
        local_ids = torch.gather(keep_ids, 1, top_pos).to(torch.int64)
        global_ids = local_ids + self.shard_start
        return global_ids, top_vals
