#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline streaming GPTQ / imatrix VoltaQ68 (VQ6 + VQ8) requantizer and Gold BF16 eval collector.

Streams one transformer layer at a time from BF16 HF safetensors onto a single GPU in exact FP32
(lossless superset of BF16, fast 15.7 TFLOPS SGEMM on Volta V100) so 30B-35B models run cleanly
within ~6 GiB VRAM and < 20 GiB host RAM.

Supports BOTH pilot architectures via official `transformers` decoder layers:
  - `muse_glimmer` (`MuseGlimmerForConditionalGeneration`, 52L dense + output_gate_proj + iRoPE)
  - `qwen4_exp`    (`Qwen4ExpForConditionalGeneration`, 40L hybrid GDN + QSA + PLE + HC + 256E MoE)

Subcommands:
  1. `collect-bf16-eval`:
     Runs exact streaming BF16 (FP32 compute) forward over a fixed sealed eval prompts JSON
     (created by `eval_quant_quality.py build-prompts`) and emits exact top-20 logprobs keyed
     by `"token_id:<id>"` — 100% aligned Gold BF16 reference for `eval_quant_quality.py compare`.

  2. `quantize`:
     Calibrates exact per-layer input Hessians H = X^T X over diverse multi-domain prompts,
     performs sensitivity-guided mixed 6/8 allocation + block-Cholesky GPTQ + Hessian-weighted
     (imatrix) clip search + 1-step WLS `(d, m)` refinement, and exports a ready-to-serve
     `volta_q68` HF safetensors checkpoint (`--preset volta_q68 | volta_q8 | volta_q6_rtn`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


# ---------------------------------------------------------------------------
# Streaming Safetensors I/O (bounded open handles + shard-flushing writer)
# ---------------------------------------------------------------------------


class ShardedSafetensorsReader:
    def __init__(self, model_dir: str | Path, max_open: int = 3) -> None:
        self.model_dir = Path(model_dir)
        self.max_open = max_open
        self._handles: OrderedDict[str, Any] = OrderedDict()
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = dict(idx["weight_map"])
        else:
            single = self.model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No safetensors index or file in {self.model_dir}")
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}

    def _get_handle(self, filename: str):
        if filename in self._handles:
            self._handles.move_to_end(filename)
            return self._handles[filename]
        if len(self._handles) >= self.max_open:
            self._handles.popitem(last=False)
        h = safe_open(str(self.model_dir / filename), framework="pt", device="cpu")
        self._handles[filename] = h
        return h

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> torch.Tensor:
        fn = self.weight_map[key]
        return self._get_handle(fn).get_tensor(key)

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def close(self) -> None:
        self._handles.clear()


class ShardedSafetensorsWriter:
    def __init__(self, out_dir: str | Path, max_shard_bytes: int = int(4.5 * 1024**3)) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self._buf: dict[str, torch.Tensor] = {}
        self._buf_bytes = 0
        self._shard_idx = 0
        self._tmp_shards: list[tuple[Path, list[str]]] = []
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        if self._buf and self._buf_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self.total_bytes += nbytes

    def _flush(self) -> None:
        if not self._buf:
            return
        self._shard_idx += 1
        tmp_path = self.out_dir / f".tmp_shard_{self._shard_idx:05d}.safetensors"
        keys = list(self._buf.keys())
        save_file(self._buf, str(tmp_path), metadata={"format": "pt"})
        self._tmp_shards.append((tmp_path, keys))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self, extra_weight_map: dict[str, str] | None = None) -> dict[str, str]:
        self._flush()
        n_total = len(self._tmp_shards)
        weight_map: dict[str, str] = {}
        for i, (tmp_path, keys) in enumerate(self._tmp_shards, start=1):
            final_name = f"model-{i:05d}-of-{n_total:05d}.safetensors"
            final_path = self.out_dir / final_name
            tmp_path.rename(final_path)
            for k in keys:
                weight_map[k] = final_name
        if extra_weight_map:
            weight_map.update(extra_weight_map)
        index = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": weight_map,
        }
        (self.out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2), encoding="utf-8"
        )
        return weight_map


# ---------------------------------------------------------------------------
# Bit-Exact Packing & Quantization Math (VQ8 & VQ6, RTN / imatrix / GPTQ)
# ---------------------------------------------------------------------------


def pack_u6_to_vq6_torch(u6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack uint8 `[N, K]` (values 0..63, K % 64 == 0) -> `(q4 [N, K/2], q2 [N, K/4])`."""
    u = u6.to(torch.uint8).contiguous()
    lo = u & 0x0F
    q4 = lo[:, 0::2] | (lo[:, 1::2] << 4)
    hi = (u >> 4) & 0x03
    q2 = hi[:, 0::4] | (hi[:, 1::4] << 2) | (hi[:, 2::4] << 4) | (hi[:, 3::4] << 6)
    return q4.contiguous(), q2.contiguous()


@torch.no_grad()
def fit_vq8_group_params(
    w_grp: torch.Tensor,
    h_diag: torch.Tensor | None = None,
    use_clip_search: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit symmetric VQ8 `(q_i8 [N, G], d_f16 [N], w_hat [N, G])` for one group `[N, G]`."""
    n, g = w_grp.shape
    w = w_grp.float()
    max_abs = w.abs().amax(dim=1).clamp_min(1e-7)
    imp = (
        (h_diag.float().clamp_min(1e-12) if h_diag.ndim == 2 else h_diag.float().clamp_min(1e-12).unsqueeze(0))
        if h_diag is not None
        else torch.ones((1, g), dtype=torch.float32, device=w.device)
    )

    if not use_clip_search:
        d_f16 = (max_abs / 127.0).to(torch.float16)
        d_f = d_f16.float().clamp_min(1e-7)
        q = torch.round(w / d_f[:, None]).clamp(-127, 127)
        w_hat = q * d_f[:, None]
        return q.to(torch.int8), d_f16, w_hat

    best_err = torch.full((n,), float("inf"), dtype=torch.float32, device=w.device)
    best_d = (max_abs / 127.0).to(torch.float16)
    best_q = torch.zeros_like(w)

    for shrink in (1.00, 0.99, 0.975, 0.955, 0.93, 0.90):
        d_cand = ((max_abs * shrink) / 127.0).to(torch.float16)
        d_f = d_cand.float().clamp_min(1e-7)
        q_cand = torch.round(w / d_f[:, None]).clamp(-127, 127)
        err = (((w - q_cand * d_f[:, None]) ** 2) * imp).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_d = torch.where(better, d_cand, best_d)
        best_q = torch.where(better[:, None], q_cand, best_q)

    # 1-step Hessian-weighted least-squares scale refinement
    num = (imp * best_q * w).sum(dim=1)
    den = (imp * best_q * best_q).sum(dim=1).clamp_min(1e-12)
    d_wls = (num / den).abs().clamp_min(1e-7).to(torch.float16)
    d_wls_f = d_wls.float().clamp_min(1e-7)
    q_wls = torch.round(w / d_wls_f[:, None]).clamp(-127, 127)
    err_wls = (((w - q_wls * d_wls_f[:, None]) ** 2) * imp).sum(dim=1)
    better = err_wls < best_err
    best_d = torch.where(better, d_wls, best_d)
    best_q = torch.where(better[:, None], q_wls, best_q)

    # Exact zero rows stay zero
    zero_row = w.abs().amax(dim=1) == 0
    if zero_row.any():
        best_d = torch.where(zero_row, torch.zeros_like(best_d), best_d)
        best_q = torch.where(zero_row[:, None], torch.zeros_like(best_q), best_q)

    w_hat = best_q * best_d.float()[:, None]
    return best_q.to(torch.int8), best_d, w_hat


@torch.no_grad()
def fit_vq6_group_params(
    w_grp: torch.Tensor,
    h_diag: torch.Tensor | None = None,
    use_clip_search: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit asymmetric centered VQ6 `(u6 [N, G], d_f16 [N], m_f16 [N], w_hat [N, G])`.

    Exact reconstruction: `w_hat = (u6 - 32) * fp16(d) + fp16(m)`, `u6 in [0, 63]`.
    """
    n, g = w_grp.shape
    w = w_grp.float()
    w_min = w.amin(dim=1)
    w_max = w.amax(dim=1)
    imp = (
        (h_diag.float().clamp_min(1e-12) if h_diag.ndim == 2 else h_diag.float().clamp_min(1e-12).unsqueeze(0))
        if h_diag is not None
        else torch.ones((1, g), dtype=torch.float32, device=w.device)
    )

    def _eval_bounds(lo: torch.Tensor, hi: torch.Tensor):
        span = (hi - lo).clamp_min(1e-7)
        d_f16 = (span / 63.0).to(torch.float16)
        d_f = d_f16.float().clamp_min(1e-7)
        m_f16 = (lo + 32.0 * d_f).to(torch.float16)
        m_f = m_f16.float()
        u6 = torch.round((w - m_f[:, None]) / d_f[:, None] + 32.0).clamp(0, 63)
        w_hat = (u6 - 32.0) * d_f[:, None] + m_f[:, None]
        err = (((w - w_hat) ** 2) * imp).sum(dim=1)
        return u6, d_f16, m_f16, err

    if not use_clip_search:
        u6, d_f16, m_f16, _ = _eval_bounds(w_min, w_max)
        zero_row = (w_max - w_min) == 0
        if zero_row.any():
            d_f16 = torch.where(zero_row, torch.zeros_like(d_f16), d_f16)
            m_f16 = torch.where(zero_row, w_min.to(torch.float16), m_f16)
            u6 = torch.where(zero_row[:, None], torch.full_like(u6, 32.0), u6)
        w_hat = (u6 - 32.0) * d_f16.float()[:, None] + m_f16.float()[:, None]
        return u6.to(torch.uint8), d_f16, m_f16, w_hat

    mid = 0.5 * (w_min + w_max)
    half_span = 0.5 * (w_max - w_min)
    best_u6, best_d, best_m, best_err = _eval_bounds(w_min, w_max)

    # Hessian-weighted clip search around both midpoint and weighted mean
    w_mean = (w * imp).sum(dim=1) / imp.sum(dim=1).clamp_min(1e-12)
    for shrink in (0.985, 0.965, 0.94, 0.91, 0.875, 0.84):
        for center in (mid, w_mean):
            lo = torch.maximum(w_min, center - half_span * shrink)
            hi = torch.minimum(w_max, center + half_span * shrink)
            u6_c, d_c, m_c, err_c = _eval_bounds(lo, hi)
            better = err_c < best_err
            best_err = torch.where(better, err_c, best_err)
            best_d = torch.where(better, d_c, best_d)
            best_m = torch.where(better, m_c, best_m)
            best_u6 = torch.where(better[:, None], u6_c, best_u6)

    # 1-step exact 2x2 Hessian-weighted least-squares (d, m) refinement holding q = u6 - 32 fixed
    q = best_u6 - 32.0
    s0 = imp.sum(dim=1).expand(n)
    sq = (imp * q).sum(dim=1)
    sqq = (imp * q * q).sum(dim=1)
    sw = (imp * w).sum(dim=1)
    sqw = (imp * q * w).sum(dim=1)
    det = s0 * sqq - sq * sq
    valid = det.abs() > 1e-12
    safe_det = torch.where(valid, det, torch.ones_like(det))
    d_wls = ((s0 * sqw - sq * sw) / safe_det).clamp_min(1e-7).to(torch.float16)
    m_wls = ((sqq * sw - sq * sqw) / safe_det).to(torch.float16)
    d_wls_f = d_wls.float().clamp_min(1e-7)
    m_wls_f = m_wls.float()
    u6_wls = torch.round((w - m_wls_f[:, None]) / d_wls_f[:, None] + 32.0).clamp(0, 63)
    w_hat_wls = (u6_wls - 32.0) * d_wls_f[:, None] + m_wls_f[:, None]
    err_wls = (((w - w_hat_wls) ** 2) * imp).sum(dim=1)
    better = valid & (err_wls < best_err)
    best_d = torch.where(better, d_wls, best_d)
    best_m = torch.where(better, m_wls, best_m)
    best_u6 = torch.where(better[:, None], u6_wls, best_u6)

    zero_row = (w_max - w_min) == 0
    if zero_row.any():
        best_d = torch.where(zero_row, torch.zeros_like(best_d), best_d)
        best_m = torch.where(zero_row, w_min.to(torch.float16), best_m)
        best_u6 = torch.where(zero_row[:, None], torch.full_like(best_u6, 32.0), best_u6)

    w_hat = (best_u6 - 32.0) * best_d.float()[:, None] + best_m.float()[:, None]
    return best_u6.to(torch.uint8), best_d, best_m, w_hat


@torch.no_grad()
def _compute_cholesky_hinv(H: torch.Tensor, damp_pct: float = 0.01) -> torch.Tensor:
    """Compute upper-triangular Cholesky factor `L_inv` of `(H + lambda I)^{-1}` robustly."""
    k = H.shape[0]
    Hf = H.float().clone()
    diag = torch.diag(Hf)
    dead = diag <= 0
    if dead.any():
        Hf[dead, dead] = 1.0
    mean_diag = torch.diag(Hf).mean().clamp_min(1e-8)
    idx = torch.arange(k, device=Hf.device)
    for mult in (1.0, 2.0, 5.0, 10.0, 25.0, 100.0):
        H_d = Hf.clone()
        H_d[idx, idx] += (damp_pct * mult) * mean_diag
        try:
            L = torch.linalg.cholesky(H_d)
            H_inv = torch.cholesky_inverse(L)
            H_inv = 0.5 * (H_inv + H_inv.T)
            L_inv = torch.linalg.cholesky(H_inv, upper=True)
            if torch.isfinite(L_inv).all():
                return L_inv
        except RuntimeError:
            continue
    # Fallback diagonal inverse if Hessian is severely degenerate
    inv_sqrt = torch.diag(Hf).clamp_min(1e-6).rsqrt()
    return torch.diag(inv_sqrt)


@torch.no_grad()
def quantize_matrix_volta(
    W_in: torch.Tensor,
    scheme: str,
    group_size: int = 64,
    H: torch.Tensor | None = None,
    use_gptq: bool = True,
    use_clip_search: bool = True,
    block_size: int = 128,
    damp_pct: float = 0.01,
    work_device: torch.device | None = None,
    return_w_hat: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, float]:
    """Quantize `[N, K]` matrix on GPU into VQ8 or VQ6.

    Automatically row-chunks huge vocab matrices (`N > 32768`, e.g. embed_tokens / lm_head)
    so peak VRAM stays < 2 GiB on 16 GiB V100 with bit-identical GPTQ math.
    Returns `(cpu_tensors_dict, W_hat_gpu_fp32_or_None, rel_hessian_err)`.
    """
    assert scheme in ("vq8", "vq6")
    n, k = int(W_in.shape[0]), int(W_in.shape[1])
    ng = k // group_size
    assert k % group_size == 0
    if scheme == "vq6":
        assert k % 64 == 0

    dev = work_device if work_device is not None else (
        H.device if H is not None else W_in.device
    )

    if n > 32768 and not return_w_hat:
        # Compute shared H^-1 Cholesky factor ONCE on GPU, then stream row chunks!
        h_diag = torch.diag(H).float().clamp_min(1e-12) if H is not None else None
        dead = (torch.diag(H) <= 0) if (use_gptq and H is not None) else None
        L_inv = _compute_cholesky_hinv(H, damp_pct=damp_pct) if (use_gptq and H is not None) else None
        Hf = H.float() if H is not None else None
        chunk_rows = 16384
        parts: dict[str, list[torch.Tensor]] = {}
        num_tot = 0.0
        den_tot = 0.0
        for r0 in range(0, n, chunk_rows):
            r1 = min(r0 + chunk_rows, n)
            Wc = W_in[r0:r1].to(device=dev, dtype=torch.float32)
            t_c, wh_c, _ = _quantize_matrix_core(
                Wc,
                scheme=scheme,
                group_size=group_size,
                h_diag=h_diag,
                dead=dead,
                L_inv=L_inv,
                use_clip_search=use_clip_search,
                block_size=block_size,
            )
            for key, val in t_c.items():
                parts.setdefault(key, []).append(val)
            diff = Wc - wh_c
            if Hf is not None:
                num_tot += ((diff @ Hf) * diff).sum().item()
                den_tot += ((Wc @ Hf) * Wc).sum().item()
            else:
                num_tot += (diff * diff).sum().item()
                den_tot += (Wc * Wc).sum().item()
            del Wc, wh_c, diff
        out_tensors = {key: torch.cat(vs, dim=0).contiguous() for key, vs in parts.items()}
        return out_tensors, None, float(num_tot / max(den_tot, 1e-12))

    W_orig = W_in.to(device=dev, dtype=torch.float32)
    h_diag = torch.diag(H).float().clamp_min(1e-12) if H is not None else None
    dead = (torch.diag(H) <= 0) if (use_gptq and H is not None) else None
    L_inv = _compute_cholesky_hinv(H, damp_pct=damp_pct) if (use_gptq and H is not None) else None
    out_tensors, W_hat, _ = _quantize_matrix_core(
        W_orig,
        scheme=scheme,
        group_size=group_size,
        h_diag=h_diag,
        dead=dead,
        L_inv=L_inv,
        use_clip_search=use_clip_search,
        block_size=block_size,
    )
    diff = W_orig - W_hat
    if H is not None:
        Hf = H.float()
        num = ((diff @ Hf) * diff).sum().item()
        den = ((W_orig @ Hf) * W_orig).sum().item()
    else:
        num = (diff * diff).sum().item()
        den = (W_orig * W_orig).sum().item()
    rel_err = float(num / max(den, 1e-12))
    return out_tensors, (W_hat if return_w_hat else None), rel_err


@torch.no_grad()
def _quantize_matrix_core(
    W_orig: torch.Tensor,
    *,
    scheme: str,
    group_size: int,
    h_diag: torch.Tensor | None,
    dead: torch.Tensor | None,
    L_inv: torch.Tensor | None,
    use_clip_search: bool,
    block_size: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, float]:
    n, k = W_orig.shape
    ng = k // group_size
    W = W_orig.clone()
    if dead is not None and dead.any():
        W[:, dead] = 0.0

    W_hat = torch.empty_like(W)

    if scheme == "vq8":
        q_i8 = torch.empty((n, k), dtype=torch.int8, device=W.device)
        d_f16 = torch.empty((n, ng), dtype=torch.float16, device=W.device)
        if L_inv is None:
            for g_idx in range(ng):
                c0 = g_idx * group_size
                c1 = c0 + group_size
                hd = h_diag[c0:c1] if h_diag is not None else None
                qg, dg, wh = fit_vq8_group_params(
                    W[:, c0:c1], hd, use_clip_search=use_clip_search
                )
                q_i8[:, c0:c1] = qg
                d_f16[:, g_idx] = dg
                W_hat[:, c0:c1] = wh
        else:
            for b0 in range(0, k, block_size):
                b1 = min(b0 + block_size, k)
                W_blk = W[:, b0:b1].clone()
                Err = torch.zeros_like(W_blk)
                L_blk = L_inv[b0:b1, b0:b1]
                cur_d_f = None
                for j in range(b1 - b0):
                    col = b0 + j
                    if col % group_size == 0:
                        g_idx = col // group_size
                        g_end_in_blk = min(j + group_size, b1 - b0)
                        w_grp = W_blk[:, j:g_end_in_blk]
                        hd = h_diag[col : col + (g_end_in_blk - j)] if h_diag is not None else None
                        _, dg, _ = fit_vq8_group_params(
                            w_grp, hd, use_clip_search=use_clip_search
                        )
                        d_f16[:, g_idx] = dg
                        cur_d_f = dg.float().clamp_min(1e-7)
                    w_col = W_blk[:, j]
                    q_col = torch.round(w_col / cur_d_f).clamp(-127, 127)
                    q_i8[:, col] = q_col.to(torch.int8)
                    wh_col = q_col * cur_d_f
                    W_hat[:, col] = wh_col
                    e_col = (w_col - wh_col) / L_blk[j, j]
                    Err[:, j] = e_col
                    if j + 1 < b1 - b0:
                        W_blk[:, j + 1 :] -= e_col[:, None] * L_blk[j, j + 1 :][None, :]
                if b1 < k:
                    W[:, b1:] -= Err @ L_inv[b0:b1, b1:]

        out_tensors = {
            "vq_q8": q_i8.cpu().contiguous(),
            "vq_d": d_f16.cpu().contiguous(),
        }
    else:
        u6_all = torch.empty((n, k), dtype=torch.uint8, device=W.device)
        dm_f16 = torch.empty((n, ng, 2), dtype=torch.float16, device=W.device)
        if L_inv is None:
            for g_idx in range(ng):
                c0 = g_idx * group_size
                c1 = c0 + group_size
                hd = h_diag[c0:c1] if h_diag is not None else None
                ug, dg, mg, wh = fit_vq6_group_params(
                    W[:, c0:c1], hd, use_clip_search=use_clip_search
                )
                u6_all[:, c0:c1] = ug
                dm_f16[:, g_idx, 0] = dg
                dm_f16[:, g_idx, 1] = mg
                W_hat[:, c0:c1] = wh
        else:
            for b0 in range(0, k, block_size):
                b1 = min(b0 + block_size, k)
                W_blk = W[:, b0:b1].clone()
                Err = torch.zeros_like(W_blk)
                L_blk = L_inv[b0:b1, b0:b1]
                cur_d_f = None
                cur_m_f = None
                for j in range(b1 - b0):
                    col = b0 + j
                    if col % group_size == 0:
                        g_idx = col // group_size
                        g_end_in_blk = min(j + group_size, b1 - b0)
                        w_grp = W_blk[:, j:g_end_in_blk]
                        hd = h_diag[col : col + (g_end_in_blk - j)] if h_diag is not None else None
                        _, dg, mg, _ = fit_vq6_group_params(
                            w_grp, hd, use_clip_search=use_clip_search
                        )
                        dm_f16[:, g_idx, 0] = dg
                        dm_f16[:, g_idx, 1] = mg
                        cur_d_f = dg.float().clamp_min(1e-7)
                        cur_m_f = mg.float()
                    w_col = W_blk[:, j]
                    u_col = torch.round((w_col - cur_m_f) / cur_d_f + 32.0).clamp(0, 63)
                    u6_all[:, col] = u_col.to(torch.uint8)
                    wh_col = (u_col - 32.0) * cur_d_f + cur_m_f
                    W_hat[:, col] = wh_col
                    e_col = (w_col - wh_col) / L_blk[j, j]
                    Err[:, j] = e_col
                    if j + 1 < b1 - b0:
                        W_blk[:, j + 1 :] -= e_col[:, None] * L_blk[j, j + 1 :][None, :]
                if b1 < k:
                    W[:, b1:] -= Err @ L_inv[b0:b1, b1:]

        q4, q2 = pack_u6_to_vq6_torch(u6_all)
        out_tensors = {
            "vq_q4": q4.cpu().contiguous(),
            "vq_q2": q2.cpu().contiguous(),
            "vq_dm": dm_f16.reshape(n, ng * 2).cpu().contiguous(),
        }

    return out_tensors, W_hat, 0.0


@torch.no_grad()
def quantize_experts_batched_volta(
    W_all: torch.Tensor,
    scheme: str,
    *,
    group_size: int = 64,
    H_cpu: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    H_shared: torch.Tensor | None = None,
    alpha_shrink: float = 256.0,
    min_cnt: int = 32,
    use_gptq: bool = True,
    use_clip_search: bool = True,
    block_size: int = 128,
    batch_size: int = 32,
) -> tuple[dict[str, torch.Tensor], float]:
    """Batched GPU GPTQ/clip quantizer for 3D MoE expert banks `[E, N, K]`.

    Mathematically identical to per-expert `quantize_matrix_volta`, but processes `batch_size`
    experts simultaneously on GPU (~25x faster on Volta sm_70 for 256-expert Q4S layers).
    Updates `W_all` in-place with dequantized `W_hat` for sequential error propagation.
    """
    assert scheme in ("vq8", "vq6")
    n_exp, n, k = int(W_all.shape[0]), int(W_all.shape[1]), int(W_all.shape[2])
    ng = k // group_size
    dev = W_all.device

    if scheme == "vq8":
        pack: dict[str, torch.Tensor] = {
            "vq_q8": torch.empty((n_exp, n, k), dtype=torch.int8),
            "vq_d": torch.empty((n_exp, n, ng), dtype=torch.float16),
        }
    else:
        pack = {
            "vq_q4": torch.empty((n_exp, n, k // 2), dtype=torch.uint8),
            "vq_q2": torch.empty((n_exp, n, k // 4), dtype=torch.uint8),
            "vq_dm": torch.empty((n_exp, n, ng * 2), dtype=torch.float16),
        }

    err_sum = 0.0
    eye_k = torch.eye(k, dtype=torch.float32, device=dev) if (use_gptq and H_cpu is not None and H_shared is None) else None

    for e0 in range(0, n_exp, batch_size):
        e1 = min(e0 + batch_size, n_exp)
        bsz = e1 - e0
        W_orig = W_all[e0:e1].float()
        W = W_orig.clone()

        Hb: torch.Tensor | None = None
        h_diag: torch.Tensor | None = None
        L_inv: torch.Tensor | None = None

        if H_cpu is not None and counts is not None:
            Hb = torch.empty((bsz, k, k), dtype=torch.float32, device=dev)
            has_real_h = [False] * bsz
            damps = [0.01] * bsz
            for i in range(bsz):
                e = e0 + i
                cnt_e = int(counts[e].item())
                if H_shared is not None:
                    if cnt_e > 0:
                        He = H_cpu[e].to(dev, dtype=torch.float32) / cnt_e
                        lam_e = cnt_e / (cnt_e + alpha_shrink)
                        Hb[i].copy_(lam_e * He + (1.0 - lam_e) * H_shared)
                    else:
                        Hb[i].copy_(H_shared)
                    has_real_h[i] = True
                    damps[i] = 0.01
                else:
                    if cnt_e >= min_cnt:
                        Hb[i].copy_(H_cpu[e].to(dev, dtype=torch.float32) / cnt_e)
                        has_real_h[i] = True
                        damps[i] = 0.01 if cnt_e >= 256 else 0.05
                    else:
                        assert eye_k is not None
                        Hb[i].copy_(eye_k)
                        has_real_h[i] = False
                        damps[i] = 0.05

            diag_b = torch.diagonal(Hb, dim1=1, dim2=2).contiguous()  # [B, K]
            h_diag = torch.maximum(diag_b, torch.tensor(1e-12, device=dev, dtype=torch.float32))
            if use_gptq:
                dead = diag_b <= 0
                if dead.any():
                    W.masked_fill_(dead[:, None, :], 0.0)
                L_inv = torch.empty((bsz, k, k), dtype=torch.float32, device=dev)
                for i in range(bsz):
                    if has_real_h[i]:
                        L_inv[i].copy_(_compute_cholesky_hinv(Hb[i], damp_pct=damps[i]))
                    else:
                        assert eye_k is not None
                        L_inv[i].copy_(eye_k)

        W_hat = torch.empty_like(W)
        if scheme == "vq8":
            q_i8 = torch.empty((bsz, n, k), dtype=torch.int8, device=dev)
            d_f16 = torch.empty((bsz, n, ng), dtype=torch.float16, device=dev)
            if L_inv is None:
                for g_idx in range(ng):
                    c0 = g_idx * group_size
                    c1 = c0 + group_size
                    w_grp = W[:, :, c0:c1].reshape(bsz * n, group_size)
                    hd = (
                        h_diag[:, c0:c1].unsqueeze(1).expand(bsz, n, group_size).reshape(bsz * n, group_size)
                        if h_diag is not None
                        else None
                    )
                    qg, dg, wh = fit_vq8_group_params(w_grp, hd, use_clip_search=use_clip_search)
                    q_i8[:, :, c0:c1] = qg.view(bsz, n, group_size)
                    d_f16[:, :, g_idx] = dg.view(bsz, n)
                    W_hat[:, :, c0:c1] = wh.view(bsz, n, group_size)
            else:
                for b0 in range(0, k, block_size):
                    b1 = min(b0 + block_size, k)
                    blk = b1 - b0
                    W_blk = W[:, :, b0:b1].clone()
                    Err = torch.zeros_like(W_blk)
                    L_blk = L_inv[:, b0:b1, b0:b1]
                    cur_d_f = None
                    for j in range(blk):
                        col = b0 + j
                        if col % group_size == 0:
                            g_idx = col // group_size
                            glen = min(group_size, blk - j)
                            w_grp = W_blk[:, :, j : j + glen].reshape(bsz * n, glen)
                            hd = (
                                h_diag[:, col : col + glen]
                                .unsqueeze(1)
                                .expand(bsz, n, glen)
                                .reshape(bsz * n, glen)
                                if h_diag is not None
                                else None
                            )
                            _, dg, _ = fit_vq8_group_params(w_grp, hd, use_clip_search=use_clip_search)
                            dg_bn = dg.view(bsz, n)
                            d_f16[:, :, g_idx] = dg_bn
                            cur_d_f = dg_bn.float().clamp_min(1e-7)
                        w_col = W_blk[:, :, j]
                        q_col = torch.round(w_col / cur_d_f).clamp(-127, 127)
                        q_i8[:, :, col] = q_col.to(torch.int8)
                        wh_col = q_col * cur_d_f
                        W_hat[:, :, col] = wh_col
                        e_col = (w_col - wh_col) / L_blk[:, j, j][:, None]
                        Err[:, :, j] = e_col
                        if j + 1 < blk:
                            W_blk[:, :, j + 1 :] -= e_col[:, :, None] * L_blk[:, j, j + 1 :][:, None, :]
                    if b1 < k:
                        W[:, :, b1:] -= torch.bmm(Err, L_inv[:, b0:b1, b1:])
            pack["vq_q8"][e0:e1].copy_(q_i8.cpu())
            pack["vq_d"][e0:e1].copy_(d_f16.cpu())
        else:
            u6_all = torch.empty((bsz, n, k), dtype=torch.uint8, device=dev)
            dm_f16 = torch.empty((bsz, n, ng, 2), dtype=torch.float16, device=dev)
            if L_inv is None:
                for g_idx in range(ng):
                    c0 = g_idx * group_size
                    c1 = c0 + group_size
                    w_grp = W[:, :, c0:c1].reshape(bsz * n, group_size)
                    hd = (
                        h_diag[:, c0:c1].unsqueeze(1).expand(bsz, n, group_size).reshape(bsz * n, group_size)
                        if h_diag is not None
                        else None
                    )
                    ug, dg, mg, wh = fit_vq6_group_params(w_grp, hd, use_clip_search=use_clip_search)
                    u6_all[:, :, c0:c1] = ug.view(bsz, n, group_size)
                    dm_f16[:, :, g_idx, 0] = dg.view(bsz, n)
                    dm_f16[:, :, g_idx, 1] = mg.view(bsz, n)
                    W_hat[:, :, c0:c1] = wh.view(bsz, n, group_size)
            else:
                for b0 in range(0, k, block_size):
                    b1 = min(b0 + block_size, k)
                    blk = b1 - b0
                    W_blk = W[:, :, b0:b1].clone()
                    Err = torch.zeros_like(W_blk)
                    L_blk = L_inv[:, b0:b1, b0:b1]
                    cur_d_f = None
                    cur_m_f = None
                    for j in range(blk):
                        col = b0 + j
                        if col % group_size == 0:
                            g_idx = col // group_size
                            glen = min(group_size, blk - j)
                            w_grp = W_blk[:, :, j : j + glen].reshape(bsz * n, glen)
                            hd = (
                                h_diag[:, col : col + glen]
                                .unsqueeze(1)
                                .expand(bsz, n, glen)
                                .reshape(bsz * n, glen)
                                if h_diag is not None
                                else None
                            )
                            _, dg, mg, _ = fit_vq6_group_params(w_grp, hd, use_clip_search=use_clip_search)
                            dg_bn = dg.view(bsz, n)
                            mg_bn = mg.view(bsz, n)
                            dm_f16[:, :, g_idx, 0] = dg_bn
                            dm_f16[:, :, g_idx, 1] = mg_bn
                            cur_d_f = dg_bn.float().clamp_min(1e-7)
                            cur_m_f = mg_bn.float()
                        w_col = W_blk[:, :, j]
                        u_col = torch.round((w_col - cur_m_f) / cur_d_f + 32.0).clamp(0, 63)
                        u6_all[:, :, col] = u_col.to(torch.uint8)
                        wh_col = (u_col - 32.0) * cur_d_f + cur_m_f
                        W_hat[:, :, col] = wh_col
                        e_col = (w_col - wh_col) / L_blk[:, j, j][:, None]
                        Err[:, :, j] = e_col
                        if j + 1 < blk:
                            W_blk[:, :, j + 1 :] -= e_col[:, :, None] * L_blk[:, j, j + 1 :][:, None, :]
                    if b1 < k:
                        W[:, :, b1:] -= torch.bmm(Err, L_inv[:, b0:b1, b1:])
            q4, q2 = pack_u6_to_vq6_torch(u6_all.reshape(bsz * n, k))
            pack["vq_q4"][e0:e1].copy_(q4.view(bsz, n, k // 2).cpu())
            pack["vq_q2"][e0:e1].copy_(q2.view(bsz, n, k // 4).cpu())
            pack["vq_dm"][e0:e1].copy_(dm_f16.reshape(bsz, n, ng * 2).cpu())

        diff = W_orig - W_hat
        if Hb is not None:
            num = (torch.bmm(diff, Hb) * diff).sum(dim=(1, 2))
            den = (torch.bmm(W_orig, Hb) * W_orig).sum(dim=(1, 2)).clamp_min(1e-12)
        else:
            num = (diff * diff).sum(dim=(1, 2))
            den = (W_orig * W_orig).sum(dim=(1, 2)).clamp_min(1e-12)
        err_sum += float((num / den).sum().item())
        W_all[e0:e1].copy_(W_hat.to(W_all.dtype))
        del W_orig, W, W_hat, diff, Hb, L_inv

    return pack, float(err_sum / max(n_exp, 1))


# ---------------------------------------------------------------------------
# Calibration Dataset Builder (stratified across diverse domains)
# ---------------------------------------------------------------------------


def build_calibration_seqs(
    calib_jsonl: str,
    tokenizer_dir: str,
    num_samples: int = 256,
    seq_len: int = 1024,
    seed: int = 20261222,
    src_tokenizer_dir: str = "/data/models/Qwen4-35B-A3B-GGUF/hf-vision-config",
    max_per_domain: int = 64,
) -> list[torch.Tensor]:
    import random
    from transformers import AutoTokenizer

    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    src_tok: Any = None
    same_tok = (
        Path(tokenizer_dir).resolve() == Path(src_tokenizer_dir).resolve()
        or ("qwen4" in str(tokenizer_dir).lower() and "qwen4" in str(src_tokenizer_dir).lower())
    )
    by_dom: dict[str, list[str | list[int]]] = {}
    for path_str in [p.strip() for p in str(calib_jsonl).split(",") if p.strip()]:
        with open(path_str, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                dom = str(r.get("domain") or r.get("category") or "general")
                bucket = by_dom.setdefault(dom, [])
                if len(bucket) >= max_per_domain:
                    continue
                txt = r.get("prompt") or r.get("text") or ""
                if not txt and isinstance(r.get("messages"), list):
                    txt = "\n".join(str(m.get("content", "")) for m in r["messages"])
                if txt:
                    if len(txt) >= 120:
                        bucket.append(txt)
                    continue
                pids = r.get("prompt_ids")
                if isinstance(pids, list) and len(pids) >= 64:
                    if same_tok:
                        bucket.append(pids[:seq_len])
                    else:
                        if src_tok is None:
                            src_tok = AutoTokenizer.from_pretrained(
                                src_tokenizer_dir, trust_remote_code=True
                            )
                        dec = src_tok.decode(pids[: seq_len * 2], skip_special_tokens=True).strip()
                        if len(dec) >= 120:
                            bucket.append(dec)

    domains = sorted(d for d, v in by_dom.items() if v)
    if not domains:
        raise RuntimeError(f"No usable calibration prompts found in {calib_jsonl}")
    for d in domains:
        rng.shuffle(by_dom[d])

    # Round-robin across domains, concatenating short prompts cleanly up to seq_len tokens
    pools = {d: iter(by_dom[d]) for d in domains}
    seqs: list[torch.Tensor] = []
    buf: list[int] = []
    eos_raw = tok.eos_token_id
    eos = int(eos_raw[0]) if isinstance(eos_raw, list) else (int(eos_raw) if eos_raw is not None else 0)
    dom_i = 0
    stalls = 0
    while len(seqs) < num_samples and stalls < len(domains) * 2:
        d = domains[dom_i % len(domains)]
        dom_i += 1
        try:
            item = next(pools[d])
            stalls = 0
        except StopIteration:
            stalls += 1
            continue
        ids = item if isinstance(item, list) else tok.encode(item, add_special_tokens=True)
        if len(ids) >= seq_len:
            seqs.append(torch.tensor(ids[:seq_len], dtype=torch.long))
        else:
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= seq_len and len(seqs) < num_samples:
                seqs.append(torch.tensor(buf[:seq_len], dtype=torch.long))
                buf = buf[seq_len:]

    if len(seqs) < num_samples and len(buf) >= 128:
        seqs.append(torch.tensor(buf[:seq_len], dtype=torch.long))

    print(
        f"[calib] Prepared {len(seqs)} calibration sequences across {len(domains)} domains "
        f"({sum(s.numel() for s in seqs):,} tokens)",
        flush=True,
    )
    return seqs


# ---------------------------------------------------------------------------
# Streaming Model Abstraction (MuseGlimmer + Qwen4Exp via transformers 5.25+)
# ---------------------------------------------------------------------------


def _load_submodule_weights(
    mod: nn.Module,
    reader: ShardedSafetensorsReader,
    ckpt_prefix: str,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    cpu_substrings: tuple[str, ...] = (),
) -> list[str]:
    """Materialize a meta module's parameters/buffers from safetensors onto `device`."""
    loaded: list[str] = []
    # First move empty buffers cleanly
    for bname, buf in list(mod.named_buffers()):
        full = f"{ckpt_prefix}{bname}"
        if reader.has(full):
            t = reader.get(full).to(device=device, dtype=dtype if buf.is_floating_point() else buf.dtype)
            loaded.append(full)
        else:
            t = torch.zeros(buf.shape, dtype=dtype if buf.is_floating_point() else buf.dtype, device=device)
        parts = bname.split(".")
        parent = mod
        for p in parts[:-1]:
            parent = getattr(parent, p)
        parent.register_buffer(parts[-1], t, persistent=True)

    for pname, param in list(mod.named_parameters()):
        full = f"{ckpt_prefix}{pname}"
        if not reader.has(full):
            if (
                "ple_embedding.ngram_embedding.weight" in pname
                and reader.has(f"{ckpt_prefix}ple.ple_embedding.ngram_embedding.shard_0.weight")
            ):
                # Handled via zero-RAM mmap shard lookup in _wrap_q4s_cpu_ple_embedding
                continue
            raise KeyError(f"Missing tensor in checkpoint: {full}")
        keep_cpu = any(s in pname for s in cpu_substrings)
        raw = reader.get(full)
        if keep_cpu:
            t = raw.to(device="cpu", dtype=torch.bfloat16 if raw.dtype == torch.bfloat16 else raw.dtype)
        else:
            t = raw.to(device=device, dtype=dtype if raw.is_floating_point() else raw.dtype)
        loaded.append(full)
        parts = pname.split(".")
        parent = mod
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Parameter(t, requires_grad=False))
    return loaded


def _wrap_q4s_cpu_ple_embedding(
    layer: nn.Module,
    compute_device: torch.device,
    reader: ShardedSafetensorsReader | None = None,
    layer_prefix: str = "",
) -> None:
    """Keep Q4S's 39 GiB BF16 PLE ngram shards out of VRAM (and out of CPU RAM via mmap!)."""
    ple = getattr(layer, "ple", None)
    if ple is None:
        return
    ple_emb = getattr(ple, "ple_embedding", None)
    if ple_emb is None:
        return
    # Only recompute hash buffers if they were not present in the safetensors checkpoint
    if reader is None or not reader.has(f"{layer_prefix}ple.ple_embedding.layer_multipliers"):
        from transformers.models.qwen4_exp.modeling_qwen4_exp import _build_layer_multipliers

        ple_emb.register_buffer(
            "layer_multipliers",
            _build_layer_multipliers(
                ple_emb.unigram_vocab_size,
                ple_emb.ngram_size,
                ple_emb.ple_layer_index,
                ple_emb.seed,
            ).to(device=compute_device),
            persistent=False,
        )
        ple_emb.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(ple_emb.head_vocab_sizes, dtype=torch.long, device=compute_device),
            persistent=False,
        )
        ple_emb.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(ple_emb.head_offsets, dtype=torch.long, device=compute_device),
            persistent=False,
        )
    ngram_emb = getattr(ple_emb, "ngram_embedding", None)
    if ngram_emb is None:
        return

    shard0_key = f"{layer_prefix}ple.ple_embedding.ngram_embedding.shard_0.weight"
    if reader is not None and reader.has(shard0_key):
        # Zero-RAM exact row lookup across 128 mmap'd BF16 PLE shards!
        first_fn = reader.weight_map[shard0_key]
        if first_fn not in reader._handles:
            reader._handles[first_fn] = safe_open(
                str(reader.model_dir / first_fn), framework="pt", device="cpu"
            )
        sh0 = reader._handles[first_fn].get_slice(shard0_key).get_shape()
        rows_per_shard, dim = int(sh0[0]), int(sh0[1])

        def _sharded_mmap_fwd(input_ids: torch.Tensor, *args, **kwargs):
            orig_shape = input_ids.shape
            flat = input_ids.detach().to("cpu", dtype=torch.long).reshape(-1)
            out = torch.empty((flat.numel(), dim), dtype=torch.float32)
            s_ids = flat // rows_per_shard
            l_ids = flat % rows_per_shard
            for sid in torch.unique(s_ids).tolist():
                sid_i = int(sid)
                mask = s_ids == sid_i
                k = f"{layer_prefix}ple.ple_embedding.ngram_embedding.shard_{sid_i}.weight"
                fn = reader.weight_map[k]
                if fn not in reader._handles:
                    reader._handles[fn] = safe_open(
                        str(reader.model_dir / fn), framework="pt", device="cpu"
                    )
                sl = reader._handles[fn].get_slice(k)
                uniq_loc, inv = torch.unique(l_ids[mask], return_inverse=True)
                rows_bf16 = torch.stack([sl[int(r)] for r in uniq_loc.tolist()], dim=0)
                out[mask] = rows_bf16[inv].float()
            return out.reshape(*orig_shape, dim).to(device=compute_device)

        ngram_emb.forward = _sharded_mmap_fwd  # type: ignore[method-assign]
        return

    orig_fwd = ngram_emb.forward

    def _cpu_fwd(input_ids: torch.Tensor, *args, **kwargs):
        out = orig_fwd(input_ids.cpu(), *args, **kwargs)
        return out.to(device=compute_device, dtype=torch.float32)

    ngram_emb.forward = _cpu_fwd  # type: ignore[method-assign]


def _detect_model_family(model_dir: Path) -> tuple[str, Any, Any, str]:
    """Return `(family, hf_config, text_config, lang_prefix)`."""
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    mtype = str(raw.get("model_type", "")).lower()
    if mtype in ("qwen4_moe", "qwen4_moe_text"):
        from transformers.models.qwen4_exp.configuration_qwen4_exp import (
            Qwen4ExpTextConfig,
        )

        has_tc = "text_config" in raw and isinstance(raw["text_config"], dict)
        tc_dict = dict(raw["text_config"] if has_tc else raw)
        tc_dict["model_type"] = "qwen4_exp_text"
        tcfg = Qwen4ExpTextConfig(**tc_dict)
        prefix = "model.language_model." if has_tc else "model."
        return "qwen4_exp", raw, tcfg, prefix

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    mtype = str(getattr(cfg, "model_type", "")).lower()
    if mtype == "muse_glimmer":
        return "muse_glimmer", cfg, cfg.text_config, "model.language_model."
    if mtype == "muse_glimmer_text":
        return "muse_glimmer", cfg, cfg, "model."
    if mtype in ("qwen4_exp", "qwen4_exp_text"):
        tcfg = getattr(cfg, "text_config", cfg)
        prefix = "model.language_model." if hasattr(cfg, "text_config") else "model."
        return "qwen4_exp", cfg, tcfg, prefix
    raise ValueError(f"Unsupported model_type={mtype!r} in {model_dir}")


def _build_layer_module(family: str, text_config: Any, layer_idx: int) -> nn.Module:
    if family == "muse_glimmer":
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerTextDecoderLayer,
        )

        with torch.device("meta"):
            return MuseGlimmerTextDecoderLayer(text_config, layer_idx)
    if family == "qwen4_exp":
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpTextDecoderLayer,
        )

        with torch.device("meta"):
            return Qwen4ExpTextDecoderLayer(text_config, layer_idx)
    raise ValueError(family)


def _build_embed_and_final(family: str, text_config: Any):
    if family == "muse_glimmer":
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerRMSNorm,
            MuseGlimmerTextNormedEmbedding,
            MuseGlimmerTextRotaryEmbedding,
        )

        with torch.device("meta"):
            embed = MuseGlimmerTextNormedEmbedding(
                text_config.vocab_size,
                text_config.hidden_size,
                text_config.pad_token_id,
                text_config.rms_norm_eps,
            )
            final_norm = MuseGlimmerRMSNorm(
                text_config.hidden_size, eps=text_config.rms_norm_eps
            )
        rotary = MuseGlimmerTextRotaryEmbedding(text_config)
        return embed, rotary, final_norm
    if family == "qwen4_exp":
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpTextGatedResidual,
            Qwen4ExpTextRotaryEmbedding,
        )

        with torch.device("meta"):
            embed = nn.Embedding(
                text_config.vocab_size, text_config.hidden_size, text_config.pad_token_id
            )
            final_norm = Qwen4ExpTextGatedResidual(text_config, use_combine=False)
        rotary = Qwen4ExpTextRotaryEmbedding(text_config)
        return embed, rotary, final_norm
    raise ValueError(family)


def _run_layer_forward(
    family: str,
    text_config: Any,
    layer: nn.Module,
    layer_idx: int,
    hidden_states: torch.Tensor,
    rotary_emb: nn.Module,
    input_ids_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one decoder layer in exact FP32 with identical mask/RoPE semantics to transformers."""
    from transformers.masking_utils import create_causal_mask

    device = hidden_states.device
    bsz, seqlen = hidden_states.shape[0], hidden_states.shape[1]

    if family == "muse_glimmer":
        from transformers.masking_utils import create_sliding_window_causal_mask

        position_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
        mask_kwargs = {
            "config": text_config,
            "inputs_embeds": hidden_states,
            "attention_mask": None,
            "cache": None,
            "position_ids": position_ids,
        }
        ltype = text_config.layer_types[layer_idx]
        attn_mask = (
            create_sliding_window_causal_mask(**mask_kwargs)
            if ltype == "sliding_attention"
            else create_causal_mask(**mask_kwargs)
        )
        pos_emb = (
            rotary_emb(hidden_states, position_ids)
            if text_config.layer_rope_theta[layer_idx]
            else None
        )
        out = layer(
            hidden_states,
            attention_mask=attn_mask,
            position_embeddings=pos_emb,
            position_ids=position_ids,
            cache=None,
        )
        return out[0] if isinstance(out, tuple) else out

    # Qwen4Exp
    from transformers.masking_utils import create_recurrent_attention_mask

    base_pos = torch.arange(seqlen, device=device)
    text_pos = base_pos.unsqueeze(0).expand(bsz, -1)
    pos_3d = base_pos.view(1, 1, -1).expand(3, bsz, -1)
    # Rotary embedding expects [3, B, T] on Qwen4Exp
    pos_emb = rotary_emb(hidden_states, pos_3d)
    mask_kwargs = {
        "config": text_config,
        "inputs_embeds": hidden_states,
        "attention_mask": None,
        "cache": None,
        "position_ids": text_pos,
        "allow_is_causal_skip": False,
    }
    attn_mask = create_causal_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    ple_ids = input_ids_cpu.to(device) if input_ids_cpu is not None else None
    out = layer(
        hidden_states,
        position_embeddings=pos_emb,
        attention_mask=attn_mask,
        conv_mask=conv_mask,
        cache=None,
        ple_input_ids=ple_ids,
    )
    return out[0] if isinstance(out, tuple) else out


def _apply_lm_head_and_transform(
    family: str,
    text_config: Any,
    hidden_states: torch.Tensor,
    lm_head_w: torch.Tensor,
) -> torch.Tensor:
    logits = F.linear(hidden_states.float(), lm_head_w.float())
    if family == "muse_glimmer":
        mult = float(getattr(text_config, "output_multiplier", 1.0))
        cap = getattr(text_config, "final_logit_softcapping", None)
        if mult != 1.0:
            logits = logits * mult
        if cap is not None:
            logits = float(cap) * torch.tanh(logits / float(cap))
    return logits


# ---------------------------------------------------------------------------
# Subcommand 1: Gold BF16 Reference Collector (`collect-bf16-eval`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def cmd_collect_bf16_eval(args: argparse.Namespace) -> None:
    t0 = time.time()
    model_dir = Path(args.model)
    family, _hf_cfg, text_cfg, lang_prefix = _detect_model_family(model_dir)
    # Use eager/sdpa attention cleanly
    text_cfg._attn_implementation = "sdpa"
    device = torch.device(args.device)
    reader = ShardedSafetensorsReader(model_dir)

    pdata = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    prompts = pdata["prompts"]
    top_k = int(args.top_k)

    print(
        f"[bf16-eval] family={family} layers={text_cfg.num_hidden_layers} "
        f"prompts={len(prompts)} device={device}",
        flush=True,
    )

    embed, rotary, final_norm = _build_embed_and_final(family, text_cfg)
    _load_submodule_weights(embed, reader, f"{lang_prefix}embed_tokens.", device, torch.float32)
    rotary = rotary.to(device=device, dtype=torch.float32)

    # Embed all prompts in FP32 and store on CPU
    states_cpu: list[torch.Tensor] = []
    ids_cpu: list[torch.Tensor] = []
    for p in prompts:
        tids = torch.tensor(p["token_ids"], dtype=torch.long).unsqueeze(0)
        ids_cpu.append(tids)
        h = embed(tids.to(device)).float()
        if family == "qwen4_exp":
            h = h.repeat(1, 1, text_cfg.hc_count)
        states_cpu.append(h.cpu())

    del embed
    torch.cuda.empty_cache()

    n_layers = int(text_cfg.num_hidden_layers)
    for li in range(n_layers):
        t_l = time.time()
        layer = _build_layer_module(family, text_cfg, li)
        _load_submodule_weights(
            layer,
            reader,
            f"{lang_prefix}layers.{li}.",
            device,
            torch.float32,
            cpu_substrings=("ple_embedding.ngram_embedding",),
        )
        if family == "qwen4_exp":
            _wrap_q4s_cpu_ple_embedding(layer, device, reader=reader, layer_prefix=f"{lang_prefix}layers.{li}.")
        layer.eval()

        for i in range(len(states_cpu)):
            h_in = states_cpu[i].to(device, dtype=torch.float32)
            h_out = _run_layer_forward(
                family,
                text_cfg,
                layer,
                li,
                h_in,
                rotary,
                input_ids_cpu=ids_cpu[i] if family == "qwen4_exp" else None,
            )
            states_cpu[i] = h_out.cpu()

        del layer
        gc.collect()
        torch.cuda.empty_cache()
        if (li + 1) % 4 == 0 or (li + 1) == n_layers:
            print(
                f"  [bf16-eval] layer {li+1}/{n_layers} ({time.time()-t_l:.1f}s/L, "
                f"elapsed {time.time()-t0:.1f}s)",
                flush=True,
            )

    # Final norm / HC mixer + lm_head
    norm_prefix = (
        f"{lang_prefix}norm."
        if family == "muse_glimmer"
        else f"{lang_prefix}hyper_connection_mixer."
    )
    _load_submodule_weights(final_norm, reader, norm_prefix, device, torch.float32)
    final_norm.eval()
    lm_w_key = "lm_head.weight" if reader.has("lm_head.weight") else f"{lang_prefix}embed_tokens.weight"
    lm_head_w = reader.get(lm_w_key).to(device=device, dtype=torch.float32)

    records = []
    for i, p in enumerate(prompts):
        h = final_norm(states_cpu[i].to(device, dtype=torch.float32))
        logits = _apply_lm_head_and_transform(family, text_cfg, h, lm_head_w)[0]  # [L, V]
        log_probs = F.log_softmax(logits, dim=-1)
        tids = p["token_ids"]
        pos_data = []
        # Position idx (1..L-1) is predicted from logits[idx - 1]
        for idx in range(1, len(tids)):
            row_lp = log_probs[idx - 1]
            target_tid = int(tids[idx])
            tlp = float(row_lp[target_tid].item())
            vals, inds = torch.topk(row_lp, k=top_k)
            items = [[f"token_id:{int(tid)}", round(float(v), 5)] for tid, v in zip(inds.tolist(), vals.tolist())]
            pos_data.append([round(tlp, 5), items[0][0], items])
        records.append(
            {
                "idx": p["idx"],
                "domain": p["domain"],
                "n_tokens": len(pos_data),
                "pos": pos_data,
            }
        )

    reader.close()
    out_obj = {
        "label": args.label,
        "model": str(model_dir),
        "prompts_file": str(args.prompts),
        "top_k": top_k,
        "records": records,
        "tier2": {},
        "tier3": {},
        "tier4": {},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj), encoding="utf-8")
    print(
        f"[bf16-eval] Saved Gold BF16 reference ({sum(r['n_tokens'] for r in records):,} scored tokens, "
        f"{time.time()-t0:.1f}s) -> {args.out}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: Offline Streaming GPTQ / Sensitivity VoltaQ68 Quantizer
# ---------------------------------------------------------------------------


def _preset_config(family: str, preset: str, n_layers: int) -> dict[str, Any]:
    """Return quantization policy for a given `(family, preset)`."""
    if preset == "volta_q8":
        return {
            "default_scheme": "vq8",
            "use_gptq": True,
            "use_clip_search": True,
            "promote_down_k": 0,
            "boundary_down_vq8": set(),
            "expert_w13": "vq8",
            "expert_w2": "vq8",
            "boundary_expert_w2_vq8": set(),
        }
    if preset == "volta_q6_rtn":
        return {
            "default_scheme": "vq6",
            "use_gptq": False,
            "use_clip_search": False,
            "promote_down_k": 0,
            "boundary_down_vq8": set(),
            "expert_w13": "vq6",
            "expert_w2": "vq6",
            "boundary_expert_w2_vq8": set(),
        }
    if preset == "volta_q68":
        if family == "muse_glimmer":
            # Protect early/late boundary down_proj + high-sensitivity middle down_proj layers
            boundary = {0, 1, 2, 3, n_layers - 4, n_layers - 3, n_layers - 2, n_layers - 1}
            return {
                "default_scheme": "vq6",
                "use_gptq": True,
                "use_clip_search": True,
                "promote_down_rel_thresh": 0.00011,  # promotes sensitive down_proj to VQ8
                "boundary_down_vq8": boundary,
                "expert_w13": "vq6",
                "expert_w2": "vq6",
                "boundary_expert_w2_vq8": set(),
            }
        # Qwen4-35B-A3B: dense attn/GDN + shared_expert + lm_head in VQ8; routed experts VQ6
        # with 8 boundary layers' routed down_proj in VQ8 (+110 MiB/GPU, matching/beating UD-Q6_K_XL).
        boundary_exp = {0, 1, 2, 3, n_layers - 4, n_layers - 3, n_layers - 2, n_layers - 1}
        return {
            "default_scheme": "vq6",
            "use_gptq": True,
            "use_clip_search": True,
            "promote_down_rel_thresh": 0.0,
            "boundary_down_vq8": set(),
            "expert_w13": "vq6",
            "expert_w2": "vq6",
            "boundary_expert_w2_vq8": boundary_exp,
        }
    raise ValueError(f"Unknown preset: {preset!r}")


def _decide_linear_scheme(
    family: str,
    preset: str,
    layer_idx: int,
    sub_name: str,
    in_features: int,
    group_size: int,
    policy: dict[str, Any],
) -> str | None:
    """Return `'vq8'`, `'vq6'`, or `None` (keep FP16) for a decoder-layer `nn.Linear`."""
    # Always keep tiny / hyper-sensitive structural projections in FP16
    fp16_markers = (
        "hyper_connection",
        "ple.",
        "indexer.",
        "in_proj_a",
        "in_proj_b",
        "shared_expert_gate",
        "self_attn.gate_proj",
        "output_gate_proj",
    )
    if sub_name == "mlp.gate" or sub_name.endswith(".mlp.gate"):
        return None
    if any(m in sub_name for m in fp16_markers):
        return None
    if in_features < 64 or (in_features % group_size) != 0:
        return None

    if preset == "volta_q8":
        return "vq8"
    if preset == "volta_q6_rtn":
        # Naive control: uniform VQ6 everywhere eligible (no mixed 8-bit protection!)
        return "vq6"

    # Sensitivity-guided `volta_q68`:
    # 1. All attention / GDN projections -> VQ8 (uniform across q/k/v and in_proj_qkv/z so fused GEMM stays 1-pass!)
    if sub_name.startswith(("self_attn.", "linear_attn.")):
        return "vq8"
    # 2. Q4S shared_expert -> VQ8 (tiny ~126M params, fuses into SH_MODE_VQ8_G64 in persistent EP4 kernel!)
    if "shared_expert." in sub_name:
        return "vq8"
    # 3. Muse-Glimmer boundary down_proj -> VQ8; middle down_proj decided dynamically via sensitivity threshold
    if sub_name == "mlp.down_proj" and layer_idx in policy["boundary_down_vq8"]:
        return "vq8"
    return "vq6"


@torch.no_grad()
def cmd_quantize(args: argparse.Namespace) -> None:
    t0 = time.time()
    model_dir = Path(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    family, _hf_cfg, text_cfg, lang_prefix = _detect_model_family(model_dir)
    text_cfg._attn_implementation = "sdpa"
    device = torch.device(args.device)
    group_size = int(args.group_size)
    preset = str(args.preset)
    n_layers = int(text_cfg.num_hidden_layers)
    policy = _preset_config(family, preset, n_layers)

    print(
        f"[quantize] family={family} preset={preset} G={group_size} "
        f"gptq={policy['use_gptq']} clip={policy['use_clip_search']} "
        f"layers={n_layers} device={device}",
        flush=True,
    )

    reader = ShardedSafetensorsReader(model_dir)
    writer = ShardedSafetensorsWriter(out_dir)

    use_calib = policy["use_gptq"] or policy["use_clip_search"]
    calib_seqs: list[torch.Tensor] = []
    if use_calib:
        calib_seqs = build_calibration_seqs(
            args.calib_jsonl,
            str(model_dir),
            num_samples=int(args.calib_samples),
            seq_len=int(args.calib_seq_len),
        )

    vq8_modules: list[str] = []
    vq6_modules: list[str] = []
    unquant_modules: list[str] = [
        "vision_encoder",
        "vision_adapter",
        "vision_projection",
        "vision_tower",
        "visual",
        "mtp",
        "ple",
        "hyper_connection",
        "indexer",
        "in_proj_ba",
        "in_proj_a",
        "in_proj_b",
        "mlp.gate",
        "shared_expert_gate",
        "self_attn.gate_proj",
        "output_gate_proj",
    ]
    report_layers: list[dict[str, Any]] = []
    expert_schemes_record: dict[str, str] = {}

    # 1. Embeddings (Muse-Glimmer: VQ8 on embed_tokens to save 1.3 GiB VRAM;
    #    Qwen4Exp: keep embed_tokens FP16 so SM70 UVA pinned-host offload saves 100% VRAM!)
    embed, rotary, final_norm = _build_embed_and_final(family, text_cfg)
    _load_submodule_weights(embed, reader, f"{lang_prefix}embed_tokens.", device, torch.float32)
    rotary = rotary.to(device=device, dtype=torch.float32)

    states_cpu: list[torch.Tensor] = []
    ids_cpu: list[torch.Tensor] = []
    calib_bsz = max(1, int(getattr(args, "calib_batch_size", 1)))
    if use_calib:
        for b0 in range(0, len(calib_seqs), calib_bsz):
            batch_seqs = calib_seqs[b0 : b0 + calib_bsz]
            min_len = min(int(s.numel()) for s in batch_seqs)
            tids = torch.stack([s[:min_len] for s in batch_seqs], dim=0)
            ids_cpu.append(tids)
            h = embed(tids.to(device)).float()
            if family == "qwen4_exp":
                h = h.repeat(1, 1, text_cfg.hc_count)
            states_cpu.append(h.to(torch.float16).cpu())

    embed_key_base = f"{lang_prefix}embed_tokens"
    emb_w_cpu = embed.weight.data.cpu()
    del embed
    torch.cuda.empty_cache()

    if family == "muse_glimmer" and preset != "volta_q6_rtn":
        # Quantize embed_tokens as VQ8 (row-chunked on GPU -> <1.5 GiB peak VRAM!)
        emb_tensors, _, emb_err = quantize_matrix_volta(
            emb_w_cpu,
            "vq8",
            group_size=group_size,
            H=None,
            use_gptq=False,
            use_clip_search=True,
            work_device=device,
            return_w_hat=False,
        )
        for suf, t in emb_tensors.items():
            writer.add(f"{embed_key_base}.{suf}", t)
        vq8_modules.append(embed_key_base)
        print(f"  [embed_tokens] VQ8 G={group_size} rel_err={emb_err:.3e}", flush=True)
    else:
        writer.add(f"{embed_key_base}.weight", emb_w_cpu.to(torch.float16))
        unquant_modules.append(embed_key_base)
        unquant_modules.append("embed_tokens")
        print(f"  [embed_tokens] kept FP16 (UVA offload / RTN control)", flush=True)

    del emb_w_cpu
    torch.cuda.empty_cache()

    # 2. Stream all transformer layers 0 .. n_layers-1
    extra_ple_weight_map: dict[str, str] = {}
    for li in range(n_layers):
        t_l = time.time()
        layer = _build_layer_module(family, text_cfg, li)
        layer_prefix = f"{lang_prefix}layers.{li}."
        _load_submodule_weights(
            layer,
            reader,
            layer_prefix,
            device,
            torch.float32,
            cpu_substrings=("ple_embedding.ngram_embedding",),
        )
        if family == "qwen4_exp":
            _wrap_q4s_cpu_ple_embedding(layer, device, reader=reader, layer_prefix=layer_prefix)
        layer.eval()

        # Identify quantizable nn.Linear modules in this layer
        lin_mods: dict[str, nn.Linear] = {}
        for sub_name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear):
                lin_mods[sub_name] = mod

        # Accumulate exact input Hessians H = (1/N) X^T X on GPU if calibrating
        hessians: dict[str, torch.Tensor] = {}
        h_counts: dict[str, int] = {}
        hooks = []

        # Q4S MoE expert Hessian accumulators (per-expert gu [2048,2048] + dn [512,512])
        experts_mod = getattr(getattr(layer, "mlp", None), "experts", None)
        exp_h_gu: torch.Tensor | None = None
        exp_h_dn: torch.Tensor | None = None
        exp_counts: torch.Tensor | None = None
        exp_h_shared: torch.Tensor | None = None
        exp_shared_cnt = 0

        if use_calib:
            for sub_name, mod in lin_mods.items():
                if _decide_linear_scheme(
                    family, preset, li, sub_name, mod.in_features, group_size, policy
                ) is None:
                    continue
                k = mod.in_features
                hessians[sub_name] = torch.zeros((k, k), dtype=torch.float32, device=device)
                h_counts[sub_name] = 0

                def _make_hook(nm: str):
                    def _hook(_m, inp, _out):
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                        nt = x.shape[0]
                        if nt == 0:
                            return
                        hessians[nm].addmm_(x.T, x)
                        h_counts[nm] += nt

                    return _hook

                hooks.append(mod.register_forward_hook(_make_hook(sub_name)))

            if experts_mod is not None and hasattr(experts_mod, "gate_up_proj"):
                n_exp = int(experts_mod.num_experts)
                h_dim = int(experts_mod.hidden_dim)
                i_dim = int(experts_mod.intermediate_dim)
                # Keep per-expert Hessians in CPU FP32 (256 * 16MB = 4GB for gu, 256MB for dn)
                exp_h_gu = torch.zeros((n_exp, h_dim, h_dim), dtype=torch.float32, device="cpu")
                exp_h_dn = torch.zeros((n_exp, i_dim, i_dim), dtype=torch.float32, device="cpu")
                exp_counts = torch.zeros((n_exp,), dtype=torch.long, device="cpu")
                exp_h_shared = torch.zeros((h_dim, h_dim), dtype=torch.float32, device=device)

                orig_exp_fwd = experts_mod.forward

                def _calib_exp_fwd(hidden_states, top_k_index, top_k_weights):
                    nonlocal exp_shared_cnt
                    hs = hidden_states.detach().float()
                    exp_h_shared.addmm_(hs.T, hs)
                    exp_shared_cnt += hs.shape[0]
                    # Run exact expert forward while capturing per-expert Hessians
                    final_hs = torch.zeros_like(hidden_states)
                    expert_mask = F.one_hot(top_k_index, num_classes=n_exp + 1).permute(2, 1, 0)
                    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                    for e_t in expert_hit:
                        e_idx = int(e_t[0].item())
                        if e_idx >= n_exp:
                            continue
                        top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                        cur = hidden_states[token_idx]
                        cur_f = cur.float()
                        exp_h_gu[e_idx] += (cur_f.T @ cur_f).cpu()
                        exp_counts[e_idx] += cur_f.shape[0]
                        gate, up = F.linear(cur, experts_mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                        inter = experts_mod.act_fn(gate) * up
                        inter_f = inter.float()
                        exp_h_dn[e_idx] += (inter_f.T @ inter_f).cpu()
                        out_e = F.linear(inter, experts_mod.down_proj[e_idx])
                        out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                        final_hs.index_add_(0, token_idx, out_e.to(final_hs.dtype))
                    return final_hs

                experts_mod.forward = _calib_exp_fwd  # type: ignore[method-assign]

            # Calibration pass through unmodified BF16 (FP32) layer
            for i in range(len(states_cpu)):
                h_in = states_cpu[i].to(device, dtype=torch.float32)
                _ = _run_layer_forward(
                    family,
                    text_cfg,
                    layer,
                    li,
                    h_in,
                    rotary,
                    input_ids_cpu=ids_cpu[i] if family == "qwen4_exp" else None,
                )

            for hk in hooks:
                hk.remove()
            if experts_mod is not None and hasattr(experts_mod, "gate_up_proj"):
                experts_mod.forward = orig_exp_fwd  # type: ignore[method-assign]

            for nm in list(hessians.keys()):
                if h_counts[nm] > 0:
                    hessians[nm].mul_(1.0 / h_counts[nm])

        # Quantize every linear module in this layer
        layer_metrics: dict[str, Any] = {"layer": li, "linears": {}}
        quantized_param_names: set[str] = set()

        for sub_name, mod in lin_mods.items():
            full_base = f"{layer_prefix}{sub_name}"
            scheme = _decide_linear_scheme(
                family, preset, li, sub_name, mod.in_features, group_size, policy
            )
            if scheme is None:
                continue
            H_m = hessians.get(sub_name)
            tensors, w_hat, rel_err = quantize_matrix_volta(
                mod.weight.data,
                scheme,
                group_size=group_size,
                H=H_m,
                use_gptq=policy["use_gptq"],
                use_clip_search=policy["use_clip_search"],
            )
            # Sensitivity-guided dynamic promotion of high-error Muse-Glimmer `mlp.down_proj` to VQ8!
            thresh = float(policy.get("promote_down_rel_thresh", 0.0))
            if (
                scheme == "vq6"
                and sub_name == "mlp.down_proj"
                and thresh > 0.0
                and rel_err > thresh
            ):
                tensors8, w_hat8, rel_err8 = quantize_matrix_volta(
                    mod.weight.data,
                    "vq8",
                    group_size=group_size,
                    H=H_m,
                    use_gptq=policy["use_gptq"],
                    use_clip_search=policy["use_clip_search"],
                )
                scheme = "vq8"
                tensors, w_hat, rel_err = tensors8, w_hat8, rel_err8

            for suf, t in tensors.items():
                writer.add(f"{full_base}.{suf}", t)
            if scheme == "vq8":
                vq8_modules.append(full_base)
            else:
                vq6_modules.append(full_base)
            mod.weight.data.copy_(w_hat)
            quantized_param_names.add(f"{sub_name}.weight")
            layer_metrics["linears"][sub_name] = {"scheme": scheme, "rel_err": round(rel_err, 6)}

        # Quantize Q4S routed MoE experts (3D fused gate_up_proj & down_proj)
        if experts_mod is not None and hasattr(experts_mod, "gate_up_proj"):
            n_exp = int(experts_mod.num_experts)
            h_dim = int(experts_mod.hidden_dim)
            i_dim = int(experts_mod.intermediate_dim)
            w13_scheme = policy["expert_w13"]
            w2_scheme = (
                "vq8"
                if li in policy["boundary_expert_w2_vq8"]
                else policy["expert_w2"]
            )
            expert_schemes_record[f"layer_{li}_w13"] = w13_scheme
            expert_schemes_record[f"layer_{li}_w2"] = w2_scheme

            H_sh = (exp_h_shared / max(exp_shared_cnt, 1)) if exp_h_shared is not None else None

            w13_pack, err_w13_mean = quantize_experts_batched_volta(
                experts_mod.gate_up_proj.data,
                w13_scheme,
                group_size=group_size,
                H_cpu=exp_h_gu if use_calib else None,
                counts=exp_counts if use_calib else None,
                H_shared=H_sh if use_calib else None,
                alpha_shrink=256.0,
                use_gptq=policy["use_gptq"],
                use_clip_search=policy["use_clip_search"],
                batch_size=32,
            )
            w2_pack, err_w2_mean = quantize_experts_batched_volta(
                experts_mod.down_proj.data,
                w2_scheme,
                group_size=group_size,
                H_cpu=exp_h_dn if use_calib else None,
                counts=exp_counts if use_calib else None,
                H_shared=None,
                min_cnt=32,
                use_gptq=policy["use_gptq"],
                use_clip_search=policy["use_clip_search"],
                batch_size=64,
            )

            for suf, t in w13_pack.items():
                writer.add(f"{layer_prefix}mlp.experts.gate_up_proj.{suf}", t)
            for suf, t in w2_pack.items():
                writer.add(f"{layer_prefix}mlp.experts.down_proj.{suf}", t)
            quantized_param_names.add("mlp.experts.gate_up_proj")
            quantized_param_names.add("mlp.experts.down_proj")
            layer_metrics["experts"] = {
                "w13_scheme": w13_scheme,
                "w13_mean_rel_err": round(err_w13_mean, 6),
                "w2_scheme": w2_scheme,
                "w2_mean_rel_err": round(err_w2_mean, 6),
            }

        # Write all remaining unquantized params (norms, biases, conv1d, HC, routers, etc.)
        for pname, param in layer.named_parameters():
            if pname in quantized_param_names:
                continue
            full_key = f"{layer_prefix}{pname}"
            if "ple_embedding.ngram_embedding" in pname:
                if reader.has(full_key):
                    src_shard = reader.weight_map[full_key]
                    dst_shard = out_dir / f"ple_src_{src_shard}"
                    if not dst_shard.exists():
                        os.symlink(str((model_dir / src_shard).resolve()), str(dst_shard))
                    extra_ple_weight_map[full_key] = dst_shard.name
                else:
                    # 128-part sharded PLE ngram_embedding.shard_0..127.weight:
                    # Symlink pure-PLE shards (0 extra bytes), and copy ONLY PLE tensors out of
                    # any mixed shard (e.g. shard 11) so vLLM's *.safetensors glob never sees
                    # stale BF16 non-PLE weights!
                    shard_keys_by_file: dict[str, list[str]] = {}
                    for wk, wf in reader.weight_map.items():
                        shard_keys_by_file.setdefault(wf, []).append(wk)
                    part_idx = 0
                    while True:
                        sk = f"{layer_prefix}ple.ple_embedding.ngram_embedding.shard_{part_idx}.weight"
                        if not reader.has(sk):
                            break
                        src_shard = reader.weight_map[sk]
                        is_pure_ple = all(
                            "ple_embedding.ngram_embedding.shard_" in k
                            for k in shard_keys_by_file.get(src_shard, ())
                        )
                        if is_pure_ple:
                            dst_shard = out_dir / f"ple_src_{src_shard}"
                            if not dst_shard.exists():
                                os.symlink(str((model_dir / src_shard).resolve()), str(dst_shard))
                            extra_ple_weight_map[sk] = dst_shard.name
                        else:
                            writer.add(sk, reader.get(sk))
                        part_idx += 1
                continue
            # Preserve exact checkpoint dtype (BF16 -> FP16 for Volta FP16 serving; keep F32 for A_log/dt_bias)
            raw_orig_dt = reader.get(full_key).dtype if reader.has(full_key) else torch.float16
            if raw_orig_dt == torch.float32:
                out_dt = torch.float32
            elif raw_orig_dt in (torch.bfloat16, torch.float16):
                out_dt = torch.float16
            else:
                out_dt = raw_orig_dt
            writer.add(full_key, param.data.to(out_dt))

        # Also preserve any persistent buffers stored in the source checkpoint (e.g. Q4S PLE hash buffers)
        for bname, buf in layer.named_buffers():
            full_key = f"{layer_prefix}{bname}"
            if reader.has(full_key):
                raw_b = reader.get(full_key)
                writer.add(full_key, raw_b)

        # Sequential error propagation: propagate calibration states through QUANTIZED layer
        if use_calib:
            for i in range(len(states_cpu)):
                h_in = states_cpu[i].to(device, dtype=torch.float32)
                h_out = _run_layer_forward(
                    family,
                    text_cfg,
                    layer,
                    li,
                    h_in,
                    rotary,
                    input_ids_cpu=ids_cpu[i] if family == "qwen4_exp" else None,
                )
                states_cpu[i] = h_out.to(torch.float16).cpu()

        report_layers.append(layer_metrics)
        down_info = layer_metrics["linears"].get("mlp.down_proj") or layer_metrics.get("experts")
        print(
            f"  [quantize] L{li:02d}/{n_layers-1} done ({time.time()-t_l:.1f}s) | {down_info}",
            flush=True,
        )

        del layer, hessians, exp_h_gu, exp_h_dn, exp_h_shared
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Final norm / HC mixer + lm_head
    norm_prefix = (
        f"{lang_prefix}norm."
        if family == "muse_glimmer"
        else f"{lang_prefix}hyper_connection_mixer."
    )
    _load_submodule_weights(final_norm, reader, norm_prefix, device, torch.float32)
    final_norm.eval()
    for pname, param in final_norm.named_parameters():
        full_key = f"{norm_prefix}{pname}"
        raw_dt = reader.get(full_key).dtype if reader.has(full_key) else torch.float16
        out_dt = torch.float32 if raw_dt == torch.float32 else torch.float16
        writer.add(full_key, param.data.to(out_dt))

    H_lm: torch.Tensor | None = None
    if use_calib:
        h_dim = int(text_cfg.hidden_size)
        H_lm = torch.zeros((h_dim, h_dim), dtype=torch.float32, device=device)
        n_tok_lm = 0
        for i in range(len(states_cpu)):
            h_f = final_norm(states_cpu[i].to(device, dtype=torch.float32)).reshape(-1, h_dim)
            H_lm.addmm_(h_f.T, h_f)
            n_tok_lm += h_f.shape[0]
        H_lm.mul_(1.0 / max(n_tok_lm, 1))

    if reader.has("lm_head.weight"):
        lm_w_cpu = reader.get("lm_head.weight")
        lm_scheme = "vq6" if preset == "volta_q6_rtn" else "vq8"
        lm_tensors, _, lm_err = quantize_matrix_volta(
            lm_w_cpu,
            lm_scheme,
            group_size=group_size,
            H=H_lm,
            use_gptq=policy["use_gptq"],
            use_clip_search=policy["use_clip_search"],
            work_device=device,
            return_w_hat=False,
        )
        del lm_w_cpu
        for suf, t in lm_tensors.items():
            writer.add(f"lm_head.{suf}", t)
        if lm_scheme == "vq8":
            vq8_modules.append("lm_head")
        else:
            vq6_modules.append("lm_head")
        print(f"  [lm_head] {lm_scheme.upper()} G={group_size} rel_err={lm_err:.3e}", flush=True)

    # Optional self-contained quantized vision shard symlink (e.g. Muse-Glimmer native int4 vision)
    if args.vision_safetensors:
        vis_src = Path(args.vision_safetensors).resolve()
        if not vis_src.is_file():
            raise FileNotFoundError(f"vision_safetensors not found: {vis_src}")
        vis_dst = out_dir / "vision_int4.safetensors"
        if vis_dst.exists() or vis_dst.is_symlink():
            vis_dst.unlink()
        os.symlink(str(vis_src), str(vis_dst))
        vis_prefixes = (
            "vision_tower.",
            "vision_adapter.",
            "vision_projection.",
            "model.vision_tower.",
            "model.vision_adapter.",
            "model.vision_projection.",
            "model.vision_encoder.",
            "vision_encoder.",
            "model.perception_emb_norm.",
            "perception_emb_norm.",
            "model.visual.",
            "visual.",
        )
        with safe_open(str(vis_src), framework="pt", device="cpu") as vf:
            n_vis = 0
            for vk in vf.keys():
                if vk.startswith(vis_prefixes):
                    extra_ple_weight_map[vk] = vis_dst.name
                    n_vis += 1
        print(f"  [vision] linked {vis_src.name} -> {vis_dst.name} ({n_vis} vision tensors)", flush=True)

    reader.close()
    writer.finalize(extra_weight_map=extra_ple_weight_map or None)

    # 4. Copy tokenizer / metadata & write config.json with quantization_config
    for meta_name in (
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "image_processor_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ):
        src_p = model_dir / meta_name
        if src_p.is_file():
            shutil.copy2(str(src_p), str(out_dir / meta_name))

    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if family == "qwen4_exp":
        # Normalize official HF `qwen4_moe` -> NEUROMANCE / transformers 5.25 `qwen4_exp`
        if str(cfg_dict.get("model_type", "")).lower() == "qwen4_moe":
            cfg_dict["model_type"] = "qwen4_exp"
            cfg_dict["architectures"] = ["Qwen4ExpForConditionalGeneration"]
        elif str(cfg_dict.get("model_type", "")).lower() == "qwen4_moe_text":
            cfg_dict["model_type"] = "qwen4_exp_text"
            cfg_dict["architectures"] = ["Qwen4ExpForCausalLM"]
        if isinstance(cfg_dict.get("text_config"), dict):
            tc = cfg_dict["text_config"]
            if str(tc.get("model_type", "")).lower() == "qwen4_moe_text":
                tc["model_type"] = "qwen4_exp_text"
            tc["dtype"] = "float16"
            tc.setdefault("num_nextn_predict_layers", int(tc.get("mtp_num_hidden_layers", 1)))
    quant_cfg = {
        "quant_method": "volta_q68",
        "preset": preset,
        "default_scheme": policy["default_scheme"],
        "group_size": group_size,
        "vq8_modules": sorted(set(vq8_modules)),
        "vq6_modules": sorted(set(vq6_modules)),
        "modules_to_not_convert": sorted(set(unquant_modules)),
        "expert_schemes": expert_schemes_record,
    }
    cfg_dict["quantization_config"] = quant_cfg
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    # Save quantization audit report
    n_vq8 = len(set(vq8_modules))
    n_vq6 = len(set(vq6_modules))
    report = {
        "model": str(model_dir),
        "out_dir": str(out_dir),
        "family": family,
        "preset": preset,
        "group_size": group_size,
        "total_written_gib": round(writer.total_bytes / (1024.0**3), 3),
        "n_vq8_modules": n_vq8,
        "n_vq6_modules": n_vq6,
        "elapsed_s": round(time.time() - t0, 1),
        "layers": report_layers,
    }
    (out_dir / "volta_q68_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[quantize] COMPLETE -> {out_dir} | {writer.total_bytes / (1024.0**3):.2f} GiB | "
        f"vq8={n_vq8} vq6={n_vq6} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="VoltaQ68 offline GPTQ/imatrix quantizer & BF16 Gold eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("collect-bf16-eval")
    p_bf.add_argument("--model", required=True)
    p_bf.add_argument("--prompts", required=True)
    p_bf.add_argument("--out", required=True)
    p_bf.add_argument("--label", default="BF16-Gold")
    p_bf.add_argument("--top-k", type=int, default=20)
    p_bf.add_argument("--device", default="cuda:0")

    p_q = sub.add_parser("quantize")
    p_q.add_argument("--model", required=True)
    p_q.add_argument("--out-dir", required=True)
    p_q.add_argument("--preset", choices=["volta_q68", "volta_q8", "volta_q6_rtn"], default="volta_q68")
    p_q.add_argument("--group-size", type=int, choices=[32, 64], default=64)
    p_q.add_argument("--calib-jsonl", default="/data/r2_work/prompts/prompts_q4_r2_diverse_topup.jsonl")
    p_q.add_argument("--calib-samples", type=int, default=256)
    p_q.add_argument("--calib-seq-len", type=int, default=1024)
    p_q.add_argument("--calib-batch-size", type=int, default=1)
    p_q.add_argument("--vision-safetensors", default=None)
    p_q.add_argument("--device", default="cuda:0")

    args = ap.parse_args()
    if args.cmd == "collect-bf16-eval":
        cmd_collect_bf16_eval(args)
    else:
        cmd_quantize(args)


if __name__ == "__main__":
    main()
