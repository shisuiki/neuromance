#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 2 Comprehensive 8-Process Multi-GPU Real-Weight Qwen4-35B-A3B EP8 (E_local=32) vs DP2xEP4 (E_local=64).

Runs 8 separate OS worker processes (1 GPU per process, zero GIL contention, real cudaIpcMemHandle
exchange via `ep8_p2p.init_multiprocess_ep8`, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`!)
— matching real vLLM DP2 x TP4-Attn + EP8-MoE execution 1-to-1!
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

import q4sfuse.ep4_moe as nv_moe
import q4sfuse.ep4_moe_gguf as gg_moe
import q4sfuse.ep8_p2p as ep8_p2p

H = 2048
I = 512
SH_I = 128
E_TOTAL = 256
TOPK = 8
NGPU = 8

# Measured in Step 1: all-4-pairs full-duplex BW = 45.59 GB/s (4x8+2x16) vs 51.64 GB/s (8x8 ideal).
PLX8764_BW_RATIO = 45.59 / 51.64

GGUF_PATH = "/data/models/Qwen4-35B-A3B-Uncensored-GGUF/AD-Q6_K-Repair/Qwen4-35B-A3B-Uncensored-AD-Q6_K-Repair-00001-of-00002.gguf"
VQ8_DIR = "/data/models/Qwen4-35B-A3B-VoltaQ8"
NVFP4_DIR = "/data/models/Qwen4-35B-A3B-NVFP4"


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    na, nb = af.norm(), bf.norm()
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    return float(torch.dot(af, bf) / (na * nb))


# ===========================================================================
# Real Weight Loaders (each worker loads ONLY its needed slice!)
# ===========================================================================
def load_gguf_shard(layer_idx: int, rank: int, ep_size: int) -> dict[str, Any]:
    import gguf

    reader = gguf.GGUFReader(GGUF_PATH)
    prefix = f"blk.{layer_idx}."
    tensors = {}
    qtypes = {}
    for t in reader.tensors:
        if t.name.startswith(prefix + "ffn_"):
            short = t.name[len(prefix):]
            tensors[short] = t.data
            qtypes[short] = int(t.tensor_type)

    lane = rank % 4
    ep_rank = lane if ep_size == 4 else rank
    e_local = E_TOTAL // ep_size
    lo, hi = ep_rank * e_local, (ep_rank + 1) * e_local
    s0, s1 = lane * SH_I, (lane + 1) * SH_I

    gate_w = torch.from_numpy(np.array(tensors["ffn_gate_inp.weight"], copy=True)).reshape(E_TOTAL, H).half()
    sh_gate_w = torch.from_numpy(np.array(tensors["ffn_gate_inp_shexp.weight"], copy=True)).reshape(1, H).half()

    def _raw_slice(name: str, n_rows: int) -> torch.Tensor:
        raw = tensors[name]
        # Avoid copying all 256 experts: view raw mmap bytes and slice [lo:hi]!
        u8 = np.asarray(raw, dtype=np.uint8).reshape(E_TOTAL, n_rows, -1)
        return torch.from_numpy(np.array(u8[lo:hi], copy=True))

    w_gate_raw = _raw_slice("ffn_gate_exps.weight", I)
    w_up_raw = _raw_slice("ffn_up_exps.weight", I)
    w_down_raw = _raw_slice("ffn_down_exps.weight", H)

    sh_g = np.asarray(tensors["ffn_gate_shexp.weight"], dtype=np.uint8).reshape(I, -1)
    sh_u = np.asarray(tensors["ffn_up_shexp.weight"], dtype=np.uint8).reshape(I, -1)
    sh_d = np.asarray(tensors["ffn_down_shexp.weight"], dtype=np.uint8).reshape(H, -1)

    return {
        "kind": "gguf",
        "w13_qtype": qtypes["ffn_gate_exps.weight"],
        "w2_qtype": qtypes["ffn_down_exps.weight"],
        "gate_w": gate_w,
        "sh_gate_w": sh_gate_w,
        "w_gate_raw": w_gate_raw,
        "w_up_raw": w_up_raw,
        "w_down_raw": w_down_raw,
        "sh_gate_raw": torch.from_numpy(np.array(sh_g[s0:s1], copy=True)),
        "sh_up_raw": torch.from_numpy(np.array(sh_u[s0:s1], copy=True)),
        "sh_down_raw": torch.from_numpy(np.array(sh_d[:, (s0 // 32) * 34 : (s1 // 32) * 34], copy=True)),
    }


def load_vq8_shard(rank: int, ep_size: int) -> dict[str, Any]:
    from safetensors import safe_open

    lane = rank % 4
    ep_rank = lane if ep_size == 4 else rank
    e_local = E_TOTAL // ep_size
    lo, hi = ep_rank * e_local, (ep_rank + 1) * e_local
    s0, s1 = lane * SH_I, (lane + 1) * SH_I

    st_path = os.path.join(VQ8_DIR, "model-00001-of-00009.safetensors")
    p = "model.language_model.layers.0.mlp."
    with safe_open(st_path, framework="pt", device="cpu") as f:
        return {
            "kind": "vq8",
            "gate_w": f.get_tensor(p + "gate.weight").half().contiguous(),
            "sh_gate_w": f.get_tensor(p + "shared_expert_gate.weight").half().reshape(1, H).contiguous(),
            "w13_q": f.get_slice(p + "experts.gate_up_proj.vq_q8")[lo:hi].contiguous(),
            "w13_d": f.get_slice(p + "experts.gate_up_proj.vq_d")[lo:hi].half().contiguous(),
            "w2_q": f.get_slice(p + "experts.down_proj.vq_q8")[lo:hi].contiguous(),
            "w2_d": f.get_slice(p + "experts.down_proj.vq_d")[lo:hi].half().contiguous(),
            "sh_g_q": f.get_slice(p + "shared_expert.gate_proj.vq_q8")[s0:s1].contiguous(),
            "sh_g_d": f.get_slice(p + "shared_expert.gate_proj.vq_d")[s0:s1].half().contiguous(),
            "sh_u_q": f.get_slice(p + "shared_expert.up_proj.vq_q8")[s0:s1].contiguous(),
            "sh_u_d": f.get_slice(p + "shared_expert.up_proj.vq_d")[s0:s1].half().contiguous(),
            "sh_d_q": f.get_slice(p + "shared_expert.down_proj.vq_q8")[:, s0:s1].contiguous(),
            "sh_d_d": f.get_slice(p + "shared_expert.down_proj.vq_d")[:, s0 // 64 : s1 // 64].half().contiguous(),
        }


def load_nvfp4_shard(rank: int, ep_size: int) -> dict[str, Any]:
    from safetensors import safe_open

    lane = rank % 4
    ep_rank = lane if ep_size == 4 else rank
    e_local = E_TOTAL // ep_size
    lo, hi = ep_rank * e_local, (ep_rank + 1) * e_local
    s0, s1 = lane * SH_I, (lane + 1) * SH_I

    idx = json.load(open(os.path.join(NVFP4_DIR, "model.safetensors.index.json")))["weight_map"]
    p = "model.language_model.layers.0.mlp."
    files = {}

    def _get(k: str) -> torch.Tensor:
        fn = idx[k]
        if fn not in files:
            files[fn] = safe_open(os.path.join(NVFP4_DIR, fn), framework="pt", device="cpu")
        return files[fn].get_tensor(k)

    gate_w = _get(p + "gate.weight").half().contiguous()
    sh_gate_w = _get(p + "shared_expert_gate.weight").half().reshape(1, H).contiguous()
    sh_g_w = _get(p + "shared_expert.gate_proj.weight")
    sh_u_w = _get(p + "shared_expert.up_proj.weight")
    sh_d_w = _get(p + "shared_expert.down_proj.weight")
    if sh_g_w.dtype in (torch.float16, torch.bfloat16, torch.float32):
        sh_g_f16 = sh_g_w[s0:s1].half().contiguous()
        sh_u_f16 = sh_u_w[s0:s1].half().contiguous()
        sh_d_f16 = sh_d_w[:, s0:s1].half().contiguous()
    else:
        sg = _get(p + "shared_expert.gate_proj.weight_scale").float()
        su = _get(p + "shared_expert.up_proj.weight_scale").float()
        sd = _get(p + "shared_expert.down_proj.weight_scale").float()
        sh_g_f16 = (sh_g_w[s0:s1].float() * sg).half().contiguous()
        sh_u_f16 = (sh_u_w[s0:s1].float() * su).half().contiguous()
        sh_d_f16 = (sh_d_w[:, s0:s1].float() * sd).half().contiguous()

    w13_codes = torch.empty((e_local, 2 * I, H // 2), dtype=torch.uint8)
    w13_scales = torch.empty((e_local, 2 * I, H // 16), dtype=torch.uint8)
    g13_t = torch.empty((e_local, 2), dtype=torch.float32)
    w2_codes = torch.empty((e_local, H, I // 2), dtype=torch.uint8)
    w2_scales = torch.empty((e_local, H, I // 16), dtype=torch.uint8)
    g2_t = torch.empty((e_local,), dtype=torch.float32)

    for le in range(e_local):
        e = lo + le
        ep = f"{p}experts.{e}."
        w13_codes[le, :I] = _get(ep + "gate_proj.weight").view(torch.uint8)
        w13_codes[le, I:] = _get(ep + "up_proj.weight").view(torch.uint8)
        w13_scales[le, :I] = _get(ep + "gate_proj.weight_scale").view(torch.uint8)
        w13_scales[le, I:] = _get(ep + "up_proj.weight_scale").view(torch.uint8)
        g13_t[le, 0] = _get(ep + "gate_proj.weight_scale_2").float().reshape(())
        g13_t[le, 1] = _get(ep + "up_proj.weight_scale_2").float().reshape(())
        w2_codes[le] = _get(ep + "down_proj.weight").view(torch.uint8)
        w2_scales[le] = _get(ep + "down_proj.weight_scale").view(torch.uint8)
        g2_t[le] = _get(ep + "down_proj.weight_scale_2").float().reshape(())

    return {
        "kind": "nvfp4",
        "gate_w": gate_w,
        "sh_gate_w": sh_gate_w,
        "sh_g_f16": sh_g_f16,
        "sh_u_f16": sh_u_f16,
        "sh_d_f16": sh_d_f16,
        "w13_codes": w13_codes,
        "w13_scales": w13_scales,
        "g13_t": g13_t,
        "w2_codes": w2_codes,
        "w2_scales": w2_scales,
        "g2_t": g2_t,
    }


class RankMoEShard:
    def __init__(self, rank: int, ep_size: int, wdata: dict[str, Any]):
        self.rank = rank
        self.dev = torch.device(f"cuda:{rank}")
        self.ep_size = ep_size
        self.lane = rank % 4
        self.kind = wdata["kind"]
        self.ep_rank = self.lane if ep_size == 4 else rank
        self.e_local = E_TOTAL // ep_size
        self.expert_lo = self.ep_rank * self.e_local
        self.expert_hi = self.expert_lo + self.e_local

        self.gate_w = wdata["gate_w"].to(self.dev).contiguous()
        self.sh_gt_w = wdata["sh_gate_w"].to(self.dev).contiguous()

        if self.kind == "gguf":
            self.w13_qtype = wdata["w13_qtype"]
            self.w2_qtype = wdata["w2_qtype"]
            self.sh_mode = gg_moe.SH_MODE_Q8_0
            sh_gu_raw = torch.cat([wdata["sh_gate_raw"], wdata["sh_up_raw"]], dim=0).to(self.dev).contiguous()
            self.sh_gu_q, self.sh_gu_d = gg_moe.repack_q8_0_raw_to_split(sh_gu_raw)
            self.sh_dn_q, self.sh_dn_d = gg_moe.repack_q8_0_raw_to_split(wdata["sh_down_raw"].to(self.dev).contiguous())
            self.sh_gu_f16 = (self.sh_gu_q.float().view(2 * SH_I, H // 32, 32) * self.sh_gu_d.float().unsqueeze(-1)).view(2 * SH_I, H).half().contiguous()
            self.sh_dn_f16 = (self.sh_dn_q.float().view(H, SH_I // 32, 32) * self.sh_dn_d.float().unsqueeze(-1)).view(H, SH_I).half().contiguous()
            if self.w13_qtype == gg_moe.QTYPE_Q8_0:
                self.w13_p0 = torch.empty((self.e_local, 2 * I, H), dtype=torch.int8, device=self.dev)
                self.w13_d = torch.empty((self.e_local, 2 * I, H // 32), dtype=torch.float16, device=self.dev)
                self.w13_p1 = self.w13_p2 = None
                self.w2_p0 = torch.empty((self.e_local, H, I), dtype=torch.int8, device=self.dev)
                self.w2_d = torch.empty((self.e_local, H, I // 32), dtype=torch.float16, device=self.dev)
                self.w2_p1 = self.w2_p2 = None
                for le in range(self.e_local):
                    gg_moe.repack_q8_0_raw_to_tiled(wdata["w_gate_raw"][le].to(self.dev), self.w13_p0[le, :I], self.w13_d[le, :I])
                    gg_moe.repack_q8_0_raw_to_tiled(wdata["w_up_raw"][le].to(self.dev), self.w13_p0[le, I:], self.w13_d[le, I:])
                    gg_moe.repack_q8_0_raw_to_tiled(wdata["w_down_raw"][le].to(self.dev), self.w2_p0[le], self.w2_d[le])
            else:
                self.w13_p0 = torch.empty((self.e_local, 2 * I, H // 2), dtype=torch.uint8, device=self.dev)
                self.w13_p1 = torch.empty((self.e_local, 2 * I, H // 4), dtype=torch.uint8, device=self.dev)
                self.w13_p2 = torch.empty((self.e_local, 2 * I, H // 16), dtype=torch.int8, device=self.dev)
                self.w13_d = torch.empty((self.e_local, 2 * I, H // 256), dtype=torch.float16, device=self.dev)
                self.w2_p0 = torch.empty((self.e_local, H, I // 2), dtype=torch.uint8, device=self.dev)
                self.w2_p1 = torch.empty((self.e_local, H, I // 4), dtype=torch.uint8, device=self.dev)
                self.w2_p2 = torch.empty((self.e_local, H, I // 16), dtype=torch.int8, device=self.dev)
                self.w2_d = torch.empty((self.e_local, H, I // 256), dtype=torch.float16, device=self.dev)
                for le in range(self.e_local):
                    gg_moe.repack_q6_k_raw_to_tiled(
                        wdata["w_gate_raw"][le].to(self.dev),
                        self.w13_p0[le, :I], self.w13_p1[le, :I], self.w13_p2[le, :I], self.w13_d[le, :I],
                    )
                    gg_moe.repack_q6_k_raw_to_tiled(
                        wdata["w_up_raw"][le].to(self.dev),
                        self.w13_p0[le, I:], self.w13_p1[le, I:], self.w13_p2[le, I:], self.w13_d[le, I:],
                    )
                    gg_moe.repack_q6_k_raw_to_tiled(
                        wdata["w_down_raw"][le].to(self.dev),
                        self.w2_p0[le], self.w2_p1[le], self.w2_p2[le], self.w2_d[le],
                    )
            gg_moe.preallocate_ep4_route_scratch(self.dev, max_tokens=4096)
            gg_moe.preallocate_ep4_gguf_prefill_scratch(self.dev, e_local=self.e_local, max_tokens=4096)
            gg_moe.preallocate_ep4_gguf_fused_scratch(self.dev)

        elif self.kind == "vq8":
            self.w13_qtype = gg_moe.QTYPE_VQ8_G64
            self.w2_qtype = gg_moe.QTYPE_VQ8_G64
            self.sh_mode = gg_moe.SH_MODE_VQ8_G64
            self.sh_gu_q = torch.cat([wdata["sh_g_q"], wdata["sh_u_q"]], dim=0).to(self.dev).contiguous()
            self.sh_gu_d = torch.cat([wdata["sh_g_d"], wdata["sh_u_d"]], dim=0).to(self.dev).contiguous()
            self.sh_dn_q = wdata["sh_d_q"].to(self.dev).contiguous()
            self.sh_dn_d = wdata["sh_d_d"].to(self.dev).contiguous()
            self.sh_gu_f16 = (self.sh_gu_q.float().view(2 * SH_I, H // 64, 64) * self.sh_gu_d.float().unsqueeze(-1)).view(2 * SH_I, H).half().contiguous()
            self.sh_dn_f16 = (self.sh_dn_q.float().view(H, SH_I // 64, 64) * self.sh_dn_d.float().unsqueeze(-1)).view(H, SH_I).half().contiguous()
            self.w13_p0 = torch.empty((self.e_local, 2 * I, H), dtype=torch.int8, device=self.dev)
            self.w13_d = torch.empty((self.e_local, 2 * I, H // 64), dtype=torch.float16, device=self.dev)
            self.w13_p1 = self.w13_p2 = None
            self.w2_p0 = torch.empty((self.e_local, H, I), dtype=torch.int8, device=self.dev)
            self.w2_d = torch.empty((self.e_local, H, I // 64), dtype=torch.float16, device=self.dev)
            self.w2_p1 = self.w2_p2 = None
            for le in range(self.e_local):
                gg_moe.repack_vq8_split_to_tiled(wdata["w13_q"][le].to(self.dev), wdata["w13_d"][le].to(self.dev), self.w13_p0[le], self.w13_d[le])
                gg_moe.repack_vq8_split_to_tiled(wdata["w2_q"][le].to(self.dev), wdata["w2_d"][le].to(self.dev), self.w2_p0[le], self.w2_d[le])
            gg_moe.preallocate_ep4_route_scratch(self.dev, max_tokens=4096)
            gg_moe.preallocate_ep4_gguf_prefill_scratch(self.dev, e_local=self.e_local, max_tokens=4096)
            gg_moe.preallocate_ep4_gguf_fused_scratch(self.dev)

        else:  # nvfp4
            self.sh_gu_f16 = torch.cat([wdata["sh_g_f16"], wdata["sh_u_f16"]], dim=0).to(self.dev).contiguous()
            self.sh_dn_f16 = wdata["sh_d_f16"].to(self.dev).contiguous()
            self.w13_qpn = torch.empty((self.e_local, 2 * I, H // 2), dtype=torch.uint8, device=self.dev)
            self.s13_qpn = torch.empty((self.e_local, 2 * I, H // 16), dtype=torch.uint8, device=self.dev)
            self.w2_qpn = torch.empty((self.e_local, H, I // 2), dtype=torch.uint8, device=self.dev)
            self.s2_qpn = torch.empty((self.e_local, H, I // 16), dtype=torch.uint8, device=self.dev)
            for le in range(self.e_local):
                qc13, qs13 = nv_moe._qpn_prepack(wdata["w13_codes"][le].to(self.dev), wdata["w13_scales"][le].to(self.dev))
                self.w13_qpn[le].copy_(qc13.view(2 * I, H // 2))
                self.s13_qpn[le].copy_(qs13.view(2 * I, H // 16))
                qc2, qs2 = nv_moe._qpn_prepack(wdata["w2_codes"][le].to(self.dev), wdata["w2_scales"][le].to(self.dev))
                self.w2_qpn[le].copy_(qc2.view(H, I // 2))
                self.s2_qpn[le].copy_(qs2.view(H, I // 16))
            self.g13_t = wdata["g13_t"].to(self.dev).contiguous()
            self.g2_t = wdata["g2_t"].to(self.dev).contiguous()
            nv_moe.preallocate_ep4_route_scratch(self.dev, max_tokens=4096)
            nv_moe.preallocate_ep4_prefill_scratch(self.dev, e_local=self.e_local, max_tokens=4096)
            nv_moe.preallocate_ep4_moe_fused_scratch(self.dev)

    def routed_weight_bytes(self) -> int:
        if self.kind in ("gguf", "vq8"):
            ts = [self.w13_p0, self.w13_p1, self.w13_p2, self.w13_d, self.w2_p0, self.w2_p1, self.w2_p2, self.w2_d]
        else:
            ts = [self.w13_qpn, self.s13_qpn, self.g13_t, self.w2_qpn, self.s2_qpn, self.g2_t]
        return sum(t.numel() * t.element_size() for t in ts if t is not None)

    def run_shared_f16(self, x: torch.Tensor) -> torch.Tensor:
        gu = torch.mm(x, self.sh_gu_f16.t())
        g, u = gu[:, :SH_I], gu[:, SH_I:]
        act = (F.silu(g.float()) * u.float()).half()
        dn = torch.mm(act, self.sh_dn_f16.t())
        sig = torch.sigmoid(torch.mm(x.float(), self.sh_gt_w.float().t())).half()
        return (dn * sig).contiguous()

    def run_local_moe(self, x: torch.Tensor, m_shared: int, out: torch.Tensor | None = None) -> torch.Tensor:
        m = int(x.shape[0])
        if m == 0:
            return out if out is not None else torch.empty((0, H), dtype=torch.float16, device=self.dev)

        if m <= 8 and (m_shared == 0 or m_shared == m):
            if self.kind in ("gguf", "vq8"):
                if m_shared == m:
                    return gg_moe.ep4_gguf_moe_fused_cuda(
                        x, self.gate_w,
                        self.w13_qtype, self.w13_p0, self.w13_p1, self.w13_p2, self.w13_d,
                        self.w2_qtype, self.w2_p0, self.w2_p1, self.w2_p2, self.w2_d,
                        self.expert_lo, self.expert_hi,
                        sh_mode=self.sh_mode,
                        sh_gu_w=self.sh_gu_q, sh_gu_d=self.sh_gu_d,
                        sh_dn_w=self.sh_dn_q, sh_dn_d=self.sh_dn_d,
                        sh_gt_w=self.sh_gt_w, out=out,
                    )
                return gg_moe.ep4_gguf_moe_fused_cuda(
                    x, self.gate_w,
                    self.w13_qtype, self.w13_p0, self.w13_p1, self.w13_p2, self.w13_d,
                    self.w2_qtype, self.w2_p0, self.w2_p1, self.w2_p2, self.w2_d,
                    self.expert_lo, self.expert_hi, out=out,
                )
            else:
                if m_shared == m:
                    return nv_moe.ep4_nvfp4_moe_fused_cuda(
                        x, self.gate_w,
                        self.w13_qpn, self.s13_qpn, self.g13_t,
                        self.w2_qpn, self.s2_qpn, self.g2_t,
                        self.expert_lo, self.expert_hi,
                        sh_gu_w=self.sh_gu_f16, sh_dn_w=self.sh_dn_f16, sh_gt_w=self.sh_gt_w,
                        out=out,
                    )
                return nv_moe.ep4_nvfp4_moe_fused_cuda(
                    x, self.gate_w,
                    self.w13_qpn, self.s13_qpn, self.g13_t,
                    self.w2_qpn, self.s2_qpn, self.g2_t,
                    self.expert_lo, self.expert_hi, out=out,
                )

        if m <= 8 and 0 < m_shared < m:
            y = self.run_local_moe(x, 0, out=out)
            y[:m_shared].add_(self.run_shared_f16(x[:m_shared]))
            return y

        sh_out = self.run_shared_f16(x[:m_shared]) if m_shared > 0 else None
        logits = torch.mm(x, self.gate_w.t(), out_dtype=torch.float32)
        if self.kind in ("gguf", "vq8"):
            ids, wts, _s2d, perm, gids, goff, _lc = gg_moe.select_and_route_ep4_cuda(
                logits, self.expert_lo, self.expert_hi, topk=TOPK, return_local_counts=False
            )
            return gg_moe.run_gguf_experts_prefill_cuda(
                x,
                self.w13_qtype, self.w13_p0, self.w13_p1, self.w13_p2, self.w13_d,
                self.w2_qtype, self.w2_p0, self.w2_p1, self.w2_p2, self.w2_d,
                ids, wts, precomputed_route=(perm, gids, goff),
                combine=True, shared_out=sh_out, out=out,
            )
        else:
            ids, wts, _s2d, perm, gids, goff, _lc = nv_moe.select_and_route_ep4_cuda(
                logits, self.expert_lo, self.expert_hi, topk=TOPK, return_local_counts=False
            )
            res = nv_moe.run_nvfp4_experts_prefill_cuda(
                x,
                self.w13_qpn, self.s13_qpn, self.g13_t,
                self.w2_qpn, self.s2_qpn, self.g2_t,
                ids, wts, precomputed_route=(perm, gids, goff),
                combine=True, shared_out=sh_out,
            )
            if out is not None:
                out.copy_(res)
                return out
            return res


def worker_main(rank: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29678"
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=NGPU)

    # Real multi-process CUDA IPC handle exchange (with expandable_segments:True active!)
    ext = ep8_p2p.init_multiprocess_ep8(dist.group.WORLD, rank, rank)
    b = rank // 4
    dev = torch.device(f"cuda:{rank}")
    all_out: dict[str, Any] = {}

    try:
        # ------------------------------------------------------------------
        # PHASE 1: Multi-process IPC Parity + CUDA Graph + Raw Collective
        # ------------------------------------------------------------------
        if rank == 0:
            print("\n" + "=" * 102)
            print("PHASE 1: 8-PROCESS CUDA-IPC PARITY (expandable_segments=True), CUDA GRAPH, & RAW COLLECTIVE")
            print("=" * 102)

        parity_cases = [
            ("Col-LP (1,0)", 1, 0),
            ("Col-LP (1,1)", 1, 1),
            ("Col-LP (2,3)", 2, 3),
            ("Col-LP (3,0)", 3, 0),
            ("Row-LP (4,4)", 4, 4),
            ("Row-LP (5,7)", 5, 7),
            ("Row-LP (8,0)", 8, 0),
            ("Row-LP (8,8)", 8, 8),
            ("Row-LP (32,32)", 32, 32),
            ("Row-LP (64,64)", 64, 64),
            ("Row-LP (128,128)", 128, 128),
            ("CE (512,0)", 512, 0),
            ("CE (512,512)", 512, 512),
            ("CE (2048,0)", 2048, 0),
            ("CE (1024,1024)", 1024, 1024),
            ("Mix CE+LP (512,16)", 512, 16),
            ("Mix CE+LP (2048,16)", 2048, 16),
            ("Mix LP+CE (16,2048)", 16, 2048),
        ]
        for name, m0, m1 in parity_cases:
            torch.manual_seed(1234 + m0 * 31 + m1)
            x0_cpu = (torch.randn(m0, H) * 0.5).half() if m0 > 0 else None
            x1_cpu = (torch.randn(m1, H) * 0.5).half() if m1 > 0 else None
            y0_parts = [(torch.randn(m0, H) * 0.25).half() for _ in range(8)] if m0 > 0 else None
            y1_parts = [(torch.randn(m1, H) * 0.25).half() for _ in range(8)] if m1 > 0 else None

            ms = m0 if b == 0 else m1
            mr = m1 if b == 0 else m0
            xl = (x0_cpu if b == 0 else x1_cpu).to(dev).contiguous() if ms > 0 else None
            xr = torch.empty((mr, H), dtype=torch.float16, device=dev) if mr > 0 else None
            yl = (y0_parts[rank] if b == 0 else y1_parts[rank]).to(dev).contiguous() if ms > 0 else None
            yr = (y1_parts[rank] if b == 0 else y0_parts[rank]).to(dev).contiguous() if mr > 0 else None
            yf = torch.empty((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None

            dist.barrier()
            ext.ep8_dispatch(xl, xr, ms, mr, rank)
            ext.ep8_combine(yl, yr, yf, ms, mr, rank)
            torch.cuda.synchronize(rank)

            d_err = 0.0
            c_err = 0.0
            if mr > 0:
                ref_x = x1_cpu if b == 0 else x0_cpu
                d_err = float((xr.cpu() - ref_x).abs().max())
            if ms > 0:
                ref_y = sum(p.float() for p in (y0_parts if b == 0 else y1_parts)).half()
                c_err = float((yf.cpu() - ref_y).abs().max())
            errs = [None] * NGPU
            dist.all_gather_object(errs, (d_err, c_err))
            if rank == 0:
                md = max(e[0] for e in errs)
                mc = max(e[1] for e in errs)
                assert md == 0.0 and mc <= 2e-2, f"{name} FAIL: md={md} mc={mc}"
                print(f"  [PASS] {name:20s} | disp_err={md:.6f}  comb_err={mc:.6f}")

        # 8-process CUDA Graph capture + 50x replay (global capture mode!)
        for m_cg in (8, 32):
            torch.manual_seed(999 + m_cg)
            x0_cpu = (torch.randn(m_cg, H) * 0.5).half()
            x1_cpu = (torch.randn(m_cg, H) * 0.5).half()
            y0_p = [(torch.randn(m_cg, H) * 0.25).half() for _ in range(8)]
            y1_p = [(torch.randn(m_cg, H) * 0.25).half() for _ in range(8)]
            xl = (x0_cpu if b == 0 else x1_cpu).to(dev).contiguous()
            xr = torch.empty((m_cg, H), dtype=torch.float16, device=dev)
            yl = (y0_p[rank] if b == 0 else y1_p[rank]).to(dev).contiguous()
            yr = (y1_p[rank] if b == 0 else y0_p[rank]).to(dev).contiguous()
            yf = torch.empty((m_cg, H), dtype=torch.float16, device=dev)

            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                for _ in range(2):
                    ext.ep8_dispatch(xl, xr, m_cg, m_cg, rank)
                    ext.ep8_combine(yl, yr, yf, m_cg, m_cg, rank)
            s.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                ext.ep8_dispatch(xl, xr, m_cg, m_cg, rank)
                ext.ep8_combine(yl, yr, yf, m_cg, m_cg, rank)
            dist.barrier()
            t0 = time.perf_counter()
            with torch.cuda.stream(s):
                for _ in range(50):
                    g.replay()
            s.synchronize()
            torch.cuda.synchronize(rank)
            dist.barrier()
            cg_us = (time.perf_counter() - t0) * 1e6 / 50.0
            d_err = float((xr.cpu() - (x1_cpu if b == 0 else x0_cpu)).abs().max())
            ref_y = sum(p.float() for p in (y0_p if b == 0 else y1_p)).half()
            c_err = float((yf.cpu() - ref_y).abs().max())
            errs = [None] * NGPU
            dist.all_gather_object(errs, (d_err, c_err, cg_us))
            if rank == 0:
                md = max(e[0] for e in errs)
                mc = max(e[1] for e in errs)
                mus = max(e[2] for e in errs)
                assert md == 0.0 and mc <= 2e-2
                print(f"  [PASS] 8-proc CUDA-Graph 50x replay M=({m_cg},{m_cg}) | disp={md:.6f} comb={mc:.6f} | {mus:.2f} us/L ({mus*0.04:.2f} ms/40L)")

        # Raw collective shootout (8 separate OS processes, ZERO GIL contention!)
        regimes = [
            ("Single B=1 K=0  (1,0)", 1, 0),
            ("Single B=1 K=3  (4,0)", 4, 0),
            ("Single B=1 K=7  (8,0)", 8, 0),
            ("Single B=4 K=3  (16,0)", 16, 0),
            ("Single B=8 K=3  (32,0)", 32, 0),
            ("Single B=16 K=3 (64,0)", 64, 0),
            ("Dual   B=2 K=0  (1,1)", 1, 1),
            ("Dual   B=2 K=3  (4,4)", 4, 4),
            ("Dual   B=2 K=7  (8,8)", 8, 8),
            ("Dual   B=8 K=3  (16,16)", 16, 16),
            ("Dual   B=16 K=3 (32,32)", 32, 32),
            ("Dual   B=32 K=3 (64,64)", 64, 64),
            ("Dual   B=64 K=3 (128,128)", 128, 128),
            ("Single PF (512,0)", 512, 0),
            ("Single PF (2048,0)", 2048, 0),
            ("Dual   PF (512,512)", 512, 512),
            ("Dual   PF (1024,1024)", 1024, 1024),
            ("Mixed  PF+Dec (512,16)", 512, 16),
            ("Mixed  PF+Dec (2048,16)", 2048, 16),
        ]

        if rank == 0:
            print("\n  Raw Collective Timing (8 separate OS processes, 40-layer scaled):")
            print(f"  {'Regime (M0, M1)':25s} | {'EP4 AR4(us)':>11s} {'40L(ms)':>8s} | {'EP8 D+C(us)':>11s} {'40L(ms)':>8s} | {'Net +us/L':>9s} {'Net +40L':>9s} | {'8x8 +40L':>9s}")

        raw_results = {}
        for name, m0, m1 in regimes:
            mmax = max(m0, m1)
            iters = 160 if mmax <= 64 else (80 if mmax <= 512 else 40)
            warm = 20
            ms = m0 if b == 0 else m1
            mr = m1 if b == 0 else m0
            xl = torch.randn((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None
            xr = torch.empty((mr, H), dtype=torch.float16, device=dev) if mr > 0 else None
            yl = torch.randn((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None
            yr = torch.randn((mr, H), dtype=torch.float16, device=dev) if mr > 0 else None
            yf = torch.empty((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None

            # EP4 AR4 (CUDA-graphed for mmax <= 128 to eliminate Python launch jitter!)
            s_raw = torch.cuda.Stream(device=dev)
            if mmax <= 128:
                if ms > 0:
                    with torch.cuda.stream(s_raw):
                        for _ in range(warm):
                            ext.nv2_allreduce_4gpu(yl, yf, rank)
                    s_raw.synchronize()
                    dist.barrier()
                    g4_cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g4_cg, stream=s_raw):
                        ext.nv2_allreduce_4gpu(yl, yf, rank)
                    s_raw.synchronize()
                    dist.barrier()
                    t0 = time.perf_counter()
                    with torch.cuda.stream(s_raw):
                        for _ in range(iters):
                            g4_cg.replay()
                    s_raw.synchronize()
                    us4 = (time.perf_counter() - t0) * 1e6 / iters
                    del g4_cg
                else:
                    dist.barrier()
                    dist.barrier()
                    us4 = 0.0
                g4 = [0.0] * NGPU
                dist.all_gather_object(g4, us4)

                with torch.cuda.stream(s_raw):
                    for _ in range(warm):
                        ext.ep8_dispatch(xl, xr, ms, mr, rank)
                        ext.ep8_combine(yl, yr, yf, ms, mr, rank)
                s_raw.synchronize()
                dist.barrier()
                g8_cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g8_cg, stream=s_raw):
                    ext.ep8_dispatch(xl, xr, ms, mr, rank)
                    ext.ep8_combine(yl, yr, yf, ms, mr, rank)
                s_raw.synchronize()
                dist.barrier()
                t0 = time.perf_counter()
                with torch.cuda.stream(s_raw):
                    for _ in range(iters):
                        g8_cg.replay()
                s_raw.synchronize()
                us8 = (time.perf_counter() - t0) * 1e6 / iters
                del g8_cg
                g8 = [0.0] * NGPU
                dist.all_gather_object(g8, us8)
                torch.cuda.synchronize(rank)
            else:
                for _ in range(warm):
                    if ms > 0:
                        ext.nv2_allreduce_4gpu(yl, yf, rank)
                torch.cuda.synchronize(rank)
                dist.barrier()
                t0 = time.perf_counter()
                for _ in range(iters):
                    if ms > 0:
                        ext.nv2_allreduce_4gpu(yl, yf, rank)
                torch.cuda.synchronize(rank)
                us4 = (time.perf_counter() - t0) * 1e6 / iters
                g4 = [0.0] * NGPU
                dist.all_gather_object(g4, us4)

                # EP8 D+C
                for _ in range(warm):
                    ext.ep8_dispatch(xl, xr, ms, mr, rank)
                    ext.ep8_combine(yl, yr, yf, ms, mr, rank)
                torch.cuda.synchronize(rank)
                dist.barrier()
                t0 = time.perf_counter()
                for _ in range(iters):
                    ext.ep8_dispatch(xl, xr, ms, mr, rank)
                    ext.ep8_combine(yl, yr, yf, ms, mr, rank)
                torch.cuda.synchronize(rank)
                us8 = (time.perf_counter() - t0) * 1e6 / iters
                g8 = [0.0] * NGPU
                dist.all_gather_object(g8, us8)

            if rank == 0:
                t4 = max(g4)
                t8 = max(g8)
                net = t8 - t4
                net8x8 = net * PLX8764_BW_RATIO if mmax >= 32 else net
                print(
                    f"  {name:25s} | {t4:11.2f} {t4*0.04:8.2f} | {t8:11.2f} {t8*0.04:8.2f} | "
                    f"{net:+9.2f} {net*0.04:+8.2f}ms | {net8x8*0.04:+8.2f}ms"
                )
                raw_results[name] = {
                    "m0": m0, "m1": m1, "ep4_ar_us": t4, "ep8_dc_us": t8,
                    "net_us": net, "net_8x8_us": net8x8,
                }
        all_out["raw_p2p"] = raw_results

        # ------------------------------------------------------------------
        # PHASE 2: Real-Weight Qwen4-35B-A3B MoE Benchmark (4 formats!)
        # ------------------------------------------------------------------
        torch.manual_seed(2026)
        x0_pool = (torch.randn((2048, H)) * 0.7).half()
        x1_pool = (torch.randn((2048, H)) * 0.7).half()

        format_specs = [
            ("ad_q6k_layer3", "AD-Q6_K-Repair Layer 3 (Q6_K routed, Q8_0 shared)", lambda r, ep: load_gguf_shard(3, r, ep)),
            ("ad_q80_layer0", "AD-Q6_K-Repair Layer 0 (Q8_0 routed, Q8_0 shared)", lambda r, ep: load_gguf_shard(0, r, ep)),
            ("voltaq8_layer0", "VoltaQ8 Layer 0 (VQ8_G64 routed & shared)", lambda r, ep: load_vq8_shard(r, ep)),
            ("nvfp4_layer0", "NVFP4 Layer 0 (QPN NVFP4 routed, FP16 shared)", lambda r, ep: load_nvfp4_shard(r, ep)),
        ]

        for fkey, label, loader in format_specs:
            dist.barrier()
            t_ld = time.perf_counter()
            ep4_s = RankMoEShard(rank, 4, loader(rank, 4))
            ep8_s = RankMoEShard(rank, 8, loader(rank, 8))
            torch.cuda.synchronize(rank)
            dist.barrier()
            ep4_gb = ep4_s.routed_weight_bytes() * 40 / (1024 ** 3)
            ep8_gb = ep8_s.routed_weight_bytes() * 40 / (1024 ** 3)
            saved_gb = ep4_gb - ep8_gb

            if rank == 0:
                print("\n" + "=" * 114)
                print(f"PHASE 2: REAL-WEIGHT Qwen4-35B-A3B MoE — {label}")
                print("=" * 114)
                print(
                    f"  Parallel 8-proc load+repack in {time.perf_counter()-t_ld:.1f}s | "
                    f"40L routed weights/GPU: EP4={ep4_gb:.2f} GB -> EP8={ep8_gb:.2f} GB (SAVED +{saved_gb:.2f} GB/GPU!)"
                )

            # Exact Parity EP8 vs EP4
            for m0, m1 in [(1, 0), (8, 0), (4, 4), (8, 8), (32, 32), (512, 16)]:
                ms = m0 if b == 0 else m1
                mr = m1 if b == 0 else m0
                xl = (x0_pool[:m0] if b == 0 else x1_pool[:m1]).to(dev).contiguous() if ms > 0 else None
                yf4 = torch.empty((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None
                dist.barrier()
                if ms > 0:
                    yp4 = ep4_s.run_local_moe(xl, ms)
                    ext.nv2_allreduce_4gpu(yp4, yf4, rank)
                torch.cuda.synchronize(rank)

                m_tot = ms + mr
                x_all = torch.empty((m_tot, H), dtype=torch.float16, device=dev)
                if ms > 0:
                    x_all[:ms].copy_(xl)
                xr_v = x_all[ms:] if mr > 0 else None
                y_all = torch.empty((m_tot, H), dtype=torch.float16, device=dev)
                yf8 = torch.empty((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None
                dist.barrier()
                if ms > 0 and mr == 0:
                    ext.ep8_dispatch(xl, None, ms, 0, rank)
                    ep8_s.run_local_moe(xl, ms, out=y_all)
                    ext.ep8_combine(y_all, None, yf8, ms, 0, rank)
                elif ms == 0 and mr > 0:
                    ext.ep8_dispatch(None, xr_v, 0, mr, rank)
                    ep8_s.run_local_moe(xr_v, 0, out=y_all)
                    ext.ep8_combine(None, y_all, None, 0, mr, rank)
                else:
                    ext.ep8_dispatch(xl, xr_v, ms, mr, rank)
                    ep8_s.run_local_moe(x_all, ms, out=y_all)
                    ext.ep8_combine(y_all[:ms], y_all[ms:], yf8, ms, mr, rank)
                torch.cuda.synchronize(rank)

                my_cos = cos_sim(yf8, yf4) if ms > 0 else 1.0
                my_err = float((yf8 - yf4).abs().max()) if ms > 0 else 0.0
                res = [None] * NGPU
                dist.all_gather_object(res, (my_cos, my_err))
                if rank == 0:
                    mc = min(x[0] for x in res)
                    me = max(x[1] for x in res)
                    assert mc > 0.9999, f"{label} M=({m0},{m1}) PARITY FAIL cos={mc:.6f} err={me:.5f}"
                    print(f"  [PARITY PASS] M=({m0:4d},{m1:2d}) | cos={mc:.7f}  max_abs_err={me:.5f}")

            if rank == 0:
                print(
                    f"\n  {'Regime (M0, M1)':25s} | {'EP4 40L':>8s} | {'EP8 40L':>8s} | {'Speedup':>8s} | "
                    f"{'EP8_8x8':>8s} {'Spd_8x8':>8s} | {'EP4_B1_dec':>10s} {'EP8_B1_dec':>10s}"
                )
                print("  " + "-" * 108)

            rows = []
            for name, m0, m1 in regimes:
                mmax = max(m0, m1)
                use_cg = (mmax <= 128)
                iters = 100 if mmax <= 32 else (60 if mmax <= 128 else (20 if mmax <= 512 else 10))
                warm = 6 if use_cg else (10 if mmax <= 128 else 4)
                ms = m0 if b == 0 else m1
                mr = m1 if b == 0 else m0
                xl = (x0_pool[:m0] if b == 0 else x1_pool[:m1]).to(dev).contiguous() if ms > 0 else None
                x_all = torch.empty((ms + mr, H), dtype=torch.float16, device=dev)
                if ms > 0:
                    x_all[:ms].copy_(xl)
                xr_v = x_all[ms:] if mr > 0 else None
                y_p4 = torch.empty((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None
                y_f4 = torch.empty((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None
                y_a8 = torch.empty((ms + mr, H), dtype=torch.float16, device=dev)
                y_f8 = torch.empty((ms, H), dtype=torch.float16, device=dev) if ms > 0 else None
                yl_v = y_a8[:ms] if ms > 0 else None
                yr_v = y_a8[ms:] if mr > 0 else None

                def _ep4_step():
                    if ms > 0:
                        ep4_s.run_local_moe(xl, ms, out=y_p4)
                        ext.nv2_allreduce_4gpu(y_p4, y_f4, rank)

                def _ep8_step():
                    if ms > 0 and mr == 0:
                        ext.ep8_dispatch(xl, None, ms, 0, rank)
                        ep8_s.run_local_moe(xl, ms, out=y_a8)
                        ext.ep8_combine(y_a8, None, y_f8, ms, 0, rank)
                    elif ms == 0 and mr > 0:
                        ext.ep8_dispatch(None, xr_v, 0, mr, rank)
                        ep8_s.run_local_moe(xr_v, 0, out=y_a8)
                        ext.ep8_combine(None, y_a8, None, 0, mr, rank)
                    else:
                        ext.ep8_dispatch(xl, xr_v, ms, mr, rank)
                        ep8_s.run_local_moe(x_all, ms, out=y_a8)
                        ext.ep8_combine(yl_v, yr_v, y_f8, ms, mr, rank)

                def _ep8_comp_step():
                    if ms > 0 and mr == 0:
                        ep8_s.run_local_moe(xl, ms, out=y_a8)
                    elif ms == 0 and mr > 0:
                        ep8_s.run_local_moe(xr_v, 0, out=y_a8)
                    else:
                        ep8_s.run_local_moe(x_all, ms, out=y_a8)

                if use_cg:
                    s_cg = torch.cuda.Stream(device=dev)

                    def _time_cg(step_fn, skip_capture=False) -> float:
                        if skip_capture:
                            dist.barrier()
                            dist.barrier()
                            return 0.0
                        with torch.cuda.stream(s_cg):
                            for _ in range(warm):
                                step_fn()
                        s_cg.synchronize()
                        dist.barrier()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=s_cg):
                            step_fn()
                        s_cg.synchronize()
                        dist.barrier()
                        t0 = time.perf_counter()
                        with torch.cuda.stream(s_cg):
                            for _ in range(iters):
                                g.replay()
                        s_cg.synchronize()
                        dt = (time.perf_counter() - t0) * 1e6 / iters
                        del g
                        torch.cuda.synchronize(rank)
                        return dt

                    us4 = _time_cg(_ep4_step, skip_capture=(ms == 0))
                    g4 = [0.0] * NGPU
                    dist.all_gather_object(g4, us4)

                    us8 = _time_cg(_ep8_step)
                    g8 = [0.0] * NGPU
                    dist.all_gather_object(g8, us8)

                    usc = _time_cg(_ep8_comp_step)
                    gc = [0.0] * NGPU
                    dist.all_gather_object(gc, usc)
                else:
                    # Eager timing for large prefill (M >= 512, GPU-bound 25-80ms)
                    for _ in range(warm):
                        _ep4_step()
                    torch.cuda.synchronize(rank)
                    dist.barrier()
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ep4_step()
                    torch.cuda.synchronize(rank)
                    us4 = (time.perf_counter() - t0) * 1e6 / iters
                    g4 = [0.0] * NGPU
                    dist.all_gather_object(g4, us4)

                    for _ in range(warm):
                        _ep8_step()
                    torch.cuda.synchronize(rank)
                    dist.barrier()
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ep8_step()
                    torch.cuda.synchronize(rank)
                    us8 = (time.perf_counter() - t0) * 1e6 / iters
                    g8 = [0.0] * NGPU
                    dist.all_gather_object(g8, us8)

                    dist.barrier()
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ep8_comp_step()
                    torch.cuda.synchronize(rank)
                    usc = (time.perf_counter() - t0) * 1e6 / iters
                    gc = [0.0] * NGPU
                    dist.all_gather_object(gc, usc)

                if rank == 0:
                    ep4_b0 = max(g4[:4]) * 0.04
                    ep4_b1 = max(g4[4:]) * 0.04
                    ep4_ms = max(ep4_b0, ep4_b1)
                    ep8_b0 = max(g8[:4]) * 0.04
                    ep8_b1 = max(g8[4:]) * 0.04
                    ep8_ms = max(ep8_b0, ep8_b1)
                    ep8_comp = max(gc) * 0.04
                    ep8_comm = max(0.0, ep8_ms - ep8_comp)
                    ep8_8x8 = ep8_comp + ep8_comm * (PLX8764_BW_RATIO if mmax >= 32 else 1.0)
                    spd = ep4_ms / ep8_ms
                    spd8 = ep4_ms / ep8_8x8
                    b1s4 = f"{ep4_b1:8.2f}ms" if m1 > 0 else "      idle"
                    b1s8 = f"{ep8_b1:8.2f}ms" if m1 > 0 else "   (helps)"
                    print(
                        f"  {name:25s} | {ep4_ms:7.2f}ms | {ep8_ms:7.2f}ms | {spd:7.2f}x | "
                        f"{ep8_8x8:7.2f}ms {spd8:7.2f}x | {b1s4:>10s} {b1s8:>10s}"
                    )
                    rows.append({
                        "name": name, "m0": m0, "m1": m1,
                        "ep4_ms": ep4_ms, "ep4_b0_ms": ep4_b0, "ep4_b1_ms": ep4_b1,
                        "ep8_ms": ep8_ms, "ep8_b0_ms": ep8_b0, "ep8_b1_ms": ep8_b1,
                        "ep8_comp_ms": ep8_comp, "ep8_comm_ms": ep8_comm,
                        "ep8_8x8_ms": ep8_8x8, "speedup": spd, "speedup_8x8": spd8,
                    })

            all_out[fkey] = {
                "label": label,
                "ep4_routed_gb_40l": ep4_gb,
                "ep8_routed_gb_40l": ep8_gb,
                "saved_gb_per_gpu": saved_gb,
                "rows": rows,
            }
            del ep4_s, ep8_s
            torch.cuda.empty_cache()

        if rank == 0:
            print("\n" + "=" * 114)
            print("EXACT 40-LAYER WEIGHTED LIVE PRODUCTION MODEL: AD-Q6_K-Repair (30 x Q6_K + 10 x Q8_0)")
            print("=" * 114)
            r6 = all_out["ad_q6k_layer3"]["rows"]
            r8 = all_out["ad_q80_layer0"]["rows"]
            v4 = 0.75 * all_out["ad_q6k_layer3"]["ep4_routed_gb_40l"] + 0.25 * all_out["ad_q80_layer0"]["ep4_routed_gb_40l"]
            v8 = 0.75 * all_out["ad_q6k_layer3"]["ep8_routed_gb_40l"] + 0.25 * all_out["ad_q80_layer0"]["ep8_routed_gb_40l"]
            print(f"  40L routed weights/GPU: EP4={v4:.2f} GB -> EP8={v8:.2f} GB (SAVED +{v4 - v8:.2f} GB/GPU!)")
            print(f"  {'Regime (M0, M1)':25s} | {'EP4 40L':>8s} | {'EP8 40L':>8s} | {'Speedup':>8s} | {'EP8_8x8':>8s} {'Spd_8x8':>8s} | {'Delta ms':>9s}")
            print("  " + "-" * 92)
            wrows = []
            for a, bb in zip(r6, r8):
                e4 = 0.75 * a["ep4_ms"] + 0.25 * bb["ep4_ms"]
                e8 = 0.75 * a["ep8_ms"] + 0.25 * bb["ep8_ms"]
                e88 = 0.75 * a["ep8_8x8_ms"] + 0.25 * bb["ep8_8x8_ms"]
                print(
                    f"  {a['name']:25s} | {e4:7.2f}ms | {e8:7.2f}ms | {e4/e8:7.2f}x | "
                    f"{e88:7.2f}ms {e4/e88:7.2f}x | {e8 - e4:+8.2f}ms"
                )
                wrows.append({
                    "name": a["name"], "m0": a["m0"], "m1": a["m1"],
                    "ep4_ms": e4, "ep8_ms": e8, "ep8_8x8_ms": e88,
                    "speedup": e4 / e8, "speedup_8x8": e4 / e88,
                })
            all_out["ad_q6k_repair_weighted_40l"] = {
                "ep4_routed_gb_40l": v4, "ep8_routed_gb_40l": v8,
                "saved_gb_per_gpu": v4 - v8, "rows": wrows,
            }
            out_path = "/data/1cat/work/ep8_bench/step2_moe_ep8_results.json"
            with open(out_path, "w") as f:
                json.dump(all_out, f, indent=2)
            print(f"\nSaved full JSON results to {out_path}")
    finally:
        ep8_p2p.cleanup_slabs()
        dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker_main, nprocs=NGPU, join=True)
