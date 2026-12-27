# SPDX-License-Identifier: Apache-2.0
"""Standalone GPU verification & parity self-tests for q4sfuse modules.

Extracted from `qsa_nvfp4.py`, `dfly2.py`, `ep4_moe.py`, and `fp8_dense.py` to keep
production runtime modules lean while preserving 100% backward-compatible lazy forwarding
entry points on every original module.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


# =============================================================================
# 1. QSA NVFP4 KV Self-Test (`qsa_nvfp4.verify_parity_unit_test`)
# =============================================================================


def _ref_sparse_attention_fp32(
    q_fp16: torch.Tensor,
    k_all_fp32: torch.Tensor,
    v_all_fp32: torch.Tensor,
    indices: torch.Tensor | None,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    scale: float,
    *,
    gate_fp16: torch.Tensor | None = None,
    dense_short_context: bool = False,
    lse_base2: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 reference for sparse/dense QSA attention with sigmoid gate & LSE."""
    m, h_q, d = q_fp16.shape
    device = q_fp16.device
    out = torch.zeros((m, h_q, d), dtype=torch.float32, device=device)
    lse = torch.full((m, h_q), float("-inf"), dtype=torch.float32, device=device)
    q_f = q_fp16.float()
    g_f = gate_fp16.view(m, h_q, d).float() if gate_fp16 is not None else None

    for row in range(m):
        req = int(token_to_req[row].item())
        pos = int(positions[row].item())
        if req < 0 or req >= lengths.numel() or pos < 0:
            continue
        sl = int(lengths[req].item())
        max_tok = min(sl - 1, pos)
        if max_tok < 0:
            continue
        if dense_short_context:
            toks = torch.arange(0, max_tok + 1, dtype=torch.long, device=device)
        else:
            assert indices is not None
            raw_idx = indices[row].long()
            toks = raw_idx[(raw_idx >= 0) & (raw_idx <= max_tok)]
        if toks.numel() == 0:
            continue
        k_sel = k_all_fp32[req, toks]
        v_sel = v_all_fp32[req, toks]
        logits = torch.matmul(q_f[row], k_sel.t()) * scale
        row_lse_e = torch.logsumexp(logits, dim=-1)
        lse[row] = row_lse_e / math.log(2.0) if lse_base2 else row_lse_e
        probs = torch.softmax(logits, dim=-1)
        o_row = torch.matmul(probs, v_sel)
        if g_f is not None:
            o_row = o_row.half().float() * torch.sigmoid(g_f[row])
        out[row] = o_row
    return out, lse


def _sqnr_and_cos(ref: torch.Tensor, approx: torch.Tensor) -> tuple[float, float]:
    r = ref.float().reshape(-1)
    a = approx.float().reshape(-1)
    sig_pow = float(torch.mean(r * r).item())
    err_pow = float(torch.mean((r - a) ** 2).item())
    sqnr_db = 10.0 * math.log10(sig_pow / max(err_pow, 1e-30))
    cos = float(F.cosine_similarity(r.unsqueeze(0), a.unsqueeze(0)).item())
    return sqnr_db, cos


def verify_qsa_nvfp4_parity(
    device: str | torch.device = "cuda:0",
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full NVFP4 SQNR, prep_write, sparse/dense attention, Pool Mode, and CUDA-graph tests."""
    from . import qsa_nvfp4 as qsa

    dev = torch.device(device)
    ext = qsa.nvfp4_ext()
    torch.manual_seed(42)
    results: dict[str, Any] = {}

    # 1. NVFP4 Quantization Round-Trip SQNR & Cosine Similarity
    n_tok = 4096
    block_size = 512
    num_blocks = n_tok // block_size
    kv_nvfp4 = torch.empty((num_blocks, 2, block_size, 144), dtype=torch.uint8, device=dev)
    kv_gscale = torch.ones((num_blocks, block_size, 2), dtype=torch.float32, device=dev)

    k_orig = torch.randn((n_tok, 1, 256), dtype=torch.float16, device=dev) * 1.5
    v_orig = torch.randn((n_tok, 1, 256), dtype=torch.float16, device=dev) * 2.5
    k_orig[:, :, 0] *= 8.0
    v_orig[:, :, 7] *= 15.0
    k_orig[0] = torch.randn((1, 256), dtype=torch.float16, device=dev) * 1e-3
    v_orig[0] = torch.randn((1, 256), dtype=torch.float16, device=dev) * 500.0
    k_orig[1].zero_()
    v_orig[1].zero_()

    slots = torch.arange(n_tok, dtype=torch.int64, device=dev)
    slots_with_pad = torch.cat([slots, torch.tensor([-1, -1], dtype=torch.int64, device=dev)])
    k_pad = torch.cat([k_orig, torch.ones((2, 1, 256), dtype=torch.float16, device=dev)], dim=0)
    v_pad = torch.cat([v_orig, torch.ones((2, 1, 256), dtype=torch.float16, device=dev)], dim=0)
    ext.q4s_nvfp4_kv_write(k_pad, v_pad, slots_with_pad, kv_nvfp4, kv_gscale)

    k_deq = torch.empty((n_tok, 256), dtype=torch.float16, device=dev)
    v_deq = torch.empty((n_tok, 256), dtype=torch.float16, device=dev)
    ext.q4s_nvfp4_dequant_slots_fp16(slots, kv_nvfp4, kv_gscale, k_deq, v_deq)

    k_sqnr, k_cos = _sqnr_and_cos(k_orig[:, 0], k_deq)
    v_sqnr, v_cos = _sqnr_and_cos(v_orig[:, 0], v_deq)
    assert k_cos > 0.995, f"NVFP4 K cosine similarity {k_cos:.6f} <= 0.995"
    assert v_cos > 0.995, f"NVFP4 V cosine similarity {v_cos:.6f} <= 0.995"
    assert torch.all(k_deq[1] == 0) and torch.all(v_deq[1] == 0), "Zero vector did not round-trip to 0"
    results["quant"] = {
        "k_sqnr_db": round(k_sqnr, 3),
        "k_cos": round(k_cos, 6),
        "v_sqnr_db": round(v_sqnr, 3),
        "v_cos": round(v_cos, 6),
    }
    if verbose:
        qsa.log.info(
            "verify_parity[quant]: K SQNR=%.2f dB cos=%.6f | V SQNR=%.2f dB cos=%.6f",
            k_sqnr,
            k_cos,
            v_sqnr,
            v_cos,
        )

    # 2. Fused q4s_nvfp4_prep_write Parity vs PyTorch GemmaRMSNorm + NeoX RoPE
    m_prep = 16
    h_q = 4
    rotary_dim = 64
    raw_qkv = torch.randn((m_prep, (h_q + 1) * 512), dtype=torch.float16, device=dev)
    q_w = torch.randn((256,), dtype=torch.float16, device=dev) * 0.2
    k_w = torch.randn((256,), dtype=torch.float16, device=dev) * 0.2
    pos_prep = torch.randint(0, 1024, (m_prep,), dtype=torch.int64, device=dev)
    theta = torch.arange(0, rotary_dim // 2, device=dev, dtype=torch.float32)
    inv_freq = 1.0 / (10000000.0 ** (2.0 * theta / rotary_dim))
    freqs = torch.outer(torch.arange(1024, device=dev, dtype=torch.float32), inv_freq)
    cos_sin_f32 = torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()
    slots_prep = torch.arange(m_prep, dtype=torch.int64, device=dev)

    q_gate = raw_qkv[:, : h_q * 512].view(m_prep, h_q, 2, 256)
    q_raw = q_gate[:, :, 0, :].float()
    k_raw = raw_qkv[:, h_q * 512 : h_q * 512 + 256].float()
    v_raw = raw_qkv[:, h_q * 512 + 256 : h_q * 512 + 512]

    def _gemma_rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x * inv * (1.0 + w.float())).half().float()

    def _neox_rope(x: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
        hr = cs.shape[1] // 2
        c = cs[pos, :hr]
        s = cs[pos, hr:]
        if x.ndim == 3:
            c = c.unsqueeze(1)
            s = s.unsqueeze(1)
        x1 = x[..., :hr]
        x2 = x[..., hr : 2 * hr]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., 2 * hr :]], dim=-1).half()

    q_ref = _neox_rope(_gemma_rms(q_raw, q_w), pos_prep, cos_sin_f32)
    k_ref = _neox_rope(_gemma_rms(k_raw, k_w), pos_prep, cos_sin_f32).unsqueeze(1)

    kv_nv_ref = torch.empty((1, 2, 64, 144), dtype=torch.uint8, device=dev)
    kv_gs_ref = torch.ones((1, 64, 2), dtype=torch.float32, device=dev)
    ext.q4s_nvfp4_kv_write(k_ref, v_raw.unsqueeze(1), slots_prep, kv_nv_ref, kv_gs_ref)

    kv_nv_fused = torch.empty_like(kv_nv_ref)
    kv_gs_fused = torch.ones_like(kv_gs_ref)
    q_fused = torch.empty((m_prep, h_q, 256), dtype=torch.float16, device=dev)
    ext.q4s_nvfp4_prep_write(
        raw_qkv,
        pos_prep,
        cos_sin_f32,
        q_w,
        k_w,
        1e-6,
        q_fused,
        slots_prep,
        kv_nv_fused,
        kv_gs_fused,
    )
    q_max_err = float((q_fused.float() - q_ref.float()).abs().max().item())
    assert q_max_err < 3e-3, f"prep_write Q max abs err {q_max_err:.6f} >= 3e-3"
    kd1 = torch.empty((m_prep, 256), dtype=torch.float16, device=dev)
    vd1 = torch.empty((m_prep, 256), dtype=torch.float16, device=dev)
    kd2 = torch.empty((m_prep, 256), dtype=torch.float16, device=dev)
    vd2 = torch.empty((m_prep, 256), dtype=torch.float16, device=dev)
    ext.q4s_nvfp4_dequant_slots_fp16(slots_prep, kv_nv_ref, kv_gs_ref, kd1, vd1)
    ext.q4s_nvfp4_dequant_slots_fp16(slots_prep, kv_nv_fused, kv_gs_fused, kd2, vd2)
    assert torch.equal(vd1, vd2), "prep_write V did not bit-match kv_write"
    _, k_prep_cos = _sqnr_and_cos(kd1, kd2)
    assert k_prep_cos > 0.9999, f"prep_write K cosine {k_prep_cos:.6f} <= 0.9999"
    results["prep_write"] = {"q_max_err": round(q_max_err, 6), "k_cos": round(k_prep_cos, 6)}

    # 3. Sparse & Dense Attention Parity across M in {1,4,8,16,32,64,256} x L in {128,4096,20000}
    page_size = 1024
    max_L = 20000
    n_blks_max = (max_L + page_size - 1) // page_size
    perm_blks = torch.randperm(n_blks_max, dtype=torch.int32, device=dev)
    kv_nv_attn = torch.empty((n_blks_max, 2, page_size, 144), dtype=torch.uint8, device=dev)
    kv_gs_attn = torch.ones((n_blks_max, page_size, 2), dtype=torch.float32, device=dev)

    k_full = torch.randn((1, max_L, 256), dtype=torch.float16, device=dev) * 0.8
    v_full = torch.randn((1, max_L, 256), dtype=torch.float16, device=dev) * 0.8
    t_all = torch.arange(max_L, dtype=torch.int64, device=dev)
    phys_slots_all = perm_blks[t_all // page_size].to(torch.int64) * page_size + (t_all % page_size)
    ext.q4s_nvfp4_kv_write(
        k_full[0].unsqueeze(1), v_full[0].unsqueeze(1), phys_slots_all, kv_nv_attn, kv_gs_attn
    )

    k_deq_all = torch.empty((max_L, 256), dtype=torch.float16, device=dev)
    v_deq_all = torch.empty((max_L, 256), dtype=torch.float16, device=dev)
    ext.q4s_nvfp4_dequant_slots_fp16(phys_slots_all, kv_nv_attn, kv_gs_attn, k_deq_all, v_deq_all)
    k_deq_ref = k_deq_all.unsqueeze(0).float()
    v_deq_ref = v_deq_all.unsqueeze(0).float()
    k_unq_ref = k_full.float()
    v_unq_ref = v_full.float()

    part_o, part_ml = qsa._get_split_workspace(dev)
    scale = 1.0 / math.sqrt(256.0)
    attn_cases: list[dict[str, Any]] = []

    for L in (128, 4096, 20000):
        nb_L = (L + page_size - 1) // page_size
        bt = perm_blks[:nb_L].unsqueeze(0).contiguous()
        lengths = torch.tensor([L], dtype=torch.int32, device=dev)
        W = 2051

        for M in (1, 4, 8, 16, 32, 64, 256):
            head_configs = [(4, True, False)]
            if M in (1, 8, 64):
                head_configs.append((8, False, True))

            for H_q, use_gate, use_lse in head_configs:
                q_t = torch.randn((M, H_q, 256), dtype=torch.float16, device=dev) * 0.5
                gate_t = None
                if use_gate:
                    qkv_dummy = torch.randn((M, (H_q + 1) * 512), dtype=torch.float16, device=dev)
                    gate_t = qkv_dummy[:, : H_q * 512].view(M, H_q, 2, 256)[:, :, 1, :]
                tok_to_req = torch.zeros((M,), dtype=torch.int32, device=dev)
                pos = torch.clamp(
                    torch.arange(L - M, L, dtype=torch.int64, device=dev), min=0, max=L - 1
                )
                if M >= 8:
                    pos[-1] = -1

                if L <= 2048:
                    base_idx = torch.full((W,), -1, dtype=torch.int32, device=dev)
                    base_idx[:L] = torch.arange(L, dtype=torch.int32, device=dev)
                    indices = base_idx.unsqueeze(0).expand(M, W).contiguous()
                else:
                    n_groups = L // 4
                    blk_sel = torch.randint(0, n_groups, (M, 512), dtype=torch.int32, device=dev)
                    expanded = (
                        blk_sel.unsqueeze(-1) * 4 + torch.arange(4, dtype=torch.int32, device=dev)
                    ).reshape(M, 2048)
                    tail = torch.full((M, 3), -1, dtype=torch.int32, device=dev)
                    indices = torch.cat([expanded, tail], dim=-1).contiguous()

                out_dtype = torch.float32 if use_lse else torch.float16
                out_gpu = torch.empty((M, H_q, 256), dtype=out_dtype, device=dev)
                lse_gpu = torch.empty((M, H_q), dtype=torch.float32, device=dev) if use_lse else None

                ext.q4s_nvfp4_qsa_attn(
                    q_t,
                    indices,
                    bt,
                    tok_to_req,
                    pos,
                    lengths,
                    kv_nv_attn,
                    kv_gs_attn,
                    out_gpu,
                    gate_t,
                    lse_gpu,
                    scale,
                    False,
                    True,
                    part_o,
                    part_ml,
                )

                ref_q_out, ref_q_lse = _ref_sparse_attention_fp32(
                    q_t,
                    k_deq_ref,
                    v_deq_ref,
                    indices,
                    pos,
                    lengths,
                    tok_to_req,
                    scale,
                    gate_fp16=gate_t,
                    dense_short_context=False,
                    lse_base2=True,
                )
                max_err_q = float((out_gpu.float() - ref_q_out).abs().max().item())
                assert max_err_q < 5e-3, (
                    f"Sparse attn kernel mismatch at M={M}, L={L}, H={H_q}: max_err={max_err_q:.6f}"
                )
                if use_lse and lse_gpu is not None:
                    valid_lse = torch.isfinite(ref_q_lse)
                    lse_err = float((lse_gpu[valid_lse] - ref_q_lse[valid_lse]).abs().max().item())
                    assert lse_err < 1e-3, f"LSE mismatch at M={M}, L={L}, H={H_q}: err={lse_err:.6f}"
                    assert torch.all(torch.isneginf(lse_gpu[~valid_lse])), "Empty row LSE must be -inf"

                ref_unq_out, _ = _ref_sparse_attention_fp32(
                    q_t,
                    k_unq_ref,
                    v_unq_ref,
                    indices,
                    pos,
                    lengths,
                    tok_to_req,
                    scale,
                    gate_fp16=gate_t,
                    dense_short_context=False,
                    lse_base2=True,
                )
                active_rows = pos >= 0
                _, cos_e2e = _sqnr_and_cos(ref_unq_out[active_rows], out_gpu.float()[active_rows])
                assert cos_e2e > 0.990, (
                    f"End-to-end NVFP4 attn cos={cos_e2e:.6f} <= 0.990 at M={M}, L={L}, H={H_q}"
                )
                attn_cases.append(
                    {
                        "M": M,
                        "L": L,
                        "H": H_q,
                        "mode": "sparse",
                        "max_err_vs_deq_fp32": round(max_err_q, 6),
                        "cos_vs_fp32_kv": round(cos_e2e, 6),
                    }
                )

                if L == 128 and H_q == 4:
                    out_dense = torch.empty((M, H_q, 256), dtype=torch.float16, device=dev)
                    ext.q4s_nvfp4_qsa_attn(
                        q_t,
                        None,
                        bt,
                        tok_to_req,
                        pos,
                        lengths,
                        kv_nv_attn,
                        kv_gs_attn,
                        out_dense,
                        gate_t,
                        None,
                        scale,
                        True,
                        True,
                        part_o,
                        part_ml,
                    )
                    dense_diff = float((out_dense.float() - out_gpu.float()).abs().max().item())
                    assert dense_diff < 2e-3, f"Dense vs sparse diff {dense_diff:.6f} at M={M}, L=128"

    results["attn_cases_passed"] = len(attn_cases)
    results["attn_worst_kernel_err"] = max(c["max_err_vs_deq_fp32"] for c in attn_cases)
    results["attn_min_e2e_cos"] = min(c["cos_vs_fp32_kv"] for c in attn_cases)

    # 4. Gather Helper Parity + Pool Mode (Eviction / Host Fallback / Promotion) + CUDA Graph Replay
    p_phys, p_gpu, p_bs = 8, 3, 256
    p_gpu_nv = torch.empty((p_gpu, 2, p_bs, 144), dtype=torch.uint8, device=dev)
    p_gpu_gs = torch.ones((p_gpu, p_bs, 2), dtype=torch.float32, device=dev)
    p_host_nv = torch.empty((p_phys, 2, p_bs, 144), dtype=torch.uint8, device=dev)
    p_host_gs = torch.ones((p_phys, p_bs, 2), dtype=torch.float32, device=dev)
    p_map = torch.full((p_phys,), -1, dtype=torch.int32, device=dev)
    p_g2p = torch.full((p_gpu,), -1, dtype=torch.int32, device=dev)
    p_ep = torch.zeros((p_gpu,), dtype=torch.int32, device=dev)
    p_clk = torch.zeros((2,), dtype=torch.int32, device=dev)
    p_q = torch.zeros((2 * p_gpu + 1,), dtype=torch.int32, device=dev)

    pool_state = qsa.Q4SNvFp4LayerState(
        layer_id=39,
        layer_name="test_pool",
        num_heads=4,
        head_dim=256,
        block_size=p_bs,
        num_phys_blocks=p_phys,
        gpu_blocks=p_gpu,
        direct_mode=False,
        topk_width=2048,
        kv_nvfp4=p_gpu_nv,
        kv_gscale=p_gpu_gs,
        phys_to_gpu=p_map,
        gpu_to_phys=p_g2p,
        gpu_epoch=p_ep,
        clock_epoch=p_clk,
        promote_queue=p_q,
        host_nvfp4=p_host_nv,
        host_gscale=p_host_gs,
    )
    k_pool = torch.randn((p_phys * p_bs, 1, 256), dtype=torch.float16, device=dev)
    v_pool = torch.randn((p_phys * p_bs, 1, 256), dtype=torch.float16, device=dev)
    for b in range(p_phys):
        s_b = torch.arange(b * p_bs, (b + 1) * p_bs, dtype=torch.int64, device=dev)
        pool_state.write(k_pool[s_b], v_pool[s_b], s_b)

    bt_pool = torch.arange(p_phys, dtype=torch.int32, device=dev).unsqueeze(0)
    len_pool = torch.tensor([p_phys * p_bs], dtype=torch.int32, device=dev)
    q_pool = torch.randn((8, 4, 256), dtype=torch.float16, device=dev) * 0.5
    pos_pool = torch.full((8,), p_phys * p_bs - 1, dtype=torch.int64, device=dev)
    req_pool = torch.zeros((8,), dtype=torch.int32, device=dev)
    idx_pool = torch.arange(p_phys * p_bs, dtype=torch.int32, device=dev).unsqueeze(0).expand(8, -1).contiguous()
    out_pool_eager = torch.empty((8, 4, 256), dtype=torch.float16, device=dev)
    pool_state.attend(q_pool, idx_pool, bt_pool, req_pool, pos_pool, len_pool, out_pool_eager)

    gk, gv = pool_state.gather_kv_fp16(idx_pool[:1], bt_pool, req_pool[:1], pos_pool[:1], len_pool)
    ref_pool, _ = _ref_sparse_attention_fp32(
        q_pool, gk.float(), gv.float(), idx_pool, pos_pool, len_pool, req_pool, scale
    )
    pool_err = float((out_pool_eager.float() - ref_pool).abs().max().item())
    assert pool_err < 5e-3, f"Pool Mode eviction+fallback attn err {pool_err:.6f} >= 5e-3"

    slots_cg = torch.arange(p_phys * p_bs - 8, p_phys * p_bs, dtype=torch.int64, device=dev)
    out_pool_graph = torch.empty_like(out_pool_eager)
    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        pool_state.write(
            k_pool[slots_cg], v_pool[slots_cg], slots_cg, block_table=bt_pool, lengths=len_pool
        )
        pool_state.attend(q_pool, idx_pool, bt_pool, req_pool, pos_pool, len_pool, out_pool_graph)
    torch.cuda.current_stream(dev).wait_stream(s_cap)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pool_state.write(
            k_pool[slots_cg], v_pool[slots_cg], slots_cg, block_table=bt_pool, lengths=len_pool
        )
        pool_state.attend(q_pool, idx_pool, bt_pool, req_pool, pos_pool, len_pool, out_pool_graph)
    out_pool_graph.zero_()
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(out_pool_eager, out_pool_graph), "CUDA-graph replay did not bit-match eager!"

    results["pool_mode_max_err"] = round(pool_err, 6)
    results["cuda_graph_bit_exact"] = True
    results["passed"] = True
    if verbose:
        qsa.log.info(
            "verify_parity[ALL PASS]: %d attn cases (worst_kernel_err=%.6f, min_e2e_cos=%.6f), "
            "pool_err=%.6f, cuda_graph_bit_exact=True",
            results["attn_cases_passed"],
            results["attn_worst_kernel_err"],
            results["attn_min_e2e_cos"],
            results["pool_mode_max_err"],
        )
    return results


# =============================================================================
# 2. DFly2-KV Synthetic Self-Test (`dfly2.verify_synthetic_unit_test`)
# =============================================================================


def _py_dequant_nvfp4_rows(kv_u8: torch.Tensor, gscale: torch.Tensor) -> torch.Tensor:
    """Pure FP32 PyTorch reference decoder for `[N, 144] uint8` + `[N] fp32` NVFP4 KV."""
    from . import dfly2 as d2

    n = int(kv_u8.shape[0])
    dev = kv_u8.device
    codes = kv_u8[:, :128].to(torch.int64)
    sc_u8 = kv_u8[:, 128:144].to(torch.int32) & 0x7F
    sc_u8 = torch.where(sc_u8 == 0x7F, torch.full_like(sc_u8, 0x7E), sc_u8)
    sc_f = (sc_u8 << 7).to(torch.uint16).view(torch.float16).float() * 256.0
    lut = d2._E2M1_LUT.to(dev)
    vals = torch.empty((n, d2.HD), dtype=torch.float32, device=dev)
    vals[:, 0::2] = lut[codes & 0x0F]
    vals[:, 1::2] = lut[(codes >> 4) & 0x0F]
    return (vals.view(n, 16, 16) * (sc_f * gscale[:, None]).unsqueeze(-1)).reshape(n, d2.HD)


@torch.no_grad()
def verify_dfly2_synthetic(
    device: str | torch.device = "cuda:0",
    ctx_len_total: int = 20000,
    topk_width: int = 2051,
    block_size: int = 16,
    bench_iters: int = 50,
) -> dict[str, Any]:
    """Comprehensive standalone GPU verification & latency microbenchmark for Q4S DFly2-KV."""
    from . import dfly2 as d2

    dev = torch.device(device)
    assert torch.cuda.is_available(), "CUDA GPU required for verify_synthetic_unit_test"
    torch.cuda.set_device(dev)

    ops = d2.dfly2_ops_ext()
    _ = d2.dfly2_w4_ext()
    scr = d2.draft_screen_ext()

    results: dict[str, Any] = {}

    # 1. Exact Parameter Count Breakdown
    sd, cfg = d2.build_synthetic_q4s_dfly2_state_dict(
        gated_q=True, split_mtp_fusion=True, nkv_heads=d2.NKV_FULL
    )
    p_stage_a = sum(t.numel() for k, t in sd.items() if k.startswith("mtp_fusion.") or k == "mask_embedding")
    p_stage_b = sum(t.numel() for k, t in sd.items() if k.startswith("layers.") or k == "norm.weight")
    p_stage_c = sum(t.numel() for k, t in sd.items() if k.startswith("hidden_correction."))
    p_total = p_stage_a + p_stage_b + p_stage_c
    results["param_count"] = {
        "stage_a": p_stage_a,
        "stage_b": p_stage_b,
        "stage_c": p_stage_c,
        "total": p_total,
        "total_millions": round(p_total / 1e6, 3),
    }
    assert 315_000_000 <= p_total <= 325_000_000, f"Unexpected param count: {p_total}"
    print(
        f"[PASS] Param count: total={p_total:,} ({p_total / 1e6:.2f}M) "
        f"[Stage A={p_stage_a / 1e6:.2f}M, Stage B={p_stage_b / 1e6:.2f}M, Stage C={p_stage_c / 1e6:.2f}M]"
    )

    model = d2.Q4SDFly2DraftModel(None, dev, tp_rank=0, tp_size=4, state_dict=sd, config=cfg, linear_mode="w4")
    vram_model_mb = sum(b.numel() * b.element_size() for b in model.buffers() if b is not None) / 1e6
    results["model_vram_mb_per_gpu"] = round(vram_model_mb, 2)
    print(f"[PASS] Q4SDFly2DraftModel loaded (W4-g32 TP4 shard): {vram_model_mb:.2f} MB/GPU, 0 B draft KV")

    # 2 & 3. Stage B & Stage C NVFP4 Attention Parity at L = 20,000
    torch.manual_seed(123)
    blocks_per_seq = (ctx_len_total + block_size - 1) // block_size
    max_b = 8
    num_blocks = blocks_per_seq + 32
    k_raw = torch.randn((num_blocks * block_size, d2.HD), dtype=torch.float16, device=dev) * 0.5
    v_raw = torch.randn((num_blocks * block_size, d2.HD), dtype=torch.float16, device=dev) * 0.5
    k_u8, k_gs = ops.nvfp4_quantize_rows(k_raw)
    v_u8, v_gs = ops.nvfp4_quantize_rows(v_raw)

    kv_nvfp4 = torch.empty((num_blocks, 2, block_size, 144), dtype=torch.uint8, device=dev)
    kv_nvfp4[:, 0].copy_(k_u8.view(num_blocks, block_size, 144))
    kv_nvfp4[:, 1].copy_(v_u8.view(num_blocks, block_size, 144))
    kv_gscale = torch.empty((num_blocks, block_size, 2), dtype=torch.float32, device=dev)
    kv_gscale[:, :, 0].copy_(k_gs.view(num_blocks, block_size))
    kv_gscale[:, :, 1].copy_(v_gs.view(num_blocks, block_size))

    k_dq_all = _py_dequant_nvfp4_rows(k_u8, k_gs).view(num_blocks, block_size, d2.HD)
    v_dq_all = _py_dequant_nvfp4_rows(v_u8, v_gs).view(num_blocks, block_size, d2.HD)

    po_ws = torch.empty(64 * d2.BLK * d2.NQ_LOCAL * d2.HD, dtype=torch.float32, device=dev)
    plse_ws = torch.empty(64 * d2.BLK * d2.NQ_LOCAL, dtype=torch.float32, device=dev)

    stage_b_errs: dict[str, float] = {}
    stage_c_errs: dict[str, float] = {}

    for B in (1, 4, 8):
        bt = torch.stack([torch.randperm(num_blocks, device=dev, dtype=torch.int32)[:blocks_per_seq] for _ in range(B)])
        topk = torch.stack(
            [torch.randperm(ctx_len_total, device=dev, dtype=torch.int32)[:topk_width] for _ in range(B)]
        )
        if B > 1:
            topk[B - 1, -19:] = -1
        ctx_len = torch.full((B,), ctx_len_total, dtype=torch.int32, device=dev)
        if B == 8:
            ctx_len[B - 1] = 0

        q_b = (torch.randn((B * d2.BLK, d2.NQ_LOCAL, d2.HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        k_blk = (torch.randn((B, d2.BLK, d2.HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        v_blk = (torch.randn((B, d2.BLK, d2.HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        qkv = (torch.randn((B * d2.BLK, 2 * d2.NQ_LOCAL * d2.HD + 2 * d2.HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        out_b = torch.empty((B * d2.BLK, d2.NQ_LOCAL * d2.HD), dtype=torch.float16, device=dev)

        for gated_q, causal_intra in ((True, False), (False, True)):
            ops.stage_b_attn_nvfp4(
                q_b, k_blk, v_blk, qkv, kv_nvfp4, kv_gscale, bt, topk, None, ctx_len,
                po_ws, plse_ws, out_b, d2.SCALE, gated_q, causal_intra, False, False,
            )
            ref_b = torch.empty_like(out_b, dtype=torch.float32)
            for b in range(B):
                cl = int(ctx_len[b].item())
                sel = topk[b]
                valid_pos = sel[(sel >= 0) & (sel < cl)]
                if valid_pos.numel() > 0:
                    pblk = bt[b, valid_pos // block_size].long()
                    poff = (valid_pos % block_size).long()
                    k_all = torch.cat([k_dq_all[pblk, poff], k_blk[b].float()], dim=0)
                    v_all = torch.cat([v_dq_all[pblk, poff], v_blk[b].float()], dim=0)
                    n_ctx = int(valid_pos.numel())
                else:
                    k_all = k_blk[b].float()
                    v_all = v_blk[b].float()
                    n_ctx = 0
                for s in range(d2.BLK):
                    q_row = q_b[b * d2.BLK + s].float()
                    scores = torch.matmul(q_row, k_all.t()) * d2.SCALE
                    if causal_intra and s + 1 < d2.BLK:
                        scores[:, n_ctx + s + 1 :] = float("-inf")
                    o_row = torch.matmul(torch.softmax(scores, dim=-1), v_all)
                    if gated_q:
                        for h in range(d2.NQ_LOCAL):
                            g_vec = qkv[b * d2.BLK + s, h * 512 + 256 : h * 512 + 512].float()
                            o_row[h] *= torch.sigmoid(g_vec)
                    ref_b[b * d2.BLK + s] = o_row.reshape(-1)
            err = (out_b.float() - ref_b).abs().max().item()
            tag = f"B={B},gated={int(gated_q)},causal={int(causal_intra)}"
            stage_b_errs[tag] = round(err, 6)
            assert err < 5e-3, f"Stage B NVFP4 parity failed ({tag}): max_err={err}"

        q_c = (torch.randn((B, d2.NQ_LOCAL, d2.HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        gate_raw = (torch.randn((B, d2.NQ_LOCAL), dtype=torch.float16, device=dev) * 0.5).contiguous()
        bg_bias = (torch.randn((d2.NQ_LOCAL, d2.BLK), dtype=torch.float16, device=dev) * 0.3).contiguous()
        rel_bias = (torch.randn((d2.NQ_LOCAL, d2.BLK), dtype=torch.float16, device=dev) * 0.3).contiguous()
        b_sink = (torch.randn((d2.NQ_LOCAL,), dtype=torch.float16, device=dev) * 0.3).contiguous()
        out_c = torch.empty((B, d2.NQ_LOCAL * d2.HD), dtype=torch.float16, device=dev)

        for slot in (1, 4, 7):
            ops.stage_c_attn_nvfp4(
                q_c, k_blk, v_blk, gate_raw, bg_bias, rel_bias, b_sink,
                kv_nvfp4, kv_gscale, bt, topk, None, ctx_len,
                po_ws, plse_ws, out_c, slot, d2.SCALE, False, False,
            )
            ref_c = torch.empty_like(out_c, dtype=torch.float32)
            for b in range(B):
                cl = int(ctx_len[b].item())
                sel = topk[b]
                valid_pos = sel[(sel >= 0) & (sel < cl)]
                q_row = q_c[b].float()
                if valid_pos.numel() > 0:
                    pblk = bt[b, valid_pos // block_size].long()
                    poff = (valid_pos % block_size).long()
                    o_ctx = torch.matmul(
                        torch.softmax(torch.matmul(q_row, k_dq_all[pblk, poff].t()) * d2.SCALE, dim=-1),
                        v_dq_all[pblk, poff],
                    )
                else:
                    o_ctx = torch.zeros((d2.NQ_LOCAL, d2.HD), dtype=torch.float32, device=dev)
                k_vis = k_blk[b, : slot + 1].float()
                v_vis = v_blk[b, : slot + 1].float()
                sc_blk = torch.matmul(q_row, k_vis.t()) * d2.SCALE
                for j in range(slot + 1):
                    sc_blk[:, j] += rel_bias[:, slot - j].float()
                w_blk = torch.softmax(torch.cat([b_sink.float()[:, None], sc_blk], dim=-1), dim=-1)[:, 1:]
                g_val = torch.tanh(gate_raw[b].float() + bg_bias[:, slot].float())[:, None]
                ref_c[b] = (o_ctx + g_val * torch.matmul(w_blk, v_vis)).reshape(-1)
            err = (out_c.float() - ref_c).abs().max().item()
            tag = f"B={B},slot={slot}"
            stage_c_errs[tag] = round(err, 6)
            assert err < 5e-3, f"Stage C NVFP4 parity failed ({tag}): max_err={err}"

    results["stage_b_nvfp4_max_err"] = stage_b_errs
    results["stage_c_nvfp4_max_err"] = stage_c_errs
    print(f"[PASS] Stage B NVFP4 parity (L={ctx_len_total}, topk={topk_width}): max_err={max(stage_b_errs.values()):.5f}")
    print(f"[PASS] Stage C NVFP4 parity (L={ctx_len_total}, topk={topk_width}): max_err={max(stage_c_errs.values()):.5f}")

    # 3b. Pool-Mode Indirection Parity
    gpu_pool_blocks = max(1, num_blocks // 2)
    p2g = torch.full((num_blocks,), -1, dtype=torch.int32, device=dev)
    gpu_perm = torch.randperm(num_blocks, device=dev)[:gpu_pool_blocks]
    p2g[gpu_perm] = torch.arange(gpu_pool_blocks, dtype=torch.int32, device=dev)
    gpu_kv_pool = kv_nvfp4[gpu_perm].contiguous()
    gpu_gs_pool = kv_gscale[gpu_perm].contiguous()
    host_kv_pin = kv_nvfp4.to("cpu", non_blocking=False).pin_memory()
    host_gs_pin = kv_gscale.to("cpu", non_blocking=False).pin_memory()

    out_b_pool = torch.empty_like(out_b)
    ops.stage_b_attn_nvfp4(
        q_b, k_blk, v_blk, qkv, gpu_kv_pool, gpu_gs_pool, bt, topk, None, ctx_len,
        po_ws, plse_ws, out_b_pool, d2.SCALE, False, True, False, False,
        p2g, host_kv_pin, host_gs_pin,
    )
    pool_b_err = (out_b_pool.float() - out_b.float()).abs().max().item()
    assert pool_b_err == 0.0, f"Pool-Mode Stage B mismatch vs Direct Mode: {pool_b_err}"

    out_c_pool = torch.empty_like(out_c)
    ops.stage_c_attn_nvfp4(
        q_c, k_blk, v_blk, gate_raw, bg_bias, rel_bias, b_sink,
        gpu_kv_pool, gpu_gs_pool, bt, topk, None, ctx_len,
        po_ws, plse_ws, out_c_pool, 7, d2.SCALE, False, False,
        p2g, host_kv_pin, host_gs_pin,
    )
    pool_c_err = (out_c_pool.float() - out_c.float()).abs().max().item()
    assert pool_c_err == 0.0, f"Pool-Mode Stage C mismatch vs Direct Mode: {pool_c_err}"
    results["pool_mode_vs_direct_max_err"] = {"stage_b": pool_b_err, "stage_c": pool_c_err}
    print("[PASS] Pool-Mode NVFP4 indirection (50% GPU HBM + 50% UVA host): bit-exact match (err=0.0)")

    # 4. Draft-Only W4-g32 lm_head + 1-Bit 8xH_256 Draftscreen Parity
    v_local = d2.V_LOCAL_TP4
    lm_w = (torch.randn((v_local, d2.H_DIM), dtype=torch.float16, device=dev) * 0.03).contiguous()
    w4_p, w4_s = scr.prepack_lm_head_w4(lm_w)
    dbits, scodes, rowf, rowpb = d2.build_screen_codes(lambda s0, s1: lm_w[s0:s1], v_local, dev)
    n_ctas = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    cand_ws = torch.empty((max_b * max(1024, n_ctas * 16),), dtype=torch.int32, device=dev)
    ws_v = torch.empty((max_b * n_ctas,), dtype=torch.float32, device=dev)
    ws_i = torch.empty((max_b * n_ctas,), dtype=torch.int32, device=dev)

    screen_hits = 0
    screen_total = 0
    for B in (1, 2, 4, 8):
        target_ids = torch.randint(0, v_local, (B,), device=dev)
        hx = (lm_w[target_ids].float() * 4.0 + torch.randn((B, d2.H_DIM), device=dev) * 0.25).half().contiguous()
        pairs_exact = torch.empty((B, 2), dtype=torch.float32, device=dev)
        pairs_screen = torch.empty((B, 2), dtype=torch.float32, device=dev)
        scr.w4_lm_head_top1(hx, w4_p, w4_s, ws_v, ws_i, pairs_exact, v_local, 0, n_ctas)
        scr.screen_rerank_w4(hx, dbits, scodes, rowf, rowpb, cand_ws, w4_p, w4_s, pairs_screen, v_local, 0, n_ctas, 64)
        exact_ids = pairs_exact[:, 1].round().long()
        screen_ids = pairs_screen[:, 1].round().long()
        screen_hits += int((exact_ids == screen_ids).sum().item())
        screen_total += B
    assert screen_hits == screen_total, f"Draftscreen top-1 mismatch: {screen_hits}/{screen_total}"
    results["draftscreen_top1_exact_match"] = f"{screen_hits}/{screen_total}"
    print(f"[PASS] Draftscreen 1-bit 8xH_256 + W4-g32 rerank: {screen_hits}/{screen_total} exact match (V_local={v_local})")

    # 5 & 6. Full Stage A+B+C+lm_head CUDA-Graph Capture, Replay Parity & Latency Microbenchmark
    emb_table = (torch.randn((v_local, d2.H_DIM), dtype=torch.float16, device=dev) * 0.02).contiguous()
    bt_max = torch.stack([torch.randperm(num_blocks, device=dev, dtype=torch.int32)[:blocks_per_seq] for _ in range(max_b)])
    topk_max = torch.stack([torch.randperm(ctx_len_total, device=dev, dtype=torch.int32)[:topk_width] for _ in range(max_b)])
    ctx_len_max = torch.full((max_b,), ctx_len_total, dtype=torch.int32, device=dev)
    apos_max = torch.full((max_b,), ctx_len_total, dtype=torch.int32, device=dev)
    prev_hid_max = (torch.randn((max_b, d2.H_DIM), dtype=torch.float16, device=dev) * 0.5).contiguous()
    anchor_tok_max = torch.randint(0, v_local, (max_b,), dtype=torch.int32, device=dev)

    eh_in_buf = torch.empty((max_b, d2.H_DIM // 2), dtype=torch.float16, device=dev)
    eh_out_buf = torch.empty((max_b, d2.H_DIM), dtype=torch.float16, device=dev)
    h_blk_buf = torch.empty((max_b * d2.BLK, d2.H_DIM), dtype=torch.float16, device=dev)
    res_f32_buf = torch.empty((max_b * d2.BLK, d2.H_DIM), dtype=torch.float32, device=dev)
    x_norm_buf = torch.empty((max_b * d2.BLK, d2.H_DIM), dtype=torch.float16, device=dev)
    qkv_b_buf = torch.empty((max_b * d2.BLK, 2 * d2.NQ_LOCAL * d2.HD + 2 * d2.HD), dtype=torch.float16, device=dev)
    q_b_buf = torch.empty((max_b * d2.BLK, d2.NQ_LOCAL, d2.HD), dtype=torch.float16, device=dev)
    k_blk_b_buf = torch.empty((max_b, d2.BLK, d2.HD), dtype=torch.float16, device=dev)
    v_blk_b_buf = torch.empty((max_b, d2.BLK, d2.HD), dtype=torch.float16, device=dev)
    attn_out_b_buf = torch.empty((max_b * d2.BLK, d2.NQ_LOCAL * d2.HD), dtype=torch.float16, device=dev)
    o_part_buf = torch.empty((max_b * d2.BLK, d2.H_DIM), dtype=torch.float16, device=dev)
    mlp_mid_buf = torch.empty((max_b * d2.BLK, d2.I_LOCAL), dtype=torch.float16, device=dev)
    mlp_part_buf = torch.empty((max_b * d2.BLK, d2.H_DIM), dtype=torch.float16, device=dev)

    inp0_c_buf = torch.empty((max_b, 2 * d2.H_DIM), dtype=torch.float16, device=dev)
    h_norm_all_buf = torch.empty((d2.MAX_GAMMA * max_b, d2.H_DIM), dtype=torch.float16, device=dev)
    mega_h_all_buf = torch.empty((d2.MAX_GAMMA * max_b, d2.HC_MEGA_OUT_LOCAL), dtype=torch.float16, device=dev)
    e_norm_c_buf = torch.empty((max_b, d2.H_DIM), dtype=torch.float16, device=dev)
    kv0_c_buf = torch.empty((max_b, 2 * d2.HD), dtype=torch.float16, device=dev)
    mega_c_buf = torch.empty((max_b, d2.HC_MEGA_OUT_LOCAL), dtype=torch.float16, device=dev)
    hc_out_in_buf = torch.empty((max_b, d2.HC_OUT_IN_LOCAL), dtype=torch.float16, device=dev)
    q_c_buf = torch.empty((max_b, d2.NQ_LOCAL, d2.HD), dtype=torch.float16, device=dev)
    blk_k_c_buf = torch.empty((max_b, d2.BLK, d2.HD), dtype=torch.float16, device=dev)
    blk_v_c_buf = torch.empty((max_b, d2.BLK, d2.HD), dtype=torch.float16, device=dev)
    delta_c_buf = torch.empty((max_b, d2.H_DIM), dtype=torch.float16, device=dev)
    h_corr_buf = torch.empty((max_b, d2.H_DIM), dtype=torch.float16, device=dev)
    pairs_out_buf = torch.empty((max_b, 2), dtype=torch.float32, device=dev)
    draft_tok_out = torch.zeros((max_b, d2.MAX_GAMMA), dtype=torch.int64, device=dev)

    def _run_step_rank0(B: int) -> None:
        N8 = B * d2.BLK
        e0 = emb_table.index_select(0, anchor_tok_max[:B])
        eh_in = eh_in_buf[:B]
        eh_out = eh_out_buf[:B]
        h_blk = h_blk_buf[:N8]
        res_f32 = res_f32_buf[:N8]
        x_norm = x_norm_buf[:N8]
        ops.stage_a_prep(prev_hid_max[:B], e0, model.mtp_hnorm, model.mtp_enorm, eh_in, 0, d2.EPS)
        model.eh_proj.forward_into(eh_in, eh_out)
        ops.stage_a_fuse_norm(
            e0, eh_out, model.mtp_gate, model.mask_embedding, model.layers[0].input_ln,
            h_blk, res_f32, x_norm, model.stage_a_add_anchor_res, d2.EPS,
        )

        qkv_b = qkv_b_buf[:N8]
        q_b = q_b_buf[:N8]
        k_blk_b = k_blk_b_buf[:B]
        v_blk_b = v_blk_b_buf[:B]
        attn_out_b = attn_out_b_buf[:N8]
        o_part = o_part_buf[:N8]
        mlp_mid = mlp_mid_buf[:N8]
        mlp_part = mlp_part_buf[:N8]

        for li in range(d2.NUM_LAYERS):
            layer = model.layers[li]
            layer.qkv_proj.forward_into(x_norm, qkv_b)
            ops.stage_b_qk_prep(qkv_b, apos_max[:B], layer.q_norm, layer.k_norm, q_b, k_blk_b, v_blk_b, layer.gated_q, d2.EPS)
            ops.stage_b_attn_nvfp4(
                q_b, k_blk_b, v_blk_b, qkv_b, kv_nvfp4, kv_gscale, bt_max[:B], topk_max[:B], None,
                ctx_len_max[:B], po_ws, plse_ws, attn_out_b, d2.SCALE, layer.gated_q, False, False, False,
            )
            layer.o_proj.forward_into(attn_out_b, o_part)
            ops.gemma_rmsnorm_res(o_part, res_f32, layer.post_ln, x_norm, d2.EPS)
            next_ln = model.layers[li + 1].input_ln if li < d2.NUM_LAYERS - 1 else model.final_norm
            layer.mlp.forward_into(x_norm, mlp_mid, mlp_part)
            ops.gemma_rmsnorm_res(mlp_part, res_f32, next_ln, x_norm, d2.EPS)

        h_bb = x_norm
        inp0_c = inp0_c_buf[:B]
        h_norm_all = h_norm_all_buf[: d2.MAX_GAMMA * B].view(d2.MAX_GAMMA, B, d2.H_DIM)
        mega_h_all = mega_h_all_buf[: d2.MAX_GAMMA * B].view(d2.MAX_GAMMA, B, d2.HC_MEGA_OUT_LOCAL)
        e_norm_c = e_norm_c_buf[:B]
        kv0_c = kv0_c_buf[:B]
        blk_k_c = blk_k_c_buf[:B]
        blk_v_c = blk_v_c_buf[:B]

        ops.stage_c_prep_init(h_bb, e0, model.hc_hidden_norm, model.hc_embed_norm, h_norm_all, e_norm_c, inp0_c, d2.MAX_GAMMA, d2.EPS)
        model.hc_kv0_proj.forward_into(inp0_c, kv0_c)
        ops.stage_c_slot0_kv(kv0_c, apos_max[:B], model.hc_k_blk_norm, blk_k_c, blk_v_c, d2.EPS)
        model.hc_mega_h.forward_into(
            h_norm_all.view(d2.MAX_GAMMA * B, d2.H_DIM), mega_h_all.view(d2.MAX_GAMMA * B, d2.HC_MEGA_OUT_LOCAL)
        )

        mega_c = mega_c_buf[:B]
        gate_raw = mega_c[:, d2.HC_GATE_RAW_OFF : d2.HC_GATE_RAW_OFF + d2.NQ_LOCAL]
        hc_out_in = hc_out_in_buf[:B]
        mid_c = hc_out_in[:, : d2.HC_I_LOCAL]
        attn_out_c = hc_out_in[:, d2.HC_I_LOCAL :]
        q_c = q_c_buf[:B]
        delta_c = delta_c_buf[:B]
        h_corr = h_corr_buf[:B]
        pairs = pairs_out_buf[:B]

        for slot in range(1, d2.MAX_GAMMA + 1):
            model.hc_mega_e.forward_add_into(e_norm_c, mega_h_all[slot - 1], mega_c)
            ops.stage_c_qk_silu(
                mega_c, apos_max[:B], model.hc_q_norm, model.hc_k_blk_norm,
                q_c, blk_k_c, blk_v_c, mid_c, slot, d2.EPS,
            )
            ops.stage_c_attn_nvfp4(
                q_c, blk_k_c, blk_v_c, gate_raw,
                model.hc_block_gate_bias, model.hc_block_rel_bias, model.hc_block_sink,
                kv_nvfp4, kv_gscale, bt_max[:B], topk_max[:B], None, ctx_len_max[:B],
                po_ws, plse_ws, attn_out_c, slot, d2.SCALE, False, False,
            )
            model.hc_out_proj.forward_into(hc_out_in, delta_c)
            ops.add_slot_residual(h_bb, delta_c, h_corr, slot)
            scr.screen_rerank_w4(
                h_corr, dbits, scodes, rowf, rowpb, cand_ws, w4_p, w4_s, pairs, v_local, 0, n_ctas, 64
            )
            tok = pairs[:, 1].round().to(torch.int64)
            draft_tok_out[:B, slot - 1].copy_(tok)
            if slot < d2.MAX_GAMMA:
                e_next = emb_table.index_select(0, tok.clamp(0, v_local - 1))
                ops.stage_c_norm_e(e_next, model.hc_embed_norm, e_norm_c, d2.EPS)

    latency_ms: dict[int, float] = {}
    for B in (1, 2, 4, 8):
        _run_step_rank0(B)
        torch.cuda.synchronize(dev)
        eager_toks = draft_tok_out[:B].clone()
        eager_h = h_corr_buf[:B].clone()

        draft_tok_out[:B].zero_()
        h_corr_buf[:B].zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _run_step_rank0(B)
        g.replay()
        torch.cuda.synchronize(dev)

        assert torch.equal(draft_tok_out[:B], eager_toks), f"CUDA-graph token mismatch at B={B}"
        h_diff = (h_corr_buf[:B].float() - eager_h.float()).abs().max().item()
        assert h_diff == 0.0, f"CUDA-graph hidden mismatch at B={B}: {h_diff}"

        for _ in range(10):
            g.replay()
        torch.cuda.synchronize(dev)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(bench_iters):
            g.replay()
        e_ev.record()
        torch.cuda.synchronize(dev)
        ms = s_ev.elapsed_time(e_ev) / bench_iters
        latency_ms[B] = round(ms, 3)
        print(
            f"[PASS] Full CUDA-graph capture & replay B={B} (gamma=7, L={ctx_len_total}, topk={topk_width}): "
            f"bit-exact match, draft_step = {ms:.3f} ms ({ms / d2.MAX_GAMMA:.3f} ms/token)"
        )

    results["draft_step_ms_rank0"] = latency_ms
    return results


# =============================================================================
# 3. EP4 NVFP4 MoE Self-Test (`ep4_moe.verify_parity_unit_test`)
# =============================================================================


def _dequant_nvfp4_ref(
    codes: torch.Tensor,
    scales_fp8: torch.Tensor,
    g_scale: torch.Tensor,
    *,
    stacked_g2: bool = False,
    group_size: int = 16,
) -> torch.Tensor:
    """Reference PyTorch FP32 dequantization of raw checkpoint NVFP4 `[N, K/2]` -> `[N, K]`."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=codes.device,
    )
    n, k2 = codes.shape
    k = k2 * 2
    lo = lut[(codes & 0xF).long()]
    hi = lut[((codes >> 4) & 0xF).long()]
    vals = torch.stack([lo, hi], dim=-1).view(n, k // group_size, group_size)
    sf = scales_fp8.to(torch.float32).unsqueeze(-1)
    if stacked_g2:
        half_n = n // 2
        out = torch.empty_like(vals)
        out[:half_n] = vals[:half_n] * sf[:half_n] * g_scale[0].float()
        out[half_n:] = vals[half_n:] * sf[half_n:] * g_scale[1].float()
        return out.view(n, k)
    return (vals * sf * g_scale.float()).view(n, k)


def _reference_q4s_moe_fp32(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    w13_raw: torch.Tensor,
    s13_raw: torch.Tensor,
    g13_raw: torch.Tensor,
    w2_raw: torch.Tensor,
    s2_raw: torch.Tensor,
    g2_raw: torch.Tensor,
    *,
    expert_lo: int = 0,
    expert_hi: int = 256,
    is_padding: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for Qwen3Next/Q4S routing + stacked SwiGLU NVFP4 MoE."""
    m = x.shape[0]
    logits = torch.mm(x.float(), gate_w.float().t())
    probs = F.softmax(logits, dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=8, dim=-1, largest=True, sorted=True)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    out = torch.zeros((m, 2048), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in range(expert_lo, expert_hi):
        mask = topk_ids == e
        if is_padding is not None:
            mask = mask & (~is_padding.unsqueeze(1))
        if not mask.any():
            continue
        tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
        w13_f = _dequant_nvfp4_ref(w13_raw[e], s13_raw[e], g13_raw[e], stacked_g2=True)
        w2_f = _dequant_nvfp4_ref(w2_raw[e], s2_raw[e], g2_raw[e], stacked_g2=False)
        y13 = xf[tok_idx] @ w13_f.t()
        gate_part, up_part = y13[:, :512], y13[:, 512:]
        act = (F.silu(gate_part) * up_part) * topk_w[tok_idx, slot_idx].unsqueeze(-1)
        y2 = act.half().float() @ w2_f.t()
        out.index_add_(0, tok_idx, y2.half().float())
    return out.half()


def verify_ep4_moe_parity(
    device: torch.device | str | int = "cuda:0",
    batch_sizes: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 512, 2048),
    seed: int = 2026,
    verbose: bool = True,
) -> dict[str, Any]:
    """Comprehensive single-GPU parity, spill, load_weights, and CUDA-graph test suite."""
    from . import _ep4_common as ep4c, ep4_moe as em

    dev, _ = em._device_index(device)
    assert ep4c.is_sm70_device(dev), f"verify_parity_unit_test requires sm_70 GPU, got {dev}"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    em._ensure_custom_op()
    em.load_ep4_moe_fused_ext()
    em.load_ep4_route_ext()
    em.load_ep4_prefill_ext()
    em.preallocate_ep4_moe_fused_scratch(dev)
    em.preallocate_ep4_route_scratch(dev, max_tokens=max(batch_sizes))
    em.preallocate_ep4_prefill_scratch(dev, max_tokens=max(batch_sizes))

    # 1. Verify zero register spills & occupancy >= 1 for persistent M<=8 kernel.
    info = em.ep4_moe_fused_kernel_info(dev)
    assert info["local_bytes"] == 0, f"q4s_ep4_moe_fused spilled registers: {info}"
    assert info["occupancy"] >= 1, f"q4s_ep4_moe_fused occupancy < 1: {info}"
    if verbose:
        print(
            f"[PASS] q4s_ep4_moe_fused kernel info: regs={info['num_regs']}, "
            f"static_smem={info['static_smem_bytes']}B, local_bytes={info['local_bytes']}, "
            f"occ={info['occupancy']}, max_stage_routes={info['max_stage_routes']}"
        )

    # 2. Generate realistic Q4S NVFP4 weights (256 experts) with distinct gate/up s2.
    w13_raw = torch.randint(0, 256, (em._Q4S_E, em._Q4S_N13, em._Q4S_H // 2), dtype=torch.uint8, device=dev)
    s13_raw = torch.randint(
        0x18, 0x58, (em._Q4S_E, em._Q4S_N13, em._Q4S_H // em._Q4S_GROUP_SIZE), dtype=torch.uint8, device=dev
    ).view(torch.float8_e4m3fn)
    g13_raw = (1e-4 + 4e-4 * torch.rand((em._Q4S_E, 2), dtype=torch.float32, device=dev)).contiguous()
    w2_raw = torch.randint(0, 256, (em._Q4S_E, em._Q4S_H, em._Q4S_I // 2), dtype=torch.uint8, device=dev)
    s2_raw = torch.randint(
        0x18, 0x58, (em._Q4S_E, em._Q4S_H, em._Q4S_I // em._Q4S_GROUP_SIZE), dtype=torch.uint8, device=dev
    ).view(torch.float8_e4m3fn)
    g2_raw = (1e-4 + 4e-4 * torch.rand((em._Q4S_E,), dtype=torch.float32, device=dev)).contiguous()
    gate_w = (torch.randn((em._Q4S_E, em._Q4S_H), dtype=torch.float16, device=dev) * 0.04).contiguous()

    ranks: list[em.Q4SEp4Sm70Experts] = []
    for r in range(ep4c.Q4S_TP):
        mod = em.Q4SEp4Sm70Experts(
            num_experts=em._Q4S_E,
            top_k=em._Q4S_TOPK,
            hidden_size=em._Q4S_H,
            intermediate_size=em._Q4S_I,
            ep_rank=r,
            ep_size=ep4c.Q4S_TP,
            prefix=f"test.layers.0.mlp.experts.rank{r}",
            device=dev,
        )
        if r == 0:
            ckpt_items: list[tuple[str, torch.Tensor]] = []
            for e in range(em._Q4S_E):
                ckpt_items.append((f"{e}.gate_proj.weight", w13_raw[e, : em._Q4S_I]))
                ckpt_items.append((f"{e}.gate_proj.weight_scale", s13_raw[e, : em._Q4S_I]))
                ckpt_items.append((f"{e}.gate_proj.weight_scale_2", g13_raw[e, 0]))
                ckpt_items.append((f"{e}.gate_proj.input_scale", torch.tensor(0.002, dtype=torch.float32)))
                ckpt_items.append((f"{e}.up_proj.weight", w13_raw[e, em._Q4S_I :]))
                ckpt_items.append((f"{e}.up_proj.weight_scale", s13_raw[e, em._Q4S_I :]))
                ckpt_items.append((f"{e}.up_proj.weight_scale_2", g13_raw[e, 1]))
                ckpt_items.append((f"{e}.up_proj.input_scale", torch.tensor(0.002, dtype=torch.float32)))
                ckpt_items.append((f"{e}.down_proj.weight", w2_raw[e]))
                ckpt_items.append((f"{e}.down_proj.weight_scale", s2_raw[e]))
                ckpt_items.append((f"{e}.down_proj.weight_scale_2", g2_raw[e]))
                ckpt_items.append((f"{e}.down_proj.input_scale", torch.tensor(0.005, dtype=torch.float32)))
            loaded = mod.load_weights(iter(ckpt_items))
            expected_params = {
                "w13_weight",
                "w13_weight_scale",
                "w13_weight_scale_2",
                "w2_weight",
                "w2_weight_scale",
                "w2_weight_scale_2",
            }
            assert loaded == expected_params, f"load_weights mismatch: {loaded} != {expected_params}"
        else:
            lo, hi = mod.expert_lo, mod.expert_hi
            mod.w13_weight.data.copy_(w13_raw[lo:hi])
            mod.w13_weight_scale.data.copy_(s13_raw[lo:hi])
            mod.w13_weight_scale_2.data.copy_(g13_raw[lo:hi])
            mod.w2_weight.data.copy_(w2_raw[lo:hi])
            mod.w2_weight_scale.data.copy_(s2_raw[lo:hi])
            mod.w2_weight_scale_2.data.copy_(g2_raw[lo:hi])
        mod.process_weights_after_loading()
        ranks.append(mod)

    # 3. Verify QPN dequant bit-exactness on expert 0.
    dq_w13 = em.nvfp4_qpn_dequant_expert(
        ranks[0].w13_weight, ranks[0].w13_weight_scale, ranks[0].w13_weight_scale_2, 0
    )
    ref_w13 = _dequant_nvfp4_ref(w13_raw[0], s13_raw[0], g13_raw[0], stacked_g2=True).half()
    assert torch.equal(dq_w13, ref_w13), (
        f"W13 QPN dequant mismatch: max_err={(dq_w13.float() - ref_w13.float()).abs().max().item()}"
    )
    dq_w2 = em.nvfp4_qpn_dequant_expert(
        ranks[0].w2_weight, ranks[0].w2_weight_scale, ranks[0].w2_weight_scale_2, 0
    )
    ref_w2 = _dequant_nvfp4_ref(w2_raw[0], s2_raw[0], g2_raw[0], stacked_g2=False).half()
    assert torch.equal(dq_w2, ref_w2), (
        f"W2 QPN dequant mismatch: max_err={(dq_w2.float() - ref_w2.float()).abs().max().item()}"
    )
    if verbose:
        print("[PASS] QPN prepack + dequant bit-exact parity (W13 stacked & W2)")

    # 4. Verify router exact parity across small, medium, and large M.
    for m_rt in (1, 8, 16, 64, 512):
        x_rt = (torch.randn((m_rt, em._Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
        lg_rt = torch.mm(x_rt, gate_w.t(), out_dtype=torch.float32)
        probs = F.softmax(lg_rt, dim=-1)
        ref_w, ref_ids = torch.topk(probs, k=em._Q4S_TOPK, dim=-1, largest=True, sorted=True)
        ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
        for r in range(ep4c.Q4S_TP):
            lo, hi = r * em._Q4S_E_LOCAL, (r + 1) * em._Q4S_E_LOCAL
            ids, rw, _s2d, perm, gids, goff, lc = em.select_and_route_ep4_cuda(lg_rt, lo, hi)
            ref_local = torch.where(
                (ref_ids >= lo) & (ref_ids < hi), ref_ids - lo, torch.full_like(ref_ids, -1)
            ).int()
            assert torch.equal(ids, ref_local), f"Router ids mismatch at M={m_rt} rank={r}"
            w_err = (rw.view(m_rt, em._Q4S_TOPK) - ref_w).abs().max().item()
            assert w_err < 1e-6, f"Router weights mismatch at M={m_rt} rank={r}: err={w_err}"
            ref_lc = torch.bincount(ref_local[ref_local >= 0], minlength=em._Q4S_E_LOCAL).int()
            assert torch.equal(lc, ref_lc), f"Router local_counts mismatch at M={m_rt} rank={r}"
            n_loc = int(goff[min(m_rt * em._Q4S_TOPK, em._Q4S_E_LOCAL)].item())
            assert n_loc == int(ref_lc.sum().item()), f"Router n_local mismatch at M={m_rt}"
    if verbose:
        print("[PASS] q4s_ep4_route exact softmax top-8 + EP4 bucket-sort parity")

    # 5. End-to-end EP4 parity across all requested batch sizes.
    results: dict[int, dict[str, float]] = {}
    for m in batch_sizes:
        x = (torch.randn((m, em._Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
        ref_full = _reference_q4s_moe_fp32(x, gate_w, w13_raw, s13_raw, g13_raw, w2_raw, s2_raw, g2_raw)
        ep4_sum = torch.zeros((m, em._Q4S_H), dtype=torch.float32, device=dev)
        for r in range(ep4c.Q4S_TP):
            ep4_sum += ranks[r](x, gate_w).float()
        ep4_out = ep4_sum.half()

        diff = (ep4_out.float() - ref_full.float()).abs()
        max_abs = float(diff.max().item())
        cos = float(F.cosine_similarity(ep4_out.float().reshape(-1), ref_full.float().reshape(-1), dim=0).item())
        rel_l2 = float(diff.norm().item() / max(ref_full.float().norm().item(), 1e-6))
        results[m] = {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos}
        assert cos > 0.9999 and rel_l2 < 5e-3, (
            f"EP4 parity failed at M={m}: max_abs={max_abs:.5f}, rel_l2={rel_l2:.5f}, cos={cos:.6f}"
        )

        if m <= em.MAX_FUSED_TOKENS:
            lg = torch.mm(x, gate_w.t(), out_dtype=torch.float32)
            ids, rw, _, perm, gids, goff, _ = em.select_and_route_ep4_cuda(lg, 0, em._Q4S_E_LOCAL)
            out_fused = ranks[0](x, gate_w)
            out_pf = em.run_nvfp4_experts_prefill_cuda(
                x,
                ranks[0].w13_weight,
                ranks[0].w13_weight_scale,
                ranks[0].w13_weight_scale_2,
                ranks[0].w2_weight,
                ranks[0].w2_weight_scale,
                ranks[0].w2_weight_scale_2,
                ids,
                rw,
                precomputed_route=(perm, gids, goff),
                combine=True,
                mode=6,
            )
            f_err = (out_fused.float() - out_pf.float()).abs().max().item()
            assert f_err < 5e-3, f"Fused vs BM=8 mismatch at M={m}: err={f_err}"

        if verbose:
            path = "fused-persistent" if m <= em.MAX_FUSED_TOKENS else "route+hmma-prefill"
            print(f"[PASS] M={m:4d} ({path:18s}): max_abs={max_abs:.5f}, rel_l2={rel_l2:.6f}, cos={cos:.7f}")

    # 6. Verify all prefill modes.
    x_m = (torch.randn((96, em._Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
    lg_m = torch.mm(x_m, gate_w.t(), out_dtype=torch.float32)
    ids_m, rw_m, _, perm_m, gids_m, goff_m, _ = em.select_and_route_ep4_cuda(lg_m, 0, em._Q4S_E_LOCAL)
    ref_r0 = _reference_q4s_moe_fp32(
        x_m, gate_w, w13_raw, s13_raw, g13_raw, w2_raw, s2_raw, g2_raw, expert_lo=0, expert_hi=em._Q4S_E_LOCAL
    )
    for md in (1, 2, 3, 4, 5, 6, 7):
        out_md = em.run_nvfp4_experts_prefill_cuda(
            x_m,
            ranks[0].w13_weight,
            ranks[0].w13_weight_scale,
            ranks[0].w13_weight_scale_2,
            ranks[0].w2_weight,
            ranks[0].w2_weight_scale,
            ranks[0].w2_weight_scale_2,
            ids_m,
            rw_m,
            precomputed_route=(perm_m, gids_m, goff_m),
            combine=True,
            mode=md,
        )
        cos_md = float(F.cosine_similarity(out_md.float().reshape(-1), ref_r0.float().reshape(-1), dim=0).item())
        assert cos_md > 0.9999, f"Prefill mode={md} parity failed: cos={cos_md:.6f}"
    if verbose:
        print("[PASS] All 7 prefill modes (BM=8/16/32/64, 2-bucket, 3-bucket, cuBLAS ref) verified")

    # 7. Verify D_local == 0 fast exit (all tokens padded -> exact zeros).
    for m_pad in (1, 8, 16):
        x_p = torch.randn((m_pad, em._Q4S_H), dtype=torch.float16, device=dev).contiguous()
        pad_all = torch.ones((m_pad,), dtype=torch.bool, device=dev)
        if m_pad <= em.MAX_FUSED_TOKENS:
            out_p = em.ep4_nvfp4_moe_fused_cuda(
                x_p,
                gate_w,
                ranks[0].w13_weight,
                ranks[0].w13_weight_scale,
                ranks[0].w13_weight_scale_2,
                ranks[0].w2_weight,
                ranks[0].w2_weight_scale,
                ranks[0].w2_weight_scale_2,
                0,
                em._Q4S_E_LOCAL,
                is_padding=pad_all,
            )
        else:
            lg_p = torch.mm(x_p, gate_w.t(), out_dtype=torch.float32)
            ids_p, rw_p, _, perm_p, gids_p, goff_p, _ = em.select_and_route_ep4_cuda(
                lg_p, 0, em._Q4S_E_LOCAL, is_padding=pad_all
            )
            out_p = em.run_nvfp4_experts_prefill_cuda(
                x_p,
                ranks[0].w13_weight,
                ranks[0].w13_weight_scale,
                ranks[0].w13_weight_scale_2,
                ranks[0].w2_weight,
                ranks[0].w2_weight_scale,
                ranks[0].w2_weight_scale_2,
                ids_p,
                rw_p,
                precomputed_route=(perm_p, gids_p, goff_p),
                combine=True,
            )
        assert float(out_p.abs().max().item()) == 0.0, f"Non-zero output on all-padded M={m_pad}"
    if verbose:
        print("[PASS] D_local == 0 / all-padded exact-zero fast-exit verified")

    # 8. Verify CUDA graph capture + replay bit-exactness for M in {1, 8, 16, 64}.
    for m_cg in (1, 8, 16, 64):
        x_cg = (torch.randn((m_cg, em._Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
        eager_out = ranks[0](x_cg, gate_w).clone()
        torch.cuda.synchronize(dev)

        g = torch.cuda.CUDAGraph()
        static_x = x_cg.clone()
        with torch.cuda.graph(g):
            static_out = ranks[0](static_x, gate_w)
        static_out.zero_()
        g.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(static_out, eager_out), (
            f"CUDA graph replay mismatch at M={m_cg}: "
            f"max_err={(static_out.float() - eager_out.float()).abs().max().item()}"
        )
    if verbose:
        print("[PASS] CUDA graph capture & replay bit-exact for M in {1, 8, 16, 64}")

    return {"kernel_info": info, "batch_metrics": results}


# =============================================================================
# 4. FP8 Dense Self-Test (`fp8_dense.verify_parity_unit_test`)
# =============================================================================


def _err_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    o = out.float().reshape(-1)
    r = ref.float().reshape(-1)
    diff = (o - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = float(r.norm().item())
    rel_err = float(diff.norm().item()) / max(denom, 1e-12)
    cos = float(F.cosine_similarity(o.unsqueeze(0), r.unsqueeze(0)).item()) if o.numel() else 1.0
    return max_abs, rel_err, cos


@torch.inference_mode()
def verify_fp8_dense_parity(
    device: str | torch.device = "cuda:0",
    ms: tuple[int, ...] = (1, 2, 4, 6, 8, 16, 32, 64, 128, 256, 512, 1088),
    min_cos_fp16: float = 0.9995,
    min_cos_dequant: float = 0.99998,
    include_lm_head: bool = True,
    verbose: bool = True,
) -> dict[str, dict[str, float]]:
    """Standalone GPU parity suite across M in {1,2,4,6,8,16,32,64,128,256,512,1088}."""
    from . import fp8_dense as fp8

    dev = torch.device(device)
    torch.cuda.set_device(dev)
    torch.manual_seed(42)
    fp8._ensure_custom_ops()
    ext = fp8.load_q4s_fp8_ext(dev)
    fp8.preallocate_workspaces(dev)

    results: dict[str, dict[str, float]] = {}

    def _record(name: str, out: torch.Tensor, ref_fp16: torch.Tensor, ref_dq: torch.Tensor) -> None:
        ma16, re16, cos16 = _err_metrics(out, ref_fp16)
        madq, redq, cosdq = _err_metrics(out, ref_dq)
        results[name] = {
            "max_abs_fp16": ma16,
            "rel_err_fp16": re16,
            "cos_fp16": cos16,
            "max_abs_dq": madq,
            "rel_err_dq": redq,
            "cos_dq": cosdq,
        }
        if verbose:
            print(
                f"[PASS] {name:38s} | vsFP16: cos={cos16:.6f} rel={re16:.5f} max={ma16:.4f} "
                f"| vsDQ: cos={cosdq:.6f} rel={redq:.5f} max={madq:.4f}"
            )
        assert not torch.isnan(out).any() and not torch.isinf(out).any(), f"{name}: NaN/Inf!"
        cos16_thresh = min_cos_fp16 if out.numel() >= 16 else min(min_cos_fp16, 0.998)
        assert cos16 >= cos16_thresh, f"{name}: FP16 cos={cos16:.6f} < {cos16_thresh}"
        assert cosdq >= min_cos_dequant, f"{name}: DQ cos={cosdq:.6f} < {min_cos_dequant}"

    def _make_weight(n: int, k: int, pad_align: int = 64):
        w_fp16 = (torch.randn((n, k), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(k))).half()
        codes, s16, s32, n_pad, n_out = fp8.quantize_fp16_to_qpn8(w_fp16, pad_align=pad_align)
        w_dq = torch.empty((n_out, k), dtype=torch.float16, device=dev)
        ext.q4s_fp8_dequant_qpn8(codes.reshape(-1), s16, w_dq, n_out, k)
        return w_fp16, w_dq, codes, s16, s32, n_pad, n_out

    for tag, n, k, align in (
        ("dequant_hc_down_260x8192", 260, 8192, 32),
        ("dequant_gdn_3072x2048", 3072, 2048, 64),
        ("dequant_shared_down_2048x128", 2048, 128, 64),
    ):
        w_fp16, w_dq, _, _, _, _, _ = _make_weight(n, k, pad_align=align)
        wf = w_fp16.float()
        sc = (wf.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
        w_ref_dq = ((wf / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc[:, None]).half()
        _record(tag, w_dq, w_fp16, w_ref_dq)

    for tag, n, k in (
        ("lin_out_2048x1024", 2048, 1024),
        ("lin_shared_gu_256x2048", 256, 2048),
        ("lin_shared_dn_2048x128", 2048, 128),
    ):
        w_fp16, w_dq, codes, s16, s32, _, n_out = _make_weight(n, k, pad_align=64)
        for m in ms:
            x = torch.randn((m, k), device=dev, dtype=torch.float16)
            y = torch.ops.vllm.q4s_fp8_linear(x, codes, s16, s32, n_out, False)
            _record(f"{tag}_M{m}", y, F.linear(x.float(), w_fp16.float()).half(), F.linear(x.float(), w_dq.float()).half())

    w_qkvz16, w_qkvz_dq, qkvz_codes, qkvz_s16, _, _, _ = _make_weight(3072, 2048, pad_align=64)
    w_ba16 = (torch.randn((16, 2048), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(2048))).half()
    for m in ms:
        x = torch.randn((m, 2048), device=dev, dtype=torch.float16)
        qkv, z, b, a = torch.ops.vllm.q4s_fp8_gdn_input(x, qkvz_codes, qkvz_s16, w_ba16, 2048, 1024)
        ref16_qkvz = F.linear(x.float(), w_qkvz16.float()).half()
        refdq_qkvz = F.linear(x.float(), w_qkvz_dq.float()).half()
        ref16_ba = F.linear(x.float(), w_ba16.float()).half()
        _record(f"gdn_qkv_M{m}", qkv, ref16_qkvz[:, :2048], refdq_qkvz[:, :2048])
        _record(f"gdn_z_M{m}", z, ref16_qkvz[:, 2048:], refdq_qkvz[:, 2048:])
        _record(f"gdn_b_M{m}", b, ref16_ba[:, :8], ref16_ba[:, :8])
        _record(f"gdn_a_M{m}", a, ref16_ba[:, 8:], ref16_ba[:, 8:])

    for qkv_n in (2560, 3072):
        idx_n = 640
        w_cat16, w_cat_dq, slab_codes, slab_s16, _, _, _ = _make_weight(qkv_n + idx_n, 2048, pad_align=64)
        for m in ms:
            x = torch.randn((m, 2048), device=dev, dtype=torch.float16)
            qkv, idx_qk = torch.ops.vllm.q4s_fp8_qsa_input(x, slab_codes, slab_s16, qkv_n, idx_n)
            ref16 = F.linear(x.float(), w_cat16.float()).half()
            refdq = F.linear(x.float(), w_cat_dq.float()).half()
            _record(f"qsa{qkv_n}_qkv_M{m}", qkv, ref16[:, :qkv_n], refdq[:, :qkv_n])
            _record(f"qsa{qkv_n}_idx_M{m}", idx_qk, ref16[:, qkv_n:], refdq[:, qkv_n:])

    def _hc_ref(xn: torch.Tensor, wd: torch.Tensor, wu: torch.Tensor, use_combine: bool):
        down = F.linear(xn.float(), wd.float()).half()
        lora_raw = down[:, :256].float() * 0.25
        lora = (lora_raw * torch.sigmoid(lora_raw)).half()
        inj = down[:, 256:260] if use_combine else xn.new_zeros((xn.shape[0], 4))
        gate = F.linear(lora.float(), wu.float()).half()
        sig = torch.sigmoid(gate.float()).view(-1, 4, 2048)
        xv = xn.float().view(-1, 4, 2048)
        return ((sig * xv).sum(dim=1) * 0.25).half(), inj

    w_up16, w_up_dq, up_codes, up_s16, _, _, _ = _make_weight(8192, 256, pad_align=64)
    for use_combine in (True, False):
        n_dn = 260 if use_combine else 256
        w_dn16, w_dn_dq, dn_codes, dn_s16, _, _, _ = _make_weight(n_dn, 8192, pad_align=32)
        tag = "hc_comb" if use_combine else "hc_final"
        for m in ms:
            xn = torch.randn((m, 8192), device=dev, dtype=torch.float16)
            out, inj = torch.ops.vllm.q4s_fp8_hc_project(
                xn, dn_codes, dn_s16, up_codes, up_s16, use_combine
            )
            ref16_out, ref16_inj = _hc_ref(xn, w_dn16, w_up16, use_combine)
            refdq_out, refdq_inj = _hc_ref(xn, w_dn_dq, w_up_dq, use_combine)
            _record(f"{tag}_out_M{m}", out, ref16_out, refdq_out)
            if use_combine:
                _record(f"{tag}_inj_M{m}", inj, ref16_inj, refdq_inj)

    if include_lm_head:
        w_lm16, w_lm_dq, lm_codes, lm_s16, lm_s32, _, lm_n = _make_weight(62080, 2048, pad_align=64)
        for m in (1, 4, 8, 16, 64, 128):
            x = torch.randn((m, 2048), device=dev, dtype=torch.float16)
            y = torch.ops.vllm.q4s_fp8_linear(x, lm_codes, lm_s16, lm_s32, lm_n, True)
            _record(f"lm_head_M{m}", y, F.linear(x.float(), w_lm16.float()).half(), F.linear(x.float(), w_lm_dq.float()).half())

    if verbose:
        min_c16 = min(v["cos_fp16"] for v in results.values())
        min_cdq = min(v["cos_dq"] for v in results.values())
        print(
            f"\nALL {len(results)} PARITY CHECKS PASSED! "
            f"(min cos vs FP16 = {min_c16:.6f}, min cos vs dequant-FP8 = {min_cdq:.6f})"
        )
    return results
