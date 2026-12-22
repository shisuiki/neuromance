# SPDX-License-Identifier: Apache-2.0
"""Numerical parity & microbenchmark tests for NEUROMANCE SM70 Muse-Glimmer & DFlash2 kernels."""

from __future__ import annotations

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for SM70 Muse-Glimmer kernel tests"
)


def _ref_paged_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_per_req: int,
    window_left: int,
    causal: bool,
    softmax_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    num_reqs = seq_lens.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads = k_cache.shape[2]
    g = num_q_heads // num_kv_heads
    bs = k_cache.shape[1]
    is_fp8 = k_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
    out = torch.zeros_like(q, dtype=torch.float32)

    for r in range(num_reqs):
        sl = int(seq_lens[r].item())
        if sl <= 0:
            continue
        k_toks = []
        v_toks = []
        for t in range(sl):
            b = int(block_table[r, t // bs].item())
            o = t % bs
            kt = k_cache[b, o]
            vt = v_cache[b, o]
            if is_fp8:
                kt = kt.view(torch.float8_e4m3fn).float() * k_scale
                vt = vt.view(torch.float8_e4m3fn).float() * v_scale
            else:
                kt = kt.float()
                vt = vt.float()
            k_toks.append(kt)
            v_toks.append(vt)
        k_all = torch.stack(k_toks, dim=0)  # [sl, nkv, 128]
        v_all = torch.stack(v_toks, dim=0)  # [sl, nkv, 128]
        for j in range(q_per_req):
            qe = (sl - (q_per_req - 1 - j)) if causal else sl
            qs = max(0, qe - 1 - window_left) if window_left >= 0 else 0
            if qe <= qs:
                continue
            qr = q[r * q_per_req + j].float()  # [nq, 128]
            for h in range(num_q_heads):
                kh = h // g
                scores = (k_all[qs:qe, kh] @ qr[h]) * softmax_scale
                probs = torch.softmax(scores, dim=0)
                out[r * q_per_req + j, h] = probs @ v_all[qs:qe, kh]
    return out.to(torch.float16)


@pytest.mark.parametrize("is_fp8", [True, False])
@pytest.mark.parametrize("causal,window_left,n_q,n_kv,q_per_req", [
    (True, 2047, 8, 1, 16),   # Muse-Glimmer SWA DFlash2 verify (B=1, K=15)
    (True, -1, 8, 1, 8),      # Muse-Glimmer Full NoPE verify (B=2, K=7)
    (True, 2047, 8, 1, 4),    # Muse-Glimmer SWA verify (B=4, K=3)
    (False, 2047, 8, 2, 16),  # DFlash2 non-causal SWA draft (G=4)
    (False, -1, 8, 2, 16),    # DFlash2 non-causal Full draft
    (True, 64, 8, 1, 16),     # Tight SWA boundary stress test
])
def test_sm70_grouped_attn_d128_parity(is_fp8, causal, window_left, n_q, n_kv, q_per_req):
    from vllm.platforms.sm70_muse import sm70_grouped_attn_d128

    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    num_reqs = 2
    block_size = 16
    seq_lens_list = [137, 293]
    max_blocks = 32
    num_blocks = 64

    q = torch.randn((num_reqs * q_per_req, n_q, 128), dtype=torch.float16, device=dev) * 0.5
    k_f16 = torch.randn((num_blocks, block_size, n_kv, 128), dtype=torch.float16, device=dev) * 0.5
    v_f16 = torch.randn((num_blocks, block_size, n_kv, 128), dtype=torch.float16, device=dev) * 0.5
    k_scale, v_scale = 0.25, 0.5
    if is_fp8:
        k_cache = (k_f16.float() / k_scale).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        v_cache = (v_f16.float() / v_scale).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    else:
        k_cache, v_cache = k_f16, v_f16

    bt = torch.randint(0, num_blocks, (num_reqs, max_blocks), dtype=torch.int32, device=dev)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(128.0)

    ok = sm70_grouped_attn_d128(
        q, k_cache, v_cache, bt, seq_lens, out,
        q_per_req=q_per_req, window_left=window_left, causal=causal,
        softmax_scale=scale, k_scale=k_scale, v_scale=v_scale,
    )
    assert ok
    ref = _ref_paged_attn(
        q, k_cache, v_cache, bt, seq_lens,
        q_per_req=q_per_req, window_left=window_left, causal=causal,
        softmax_scale=scale, k_scale=k_scale, v_scale=v_scale,
    )
    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err < 2e-3, f"max_err={max_err}"


def test_sm70_gemma_rmsnorm_and_local_sandwich():
    from vllm.platforms.sm70_muse import ensure_sm70_muse_loaded

    ext = ensure_sm70_muse_loaded()
    assert ext is not None
    dev = torch.device("cuda:0")
    torch.manual_seed(7)

    for m in (1, 8, 32):
        x = torch.randn((m, 6656), dtype=torch.float16, device=dev)
        res = torch.randn((m, 6656), dtype=torch.float16, device=dev)
        w1 = torch.randn((6656,), dtype=torch.float32, device=dev) * 0.2
        w2 = torch.randn((6656,), dtype=torch.float32, device=dev) * 0.2

        # Single GemmaRMSNorm
        out = torch.empty_like(x)
        ext.sm70_gemma_rmsnorm(x, w1, out, 1e-5, True)
        xf = x.float()
        ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w1)).to(torch.float16)
        assert (out.float() - ref.float()).abs().max().item() < 2e-3

        # Fused local sandwich norm (post + res_add + pre)
        res_out = torch.empty_like(x)
        norm_out = torch.empty_like(x)
        ext.sm70_local_sandwich_h6656(x, res, w1, w2, res_out, norm_out, 1e-8, 1e-5, True)
        post = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-8) * (1.0 + w1)).to(torch.float16)
        ref_res = (res.float() + post.float()).to(torch.float16)
        rf = ref_res.float()
        ref_norm = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w2)).to(torch.float16)
        assert (res_out.float() - ref_res.float()).abs().max().item() < 2e-3
        assert (norm_out.float() - ref_norm.float()).abs().max().item() < 2e-3


def test_sm70_muse_qk_rope_and_sigmoid_mul():
    from vllm.platforms.sm70_muse import ensure_sm70_muse_loaded

    ext = ensure_sm70_muse_loaded()
    assert ext is not None
    dev = torch.device("cuda:0")
    torch.manual_seed(11)

    m, nq, nkv = 16, 8, 1
    q_size, kv_size = nq * 128, nkv * 128
    qkvg = torch.randn((m, q_size + 2 * kv_size + q_size), dtype=torch.float16, device=dev)
    pos = torch.randint(0, 1024, (m,), dtype=torch.int64, device=dev)
    cos_sin = torch.randn((1024, 128), dtype=torch.float32, device=dev)
    q_out = torch.empty((m, q_size), dtype=torch.float16, device=dev)
    k_out = torch.empty((m, kv_size), dtype=torch.float16, device=dev)
    scale_q = 1.25

    ext.sm70_muse_qk_rope(qkvg, pos, cos_sin, q_out, k_out, nq, nkv, 1e-5, scale_q, True)

    def ref_rope(t_in, scale):
        t = t_in.float().view(m, -1, 128)
        t = (t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-5) * scale).to(torch.float16).float()
        c = cos_sin[pos, :64].unsqueeze(1)
        s = cos_sin[pos, 64:].unsqueeze(1)
        x1, x2 = t[..., :64], t[..., 64:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).view(m, -1).to(torch.float16)

    assert (q_out.float() - ref_rope(qkvg[:, :q_size], scale_q).float()).abs().max().item() < 2e-3
    assert (k_out.float() - ref_rope(qkvg[:, q_size:q_size + kv_size], 1.0).float()).abs().max().item() < 2e-3

    # Sigmoid mul reading gate directly from qkvg
    attn_out = torch.randn((m, q_size), dtype=torch.float16, device=dev)
    out = torch.empty_like(attn_out)
    gate_off = q_size + 2 * kv_size
    ext.sm70_sigmoid_mul_qkvg(qkvg, attn_out, out, gate_off)
    ref_sm = (torch.sigmoid(qkvg[:, gate_off:].float()) * attn_out.float()).to(torch.float16)
    assert (out.float() - ref_sm.float()).abs().max().item() < 2e-3


def test_sm70_dflash_context_kv_insert_fp8():
    from vllm.platforms.sm70_muse import ensure_sm70_muse_loaded

    ext = ensure_sm70_muse_loaded()
    assert ext is not None
    dev = torch.device("cuda:0")
    torch.manual_seed(19)

    num_ctx, L, nkv, bs, num_blocks = 12, 5, 2, 16, 8
    all_kv = torch.randn((num_ctx, L, 2, nkv, 128), dtype=torch.float16, device=dev) * 0.5
    k_norm_w = torch.randn((L, 128), dtype=torch.float16, device=dev) * 0.3 + 1.0
    pos = torch.randint(0, 512, (num_ctx,), dtype=torch.int64, device=dev)
    cos_sin = torch.randn((512, 128), dtype=torch.float16, device=dev)
    slots = torch.tensor([0, 1, 17, 18, -1, 33, 34, 50, 51, 64, 65, 80], dtype=torch.int64, device=dev)

    k_caches = [torch.zeros((num_blocks, bs, nkv, 128), dtype=torch.uint8, device=dev) for _ in range(L)]
    v_caches = [torch.zeros((num_blocks, bs, nkv, 128), dtype=torch.uint8, device=dev) for _ in range(L)]
    k_ptrs = torch.tensor([t.data_ptr() for t in k_caches], dtype=torch.int64, device=dev)
    v_ptrs = torch.tensor([t.data_ptr() for t in v_caches], dtype=torch.int64, device=dev)
    inv_ks = torch.full((L,), 2.0, dtype=torch.float32, device=dev)
    inv_vs = torch.full((L,), 4.0, dtype=torch.float32, device=dev)

    ext.sm70_dflash_context_kv_insert(
        all_kv, k_norm_w, pos, cos_sin, slots, k_ptrs, v_ptrs, inv_ks, inv_vs,
        bs, k_caches[0].stride(0), k_caches[0].stride(1), k_caches[0].stride(2), 1e-5, True,
    )

    for m in range(num_ctx):
        s = int(slots[m].item())
        if s < 0:
            continue
        b, o = s // bs, s % bs
        for l in range(L):
            kx = all_kv[m, l, 0].float()
            kn = (kx * torch.rsqrt(kx.pow(2).mean(-1, keepdim=True) + 1e-5) * k_norm_w[l].float()).to(torch.float16).float()
            c = cos_sin[pos[m], :64].float()
            sn = cos_sin[pos[m], 64:].float()
            kr = torch.cat([kn[:, :64] * c - kn[:, 64:] * sn, kn[:, 64:] * c + kn[:, :64] * sn], dim=-1)
            ref_k = (kr * 2.0).to(torch.float8_e4m3fn).float()
            ref_v = (all_kv[m, l, 1].float() * 4.0).to(torch.float8_e4m3fn).float()
            got_k = k_caches[l][b, o].view(torch.float8_e4m3fn).float()
            got_v = v_caches[l][b, o].view(torch.float8_e4m3fn).float()
            assert (got_k - ref_k).abs().max().item() <= 0.125
            assert (got_v - ref_v).abs().max().item() <= 0.125


def test_sm70_draftscreen_h6656_recall():
    from vllm.platforms.sm70_draftscreen_h6656 import (
        N_WORDS,
        build_codes_from_vq8,
        ensure_ds6656_loaded,
    )
    from vllm.platforms.sm70_vq import vq8_linear

    ext = ensure_ds6656_loaded()
    assert ext is not None
    dev = torch.device("cuda:0")
    torch.manual_seed(123)

    V, R, KEEP = 4096, 15, 96
    q8 = torch.randint(-127, 128, (V, 6656), dtype=torch.int8, device=dev)
    d = torch.rand((V, 104), dtype=torch.float16, device=dev) * 0.02 + 0.001
    # Inject strong signal rows so top-16 are well-separated like real LLM logits
    x = torch.randn((R, 6656), dtype=torch.float16, device=dev) * 0.2
    for r in range(R):
        # Make row (r*17) strongly aligned with x[r]
        target_v = (r * 17) % V
        q8[target_v] = (x[r].sign() * 100).to(torch.int8)

    state = build_codes_from_vq8(q8, d, group_size=64, cache_key=None)
    q_planes = torch.empty((R, 4, N_WORDS), dtype=torch.int32, device=dev)
    q_scale = torch.empty((R,), dtype=torch.float32, device=dev)
    q_sum_qi = torch.empty((R,), dtype=torch.float32, device=dev)
    cand_ids = torch.empty((R, 32, 4), dtype=torch.int32, device=dev)
    cand_scores = torch.empty((R, 32, 4), dtype=torch.float32, device=dev)

    ext.screen_h6656(
        x, state["codes"], state["rowf"], state["row_popc"], state["d_bits"],
        q_planes, q_scale, q_sum_qi, cand_ids, cand_scores, 32, 4,
    )
    _, sel = torch.topk(cand_scores.view(R, -1), k=KEEP, dim=-1, sorted=False)
    keep_ids = torch.gather(cand_ids.view(R, -1), 1, sel).contiguous()
    logits_rr = torch.empty((R, KEEP), dtype=torch.float32, device=dev)
    ext.rerank_vq8_h6656(x, q8, d, keep_ids, logits_rr)

    exact = vq8_linear(x, q8, d, group_size=64).float()
    exact_top1 = exact.argmax(dim=-1)
    got_top1 = torch.gather(keep_ids, 1, logits_rr.argmax(dim=-1, keepdim=True)).squeeze(1)
    assert torch.equal(exact_top1, got_top1), f"top1 mismatch: {exact_top1} vs {got_top1}"
    # Verify reranked FP32 logits match exact FP16 VQ8 logits within 1 FP16 ULP (~1e-3 rel)
    exact_at_got = torch.gather(exact, 1, got_top1.unsqueeze(1)).squeeze(1)
    got_max = logits_rr.max(dim=-1).values
    rel_err = ((exact_at_got - got_max).abs() / exact_at_got.abs().clamp_min(1.0)).max().item()
    assert rel_err < 2e-3, f"rel_err={rel_err}"
