# SPDX-License-Identifier: Apache-2.0
"""Unit and CUDA accuracy tests for VoltaQ68 (VQ8 & VQ6) kernels, config, and quantizer."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENGINE_ROOT = _REPO_ROOT / "engine"
_TOOLS_ROOT = _REPO_ROOT / "tools"
for _p in (str(_ENGINE_ROOT), str(_TOOLS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _has_cuda() -> bool:
    return torch.cuda.is_available()


# ---------------------------------------------------------------------------
# 1. Pure-CPU Packing, Dequantization, GPTQ/imatrix, and Config Resolution Tests
# ---------------------------------------------------------------------------


def test_vq6_pack_unpack_bit_exact_cpu():
    from vllm.platforms.sm70_vq import pack_u6_to_vq6, unpack_vq6_to_u6_cpu

    torch.manual_seed(42)
    u6 = torch.randint(0, 64, (17, 256), dtype=torch.uint8)
    # Include all boundary codes 0, 1, 15, 16, 31, 32, 47, 48, 63 explicitly
    u6[0, :64] = torch.arange(64, dtype=torch.uint8)
    q4, q2 = pack_u6_to_vq6(u6)
    assert q4.shape == (17, 128)
    assert q2.shape == (17, 64)
    rec = unpack_vq6_to_u6_cpu(q4, q2)
    assert torch.equal(u6, rec)


@pytest.mark.parametrize("group_size", [32, 64])
def test_vq8_vq6_quantize_and_dequant_cpu(group_size: int):
    from volta_q68_quantize import quantize_matrix_volta
    from vllm.platforms.sm70_vq import (
        vq6_dequant_to_fp16,
        vq6_linear,
        vq8_dequant_to_fp16,
        vq8_linear,
    )

    torch.manual_seed(7)
    n, k = 32, 256
    w = torch.randn(n, k) * 0.05 + 0.01  # slightly asymmetric distribution
    x_cal = torch.randn(512, k)
    h = (x_cal.T @ x_cal) / x_cal.shape[0]

    # VQ8 with GPTQ + clip search
    t8, wh8, err8 = quantize_matrix_volta(w, "vq8", group_size=group_size, H=h, use_gptq=True)
    assert err8 < 5e-4
    dq8 = vq8_dequant_to_fp16(t8["vq_q8"], t8["vq_d"], group_size=group_size)
    assert torch.allclose(dq8.float(), wh8, atol=2e-4, rtol=1e-3)

    # VQ6 with GPTQ + imatrix WLS
    t6, wh6, err6 = quantize_matrix_volta(w, "vq6", group_size=group_size, H=h, use_gptq=True)
    # VQ6 RTN control (no GPTQ, no clip)
    _, _, err6_rtn = quantize_matrix_volta(
        w, "vq6", group_size=group_size, H=h, use_gptq=False, use_clip_search=False
    )
    assert err6 < err6_rtn, f"GPTQ+imatrix ({err6:.3e}) must beat naive RTN ({err6_rtn:.3e})"
    assert err6 < 2e-3
    dq6 = vq6_dequant_to_fp16(t6["vq_q4"], t6["vq_q2"], t6["vq_dm"], group_size=group_size)
    assert torch.allclose(dq6.float(), wh6, atol=2e-4, rtol=1e-3)

    # Linear forward check on CPU
    x = torch.randn(4, k, dtype=torch.float16)
    y8 = vq8_linear(x, t8["vq_q8"], t8["vq_d"], group_size=group_size)
    y8_ref = (x.float() @ dq8.float().T).half()
    assert torch.allclose(y8, y8_ref, atol=2e-3, rtol=2e-3)

    y6 = vq6_linear(x, t6["vq_q4"], t6["vq_q2"], t6["vq_dm"], group_size=group_size)
    y6_ref = (x.float() @ dq6.float().T).half()
    assert torch.allclose(y6, y6_ref, atol=2e-3, rtol=2e-3)


def test_volta_q68_config_registration_and_scheme_resolution():
    pytest.importorskip("psutil")
    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS,
        get_quantization_config,
    )
    from vllm.model_executor.layers.quantization.volta_q68 import VoltaQ68Config

    assert "volta_q68" in QUANTIZATION_METHODS
    assert get_quantization_config("volta_q68") is VoltaQ68Config

    cfg = VoltaQ68Config.from_config(
        {
            "default_scheme": "vq6",
            "group_size": 64,
            "vq8_modules": [
                "lm_head",
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.v_proj",
                "model.layers.0.mlp.down_proj",
            ],
            "modules_to_not_convert": ["vision_encoder", "mlp.gate", "indexer"],
        }
    )
    cfg.packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    assert cfg.resolve_scheme("lm_head") == "vq8"
    assert cfg.resolve_scheme("model.layers.0.self_attn.qkv_proj") == "vq8"
    assert cfg.resolve_scheme("model.layers.0.mlp.down_proj") == "vq8"
    assert cfg.resolve_scheme("model.layers.0.mlp.gate_up_proj") == "vq6"
    assert cfg.resolve_scheme("model.layers.5.mlp.down_proj") == "vq6"
    assert cfg.resolve_scheme("vision_encoder.transformer.0.attn.q_proj") is None
    assert cfg.resolve_scheme("model.layers.0.mlp.gate") is None
    assert cfg.resolve_scheme("model.layers.3.self_attn.indexer.index_qk_proj") is None


# ---------------------------------------------------------------------------
# 2. Volta CUDA Kernel Exactness Tests (all regimes: GEMV, HMMA, Dequant, Emb)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("shape", [(256, 2048), (1152, 6656), (6656, 4992), (2048, 128)])
def test_cuda_vq8_and_vq6_all_regimes(group_size: int, shape: tuple[int, int]):
    from vllm.platforms.sm70_vq import (
        ensure_sm70_vq_loaded,
        pack_u6_to_vq6,
        vq6_dequant_to_fp16,
        vq6_linear,
        vq8_dequant_to_fp16,
        vq8_linear,
    )

    ext = ensure_sm70_vq_loaded()
    n, k = shape
    if k < 64 or k % group_size != 0:
        pytest.skip("shape not aligned")
    dev = torch.device("cuda:0")
    torch.manual_seed(123)

    # ---- VQ8 ----
    # Use realistic transformer weight scales (std(w) ~ 0.05..0.10) so FP16
    # outputs stay in O(1..5) and strict rtol=3e-3/atol=1e-2 validates exactness
    # without FP16 ULP noise at |y| ~ 100.
    q_i8 = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=dev)
    d_f16 = (torch.rand((n, k // group_size), device=dev) * 0.002 + 1e-4).half()
    w8_ref = (
        q_i8.float().view(n, k // group_size, group_size) * d_f16.float().unsqueeze(-1)
    ).view(n, k).half()

    dq8 = vq8_dequant_to_fp16(q_i8, d_f16, group_size=group_size)
    assert torch.equal(dq8, w8_ref), f"VQ8 dequant mismatch: max_err={(dq8 - w8_ref).abs().max().item()}"

    # ---- VQ6 ----
    u6 = torch.randint(0, 64, (n, k), dtype=torch.uint8, device=dev)
    q4, q2 = pack_u6_to_vq6(u6)
    dm = torch.empty((n, k // group_size, 2), dtype=torch.float16, device=dev)
    dm[..., 0] = (torch.rand((n, k // group_size), device=dev) * 0.008 + 1e-4).half()
    dm[..., 1] = ((torch.rand((n, k // group_size), device=dev) - 0.5) * 0.02).half()
    dm_2d = dm.reshape(n, (k // group_size) * 2).contiguous()
    w6_ref = (
        (u6.float().view(n, k // group_size, group_size) - 32.0) * dm[..., 0:1].float()
        + dm[..., 1:2].float()
    ).view(n, k).half()

    dq6 = vq6_dequant_to_fp16(q4, q2, dm_2d, group_size=group_size)
    assert (dq6.float() - w6_ref.float()).abs().max().item() <= 2e-3

    # Test GEMV (M=1, 4, 8), HMMA (M=16, 64, 128), and Regime C dequant+cuBLAS (M=384)
    for m in (1, 4, 8, 16, 64, 128, 384):
        x = (torch.randn((m, k), device=dev) * 0.25).half()
        y8_ref = (x.float() @ dq8.float().T).half()
        y8_got = vq8_linear(x, q_i8, d_f16, group_size=group_size)
        torch.testing.assert_close(
            y8_got.float(), y8_ref.float(), rtol=3e-3, atol=1e-2,
            msg=f"VQ8 linear M={m} shape={shape} G={group_size}",
        )

        y6_ref = (x.float() @ dq6.float().T).half()
        y6_got = vq6_linear(x, q4, q2, dm_2d, group_size=group_size)
        torch.testing.assert_close(
            y6_got.float(), y6_ref.float(), rtol=3e-3, atol=1e-2,
            msg=f"VQ6 linear M={m} shape={shape} G={group_size}",
        )

    # Explicitly exercise all 9 HMMA configs 0..8 on M=64
    x64 = (torch.randn((64, k), device=dev) * 0.25).half()
    y8_ref64 = (x64.float() @ dq8.float().T).half()
    y6_ref64 = (x64.float() @ dq6.float().T).half()
    out8 = torch.empty((64, n), dtype=torch.float16, device=dev)
    out6 = torch.empty((64, n), dtype=torch.float16, device=dev)
    for cfg in range(9):
        ext.vq8_hmma_gemm(x64, q_i8, d_f16, out8, group_size, cfg)
        torch.testing.assert_close(out8.float(), y8_ref64.float(), rtol=3e-3, atol=1e-2, msg=f"VQ8 cfg={cfg}")
        ext.vq6_hmma_gemm(x64, q4, q2, dm_2d, out6, group_size, cfg)
        torch.testing.assert_close(out6.float(), y6_ref64.float(), rtol=3e-3, atol=1e-2, msg=f"VQ6 cfg={cfg}")


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_cuda_vq8_vq6_embedding():
    from vllm.platforms.sm70_vq import (
        pack_u6_to_vq6,
        vq6_dequant_to_fp16,
        vq6_embedding,
        vq8_dequant_to_fp16,
        vq8_embedding,
    )

    dev = torch.device("cuda:0")
    v, h = 512, 6656
    idx = torch.tensor([0, 7, 511, -1, 600, 42], dtype=torch.int64, device=dev)

    q8 = torch.randint(-127, 128, (v, h), dtype=torch.int8, device=dev)
    d8 = (torch.rand((v, h // 64), device=dev) * 0.02 + 1e-4).half()
    w8 = vq8_dequant_to_fp16(q8, d8, group_size=64)
    got8 = vq8_embedding(idx, q8, d8, group_size=64)
    for i, r in enumerate(idx.tolist()):
        ref = w8[r] if 0 <= r < v else torch.zeros(h, dtype=torch.float16, device=dev)
        assert torch.equal(got8[i], ref)

    u6 = torch.randint(0, 64, (v, h), dtype=torch.uint8, device=dev)
    q4, q2 = pack_u6_to_vq6(u6)
    dm = (torch.randn((v, (h // 64) * 2), device=dev) * 0.02).half()
    w6 = vq6_dequant_to_fp16(q4, q2, dm, group_size=64)
    got6 = vq6_embedding(idx, q4, q2, dm, group_size=64)
    for i, r in enumerate(idx.tolist()):
        ref = w6[r] if 0 <= r < v else torch.zeros(h, dtype=torch.float16, device=dev)
        assert torch.equal(got6[i], ref)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "w13_type,w2_type,sh_mode",
    [
        (106, 106, 0),  # VQ6 + VQ6, no shared
        (106, 106, 3),  # VQ6 + VQ6 + VQ8_G64 shared
        (106, 108, 3),  # VQ6 w13 + VQ8 w2 (boundary layer!) + VQ8_G64 shared
        (108, 108, 3),  # VQ8 + VQ8 + VQ8_G64 shared
    ],
)
def test_cuda_ep4_moe_vq6_vq8_fused_and_prefill(w13_type: int, w2_type: int, sh_mode: int):
    import q4sfuse.ep4_moe_gguf as emg
    from vllm.platforms.sm70_vq import (
        pack_u6_to_vq6,
        vq6_dequant_to_fp16,
        vq8_dequant_to_fp16,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(999 + w13_type + w2_type + sh_mode)
    e_total, e_loc, h, inter, n13, topk, sh_i = 256, 64, 2048, 512, 1024, 8, 128
    lo, hi = 64, 128

    def _make_experts(n_out: int, k_in: int, qtype: int):
        w_ref = torch.empty((e_loc, n_out, k_in), dtype=torch.float16, device=dev)
        if qtype == emg.QTYPE_VQ8_G64:
            p0 = torch.empty((e_loc, n_out, k_in), dtype=torch.int8, device=dev)
            d = torch.empty((e_loc, n_out, k_in // 64), dtype=torch.float16, device=dev)
            for le in range(e_loc):
                qi = torch.randint(-127, 128, (n_out, k_in), dtype=torch.int8, device=dev)
                di = (torch.rand((n_out, k_in // 64), device=dev) * 0.002 + 1e-4).half()
                w_ref[le] = vq8_dequant_to_fp16(qi, di, group_size=64)
                emg.repack_vq8_split_to_tiled(qi, di, p0[le], d[le])
            return p0, None, None, d, w_ref
        p0 = torch.empty((e_loc, n_out, k_in // 2), dtype=torch.uint8, device=dev)
        p1 = torch.empty((e_loc, n_out, k_in // 4), dtype=torch.uint8, device=dev)
        dm = torch.empty((e_loc, n_out, (k_in // 64) * 2), dtype=torch.float16, device=dev)
        for le in range(e_loc):
            u6 = torch.randint(0, 64, (n_out, k_in), dtype=torch.uint8, device=dev)
            q4, q2 = pack_u6_to_vq6(u6)
            dmi = (torch.randn((n_out, (k_in // 64) * 2), device=dev) * 0.008).half()
            dmi[:, 0::2] = dmi[:, 0::2].abs().clamp_min(1e-4)
            w_ref[le] = vq6_dequant_to_fp16(q4, q2, dmi, group_size=64)
            emg.repack_vq6_split_to_tiled(q4, q2, dmi, p0[le], p1[le], dm[le])
        return p0, p1, None, dm, w_ref

    w13_p0, w13_p1, w13_p2, w13_d, w13_ref = _make_experts(n13, h, w13_type)
    w2_p0, w2_p1, w2_p2, w2_d, w2_ref = _make_experts(h, inter, w2_type)
    gate_w = (torch.randn((e_total, h), device=dev) * 0.05).half()

    sh_gu_q = sh_gu_d = sh_dn_q = sh_dn_d = sh_gt_w = None
    sh_gu_ref = sh_dn_ref = None
    if sh_mode == emg.SH_MODE_VQ8_G64:
        sh_gu_q = torch.randint(-127, 128, (2 * sh_i, h), dtype=torch.int8, device=dev)
        sh_gu_d = (torch.rand((2 * sh_i, h // 64), device=dev) * 0.002 + 1e-4).half()
        sh_dn_q = torch.randint(-127, 128, (h, sh_i), dtype=torch.int8, device=dev)
        sh_dn_d = (torch.rand((h, sh_i // 64), device=dev) * 0.002 + 1e-4).half()
        sh_gt_w = (torch.randn((1, h), device=dev) * 0.05).half()
        sh_gu_ref = vq8_dequant_to_fp16(sh_gu_q, sh_gu_d, group_size=64).float()
        sh_dn_ref = vq8_dequant_to_fp16(sh_dn_q, sh_dn_d, group_size=64).float()

    def _ref_forward(x_in: torch.Tensor) -> torch.Tensor:
        xf = x_in.float()
        logits = xf @ gate_w.float().T
        vals, idx = torch.topk(logits, k=topk, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        out = torch.zeros_like(xf)
        for t in range(x_in.shape[0]):
            for s in range(topk):
                ge = int(idx[t, s].item())
                if lo <= ge < hi:
                    le = ge - lo
                    h13 = xf[t : t + 1] @ w13_ref[le].float().T
                    g, u = h13.chunk(2, dim=-1)
                    inter_v = (torch.nn.functional.silu(g) * u * probs[t, s]).half().float()
                    out[t] += (inter_v @ w2_ref[le].float().T)[0]
        if sh_mode == emg.SH_MODE_VQ8_G64:
            sh13 = xf @ sh_gu_ref.T
            sg, su = sh13.chunk(2, dim=-1)
            sh_act = (torch.nn.functional.silu(sg) * su).half().float()
            sh_gate = torch.sigmoid(xf @ sh_gt_w.float().T)
            out += (sh_act @ sh_dn_ref.T) * sh_gate
        return out.half()

    # 1. Persistent 80-CTA fused decode (M=1, 4, 8)
    emg.preallocate_ep4_gguf_fused_scratch(dev)
    for m in (1, 4, 8):
        x = (torch.randn((m, h), device=dev) * 0.15).half()
        y_ref = _ref_forward(x)
        y_got = emg.ep4_gguf_moe_fused_cuda(
            x,
            gate_w,
            w13_type,
            w13_p0,
            w13_p1,
            w13_p2,
            w13_d,
            w2_type,
            w2_p0,
            w2_p1,
            w2_p2,
            w2_d,
            lo,
            hi,
            sh_mode=sh_mode,
            sh_gu_w=sh_gu_q,
            sh_gu_d=sh_gu_d,
            sh_dn_w=sh_dn_q,
            sh_dn_d=sh_dn_d,
            sh_gt_w=sh_gt_w,
        )
        torch.testing.assert_close(
            y_got.float(), y_ref.float(), rtol=3e-3, atol=1e-2,
            msg=f"EP4 fused M={m} ({w13_type},{w2_type},{sh_mode})",
        )

    # 2. Prefill HMMA.884 (modes 6=BM8, 1=BM16, 2=BM32, 3=BM64, 5=dequant+cuBLAS) on M=32
    # Exercise both pure VQ6 (106,106) and pure VQ8 (108,108) plus mixed (106,108).
    if sh_mode == 0 or (w13_type, w2_type) in ((108, 108), (106, 108)):
        emg.preallocate_ep4_route_scratch(dev, max_tokens=64)
        emg.preallocate_ep4_gguf_prefill_scratch(dev, max_tokens=64)
        x32 = (torch.randn((32, h), device=dev) * 0.15).half()
        # Routed-only reference (run_gguf_experts_prefill_cuda runs routed experts)
        xf32 = x32.float()
        logits32 = torch.mm(x32, gate_w.t(), out_dtype=torch.float32)
        vals32, idx32 = torch.topk(logits32, k=topk, dim=-1)
        probs32 = torch.softmax(vals32, dim=-1)
        y_ref32 = torch.zeros_like(xf32)
        for t in range(32):
            for s in range(topk):
                ge = int(idx32[t, s].item())
                if lo <= ge < hi:
                    le = ge - lo
                    h13 = xf32[t : t + 1] @ w13_ref[le].float().T
                    g, u = h13.chunk(2, dim=-1)
                    inter_v = (torch.nn.functional.silu(g) * u * probs32[t, s]).half().float()
                    y_ref32[t] += (inter_v @ w2_ref[le].float().T)[0]
        y_ref32 = y_ref32.half()
        ids, rw, _s2d, perm, gids, goff, _lc = emg.select_and_route_ep4_cuda(
            logits32, lo, hi, topk=topk, return_local_counts=False
        )
        for exec_mode in (6, 1, 2, 3, 5):
            y_got32 = emg.run_gguf_experts_prefill_cuda(
                x32,
                w13_type,
                w13_p0,
                w13_p1,
                w13_p2,
                w13_d,
                w2_type,
                w2_p0,
                w2_p1,
                w2_p2,
                w2_d,
                ids,
                rw,
                precomputed_route=(perm, gids, goff),
                combine=True,
                mode=exec_mode,
            )
            torch.testing.assert_close(
                y_got32.float(), y_ref32.float(), rtol=3e-3, atol=1e-2,
                msg=f"EP4 prefill mode={exec_mode} ({w13_type},{w2_type})",
            )
