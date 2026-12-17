"""CUDA kernel & numerical parity tests for DFly2-KV v2 (R2-Lean-445M) on Volta sm_70.

Runs two levels of checks:
  1. Self-contained synthetic kernel parity (`test_dfly2_r2_kernels_synthetic_cuda`):
     validates all DFly2-KV v2 CUDA ops (`r2_stage_a_norm`, `r2_stage_a_fuse`,
     `hc3_down_act`, `hc3_mix_weighted`, `hc3_combine_norm`, `add_slot_residual_norm`,
     and strided `w4_linear`) against FP32 PyTorch references with zero external
     checkpoint dependencies.
  2. Real-checkpoint load verification (`test_dfly2_r2_checkpoint_load_cuda`):
     when `Q4S_DFLY2_R2_CKPT` (default `/data/dfly2-checkpoints/q4_r2_lean_445m/export_final`)
     is present on disk, verifies `Q4SDFly2DraftModel` loads W4-g32 with `is_r2=True`,
     5 shared QSA tap layers `[23, 27, 31, 35] + corr=39`, and `I_local=2048 / HC_I_local=1024`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def _gemma_rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    wf = w.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * rms * (1.0 + wf)


@pytest.mark.gpu
@pytest.mark.sm70
def test_dfly2_r2_kernels_synthetic_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    from q4sfuse import dfly2

    ops = dfly2.dfly2_ops_ext()
    w4 = dfly2.dfly2_w4_ext()
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    B = 2
    BLK = dfly2.BLK
    N8 = B * BLK
    H = dfly2.H_DIM
    EPS = dfly2.EPS

    # 1. r2_stage_a_norm + r2_stage_a_fuse (per-stream Gemma RMSNorm over H=2048)
    e0 = torch.randn(B, H, device=dev, dtype=torch.float16) * 0.2
    prev_h4 = torch.randn(B, 4 * H, device=dev, dtype=torch.float16) * 0.2
    enorm_w = torch.randn(H, device=dev, dtype=torch.float16) * 0.1
    hnorm_w = torch.randn(H, device=dev, dtype=torch.float16) * 0.1
    e_norm = torch.empty(B, H, device=dev, dtype=torch.float16)
    h4_norm = torch.empty(B * 4, H, device=dev, dtype=torch.float16)
    ops.r2_stage_a_norm(e0, prev_h4, enorm_w, hnorm_w, e_norm, h4_norm, EPS)

    ref_enorm = _gemma_rms(e0, enorm_w, EPS)
    ref_h4norm = _gemma_rms(prev_h4.view(B * 4, H), hnorm_w, EPS)
    assert (e_norm.float() - ref_enorm).abs().max().item() < 5e-3
    assert (h4_norm.float() - ref_h4norm).abs().max().item() < 5e-3

    e_proj = torch.randn(B, H, device=dev, dtype=torch.float16) * 0.2
    h4_proj = torch.randn(B * 4, H, device=dev, dtype=torch.float16) * 0.2
    b3_delta = torch.randn(B, 3 * H, device=dev, dtype=torch.float16) * 0.1
    slot0_gate = torch.randn(3, H, device=dev, dtype=torch.float16) * 0.2
    mask_emb = torch.randn(BLK - 1, 3, H, device=dev, dtype=torch.float16) * 0.2
    slot_gate = torch.randn(BLK - 1, 3, H, device=dev, dtype=torch.float16) * 0.2
    ln0_w = torch.randn(3 * H, device=dev, dtype=torch.float16) * 0.1
    hyper_h_f32 = torch.empty(N8, 3 * H, device=dev, dtype=torch.float32)
    hc_normed = torch.empty(N8, 3 * H, device=dev, dtype=torch.float16)
    ops.r2_stage_a_fuse(
        e0, e_proj, h4_proj, b3_delta, slot0_gate, mask_emb, slot_gate, ln0_w,
        hyper_h_f32, hc_normed, EPS,
    )

    h4p = h4_proj.float().view(B, 4, H)
    ref_hh = torch.empty(B, BLK, 3, H, device=dev, dtype=torch.float32)
    e0f = e0.float()
    epf = e_proj.float()
    b3f = b3_delta.float().view(B, 3, H)
    s0g = slot0_gate.float()
    h3 = h4p[:, :3, :] + b3f
    for b in range(B):
        ref_hh[b, 0] = e0f[b].unsqueeze(0) + s0g * (epf[b].unsqueeze(0) + h3[b])
        for s in range(1, BLK):
            ref_hh[b, s] = mask_emb[s - 1].float() + slot_gate[s - 1].float() * h3[b]
    ref_hcn = _gemma_rms(ref_hh.view(N8, 3, H), ln0_w.view(1, 3, H), EPS).view(N8, 3 * H)
    ref_hh = ref_hh.view(N8, 3 * H)
    assert (hyper_h_f32 - ref_hh).abs().max().item() < 5e-3
    assert (hc_normed.float() - ref_hcn).abs().max().item() < 5e-3

    # 2. HC3 down_act (1/3 pre-scale + SiLU / 2*sigmoid), mix_weighted, combine_norm
    lr = 192
    in_raw = torch.randn(N8, 200, device=dev, dtype=torch.float16) * 0.3
    d_act = torch.empty(N8, lr, device=dev, dtype=torch.float16)
    inj = torch.empty(N8, 3, device=dev, dtype=torch.float32)
    ops.hc3_down_act(in_raw, d_act, inj)
    ref_dact = F.silu(in_raw[:, :lr].float() / 3.0)
    ref_inj = 2.0 * torch.sigmoid(in_raw[:, lr : lr + 3].float() / 3.0)
    assert (d_act.float() - ref_dact).abs().max().item() < 5e-3
    assert (inj - ref_inj).abs().max().item() < 5e-3

    up_out = torch.randn(N8, 3 * H, device=dev, dtype=torch.float16) * 0.2
    mixed = torch.empty(N8, H, device=dev, dtype=torch.float16)
    ops.hc3_mix_weighted(hc_normed, up_out, mixed)
    w3 = torch.sigmoid(up_out.float().view(N8, 3, H))
    ref_mixed = (hc_normed.float().view(N8, 3, H) * w3).sum(dim=1) / 3.0
    assert (mixed.float() - ref_mixed).abs().max().item() < 1e-2

    blk_out = torch.randn(N8, H, device=dev, dtype=torch.float16) * 0.2
    next_ln_w = torch.randn(3 * H, device=dev, dtype=torch.float16) * 0.1
    hh_copy = hyper_h_f32.clone()
    out_normed = torch.empty(N8, 3 * H, device=dev, dtype=torch.float16)
    ops.hc3_combine_norm(blk_out, hh_copy, inj, next_ln_w, out_normed, EPS)
    ref_hh2 = hyper_h_f32.view(N8, 3, H) + blk_out.float().unsqueeze(1) * inj.unsqueeze(-1)
    ref_on = _gemma_rms(ref_hh2, next_ln_w.view(1, 3, H), EPS).view(N8, 3 * H)
    assert (hh_copy - ref_hh2.view(N8, 3 * H)).abs().max().item() < 5e-3
    assert (out_normed.float() - ref_on).abs().max().item() < 5e-3

    # 3. add_slot_residual_norm
    h_blk = torch.randn(N8, H, device=dev, dtype=torch.float16) * 0.2
    delta = torch.randn(B, H, device=dev, dtype=torch.float16) * 0.2
    fnorm_w = torch.randn(H, device=dev, dtype=torch.float16) * 0.1
    h_corr = torch.empty(B, H, device=dev, dtype=torch.float16)
    slot = 3
    ops.add_slot_residual_norm(h_blk, delta, fnorm_w, h_corr, slot, EPS)
    ref_corr = _gemma_rms(h_blk.view(B, BLK, H)[:, slot, :].float() + delta.float(), fnorm_w, EPS)
    assert (h_corr.float() - ref_corr).abs().max().item() < 5e-3

    # 4. Strided w4_linear (Stage C hoisted hc_ffn_h [M, 2048] + hc_attn_h [M, 1600] -> mega [M, 3648])
    M = 14
    x_ffn = torch.randn(M, 3 * H, device=dev, dtype=torch.float16) * 0.2
    w_ffn = torch.randn(2048, 3 * H, device=dev, dtype=torch.float16) * 0.05
    wp_ffn = w4.prepack_w4(w_ffn, False)
    mega = torch.zeros(M, 3648, device=dev, dtype=torch.float16)
    contig = torch.zeros(M, 2048, device=dev, dtype=torch.float16)
    w4.w4_linear(x_ffn, wp_ffn, mega[:, :2048], 2048)
    w4.w4_linear(x_ffn, wp_ffn, contig, 2048)
    assert torch.equal(mega[:, :2048], contig), "strided w4_linear diverged from contiguous"
    assert torch.count_nonzero(mega[:, 2048:]) == 0, "strided w4_linear wrote out of bounds"


@pytest.mark.gpu
@pytest.mark.sm70
def test_dfly2_r2_checkpoint_load_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    ckpt = Path(os.environ.get("Q4S_DFLY2_R2_CKPT", "/data/dfly2-checkpoints/q4_r2_lean_445m/export_final"))
    if not (ckpt / "model.safetensors").is_file():
        pytest.skip(f"DFly2-KV v2 checkpoint not present at {ckpt}")

    from q4sfuse import dfly2

    dev = torch.device("cuda:0")
    m = dfly2.Q4SDFly2DraftModel(str(ckpt), tp_rank=0, tp_size=4, device=dev, use_w4=True)
    assert m.is_r2 is True
    assert m.i_local == 2048
    assert m.hc_i_local == 1024
    assert m.target_kv_layers == (23, 27, 31, 35)
    assert m.correction_kv_layer == 39
    assert len(m.layers) == 4
    del m
    torch.cuda.empty_cache()
