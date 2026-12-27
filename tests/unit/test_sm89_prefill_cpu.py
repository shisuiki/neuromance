"""CPU unit tests for q4sfuse.sm89_prefill (env knobs & smart Vision input normalization)."""

from __future__ import annotations

import pytest
import torch

from q4sfuse import sm89_prefill


def test_sm89_env_mode_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("Q4S_SM89_MODE", raising=False)
    monkeypatch.delenv("Q4S_SM89_MOE_MODE", raising=False)
    assert sm89_prefill.sm89_mode() == "int8"
    assert sm89_prefill.sm89_moe_mode() == "int8"

    monkeypatch.setenv("Q4S_SM89_MODE", "fp16_acc32")
    monkeypatch.setenv("Q4S_SM89_MOE_MODE", "same")
    assert sm89_prefill.sm89_mode() == "fp16_acc32"
    assert sm89_prefill.sm89_moe_mode() == "fp16"

    monkeypatch.setenv("Q4S_SM89_MOE_MODE", "fp8")
    assert sm89_prefill.sm89_moe_mode() == "fp8"


def test_qwen4_smart_input_norm_handles_raw_uint8_and_normalized_float() -> None:
    norm = sm89_prefill._Qwen4SmartInputNorm(
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), rescale=1.0 / 255.0
    )

    # 1. Raw [0..255] pixels (float > 2.0 or uint8) -> normalized to [-1, +1]
    raw_red = torch.tensor([[255.0, 0.0, 0.0], [0.0, 0.0, 255.0]], dtype=torch.float16)
    out_raw = norm(raw_red, torch.float16)
    assert out_raw.dtype == torch.float16
    assert torch.allclose(out_raw[0], torch.tensor([1.0, -1.0, -1.0], dtype=torch.float16), atol=1e-2)
    assert torch.allclose(out_raw[1], torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float16), atol=1e-2)

    raw_u8 = torch.tensor([[255, 0, 0], [0, 0, 255]], dtype=torch.uint8)
    out_u8 = norm(raw_u8, torch.float16)
    assert out_u8.dtype == torch.float16
    assert torch.allclose(out_u8[0], torch.tensor([1.0, -1.0, -1.0], dtype=torch.float16), atol=1e-2)

    # 2. Already normalized [-1, +1] floats -> passed through untouched (no double-normalization!)
    already_norm = torch.tensor([[1.0, -1.0, 0.0], [-0.5, 0.5, 1.0]], dtype=torch.float16)
    out_already = norm(already_norm, torch.float16)
    assert torch.equal(out_already, already_norm)
