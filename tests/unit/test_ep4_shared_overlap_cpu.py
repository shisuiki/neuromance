# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Volta SM-sharded MoE shared_expert overlap & Q8_0 dyn_smem guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from q4sfuse import _ep4_common as ep4_common
from q4sfuse import gguf_dense


def test_q8_0_hmma_dyn_smem_context_clamps_and_restores() -> None:
    assert gguf_dense._ACTIVE_HMMA_DYN_SMEM == 0
    with gguf_dense.q8_0_hmma_dyn_smem(53248):
        assert gguf_dense._ACTIVE_HMMA_DYN_SMEM == 53248
        with gguf_dense.q8_0_hmma_dyn_smem(999999):
            assert gguf_dense._ACTIVE_HMMA_DYN_SMEM == 53248
        assert gguf_dense._ACTIVE_HMMA_DYN_SMEM == 53248
    assert gguf_dense._ACTIVE_HMMA_DYN_SMEM == 0

    with gguf_dense.q8_0_hmma_dyn_smem(-16):
        assert gguf_dense._ACTIVE_HMMA_DYN_SMEM == 0
    assert gguf_dense._ACTIVE_HMMA_DYN_SMEM == 0


def test_ep4_overlap_shared_env_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("Q4S_EP4_OVERLAP_SHARED", raising=False)
    monkeypatch.delenv("Q4S_UVA_SM_SPLIT", raising=False)
    monkeypatch.delenv("Q4S_EP4_SHARED_SMEM", raising=False)
    monkeypatch.delenv("Q4S_EP4_SHARED_SMEM_MAX_M", raising=False)

    assert ep4_common.is_ep4_overlap_shared_enabled() is True
    assert ep4_common.ep4_shared_overlap_eager() is False
    assert ep4_common.ep4_shared_smem_bytes() == 53248
    assert ep4_common.ep4_shared_smem_max_m() == 160

    monkeypatch.setenv("Q4S_EP4_OVERLAP_SHARED", "0")
    assert ep4_common.is_ep4_overlap_shared_enabled() is False

    monkeypatch.setenv("Q4S_EP4_OVERLAP_SHARED", "always")
    assert ep4_common.is_ep4_overlap_shared_enabled() is True
    assert ep4_common.ep4_shared_overlap_eager() is True

    monkeypatch.setenv("Q4S_UVA_SM_SPLIT", "0")
    assert ep4_common.ep4_shared_smem_bytes() == 0

    monkeypatch.setenv("Q4S_UVA_SM_SPLIT", "1")
    monkeypatch.setenv("Q4S_EP4_SHARED_SMEM", "32768")
    assert ep4_common.ep4_shared_smem_bytes() == 32768


def test_run_shared_expert_overlapped_eager_sync_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("Q4S_EP4_OVERLAP_SHARED", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    calls: list[int] = []

    def _fake_shared(x: torch.Tensor) -> torch.Tensor:
        calls.append(int(x.shape[0]))
        return (x * 2.0).t().contiguous().t()  # deliberately non-contiguous

    block = SimpleNamespace(layer_idx=3, shared_expert=_fake_shared)
    x = torch.ones((16, 8), dtype=torch.float16)
    out, ev = ep4_common.run_shared_expert_overlapped(block, x, m=16, use_q8_smem=True)
    assert calls == [16]
    assert ev == 0
    assert out.is_contiguous()
    assert torch.equal(out, x * 2.0)
