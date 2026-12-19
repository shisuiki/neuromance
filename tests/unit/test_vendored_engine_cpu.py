"""CPU verification tests for the vendored NEUROMANCE serving engine (`engine/`)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "engine"


def test_vendor_manifest_and_core_paths() -> None:
    manifest_path = ENGINE_DIR / "VENDOR_MANIFEST.json"
    assert manifest_path.is_file(), "engine/VENDOR_MANIFEST.json missing"
    data = json.loads(manifest_path.read_text())
    assert data["project"] == "NEUROMANCE"
    assert len(data["upstream_commit"]) == 40
    assert data["upstream_version"]

    for rel in (
        "vllm/compilation/breakable_cudagraph.py",
        "vllm/models/qwen4_exp/nvidia/model.py",
        "vllm/v1/kv_offload/factory.py",
        "vllm/v1/kv_offload/tiering/factory.py",
        "vllm/v1/worker/gpu/async_utils.py",
        "rust/Cargo.toml",
        "csrc",
    ):
        assert (ENGINE_DIR / rel).exists(), f"missing vendored engine path: engine/{rel}"


def test_vendored_kv_offload_registers_neuromance_tiers() -> None:
    factory_src = (ENGINE_DIR / "vllm/v1/kv_offload/factory.py").read_text()
    tier_src = (ENGINE_DIR / "vllm/v1/kv_offload/tiering/factory.py").read_text()
    assert "NeuromanceTieredOffloadingSpec" in factory_src
    assert "HoneycombTieredOffloadingSpec" in factory_src
    assert "neuromance_flash_ring" in tier_src
    assert "neuromance_shm_ring" in tier_src
    assert "honeycomb_flash_ring" in tier_src
    assert "honeycomb_shm_ring" in tier_src


def test_vendored_async_utils_supports_pinned_core_spin_override() -> None:
    src = (ENGINE_DIR / "vllm/v1/worker/gpu/async_utils.py").read_text()
    assert "NEUROMANCE_BLOCKING_COPY_EVENT" in src
    assert "_make_copy_event" in src
    assert "torch.Event(blocking=True)" not in src


def test_vendored_import_utils_disables_humming_under_volta_forever() -> None:
    src = (ENGINE_DIR / "vllm/utils/import_utils.py").read_text()
    assert "NEUROMANCE_DISABLE_HUMMING" in src
    assert "libvf_audit" in src
