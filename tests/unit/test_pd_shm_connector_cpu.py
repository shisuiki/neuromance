"""CPU unit tests for HoneycombPDConnector cross-topology wire format and boundary logic."""

from __future__ import annotations

import importlib
import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages" / "neuromance-kv"))


@pytest.fixture
def pd_mod(monkeypatch: pytest.MonkeyPatch):
    """Import neuromance_kv.pd_shm_connector with isolated KVConnector stubs if vllm is minimal."""
    need_stubs = False
    try:
        importlib.import_module("vllm.distributed.kv_transfer.kv_connector.v1")
    except Exception:
        need_stubs = True

    if need_stubs:
        for name in (
            "vllm",
            "vllm.distributed",
            "vllm.distributed.kv_transfer",
            "vllm.distributed.kv_transfer.kv_connector",
            "vllm.distributed.kv_transfer.kv_connector.v1",
            "vllm.distributed.kv_transfer.kv_connector.v1.base",
        ):
            if name not in sys.modules:
                m = types.ModuleType(name)
                m.__spec__ = importlib.machinery.ModuleSpec(name, None)
                m.__path__ = []
                monkeypatch.setitem(sys.modules, name, m)

        class _KVConnectorRole:
            SCHEDULER = "scheduler"
            WORKER = "worker"

        class _KVConnectorMetadata:
            pass

        class _SupportsHMA:
            pass

        class _KVConnectorBase_V1:
            def __init__(self, vllm_config=None, role=None, kv_cache_config=None):
                self._vllm_config = vllm_config
                self._role = role
                self._kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
                self._connector_metadata = None

            def bind_connector_metadata(self, meta):
                self._connector_metadata = meta

            def _get_connector_metadata(self):
                return self._connector_metadata

        v1_mod = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1"]
        base_mod = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.base"]
        monkeypatch.setattr(v1_mod, "KVConnectorBase_V1", _KVConnectorBase_V1, raising=False)
        monkeypatch.setattr(v1_mod, "KVConnectorRole", _KVConnectorRole, raising=False)
        monkeypatch.setattr(v1_mod, "SupportsHMA", _SupportsHMA, raising=False)
        monkeypatch.setattr(base_mod, "KVConnectorMetadata", _KVConnectorMetadata, raising=False)

    sys.modules.pop("neuromance_kv.pd_shm_connector", None)
    return importlib.import_module("neuromance_kv.pd_shm_connector")


def test_classify_kv_layer_all_five_qwen4_families(pd_mod):
    assert pd_mod.extract_layer_id("model.layers.3.self_attn.attn") == 3
    assert pd_mod.classify_kv_layer("model.layers.3.self_attn.attn") == ("qsa_kv", 3)
    assert pd_mod.classify_kv_layer("model.layers.39.self_attn.indexer.compressed_key_cache") == ("idx_comp", 39)
    assert pd_mod.classify_kv_layer("model.layers.7.self_attn.indexer.raw_key_cache") == ("idx_raw", 7)
    assert pd_mod.classify_kv_layer("model.layers.12.linear_attn") == ("gdn", 12)
    assert pd_mod.classify_kv_layer("model.layers.1.ple") == ("ple", 1)
    assert pd_mod.classify_kv_layer("model.embed_tokens") == ("unknown", -1)


def test_slice_gdn_conv_tp1_to_tp4_exact_qkv_layout(pd_mod):
    torch.manual_seed(0)
    q = torch.randn(3, 2048, dtype=torch.float16)
    k = torch.randn(3, 2048, dtype=torch.float16)
    v = torch.randn(3, 4096, dtype=torch.float16)
    conv_tp1 = torch.cat([q, k, v], dim=-1)

    sharded = pd_mod.slice_gdn_conv_tp1_to_tp4(conv_tp1, tp_size=4)
    assert sharded.shape == (4, 3, 2048)
    for r in range(4):
        expected = torch.cat(
            [
                q[:, r * 512 : (r + 1) * 512],
                k[:, r * 512 : (r + 1) * 512],
                v[:, r * 1024 : (r + 1) * 1024],
            ],
            dim=-1,
        )
        assert torch.equal(sharded[r], expected)


def test_extract_qsa_kv_block_fp16_all_layouts(pd_mod):
    torch.manual_seed(1)
    bs, h_kv, d = 64, 2, 256
    k_ref = torch.randn(bs, h_kv, d, dtype=torch.float16)
    v_ref = torch.randn(bs, h_kv, d, dtype=torch.float16)

    t4_blnhc = torch.zeros(3, h_kv, bs, 2 * d, dtype=torch.float16)
    t4_blnhc[1] = torch.cat([k_ref, v_ref], dim=-1).transpose(0, 1)
    k, v = pd_mod.extract_qsa_kv_block_fp16(t4_blnhc, 1, bs, h_kv)
    assert torch.equal(k, k_ref) and torch.equal(v, v_ref)

    t4_bnlhc = torch.zeros(3, bs, h_kv, 2 * d, dtype=torch.float16)
    t4_bnlhc[2] = torch.cat([k_ref, v_ref], dim=-1)
    k, v = pd_mod.extract_qsa_kv_block_fp16(t4_bnlhc, 2, bs, h_kv)
    assert torch.equal(k, k_ref) and torch.equal(v, v_ref)

    t5a = torch.zeros(3, 2, bs, h_kv, d, dtype=torch.float16)
    t5a[1, 0] = k_ref
    t5a[1, 1] = v_ref
    k, v = pd_mod.extract_qsa_kv_block_fp16(t5a, 1, bs, h_kv)
    assert torch.equal(k, k_ref) and torch.equal(v, v_ref)

    t5b = torch.zeros(2, 3, bs, h_kv, d, dtype=torch.float16)
    t5b[0, 2] = k_ref
    t5b[1, 2] = v_ref
    k, v = pd_mod.extract_qsa_kv_block_fp16(t5b, 2, bs, h_kv)
    assert torch.equal(k, k_ref) and torch.equal(v, v_ref)


@pytest.mark.parametrize("prompt_len", [1, 3, 4, 100, 2047, 2048, 2049, 4095, 4096, 4097])
def test_raw_key_ring_remapping_across_boundaries(prompt_len: int):
    cap_p, cap_d, compress_ratio, width = 4, 16, 4, 128
    ring_p = torch.zeros((cap_p, width), dtype=torch.float32)
    for pos in range(prompt_len):
        ring_p[pos % cap_p] = float(pos + 1)

    raw_rem = prompt_len % compress_ratio
    raw_start = prompt_len - raw_rem
    ring_d = torch.zeros((cap_d, width), dtype=torch.float32)
    if raw_rem > 0:
        idx_p = [(raw_start + k) % cap_p for k in range(raw_rem)]
        exported = ring_p[idx_p].clone()
        for k in range(raw_rem):
            ring_d[(raw_start + k) % cap_d] = exported[k]

    for pos in range(raw_start, prompt_len):
        assert float(ring_d[pos % cap_d, 0]) == float(pos + 1)


def test_tokens_json_atomic_roundtrip_and_cleanup(pd_mod, tmp_path: Path):
    pd_id = "pd_unit_test_01"
    sdir = tmp_path / pd_id
    sdir.mkdir(parents=True)
    pd_mod._atomic_write_json(
        sdir / "tokens.json",
        {
            "pd_id": pd_id,
            "prompt_len": 5,
            "prompt_token_ids": [10, 20, 30, 40, 50],
            "first_token_id": 99,
        },
    )
    loaded = pd_mod.read_pd_tokens(pd_id, shm_dir=tmp_path, wait_ms=5)
    assert loaded is not None
    assert loaded["prompt_token_ids"] == [10, 20, 30, 40, 50]
    assert loaded["first_token_id"] == 99

    pd_mod.cleanup_pd_slot(pd_id, shm_dir=tmp_path)
    assert not sdir.exists()


def test_start_load_kv_mmap_roundtrip_cpu(pd_mod, tmp_path: Path):
    """End-to-end CPU round-trip of start_load_kv over real mmap files (blk_0000.bin + state.bin)."""
    bs, sb, h_kv, target_tp = 64, 64, 2, 4
    num_sb = bs // sb
    kv_per_head = num_sb * 2 * sb * 148
    ref_per_head = bs * pd_mod.REFINE_INT8_BYTES_PER_TOK
    idx_comp_bytes = 16 * 128 * 2
    conv_bpl = target_tp * 3 * 16 * 2
    ssm_bpl = target_tp * 2 * 4 * 4 * 4
    ple_b = 9 * 16 * 2
    raw_rem = 3
    raw_row_bytes = 140 * 2
    raw_bpl = raw_rem * raw_row_bytes

    pd_id = "pd_mmap_roundtrip"
    sdir = tmp_path / pd_id
    sdir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    kv_bytes = rng.integers(0, 256, size=(h_kv, kv_per_head), dtype=np.uint8)
    ref_bytes = rng.integers(0, 256, size=(h_kv, ref_per_head), dtype=np.uint8)
    ic_bytes = rng.integers(0, 256, size=(idx_comp_bytes,), dtype=np.uint8)
    conv_bytes = rng.integers(0, 256, size=(target_tp, conv_bpl // target_tp), dtype=np.uint8)
    ssm_bytes = rng.integers(0, 256, size=(target_tp, ssm_bpl // target_tp), dtype=np.uint8)
    ple_bytes = rng.integers(0, 256, size=(ple_b,), dtype=np.uint8)
    raw_bytes = rng.integers(0, 256, size=(raw_rem, raw_row_bytes), dtype=np.uint8)

    with open(sdir / "blk_0000.bin", "wb") as f:
        f.write(kv_bytes.tobytes())
        f.write(ref_bytes.tobytes())
        f.write(ic_bytes.tobytes())
        f.write(conv_bytes.tobytes())
        f.write(ssm_bytes.tobytes())
        f.write(ple_bytes.tobytes())

    with open(sdir / "state.bin", "wb") as f:
        f.write(conv_bytes.tobytes())
        f.write(ssm_bytes.tobytes())
        f.write(ple_bytes.tobytes())
        f.write(raw_bytes.tobytes())

    pd_mod._atomic_write_json(
        sdir / "meta.json",
        {
            "version": 3,
            "pd_id": pd_id,
            "prompt_len": 67,
            "num_blocks": 1,
            "block_size": bs,
            "sub_block_size": sb,
            "compress_ratio": 4,
            "total_kv_heads": h_kv,
            "target_tp": target_tp,
            "include_refine": True,
            "include_mamba_snapshots": True,
            "qsa_layers": [3],
            "gdn_layers": [0],
            "ple_layers": [1],
            "idx_comp_bytes_per_block": idx_comp_bytes,
            "gdn_conv_bytes_per_layer": conv_bpl,
            "gdn_ssm_bytes_per_layer": ssm_bpl,
            "ple_bytes": ple_b,
            "raw_rem": raw_rem,
            "raw_width": 140,
            "raw_bytes_per_layer": raw_bpl,
        },
    )

    conn = object.__new__(pd_mod.HoneycombPDConnector)
    conn._is_consumer = True
    conn._is_producer = False
    conn._shm_dir = tmp_path
    conn._xfer_stream = None
    conn._tp_size = target_tp
    conn._tp_rank = 2
    conn._layer_to_gid = {
        ("qsa_kv", 3): 0,
        ("idx_comp", 3): 0,
        ("idx_raw", 3): 1,
        ("gdn", 0): 2,
        ("ple", 1): 3,
    }
    conn._qsa_kv = {3: torch.zeros((4, 2, sb, 1, 148), dtype=torch.uint8)}
    conn._idx_comp = {3: torch.zeros((4, 16, 1, 128), dtype=torch.float16)}
    conn._idx_raw = {3: torch.zeros((4, 8, 1, 140), dtype=torch.float16)}
    conn._gdn = {
        0: (
            torch.zeros((4, 3, 16), dtype=torch.float16),
            torch.zeros((4, 2, 4, 4), dtype=torch.float32),
        )
    }
    conn._ple = {1: torch.zeros((4, 9, 16), dtype=torch.float16)}

    meta = pd_mod.HoneycombPDMetadata(
        load_reqs=[
            pd_mod.LoadRequestTask(
                req_id="req-1",
                pd_id=pd_id,
                prompt_len=67,
                start_block_idx=0,
                num_blocks=1,
                phys_blocks_by_gid={0: [2], 1: [1], 2: [3], 3: [1]},
            )
        ]
    )
    conn.bind_connector_metadata(meta)

    conn.start_load_kv(forward_context=None)

    got_kv = conn._qsa_kv[3][2].view(torch.uint8).reshape(-1).numpy()
    assert np.array_equal(got_kv, kv_bytes[1])
    got_ic = conn._idx_comp[3][2].view(torch.uint8).reshape(-1).numpy()
    assert np.array_equal(got_ic, ic_bytes)
    got_conv = conn._gdn[0][0][3].view(torch.uint8).reshape(-1).numpy()
    assert np.array_equal(got_conv, conv_bytes[2])
    got_ssm = conn._gdn[0][1][3].view(torch.uint8).reshape(-1).numpy()
    assert np.array_equal(got_ssm, ssm_bytes[2])
    got_ple = conn._ple[1][1].view(torch.uint8).reshape(-1).numpy()
    assert np.array_equal(got_ple, ple_bytes)
    for k in range(raw_rem):
        got_row = conn._idx_raw[3][1][k, 0].view(torch.uint8).reshape(-1).numpy()
        assert np.array_equal(got_row, raw_bytes[k])


def test_start_load_kv_exact_block_boundary_with_spec_blocks_cpu(pd_mod, tmp_path: Path):
    """Regression test: L == block_size (2048) under mamba_cache_mode=align + DFly2-KV spec blocks.

    When prompt_len == bs and D allocates [prefix_blk, run_blk, spec_blk], step 1 (seq_len=bs+1)
    reads `run_idx = prompt_len // bs = 1` (`run_blk`), which sits strictly between `prev_idx = 0`
    and `blks[-1] = spec_blk`. Both `run_blk` and `prefix_blk` must receive final GDN/PLE state!
    """
    bs, sb, h_kv, target_tp = 64, 64, 2, 4
    kv_per_head = (bs // sb) * 2 * sb * 148
    ref_per_head = bs * pd_mod.REFINE_INT8_BYTES_PER_TOK
    idx_comp_bytes = 16 * 128 * 2
    conv_bpl = target_tp * 3 * 16 * 2
    ssm_bpl = target_tp * 2 * 4 * 4 * 4
    ple_b = 9 * 16 * 2

    pd_id = "pd_exact_boundary_spec"
    sdir = tmp_path / pd_id
    sdir.mkdir(parents=True)

    rng = np.random.default_rng(7)
    kv_bytes = rng.integers(0, 256, size=(h_kv, kv_per_head), dtype=np.uint8)
    ref_bytes = rng.integers(0, 256, size=(h_kv, ref_per_head), dtype=np.uint8)
    ic_bytes = rng.integers(0, 256, size=(idx_comp_bytes,), dtype=np.uint8)
    conv_bytes = rng.integers(0, 256, size=(target_tp, conv_bpl // target_tp), dtype=np.uint8)
    ssm_bytes = rng.integers(0, 256, size=(target_tp, ssm_bpl // target_tp), dtype=np.uint8)
    ple_bytes = rng.integers(0, 256, size=(ple_b,), dtype=np.uint8)

    with open(sdir / "blk_0000.bin", "wb") as f:
        f.write(kv_bytes.tobytes())
        f.write(ref_bytes.tobytes())
        f.write(ic_bytes.tobytes())
    with open(sdir / "state.bin", "wb") as f:
        f.write(conv_bytes.tobytes())
        f.write(ssm_bytes.tobytes())
        f.write(ple_bytes.tobytes())

    pd_mod._atomic_write_json(
        sdir / "meta.json",
        {
            "version": 3,
            "pd_id": pd_id,
            "prompt_len": bs,  # Exact multiple of block_size!
            "num_blocks": 1,
            "block_size": bs,
            "sub_block_size": sb,
            "compress_ratio": 4,
            "total_kv_heads": h_kv,
            "target_tp": target_tp,
            "include_refine": True,
            "include_mamba_snapshots": False,
            "qsa_layers": [3],
            "gdn_layers": [0],
            "ple_layers": [1],
            "idx_comp_bytes_per_block": idx_comp_bytes,
            "gdn_conv_bytes_per_layer": conv_bpl,
            "gdn_ssm_bytes_per_layer": ssm_bpl,
            "ple_bytes": ple_b,
            "raw_rem": 0,
            "raw_width": 140,
            "raw_bytes_per_layer": 0,
        },
    )

    conn = object.__new__(pd_mod.HoneycombPDConnector)
    conn._is_consumer = True
    conn._is_producer = False
    conn._shm_dir = tmp_path
    conn._xfer_stream = None
    conn._tp_size = target_tp
    conn._tp_rank = 1
    conn._layer_to_gid = {
        ("qsa_kv", 3): 0,
        ("idx_comp", 3): 0,
        ("gdn", 0): 2,
        ("ple", 1): 3,
    }
    conn._qsa_kv = {3: torch.zeros((6, 2, sb, 1, 148), dtype=torch.uint8)}
    conn._idx_comp = {3: torch.zeros((6, 16, 1, 128), dtype=torch.float16)}
    conn._idx_raw = {}
    conn._gdn = {
        0: (
            torch.zeros((6, 3, 16), dtype=torch.float16),
            torch.zeros((6, 2, 4, 4), dtype=torch.float32),
        )
    }
    conn._ple = {1: torch.zeros((6, 9, 16), dtype=torch.float16)}

    # GDN & PLE allocate [prefix_blk=1, run_blk=4, spec_blk=5] for seq_len = bs + 1!
    conn.bind_connector_metadata(
        pd_mod.HoneycombPDMetadata(
            load_reqs=[
                pd_mod.LoadRequestTask(
                    req_id="req-boundary",
                    pd_id=pd_id,
                    prompt_len=bs,
                    start_block_idx=0,
                    num_blocks=1,
                    phys_blocks_by_gid={0: [2, 3], 2: [1, 4, 5], 3: [1, 4, 5]},
                )
            ]
        )
    )
    conn.start_load_kv(forward_context=None)

    # Critical assertion: running block `4` (col 1) MUST have received exact GDN conv/ssm & PLE!
    assert np.array_equal(conn._gdn[0][0][4].view(torch.uint8).reshape(-1).numpy(), conv_bytes[1])
    assert np.array_equal(conn._gdn[0][1][4].view(torch.uint8).reshape(-1).numpy(), ssm_bytes[1])
    assert np.array_equal(conn._ple[1][4].view(torch.uint8).reshape(-1).numpy(), ple_bytes)


def test_producer_multi_connector_after_cpu_offload_hit(pd_mod, tmp_path: Path):
    """Inside MultiConnector([OffloadingConnector, HoneycombPDConnector]), OffloadingConnector
    restores prefix blocks asynchronously before P computes the final delta; verify
    HoneycombPDConnector exports ALL blocks 0..total_blks-1 + final state and advertises
    supports_transfer_polling=True.
    """
    conn = object.__new__(pd_mod.HoneycombPDConnector)
    conn._is_consumer = False
    conn._is_producer = True
    conn._shm_dir = tmp_path
    conn._block_size = 2048
    conn._qsa_gids = {0}
    conn._include_mamba_snaps = True
    conn._prod_reqs = {}
    conn._pending_loads = []
    conn._last_gc_t = 1e18

    assert conn.supports_transfer_polling is True

    # Step 0: OffloadingConnector hits 3 blocks (6144 tokens) async; MultiConnector calls
    # HoneycombPDConnector.update_state_after_alloc(req, blocks, num_external_tokens=0).
    req = types.SimpleNamespace(
        request_id="req-offload-1",
        num_prompt_tokens=7000,
        kv_transfer_params={"do_remote_decode": True, "pd_id": "pd_offload_hit"},
    )
    blocks_step0 = types.SimpleNamespace(get_block_ids=lambda: ([10, 11, 12], [20, 21, 22]))
    conn.update_state_after_alloc(req, blocks_step0, num_external_tokens=0)

    # Step 0 schedule does NOT compute req yet (parked in WAITING_FOR_REMOTE_KVS).
    meta0 = conn.build_connector_meta(
        types.SimpleNamespace(
            num_scheduled_tokens={},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=None,
        )
    )
    assert meta0.save_blocks == []
    assert meta0.save_finals == []

    # Step 1: Async CPU->GPU load finished; req scheduled with prev_comp=6144, n_sched=856
    # and full block_ids including newly allocated tail block (13 / 23).
    nr = types.SimpleNamespace(
        req_id="req-offload-1",
        num_computed_tokens=6144,
        block_ids=([10, 11, 12, 13], [20, 21, 22, 23]),
    )
    meta1 = conn.build_connector_meta(
        types.SimpleNamespace(
            num_scheduled_tokens={"req-offload-1": 856},
            scheduled_new_reqs=[nr],
            scheduled_cached_reqs=None,
        )
    )
    assert [t.logical_block_idx for t in meta1.save_blocks] == [0, 1, 2, 3]
    assert [t.include_mamba_snap for t in meta1.save_blocks] == [True, True, True, False]
    assert len(meta1.save_finals) == 1
    assert meta1.save_finals[0].prompt_len == 7000
    assert meta1.save_finals[0].num_blocks == 4
    assert meta1.save_finals[0].last_phys_by_gid == {0: 13, 1: 23}


def test_start_load_kv_no_spec_blocks_exact_boundary(pd_mod, tmp_path: Path):
    """With PP>=2 SM70 GDN spec-replay enabled (num_speculative_blocks=0), Mamba groups
    allocate [prefix_blk, run_blk] (no trailing spec blocks). Verify exact L % bs == 0
    writes final GDN/PLE state into both prefix_blk and run_blk cleanly.
    """
    bs, sb, h_kv, target_tp = 64, 64, 2, 4
    kv_per_head = (bs // sb) * 2 * sb * 148
    ref_per_head = bs * pd_mod.REFINE_INT8_BYTES_PER_TOK
    idx_comp_bytes = 16 * 128 * 2
    conv_bpl = target_tp * 3 * 16 * 2
    ssm_bpl = target_tp * 2 * 4 * 4 * 4
    ple_b = 9 * 16 * 2

    pd_id = "pd_nospec_boundary"
    sdir = tmp_path / pd_id
    sdir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    conv_bytes = rng.integers(0, 256, size=(target_tp, conv_bpl // target_tp), dtype=np.uint8)
    ssm_bytes = rng.integers(0, 256, size=(target_tp, ssm_bpl // target_tp), dtype=np.uint8)
    ple_bytes = rng.integers(0, 256, size=(ple_b,), dtype=np.uint8)

    with open(sdir / "blk_0000.bin", "wb") as f:
        f.write(np.zeros((h_kv, kv_per_head), dtype=np.uint8).tobytes())
        f.write(np.zeros((h_kv, ref_per_head), dtype=np.uint8).tobytes())
        f.write(np.zeros((idx_comp_bytes,), dtype=np.uint8).tobytes())
    with open(sdir / "state.bin", "wb") as f:
        f.write(conv_bytes.tobytes())
        f.write(ssm_bytes.tobytes())
        f.write(ple_bytes.tobytes())

    pd_mod._atomic_write_json(
        sdir / "meta.json",
        {
            "version": 3,
            "pd_id": pd_id,
            "prompt_len": bs,
            "num_blocks": 1,
            "block_size": bs,
            "sub_block_size": sb,
            "compress_ratio": 4,
            "total_kv_heads": h_kv,
            "target_tp": target_tp,
            "include_refine": True,
            "include_mamba_snapshots": False,
            "qsa_layers": [3],
            "gdn_layers": [0],
            "ple_layers": [1],
            "idx_comp_bytes_per_block": idx_comp_bytes,
            "gdn_conv_bytes_per_layer": conv_bpl,
            "gdn_ssm_bytes_per_layer": ssm_bpl,
            "ple_bytes": ple_b,
            "raw_rem": 0,
            "raw_width": 140,
            "raw_bytes_per_layer": 0,
        },
    )

    conn = object.__new__(pd_mod.HoneycombPDConnector)
    conn._is_consumer = True
    conn._is_producer = False
    conn._shm_dir = tmp_path
    conn._xfer_stream = None
    conn._tp_size = target_tp
    conn._tp_rank = 2
    conn._layer_to_gid = {("qsa_kv", 3): 0, ("idx_comp", 3): 0, ("gdn", 0): 2, ("ple", 1): 3}
    conn._qsa_kv = {3: torch.zeros((6, 2, sb, 1, 148), dtype=torch.uint8)}
    conn._idx_comp = {3: torch.zeros((6, 16, 1, 128), dtype=torch.float16)}
    conn._idx_raw = {}
    conn._gdn = {
        0: (
            torch.zeros((6, 3, 16), dtype=torch.float16),
            torch.zeros((6, 2, 4, 4), dtype=torch.float32),
        )
    }
    conn._ple = {1: torch.zeros((6, 9, 16), dtype=torch.float16)}

    # num_speculative_blocks=0: exactly 2 blocks [prefix_blk=1, run_blk=4] (no spec blocks!)
    conn.bind_connector_metadata(
        pd_mod.HoneycombPDMetadata(
            load_reqs=[
                pd_mod.LoadRequestTask(
                    req_id="req-nospec-boundary",
                    pd_id=pd_id,
                    prompt_len=bs,
                    start_block_idx=0,
                    num_blocks=1,
                    phys_blocks_by_gid={0: [2, 3], 2: [1, 4], 3: [1, 4]},
                )
            ]
        )
    )
    conn.start_load_kv(forward_context=None)

    for blk in (1, 4):
        assert np.array_equal(conn._gdn[0][0][blk].view(torch.uint8).reshape(-1).numpy(), conv_bytes[2])
        assert np.array_equal(conn._gdn[0][1][blk].view(torch.uint8).reshape(-1).numpy(), ssm_bytes[2])
        assert np.array_equal(conn._ple[1][blk].view(torch.uint8).reshape(-1).numpy(), ple_bytes)
