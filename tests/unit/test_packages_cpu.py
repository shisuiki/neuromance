"""CPU-only unit tests for NEUROMANCE package metadata, configs, and adaptive spec_k controllers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {
    "neuromance-kv": ("neuromance_kv", "neuromance_kv:register", False),
    "inkling-v100": ("inkling_v100", "inkling_v100:register", True),
    "q27fuse": ("q27fuse", "q27fuse:register", True),
    "q4sfuse": ("q4sfuse", "q4sfuse:register", True),
}


@pytest.mark.parametrize("pkg_dir,spec", list(PACKAGES.items()))
def test_pyproject_metadata_and_entrypoints(pkg_dir: str, spec: tuple[str, str, bool]) -> None:
    module_name, entry_target, has_cuda = spec
    pyproject = REPO_ROOT / "packages" / pkg_dir / "pyproject.toml"
    assert pyproject.is_file(), f"Missing {pyproject}"

    data = tomllib.loads(pyproject.read_text())
    assert data["project"]["name"] == pkg_dir
    ep = data["project"]["entry-points"]["vllm.general_plugins"]
    assert ep[module_name] == entry_target

    if has_cuda:
        pkg_data = data["tool"]["setuptools"]["package-data"][module_name]
        assert "csrc/*.cu" in pkg_data and "csrc/*.cuh" in pkg_data
        csrc_dir = REPO_ROOT / "packages" / pkg_dir / module_name / "csrc"
        cu_files = list(csrc_dir.glob("*.cu"))
        assert len(cu_files) > 0, f"No .cu kernels found in {csrc_dir}"
        build_sh = REPO_ROOT / "packages" / pkg_dir / "build.sh"
        assert build_sh.is_file(), f"Missing AOT build script {build_sh}"


def test_package_imports_on_cpu() -> None:
    for pkg_dir, (mod_name, _, _) in PACKAGES.items():
        mod = __import__(mod_name)
        assert hasattr(mod, "register"), f"{pkg_dir} missing register()"
    # Verify backward-compatible honeycomb_kv shim & neuromance_kv entry points
    compat = __import__("honeycomb_kv")
    assert hasattr(compat, "register")
    assert compat.register is __import__("neuromance_kv").register
    pyproject = REPO_ROOT / "packages" / "neuromance-kv" / "pyproject.toml"
    ep = tomllib.loads(pyproject.read_text())["project"]["entry-points"]["vllm.general_plugins"]
    assert ep["neuromance_kv"] == "neuromance_kv:register"
    assert ep["honeycomb_kv"] == "honeycomb_kv:register"


def test_q4s_config_detection() -> None:
    from q4sfuse.profile import is_q4s_config

    q4s_cfg = SimpleNamespace(
        architectures=["Qwen4MoeForConditionalGeneration"],
        model_type="qwen4_moe",
        text_config=SimpleNamespace(model_type="qwen4_moe_text", hidden_size=2048),
    )
    assert is_q4s_config(q4s_cfg)

    q4s_text_only = SimpleNamespace(
        architectures=["Qwen4MoeForCausalLM"],
        model_type="qwen4_moe",
    )
    assert is_q4s_config(q4s_text_only)

    non_q4s = SimpleNamespace(
        architectures=["Qwen3_5ForCausalLM"],
        model_type="qwen3_5",
        text_config=SimpleNamespace(model_type="qwen3_5_text", hidden_size=5120),
    )
    assert not is_q4s_config(non_q4s)


def test_q4s_spec_k_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    from q4sfuse import spec_k

    monkeypatch.setenv("Q4S_SPEC_K", "off")
    assert spec_k.config() is None
    assert spec_k.k_for(12, 7, None) == 7

    monkeypatch.setenv("Q4S_SPEC_K", "7@1,5@2,4@9,3@13")
    cfg = spec_k.config()
    assert cfg == [(1, 7), (2, 5), (9, 4), (13, 3)]
    assert spec_k.k_for(1, 7, cfg) == 7
    assert spec_k.k_for(2, 7, cfg) == 5
    assert spec_k.k_for(8, 7, cfg) == 5
    assert spec_k.k_for(9, 7, cfg) == 4
    assert spec_k.k_for(12, 7, cfg) == 4
    assert spec_k.k_for(13, 7, cfg) == 3
    assert spec_k.k_for(16, 7, cfg) == 3
    # Clamping against server max K
    assert spec_k.k_for(1, 5, cfg) == 5

    rngs = spec_k.ranges(cfg, K=7, max_reqs=16)
    assert rngs == [(7, 1, 1), (5, 2, 8), (4, 9, 12), (3, 13, 16)]


def test_q4s_spec_k_non_monotonic_dfly2_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-monotonic DFly2-KV v2 schedules (B=2 M=8 fastpath) and repeated-K bucket merge."""
    from q4sfuse import spec_k

    # Production GGUF AD-Q6_K-Repair + Q4S_REFINE=kv schedule
    monkeypatch.setenv("Q4S_SPEC_K", "7@1,3@2,4@3,3@6")
    cfg = spec_k.config()
    assert cfg == [(1, 7), (2, 3), (3, 4), (6, 3)]
    expected_k = [7, 3, 4, 4, 4] + [3] * 11
    assert [spec_k.k_for(b, 7, cfg) for b in range(1, 17)] == expected_k

    rngs = spec_k.ranges(cfg, K=7, max_reqs=16)
    assert rngs == [(7, 1, 1), (3, 2, 2), (4, 3, 5), (3, 6, 16)]

    # Verify repeated K=3 buckets merge cleanly without duplicates (matches dfly2.py capture logic)
    by_k: dict[int, list[int]] = {}
    for k_val, lo, hi in rngs:
        by_k[k_val] = sorted(set(by_k.get(k_val, [])) | set(spec_k.capture_counts(lo, hi)))
    assert by_k[7] == [1]
    assert by_k[4] == [3, 4, 5]
    assert by_k[3] == [2, 6, 8, 10, 12, 16]

    # NVFP4 schedule holds K=4 through B=6
    monkeypatch.setenv("Q4S_SPEC_K", "7@1,3@2,4@3,3@7")
    cfg_nv = spec_k.config()
    assert [spec_k.k_for(b, 7, cfg_nv) for b in range(1, 17)] == [7, 3, 4, 4, 4, 4] + [3] * 10


def test_q4s_dfly2_v2_tap_layers_and_r2_hc3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify auto-detection of DFly2-KV v1/v2 QSA tap layers and 8-aligned R2HC3Module packing."""
    from q4sfuse import dfly2, qsa_nvfp4

    monkeypatch.delenv("Q4S_NVFP4_TAP_LAYERS", raising=False)
    monkeypatch.delenv("Q4S_DFLY2_CKPT", raising=False)
    monkeypatch.delenv("Q4S_DFLY2_SYNTHETIC_TEST", raising=False)
    assert qsa_nvfp4._tap_layers_set() == frozenset()

    # DFly2-KV v1 (4 tap layers)
    v1_dir = tmp_path / "dfly2_v1"
    v1_dir.mkdir()
    (v1_dir / "config.json").write_text(
        json.dumps({"model_type": "q4_dfly2_kv", "target_kv_layers": [27, 31, 35, 39]})
    )
    monkeypatch.setenv("Q4S_DFLY2_CKPT", str(v1_dir))
    assert qsa_nvfp4._tap_layers_set() == frozenset({27, 31, 35, 39})

    # DFly2-KV v2 / R2-Lean-445M (4 Stage-B layers + Stage-C correction layer 39 = 5 tap layers)
    v2_dir = tmp_path / "dfly2_v2"
    v2_dir.mkdir()
    (v2_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "q4_dfly2_kv_r2",
                "target_kv_layers": [23, 27, 31, 35],
                "correction_kv_layer": 39,
            }
        )
    )
    monkeypatch.setenv("Q4S_DFLY2_CKPT", str(v2_dir))
    assert qsa_nvfp4._tap_layers_set() == frozenset({23, 27, 31, 35, 39})

    # Explicit override wins over checkpoint config
    monkeypatch.setenv("Q4S_NVFP4_TAP_LAYERS", "23,39")
    assert qsa_nvfp4._tap_layers_set() == frozenset({23, 39})

    # R2HC3Module fused [6144, 200] (8-aligned HMMA) weight packing on CPU
    H3 = 3 * dfly2.H_DIM
    lr = 192
    w_norm = torch.randn(H3, dtype=torch.bfloat16)
    w_down = torch.randn(lr, H3, dtype=torch.bfloat16)
    w_up = torch.randn(H3, lr, dtype=torch.bfloat16)
    w_inj = torch.randn(3, H3, dtype=torch.bfloat16)
    sd = {
        "p.hc_norm.weight": w_norm,
        "p.input_mix_weight_down.weight": w_down,
        "p.input_mix_weight_up.weight": w_up,
        "p.block_inject_weight.weight": w_inj,
    }
    mod = dfly2.R2HC3Module(sd, "p", torch.device("cpu"), hc_count=3, hc_lowrank=lr, use_combine=True)
    assert mod.down_out_pad == 200  # ceil((192 + 3) / 8) * 8
    assert tuple(mod.down_inj_wt.shape) == (H3, 200)
    assert tuple(mod.up_wt.shape) == (lr, H3)
    assert torch.equal(mod.down_inj_wt[:, :lr], w_down.to(torch.float16).t())
    assert torch.equal(mod.down_inj_wt[:, lr : lr + 3], w_inj.to(torch.float16).t())
    assert torch.count_nonzero(mod.down_inj_wt[:, lr + 3 :]) == 0

    mod_nc = dfly2.R2HC3Module(sd, "p", torch.device("cpu"), hc_count=3, hc_lowrank=lr, use_combine=False)
    assert mod_nc.down_out_pad == 192
    assert tuple(mod_nc.down_inj_wt.shape) == (H3, 192)


def test_q27_spec_k_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    from q27fuse import spec_k

    monkeypatch.delenv("Q27_SPEC_K", raising=False)
    assert spec_k.config() is None

    monkeypatch.setenv("Q27_SPEC_K", "5@1,3@4,2@17")
    cfg = spec_k.config()
    assert cfg == [(1, 5), (4, 3), (17, 2)]
    assert spec_k.k_for(1, 5, cfg) == 5
    assert spec_k.k_for(3, 5, cfg) == 5
    assert spec_k.k_for(4, 5, cfg) == 3
    assert spec_k.k_for(16, 5, cfg) == 3
    assert spec_k.k_for(17, 5, cfg) == 2

    # Legacy colon syntax "k:n"
    monkeypatch.setenv("Q27_SPEC_K", "3:8")
    cfg_legacy = spec_k.config()
    assert spec_k.k_for(1, 5, cfg_legacy) == 5
    assert spec_k.k_for(8, 5, cfg_legacy) == 3


def test_inkling_spec_k_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    from inkling_v100 import spec_k

    monkeypatch.setenv("INKLING_SPEC_K", "0")
    assert spec_k.spec_k_config() is None
    assert spec_k.k_for(4, 7, None) == 7

    monkeypatch.setenv("INKLING_SPEC_K", "7@1,5@2,3@4")
    cfg = spec_k.spec_k_config()
    assert cfg == [(1, 7), (2, 5), (4, 3)]
    assert spec_k.k_for(1, 7, cfg) == 7
    assert spec_k.k_for(2, 7, cfg) == 5
    assert spec_k.k_for(4, 7, cfg) == 3
    assert spec_k.k_for(16, 7, cfg) == 3


@pytest.mark.parametrize(
    "script",
    [
        "tools/vllm_aot_warmup.py",
        "tools/v100-ops/v100_health_guard.py",
        "tools/v100-ops/v100_mem_scrub.py",
        "tools/v100-ops/v100_power_balance.py",
    ],
)
def test_ops_cli_help_runs_on_cpu(script: str) -> None:
    p = REPO_ROOT / script
    assert p.is_file()
    res = subprocess.run(
        [sys.executable, str(p), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, f"{script} --help failed:\n{res.stderr}"
    assert "usage:" in res.stdout.lower()


def test_no_microbenchmarks_left_in_tools() -> None:
    tools_dir = REPO_ROOT / "tools"
    assert not (tools_dir / "v100_sm_split_bench").exists()
    for pkg in ("inkling-v100", "q27fuse", "q4sfuse"):
        pkg_tools = REPO_ROOT / "packages" / pkg / "tools"
        if pkg_tools.exists():
            leftover = [p.name for p in pkg_tools.glob("test_*.py")] + [
                p.name for p in pkg_tools.glob("bench_*.py")
            ]
            assert not leftover, f"Test/bench scripts still in {pkg_tools}: {leftover}"
