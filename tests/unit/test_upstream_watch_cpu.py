"""CPU unit tests for NEUROMANCE upstream watch manifest and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import upstream_watch as uw  # noqa: E402


def test_upstream_watch_manifest_is_valid() -> None:
    manifest = uw.load_manifest()
    assert manifest["project"] == "NEUROMANCE"
    upstreams = manifest["upstreams"]
    for key in ("vllm-core", "vllm-frontend-rs", "1catrt", "volta-forever"):
        assert key in upstreams
        entry = upstreams[key]
        assert "/" in entry["repo"]
        assert len(entry["pinned_sha"]) == 40
        assert len(entry["watch_paths"]) > 0


def test_path_matching_and_mocked_check() -> None:
    assert uw.path_matches("rust/src/parser/src/reasoning/qwen3.rs", ["rust/src/parser"])
    assert uw.path_matches(
        "vllm/compilation/breakable_cudagraph.py",
        ["vllm/compilation/breakable_cudagraph.py"],
    )
    assert not uw.path_matches("rust/src/parser_extra/foo.rs", ["rust/src/parser"])

    fake_resp = {
        "ahead_by": 2,
        "files": [
            {"filename": "vllm/compilation/breakable_cudagraph.py"},
            {"filename": "docs/unrelated.md"},
        ],
        "commits": [
            {
                "sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "commit": {"message": "unrelated doc", "committer": {"date": "2026-12-19T01:00:00Z"}},
            },
            {
                "sha": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                "commit": {"message": "perf: breakable cg", "committer": {"date": "2026-12-19T02:00:00Z"}},
            },
        ],
    }
    entry = uw.load_manifest()["upstreams"]["vllm-core"]
    res = uw.check_upstream("vllm-core", entry, fetcher=lambda _url: fake_resp)
    assert res["ahead_by"] == 2
    assert res["head_sha"] == "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    assert res["matched_files"] == ["vllm/compilation/breakable_cudagraph.py"]
    assert res["commits"][0]["subject"] == "perf: breakable cg"


def test_upstream_watch_cli_status_and_help() -> None:
    script = REPO_ROOT / "tools" / "upstream_watch.py"
    for args in (["--help"], ["status"]):
        res = subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert res.returncode == 0, f"{args} failed: {res.stderr}"
    assert "vllm-frontend-rs" in res.stdout
    assert "volta-forever" in res.stdout
