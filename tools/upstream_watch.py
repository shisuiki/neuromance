#!/usr/bin/env python3
"""NEUROMANCE continuous upstream watch hook.

Tracks official vLLM (`vllm-project/vllm`), `vllm-frontend-rs` (`vllm/rust/`),
`1CatRT` (`1CatAI/1CatRT`), and `volta-forever` (`nbald/volta-forever`) against
last-audited SHAs in `upstream_watch.json`, surfacing commits that touch watched
subsystems so optimizations can be selectively backported.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "upstream_watch.json"


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "upstreams" not in data or not isinstance(data["upstreams"], dict):
        raise ValueError(f"Invalid upstream watch manifest: {path}")
    return data


def save_manifest(data: dict[str, Any], path: Path = DEFAULT_MANIFEST) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def path_matches(changed_file: str, watch_paths: list[str]) -> bool:
    norm = changed_file.lstrip("/")
    for wp in watch_paths:
        wp_norm = wp.strip("/")
        if norm == wp_norm or norm.startswith(wp_norm + "/"):
            return True
    return False


def _github_get_json(url: str, timeout: float = 20.0) -> Any:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "neuromance-upstream-watch/1.0",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_upstream(
    name: str,
    entry: dict[str, Any],
    *,
    limit: int = 25,
    fetcher=_github_get_json,
) -> dict[str, Any]:
    repo = entry["repo"]
    branch = entry.get("branch", "main")
    base = entry["pinned_sha"]
    watch_paths = list(entry.get("watch_paths") or [])

    compare_url = (
        f"https://api.github.com/repos/{repo}/compare/"
        f"{urllib.parse.quote(base)}...{urllib.parse.quote(branch)}"
    )
    comp = fetcher(compare_url)
    ahead_by = int(comp.get("ahead_by", 0))
    head_sha = comp.get("commits", [{}])[-1].get("sha", base) if comp.get("commits") else base
    if ahead_by == 0:
        return {
            "name": name,
            "repo": repo,
            "pinned_sha": base,
            "head_sha": head_sha,
            "ahead_by": 0,
            "matched_files": [],
            "commits": [],
        }

    # Filter touched files across the whole compare window first.
    files = comp.get("files") or []
    matched_files = sorted(
        f["filename"]
        for f in files
        if isinstance(f, dict) and "filename" in f and path_matches(f["filename"], watch_paths)
    )

    # Also query path-filtered commits for the first few watched roots if compare truncated.
    raw_commits = comp.get("commits") or []
    recent = []
    for c in reversed(raw_commits):
        sha = c.get("sha", "")
        msg = ((c.get("commit") or {}).get("message") or "").splitlines()[0]
        date = ((c.get("commit") or {}).get("committer") or {}).get("date", "")
        recent.append({"sha": sha[:12], "full_sha": sha, "date": date, "subject": msg})
        if len(recent) >= limit:
            break

    return {
        "name": name,
        "repo": repo,
        "pinned_sha": base,
        "head_sha": head_sha,
        "ahead_by": ahead_by,
        "matched_files": matched_files,
        "commits": recent,
    }


def cmd_status(args: argparse.Namespace) -> int:
    data = load_manifest(Path(args.manifest))
    print(f"Project: {data.get('project', 'NEUROMANCE')} ({args.manifest})\n")
    for name, u in data["upstreams"].items():
        if args.only and name not in args.only:
            continue
        print(f"[{name}] {u['repo']}@{u.get('branch', 'main')}")
        print(f"  pinned : {u['pinned_sha'][:12]} ({u.get('pinned_date', '?')})")
        print(f"  role   : {u.get('role', '')}")
        print(f"  paths  : {', '.join(u.get('watch_paths', []))}")
        if u.get("notes"):
            print(f"  notes  : {u['notes']}")
        print()
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    data = load_manifest(Path(args.manifest))
    results: list[dict[str, Any]] = []
    for name, u in data["upstreams"].items():
        if args.only and name not in args.only:
            continue
        try:
            res = check_upstream(name, u, limit=args.limit)
        except urllib.error.HTTPError as e:
            res = {"name": name, "repo": u["repo"], "error": f"HTTP {e.code}: {e.reason}"}
        except Exception as e:
            res = {"name": name, "repo": u["repo"], "error": str(e)}
        results.append(res)

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    for r in results:
        if "error" in r:
            print(f"[{r['name']}] ERROR checking {r['repo']}: {r['error']}")
            continue
        print(
            f"[{r['name']}] {r['repo']}: {r['pinned_sha'][:12]} -> {r['head_sha'][:12]} "
            f"(+{r['ahead_by']} commits, {len(r['matched_files'])} watched files touched)"
        )
        if r["matched_files"]:
            preview = r["matched_files"][:12]
            extra = len(r["matched_files"]) - len(preview)
            print("  watched files:", ", ".join(preview) + (f" (+{extra} more)" if extra else ""))
        for c in r["commits"][: args.limit]:
            print(f"    {c['sha']}  {c['date'][:10]}  {c['subject']}")
        print()
    return 0


def cmd_pin(args: argparse.Namespace) -> int:
    path = Path(args.manifest)
    data = load_manifest(path)
    if args.name not in data["upstreams"]:
        print(f"Unknown upstream '{args.name}'. Valid: {list(data['upstreams'])}", file=sys.stderr)
        return 2
    entry = data["upstreams"][args.name]
    entry["pinned_sha"] = args.sha
    entry["pinned_date"] = dt.date.today().isoformat()
    if args.note:
        entry["notes"] = args.note
    save_manifest(data, path)
    print(f"Pinned {args.name} -> {args.sha[:12]} ({entry['pinned_date']})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="upstream_watch.py",
        description="NEUROMANCE continuous upstream reference hook (vLLM, vllm-frontend-rs, 1CatRT, volta-forever).",
    )
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to upstream_watch.json")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Show pinned upstream SHAs and watched paths")
    p_st.add_argument("--only", nargs="*", help="Filter upstream names")
    p_st.set_defaults(func=cmd_status)

    p_ck = sub.add_parser("check", help="Query GitHub for upstream commits touching watched paths")
    p_ck.add_argument("--only", nargs="*", help="Filter upstream names")
    p_ck.add_argument("--limit", type=int, default=15, help="Max commits to show per upstream")
    p_ck.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ck.set_defaults(func=cmd_check)

    p_pin = sub.add_parser("pin", help="Update pinned audit SHA after reviewing upstream")
    p_pin.add_argument("name", help="Upstream key in upstream_watch.json")
    p_pin.add_argument("sha", help="New audited commit SHA")
    p_pin.add_argument("--note", default="", help="Optional updated audit note")
    p_pin.set_defaults(func=cmd_pin)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
