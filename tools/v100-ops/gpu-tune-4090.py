#!/usr/bin/env python3
"""Root helper: RTX 4090 clock locks and VF offsets (ported from wm-shu gpu-tune.py).

Supports filtering by GPU name substring (`--match "RTX 4090"`) so mixed-GPU hosts
(e.g. 8x V100 + 1x RTX 4090-48G on endmin) leave non-matching GPUs 100% untouched.

Flags:
  --match SUBSTR       Only tune GPUs whose NVML name contains SUBSTR (default: all)
  --lgc MIN,MAX        Lock graphics clocks via nvidia-smi -lgc
  --gpc-offset MHz     Set GPC clock VF curve offset via NVML
  --mem-offset SPEC    Set memory clock VF offset; accepts per-UUID overrides:
                       e.g. -500,GPU-xxxx:-1000
  --reset              Reset locked clocks and zero GPC/MEM VF offsets on matched GPUs
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
from typing import Any

_NVML: ctypes.CDLL | None = None
_VALUE_OP_FLAGS = ("--lgc", "--gpc-offset", "--mem-offset")


def _init_nvml() -> ctypes.CDLL:
    global _NVML
    if _NVML is None:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert lib.nvmlInit_v2() == 0, "nvmlInit_v2 failed"
        _NVML = lib
    return _NVML


class _AppendOp(argparse.Action):
    def __call__(self, parser: Any, namespace: argparse.Namespace, values: Any, option_string: str | None = None) -> None:
        ops = getattr(namespace, "ops", None)
        if ops is None:
            ops = []
            setattr(namespace, "ops", ops)
        ops.append((option_string, None if self.nargs == 0 else values))


def _normalize_negative_spec_args(argv: list[str]) -> list[str]:
    """Allow negative specs like `--mem-offset -500,GPU-xxxx:-1000` cleanly under argparse."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in _VALUE_OP_FLAGS and i + 1 < len(argv) and argv[i + 1].startswith("-"):
            out.append(f"{tok}={argv[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--match", default=None, metavar="SUBSTR", help="Only tune GPUs whose NVML name contains SUBSTR")
    ap.add_argument("--lgc", action=_AppendOp, metavar="MIN,MAX", help="Lock graphics clocks via nvidia-smi -lgc")
    ap.add_argument("--gpc-offset", action=_AppendOp, metavar="MHz", help="Set GPC clock VF curve offset via NVML")
    ap.add_argument("--mem-offset", action=_AppendOp, metavar="SPEC", help="Set memory clock VF offset (supports per-UUID overrides)")
    ap.add_argument("--reset", action=_AppendOp, nargs=0, help="Reset locked clocks and zero GPC/MEM VF offsets")
    return ap


def sh(*cmd: str) -> None:
    r = subprocess.run(list(cmd), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(" ".join(cmd) + ": " + r.stdout + r.stderr)


def get_name(nvml: ctypes.CDLL, h: ctypes.c_void_p) -> str:
    b = ctypes.create_string_buffer(96)
    assert nvml.nvmlDeviceGetName(h, b, 96) == 0
    return b.value.decode()


def get_uuid(nvml: ctypes.CDLL, h: ctypes.c_void_p) -> str:
    b = ctypes.create_string_buffer(96)
    assert nvml.nvmlDeviceGetUUID(h, b, 96) == 0
    return b.value.decode()


def resolve_mem_offset(nvml: ctypes.CDLL, spec: str, h: ctypes.c_void_p) -> int:
    off = None
    u_self = get_uuid(nvml, h)
    for part in spec.split(","):
        if part.startswith("GPU-"):
            u, v = part.rsplit(":", 1)
            if u == u_self:
                off = int(v)
        elif off is None:
            off = int(part)
    if off is None:
        raise RuntimeError(f"no mem offset matched for {u_self} in {spec!r}")
    return off


def tune(nvml: ctypes.CDLL, ops: list[tuple[str, str | None]], h: ctypes.c_void_p) -> None:
    u = get_uuid(nvml, h)
    for k, v in ops:
        if k == "--reset":
            sh("nvidia-smi", "-i", u, "-rgc")
            nvml.nvmlDeviceSetGpcClkVfOffset(h, 0)
            nvml.nvmlDeviceSetMemClkVfOffset(h, 0)
        elif k == "--lgc":
            assert v is not None
            sh("nvidia-smi", "-i", u, "-lgc", v)
        elif k == "--gpc-offset":
            assert v is not None
            rc = nvml.nvmlDeviceSetGpcClkVfOffset(h, int(v))
            assert rc == 0, f"gpc offset rc={rc}"
        elif k == "--mem-offset":
            assert v is not None
            rc = nvml.nvmlDeviceSetMemClkVfOffset(h, resolve_mem_offset(nvml, v, h))
            assert rc == 0, f"mem offset rc={rc}"


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_arg_parser().parse_args(_normalize_negative_spec_args(raw_argv))
    ops: list[tuple[str, str | None]] = getattr(args, "ops", None) or []

    nvml = _init_nvml()
    cnt = ctypes.c_uint()
    assert nvml.nvmlDeviceGetCount_v2(ctypes.byref(cnt)) == 0

    failed = 0
    matched = 0
    for d in range(cnt.value):
        h = ctypes.c_void_p()
        assert nvml.nvmlDeviceGetHandleByIndex_v2(d, ctypes.byref(h)) == 0
        name = get_name(nvml, h)
        if args.match and args.match.lower() not in name.lower():
            continue
        matched += 1
        try:
            tune(nvml, ops, h)
        except (RuntimeError, AssertionError) as e:
            print(f"GPU {d} ({name}): {e}", flush=True)
            failed = 1
        g, m = ctypes.c_int(), ctypes.c_int()
        nvml.nvmlDeviceGetGpcClkVfOffset(h, ctypes.byref(g))
        nvml.nvmlDeviceGetMemClkVfOffset(h, ctypes.byref(m))
        print(
            f"GPU {d} ({name}, {get_uuid(nvml, h)}): gpc offset {g.value} MHz, mem offset {m.value} MHz",
            flush=True,
        )

    if matched == 0:
        print(f"gpu-tune-4090: no GPUs matched {args.match!r}", flush=True)
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
