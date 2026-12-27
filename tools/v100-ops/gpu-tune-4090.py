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

import ctypes
import subprocess
import sys

nvml = ctypes.CDLL("libnvidia-ml.so.1")
assert nvml.nvmlInit_v2() == 0
cnt = ctypes.c_uint()
assert nvml.nvmlDeviceGetCount_v2(ctypes.byref(cnt)) == 0

raw_args = sys.argv[1:]
match_substr = None
ops = []
i = 0
while i < len(raw_args):
    k = raw_args[i]
    if k == "--match":
        match_substr = raw_args[i + 1]
        i += 2
    elif k == "--reset":
        ops.append((k, None))
        i += 1
    elif k in ("--lgc", "--gpc-offset", "--mem-offset"):
        ops.append((k, raw_args[i + 1]))
        i += 2
    else:
        sys.exit(f"unknown arg: {k}")


def sh(*cmd):
    r = subprocess.run(list(cmd), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(" ".join(cmd) + ": " + r.stdout + r.stderr)


def get_name(h) -> str:
    b = ctypes.create_string_buffer(96)
    assert nvml.nvmlDeviceGetName(h, b, 96) == 0
    return b.value.decode()


def get_uuid(h) -> str:
    b = ctypes.create_string_buffer(96)
    assert nvml.nvmlDeviceGetUUID(h, b, 96) == 0
    return b.value.decode()


def resolve_mem_offset(spec: str, h) -> int:
    off = None
    u_self = get_uuid(h)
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


def tune(d: int, h) -> None:
    u = get_uuid(h)
    for k, v in ops:
        if k == "--reset":
            sh("nvidia-smi", "-i", u, "-rgc")
            nvml.nvmlDeviceSetGpcClkVfOffset(h, 0)
            nvml.nvmlDeviceSetMemClkVfOffset(h, 0)
        elif k == "--lgc":
            sh("nvidia-smi", "-i", u, "-lgc", v)
        elif k == "--gpc-offset":
            rc = nvml.nvmlDeviceSetGpcClkVfOffset(h, int(v))
            assert rc == 0, f"gpc offset rc={rc}"
        elif k == "--mem-offset":
            rc = nvml.nvmlDeviceSetMemClkVfOffset(h, resolve_mem_offset(v, h))
            assert rc == 0, f"mem offset rc={rc}"


failed = 0
matched = 0
for d in range(cnt.value):
    h = ctypes.c_void_p()
    assert nvml.nvmlDeviceGetHandleByIndex_v2(d, ctypes.byref(h)) == 0
    name = get_name(h)
    if match_substr and match_substr.lower() not in name.lower():
        continue
    matched += 1
    try:
        tune(d, h)
    except (RuntimeError, AssertionError) as e:
        print(f"GPU {d} ({name}): {e}", flush=True)
        failed = 1
    g, m = ctypes.c_int(), ctypes.c_int()
    nvml.nvmlDeviceGetGpcClkVfOffset(h, ctypes.byref(g))
    nvml.nvmlDeviceGetMemClkVfOffset(h, ctypes.byref(m))
    print(f"GPU {d} ({name}, {get_uuid(h)}): gpc offset {g.value} MHz, mem offset {m.value} MHz", flush=True)

if matched == 0:
    print(f"gpu-tune-4090: no GPUs matched {match_substr!r}", flush=True)
sys.exit(failed)
