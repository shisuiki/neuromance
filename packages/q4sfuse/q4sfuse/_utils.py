# SPDX-License-Identifier: Apache-2.0
"""Shared lightweight utilities for q4sfuse (env parsing, logging, model detection, HC sync)."""

from __future__ import annotations

import logging
import os
from typing import Any

_UNSET = object()
_WAIT_HC_AG_FN: Any = _UNSET

_Q4S_ARCHS = frozenset(
    {
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    }
)


def get_logger(subname: str = "") -> logging.Logger:
    """Return a vLLM-integrated logger for `q4sfuse`, falling back to stdlib logging."""
    vllm_name = f"vllm.q4sfuse.{subname}" if subname else "vllm.q4sfuse"
    std_name = f"q4sfuse.{subname}" if subname else "q4sfuse"
    try:
        from vllm.logger import init_logger

        return init_logger(vllm_name)
    except Exception:
        return logging.getLogger(std_name)


def env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable with standard truthy/falsy tokens."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def env_int(name: str, default: int, min_val: int | None = None) -> int:
    """Parse an integer environment variable with optional lower clamp."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        val = default
    else:
        try:
            val = int(raw.strip())
        except ValueError:
            val = default
    return max(min_val, val) if min_val is not None else val


def env_float(name: str, default: float, min_val: float | None = None) -> float:
    """Parse a float environment variable with optional lower clamp."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        val = default
    else:
        try:
            val = float(raw.strip())
        except ValueError:
            val = default
    return max(min_val, val) if min_val is not None else val


def is_q4s_config(hf_cfg: Any) -> bool:
    """Return True iff `hf_cfg` describes a Qwen4-35B-A3B (`H=2048`) checkpoint."""
    if hf_cfg is None:
        return False
    archs = set(getattr(hf_cfg, "architectures", None) or ())
    if archs & _Q4S_ARCHS:
        return True
    tc = getattr(hf_cfg, "text_config", hf_cfg)
    mt = str(getattr(tc, "model_type", "") or "").lower()
    hs = int(getattr(tc, "hidden_size", 0) or 0)
    return ("qwen4_moe" in mt or "qwen4_exp" in mt) and hs == 2048


def wait_hc_ag_peers_if_needed(x: Any) -> None:
    """Ensure any async TP4 HC prefill AllGather pull into `x` has completed before reading `x`."""
    global _WAIT_HC_AG_FN
    fn = _WAIT_HC_AG_FN
    if fn is _UNSET:
        try:
            from vllm._sm70_flashnext_prefill_ops import (
                wait_hc_ag_peers_if_needed as _fn,
            )

            fn = _fn
        except Exception:
            fn = None
        _WAIT_HC_AG_FN = fn
    if fn is not None:
        fn(x)
