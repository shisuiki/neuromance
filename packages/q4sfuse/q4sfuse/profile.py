"""Q4S (Qwen4-35B-A3B) auto-profile hook for vLLM 0.35+ and 1Cat-vLLM.

Preserves native Volta Qwen4-35B-A3B defaults (sharded H=2048 HCX LL AllReduce,
native QPN8 / split-plane Q8_0 dense projections, GPU-resident NVFP4 QSA KV,
native HMMA D=256 Page4 prefill, and pinned-host UVA PLE) while enforcing our serving policy:
  - Default speculation is either No-Spec (opting out of automatic MTP4) or Zero-KV
    `DFly2-KV` when `Q4S_DFLY2_CKPT` is set (`gamma=7`, `0 B` draft KV, `DCP=1`).
  - Caps prefill CUDA graph capture tokens to 256 (HCX 1-hop limit) on vLLM 0.35+
    unless explicitly overridden.

Opt out with `Q4S_PROFILE=0`.
"""

from __future__ import annotations

import os
from typing import Any

from ._utils import get_logger, is_q4s_config

log = get_logger("profile")

_INSTALLED = False
_PLE_OFFLOAD_ENV_KEYS = (
    "VLLM_SM70_QWEN38_HYBRID_PLE",
    "VLLM_PLE_CPU_OFFLOAD",
    "VLLM_PLE_DISK_OFFLOAD",
)


def _dfly2_spec_config() -> dict[str, Any]:
    return {
        "method": "mtp",
        "num_speculative_tokens": 7,
        "draft_sample_method": "greedy",
        "attention_backend": "FLASH_ATTN_V100",
    }


def _is_gguf_model_cfg(model_cfg: Any) -> bool:
    model_path = str(getattr(model_cfg, "model", "") or "").lower()
    return str(getattr(model_cfg, "quantization", "") or "").lower() == "gguf" or model_path.endswith(".gguf")


def _configure_ple_uva_defaults(
    engine_args: Any,
    is_gguf: bool,
    explicit_kc_keys: set[str] | None = None,
) -> tuple[bool, str, float]:
    """Configure pinned-host UVA PLE env/kernel defaults unless explicit offload env vars are set."""
    from . import ple_bf16 as _ple_bf16_mod

    ple_uva_active = _ple_bf16_mod.is_active(is_gguf=is_gguf)
    ple_label = _ple_bf16_mod.active_label(is_gguf=is_gguf)
    ple_gib = _ple_bf16_mod.ple_host_gib_budget(is_gguf=is_gguf)
    if not ple_uva_active or any(k in os.environ for k in _PLE_OFFLOAD_ENV_KEYS):
        return False, ple_label, ple_gib

    os.environ["VLLM_SM70_QWEN38_HYBRID_PLE"] = "0"
    os.environ["VLLM_PLE_CPU_OFFLOAD"] = "0"
    os.environ["VLLM_PLE_DISK_OFFLOAD"] = "0"
    os.environ.setdefault("VLLM_QWEN4EXP_PLE_HOST_GIB", f"{ple_gib:.1f}")
    kc = getattr(engine_args, "kernel_config", None)
    if kc is not None and hasattr(kc, "ple_disk_cascade"):
        kc_explicit = (
            explicit_kc_keys
            if explicit_kc_keys is not None
            else set(getattr(kc, "model_fields_set", ()) or ())
        )
        if "ple_disk_cascade" not in kc_explicit:
            kc.ple_disk_cascade = False
    return True, ple_label, ple_gib


def _resolve_q4s_target_block_size() -> int | None:
    from . import qsa_nvfp4 as _qsa_nvfp4_mod

    bs_env = (os.environ.get("Q4S_BLOCK_SIZE", "2048") or "2048").strip().lower()
    if not _qsa_nvfp4_mod.enabled() or bs_env in ("auto", "0", "off", "none", "false"):
        return None
    try:
        return int(bs_env)
    except ValueError:
        return 2048


def _apply_v035_prefill_cg_cap(engine_args: Any) -> None:
    """Cap prefill CUDA graph capture tokens to 256 (HCX 1-hop limit) unless explicitly set."""
    cc = getattr(engine_args, "compilation_config", None)
    if cc is None or getattr(engine_args, "cudagraph_capture_sizes", None) is not None:
        return
    if isinstance(cc, dict):
        if (
            cc.get("max_prefill_cudagraph_capture_tokens") is None
            and cc.get("prefill_cudagraph_capture_token_sizes") is None
            and cc.get("cudagraph_capture_sizes") is None
        ):
            cc["max_prefill_cudagraph_capture_tokens"] = 256
    else:
        if (
            getattr(cc, "max_prefill_cudagraph_capture_tokens", None) is None
            and getattr(cc, "prefill_cudagraph_capture_token_sizes", None) is None
            and getattr(cc, "cudagraph_capture_sizes", None) is None
        ):
            cc.max_prefill_cudagraph_capture_tokens = 256


def _apply_v035_q4s_defaults(engine_args: Any) -> None:
    from . import dfly2 as _dfly2_mod
    from . import qsa_nvfp4 as _qsa_nvfp4_mod

    model_cfg = engine_args.create_model_config()
    if not is_q4s_config(getattr(model_cfg, "hf_config", None)):
        return

    os.environ.setdefault("FN_HC_ASYNC_PULL", "0")
    is_gguf = _is_gguf_model_cfg(model_cfg)
    ple_uva_applied, ple_label, _ = _configure_ple_uva_defaults(engine_args, is_gguf)

    target_bs = _resolve_q4s_target_block_size()
    if target_bs is not None:
        if getattr(engine_args, "block_size", None) is None:
            engine_args.block_size = target_bs
        if getattr(engine_args, "mamba_block_size", None) is None:
            engine_args.mamba_block_size = target_bs

    dfly2_active = _dfly2_mod.enabled()
    if dfly2_active:
        if getattr(engine_args, "speculative_config", None) is None:
            engine_args.speculative_config = _dfly2_spec_config()
        if getattr(engine_args, "decode_context_parallel_size", None) in (None, 0):
            engine_args.decode_context_parallel_size = 1

    _apply_v035_prefill_cg_cap(engine_args)
    log.info(
        "q4sfuse.profile[v0.35]: Q4S profile active (gguf=%s, nvfp4_kv=%s, "
        "ple_uva=%s(%s), dfly2=%s, bs=%s, dcp=%s, spec=%s)",
        is_gguf,
        _qsa_nvfp4_mod.enabled(),
        ple_uva_applied,
        ple_label,
        dfly2_active,
        getattr(engine_args, "block_size", None),
        getattr(engine_args, "decode_context_parallel_size", None),
        getattr(engine_args, "speculative_config", None),
    )


def _install_v035_profile() -> None:
    """Auto-wire Q4S defaults (NVFP4 KV block_size, UVA PLE, DFly2-KV, prefill CG cap) on vLLM 0.35+."""
    try:
        from vllm.engine.arg_utils import EngineArgs
    except Exception as exc:
        log.debug("q4sfuse.profile: EngineArgs unavailable (%s)", exc)
        return

    if getattr(EngineArgs.create_engine_config, "_q4s_v035_profile_wrapped", False):
        return

    orig_create = EngineArgs.create_engine_config

    def _wrapped_create_engine_config(self: Any, *args: Any, **kwargs: Any):
        try:
            _apply_v035_q4s_defaults(self)
        except Exception as exc:
            log.debug("q4sfuse.profile: v0.35 Q4S auto-wire skipped (%s)", exc)
        return orig_create(self, *args, **kwargs)

    _wrapped_create_engine_config._q4s_v035_profile_wrapped = True  # type: ignore[attr-defined]
    EngineArgs.create_engine_config = _wrapped_create_engine_config  # type: ignore[method-assign]


def _resolve_1cat_profile_impl(
    ap: Any, orig_resolve: Any, engine_args: Any, model_config: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    from . import dfly2 as _dfly2_mod
    from . import qsa_nvfp4 as _qsa_nvfp4_mod

    is_q4s = is_q4s_config(getattr(model_config, "hf_config", None))
    dfly2_active = _dfly2_mod.enabled()
    is_gguf = _is_gguf_model_cfg(model_config)
    if is_q4s:
        # Avoid async NVLink HC AG pull races under torch.compile on Q4S checkpoints.
        os.environ.setdefault("FN_HC_ASYNC_PULL", "0")

    explicit_flags, explicit_kc_keys = ap._extract_explicit_cli_flags(kwargs.get("argv"))
    kc = getattr(engine_args, "kernel_config", None)
    if kc is not None:
        explicit_kc_keys = set(explicit_kc_keys) | set(getattr(kc, "model_fields_set", ()) or ())
    spec_explicit = bool(
        getattr(engine_args, "speculative_config", None) is not None
        or getattr(engine_args, "spec_method", None)
        or getattr(engine_args, "spec_model", None)
        or getattr(engine_args, "spec_tokens", None)
        or (explicit_flags & {"speculative_config", "spec_method", "spec_model", "spec_tokens"})
    )

    ple_uva_applied = False
    ple_label = "off"
    ple_gib = 5.2
    if is_q4s:
        ple_uva_applied, ple_label, ple_gib = _configure_ple_uva_defaults(
            engine_args, is_gguf, explicit_kc_keys=explicit_kc_keys
        )

    injected_opt_out = bool(
        is_q4s
        and not dfly2_active
        and not spec_explicit
        and os.environ.get("VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS") is None
    )
    if injected_opt_out:
        os.environ["VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS"] = "1"
    try:
        report = orig_resolve(engine_args, model_config, *args, **kwargs)
    finally:
        if injected_opt_out:
            os.environ.pop("VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS", None)

    if not getattr(report, "enabled", False) or not is_q4s:
        return report

    if ple_uva_applied:
        report.applied_defaults["q4s_ple_uva"] = f"{ple_label}_pinned_host_{ple_gib:.1f}gib"

    if dfly2_active:
        if not spec_explicit:
            engine_args.speculative_config = _dfly2_spec_config()
            report.applied_defaults["speculative_config"] = "q4s_dfly2_k7"
        if "decode_context_parallel_size" not in explicit_flags:
            engine_args.decode_context_parallel_size = 1
            report.applied_defaults["decode_context_parallel_size"] = 1

    target_bs = _resolve_q4s_target_block_size()
    if target_bs is not None:
        for attr in ("block_size", "mamba_block_size"):
            if attr not in explicit_flags and getattr(engine_args, attr, None) != target_bs:
                setattr(engine_args, attr, target_bs)
                report.applied_defaults[attr] = target_bs

    log.info(
        "q4sfuse.profile: Q4S auto-profile active (gguf=%s, ep4=True, nvfp4_kv=%s, ple_uva=%s(%s), dfly2=%s, bs=%s, spec=%s)",
        is_gguf,
        _qsa_nvfp4_mod.enabled(),
        ple_uva_applied,
        ple_label,
        dfly2_active,
        getattr(engine_args, "block_size", None),
        getattr(engine_args, "speculative_config", None),
    )
    return report


def install() -> None:
    global _INSTALLED
    if _INSTALLED or os.environ.get("Q4S_PROFILE", "1") == "0":
        return
    _INSTALLED = True

    try:
        import vllm.sm70_profiles.auto_profile as ap
    except Exception as exc:
        log.debug("q4sfuse.profile: auto_profile unavailable (%s); using vLLM 0.35+ hook", exc)
        _install_v035_profile()
        return

    if getattr(ap.resolve_sm70_auto_profile, "_q4s_profile_wrapped", False):
        return

    orig_resolve = ap.resolve_sm70_auto_profile

    def _wrapped_resolve(engine_args: Any, model_config: Any, *args: Any, **kwargs: Any):
        return _resolve_1cat_profile_impl(ap, orig_resolve, engine_args, model_config, args, kwargs)

    _wrapped_resolve._q4s_profile_wrapped = True  # type: ignore[attr-defined]
    ap.resolve_sm70_auto_profile = _wrapped_resolve
