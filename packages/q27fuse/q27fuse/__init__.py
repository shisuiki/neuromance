"""q27fuse - vLLM decode plugin for serving Qwen3.8-27B-NVFP4 on 4x Tesla V100-SXM2 (sm_70).

Master switch:
  Q27_FUSE unset or 0 -> plugin is inert; any non-zero value enables the V100 decode stack:
    - Decode & DFly2-KV verify: single-copy NVFP4 MLP (mlp_fp4.cu), single-pass QPN8 FP8 projections
      (fp8_lin.cu, fp8_gdn_in.cu), single-copy FP8 LM head (fp8_head.cu), split-KV verify attention
      (attn_mq.cu, attn_dec.cu), fused GDN decode/verify cores (gdn_core.cu, gdn_verify.cu, gdn_decode.cu),
      zero-KV DFly2-KV V2 drafter (dfly2_w4.cu W4-g32, tp4_dp.cu sentinel DirectPush, draft_screen.cu
      rotated 1-bit head, dfly2_ops.cu), step-tail fusions (tail_ops.cu), and batch-adaptive
      speculative length (Q27_SPEC_K).
    - Prefill is offloaded to the disaggregated SM89 prefill node (all V100-only prefill kernels
      deleted).

Opt-in KV compression modes (default OFF):
  - Opt-in TurboQuant K6V4 paged KV cache (Q27_K6V4=1, default Q27_K6V4_SINKS=64 Q27_K6V4_RECENT=256):
      336 B/tok (1.524x KV layout over FP8) with full H_256 randomized Hadamard rotation, 6-bit sphere
      Lloyd-Max K6 + 4-bit sphere Lloyd-Max V4, zero-SMEM warp-shuffle LUTs, and Exact-FP8 V side-pool
      (0-spill HMMA.884 attn_k6v4_mq.cu, DFly2-KV).
  - Opt-in Tiered Two-Stage QJL2(K6V4) KV cache (Q27_TS_QJL2=1, Q27_TS_TOP_FRAC=0.125):
      144 B/tok GPU VRAM Stage-1 index (3.56x over FP8) + Tier-1 GPU Hot-Page K6V4 LRU cache + Tier-2
      zero-copy mapped pinned Host-RAM K6V4 slab (0-spill HMMA.884 attn_ts_qjl2_mq.cu, DFly2-KV).
  - Opt-in K8V4 paged KV cache (Q27_K8V4=1, optional Q27_K8V4_SINKS=64 Q27_K8V4_RECENT=256):
      400 B/tok (1.28x KV layout, +36% live GPU KV capacity) with exact E4M3FN K8 + symmetric INT4-g32 V4,
      opt-in Exact-FP8 V side-pool for sinks + recent window (0-spill HMMA.884 attn_k8v4_mq.cu, DFly2-KV).
"""
import logging
import os

log = logging.getLogger("q27fuse")


def enabled() -> bool:
    return (os.environ.get("Q27_FUSE", "") or "0").strip() != "0"


def register():
    if not enabled():
        if os.environ.get("Q27_SPEC_K"):
            log.warning("q27fuse: Q27_SPEC_K is set but Q27_FUSE is unset/0; ignored")
        return
    log.info(
        "q27fuse: enabled (Q27_FUSE=%s, Q27_SPEC_K=%s, Q27_K8V4=%s, Q27_K6V4=%s, Q27_TS_QJL2=%s, Q27_DFLY2=%s)",
        os.environ.get("Q27_FUSE"),
        os.environ.get("Q27_SPEC_K", ""),
        (os.environ.get("Q27_K8V4", "0") or "0").strip() not in ("", "0", "false", "False"),
        (os.environ.get("Q27_K6V4", "0") or "0").strip() not in ("", "0", "false", "False"),
        (os.environ.get("Q27_TS_QJL2", "0") or "0").strip() not in ("", "0", "false", "False"),
        bool(os.environ.get("Q27_DFLY2_CKPT", "").strip()),
    )
    from . import apc, gdn_sync, gdnv, head, patch, spec_k, tail

    has_dfly2 = bool(os.environ.get("Q27_DFLY2_CKPT", "").strip())
    for _name, _fn in (
        ("gdn_sync", gdn_sync.apply),
        ("apc", apc.apply),
        ("patch", patch.apply),
        ("spec_k", spec_k.apply),
        ("tail", tail.apply),
        ("head", head.apply),
    ):
        try:
            _fn()
        except (ImportError, AttributeError) as exc:
            log.info("q27fuse: skipped 1Cat-only hook %s on this vLLM version (%s)", _name, exc)
    if gdnv.CKPT_FIX and patch._on("Q27_GDNV"):
        try:
            gdnv.install_ckpt_fix()
        except (ImportError, AttributeError) as exc:
            log.info("q27fuse: skipped gdnv.install_ckpt_fix on this vLLM version (%s)", exc)

    if (os.environ.get("Q27_TS_QJL2", "0") or "0").strip() not in ("", "0", "false", "False"):
        from . import ts_qjl2

        ts_qjl2.apply()
    elif (os.environ.get("Q27_K6V4", "0") or "0").strip() not in ("", "0", "false", "False"):
        from . import k6v4

        k6v4.apply()
    elif (os.environ.get("Q27_K8V4", "0") or "0").strip() not in ("", "0", "false", "False"):
        from . import k8v4

        k8v4.apply()

    if has_dfly2:
        from . import dfly2

        dfly2.apply()
