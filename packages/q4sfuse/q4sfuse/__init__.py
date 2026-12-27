"""q4sfuse - Volta (sm_70) vLLM plugin for Qwen4-35B-A3B (Q4S).

Zero edits to upstream vLLM site-packages; completely inert for non-Q4S models (Q27, Inkling-2-Mini).

Capabilities layered cleanly on top of the Qwen4Moe / Qwen4Exp engine
(sharded H=2048 HCX LL AllReduce, K=128 signed-INT8 QPN8 GDN/QSA/out_proj, GPU-resident
FP16 QSA KV, native HMMA D=256 QSA Page4 prefill, and hybrid pinned PLE):
  - **EP4 NVFP4 / GGUF MoE (`ep4_moe.py`, `ep4_moe_gguf.py`)**: replaces TP4 skinny (`I_local=128`)
    with full-width EP4 (`64` experts/rank, `I=512`), seamlessly wired into `enable_sm70_ll_partial_hc`
    (1-kernel TP4 LL `allreduce_combine_norm`) and HC sequence-parallel prefill (`Q4S_EP4=0` /
    `Q4S_EP4_GGUF=0` opt out).
  - **Zero-KV `DFly2-KV` Drafter (`dfly2.py`)**: 319M-param `gamma=7` block-diffusion +
    `AttentiveCorrection` drafter reading target QSA layers `[27, 31, 35, 39]` directly on GPU HBM
    with `0 B` draft KV and `0` extra indexer compute (`Q4S_DFLY2_CKPT=<dir>`).
  - **Native GPU-Resident NVFP4 QSA KV + Indexer `chunk64` (`qsa_nvfp4.py`)**: packs OCP NVFP4
    (`E2M1 + E4M3FN-g16 + FP32 gscale`, `148 B/side/tok` self-contained per block) directly inside
    vLLM's managed GPU KV pool (`~3.02x` FP16 capacity, `0 B` extra KV VRAM), with `~49 us`
    transient block dequant onto HMMA `D=256` prefill kernels and native `H=4` NVFP4
    decode (`Q4S_NVFP4_KV=0` opts out to FP16 device KV).
  - **Lossless BF16 / FP8-g32 / Q8_0 Pinned-Host PLE (`ple_bf16.py`)**: serves PLE embeddings
    from page-locked host RAM (`0 B` GPU VRAM) gathered over UVA via an opaque SM70 custom op for
    both prefill and decode (`Q4S_PLE_PREC=off` opts out).
  - **Clean Auto-Profile (`profile.py`)**: defaults to No-Spec or Zero-KV `DFly2-KV`
    (never activates target MTP head or DFlash2/DSpark2).

Master switch:
  `Q4S_FUSE=0` disables the plugin; default is enabled (`1`).
"""

from __future__ import annotations

from ._utils import env_bool, get_logger

log = get_logger()

_REGISTERED = False


def enabled() -> bool:
    return env_bool("Q4S_FUSE", True)


def register() -> None:
    global _REGISTERED
    if _REGISTERED or not enabled():
        return
    _REGISTERED = True

    from . import sm89_prefill

    if sm89_prefill.is_sm89_platform():
        sm89_prefill.install()
        log.info(
            "q4sfuse: registered SM89 disaggregated prefill stack (mode=%s, moe=%s)",
            sm89_prefill.sm89_mode(),
            sm89_prefill.sm89_moe_mode(),
        )
        return

    from . import (
        breakable_cg,
        dfly2,
        ep4_moe,
        ep4_moe_gguf,
        gguf_adapter,
        gguf_dense,
        hc_ll_chunk64,
        ple_bf16,
        pp_fastpath,
        profile,
        qsa_nvfp4,
        sched_queue,
        spec_k,
    )

    gguf_adapter.install()
    hc_ll_chunk64.install()
    ep4_moe.install()
    ep4_moe_gguf.install()
    gguf_dense.install()
    qsa_nvfp4.install()
    ple_bf16.install()
    dfly2.install()
    spec_k.install()
    sched_queue.install()
    pp_fastpath.install()
    breakable_cg.install()
    profile.install()

    # Optional online FP8 dense override (default OFF; native engine already runs
    # K=128 signed-INT8 QPN8 GDN/QSA/out_proj + H=2048 LL HCX).
    if env_bool("Q4S_FP8_DENSE", False):
        from . import fp8_dense

        fp8_dense.install()

    log.info(
        "q4sfuse: registered Qwen4-35B-A3B V100 stack (EP4 NVFP4=%s / EP4 GGUF=%s MoE + "
        "Q8_0 GGUF dense=%s, QSA NVFP4 KV=%s, HC-LL-chunk64=%s, PLE UVA=%s[nvfp4=%s,gguf=%s], "
        "Zero-KV DFly2-KV=%s, sched_queue=%s, pp_fastpath=%s, breakable_cg=%s, blocking_ev=%s)",
        ep4_moe.is_ep4_enabled(),
        ep4_moe_gguf.is_ep4_gguf_enabled(),
        gguf_dense.gguf_dense_enabled(),
        qsa_nvfp4.enabled(),
        hc_ll_chunk64.hc_ll_chunk64_enabled(),
        ple_bf16.ple_prec_setting(),
        ple_bf16.active_label(is_gguf=False),
        ple_bf16.active_label(is_gguf=True),
        dfly2.enabled(),
        sched_queue.enabled(),
        pp_fastpath.enabled(),
        breakable_cg.breakable_cg_enabled(),
        breakable_cg.blocking_copy_event_enabled(),
    )
