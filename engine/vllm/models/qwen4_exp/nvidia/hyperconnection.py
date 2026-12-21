# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities — NVIDIA model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This NVIDIA variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

from contextlib import nullcontext
import os

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu
from .ops.hc import (
    SM100_DOWN_MIN_M,
    BlockOutput,
    GatedSharedMoEOutput,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_down_silu_sm100,
    hc_down_silu_sm100_supported,
    hc_down_silu_triton,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_small_m_supported,
    hc_up_gate_mix_tcgen05,
    hc_up_gate_mix_tcgen05_supported,
    hc_up_gate_mix_triton,
    hc_up_gate_mix_triton_supported,
)


_INV_COL_OF_LANE_CACHE: dict[torch.device, torch.Tensor] = {}


def _inv_col_of_lane(device: torch.device) -> torch.Tensor:
    """Inverse permutation of SM70 1-hop MMA lane mapping (`lane(c)` for c=0..31)."""
    t = _INV_COL_OF_LANE_CACHE.get(device)
    if t is None:
        # col_of_lane[L] = ((L >> 2) & 3) * 8 + ((L & 3) + (4 if L & 16 else 0))
        # Inverse for c in 0..31: lane = ((c & 4) << 2) | ((c >> 3) << 2) | (c & 3)
        t = torch.tensor(
            [((c & 4) << 2) | ((c >> 3) << 2) | (c & 3) for c in range(32)],
            dtype=torch.long,
            device=device,
        )
        _INV_COL_OF_LANE_CACHE[device] = t
    return t


def _hcx_1hop_max_rows() -> int:
    raw = os.environ.get("NEUROMANCE_HCX_1HOP_MAX_ROWS", "").strip()
    if raw:
        try:
            return max(1, min(256, int(raw)))
        except ValueError:
            pass
    # Keep 256 as safe default: falling out of run_1hop at M>64 into
    # Sm70HcLLCommunicator.allreduce_combine_norm + _down_and_inject/_up_gate_mix
    # still launches 2 chunk64 AR kernels AND triggers 160 NCCL weight AllGathers
    # (640 MiB/step) on sharded HC modules, whereas run_1hop executes all of
    # AR+combine+norm+down+up+AG with 0 NCCL. Env override supports A/B testing.
    return 256


def _supports_h2048_pack_mode3() -> bool:
    try:
        return hasattr(
            torch.ops.vllm_sm70_fn_prefill, "hc_p2p_unpack_gather_weights_h2048_1hop"
        )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output, it fuses its
    residual combine with the RMSNorm. A missing injection selects unit-weight
    combine. Final mixers use `use_combine=False` and do not produce a new
    injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject).
    Eligible down+inject projections use the fused SiLU GEMM; other projections
    use their Linear module's GEMM dispatch.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
        keep_replicated: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine
        self._keep_replicated = bool(keep_replicated)

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows to ensure
        # good alignment and performant implementation chosen by CuBLAS heuristics.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        # On TP4 Volta H=2048, stage replicated HC weights on CPU during loading
        # so packing into local TP4 shards never fragments the GPU allocator.
        stage_on_cpu = False
        if (
            not self._keep_replicated
            and self.hidden_size == 2048
            and self.hc_count == 4
            and self.hc_lowrank == 256
            and config.params_dtype == torch.float16
        ):
            vcfg = get_current_vllm_config_or_none()
            tp_sz = (
                int(getattr(vcfg.parallel_config, "tensor_parallel_size", 1) or 1)
                if vcfg is not None
                else 1
            )
            has_lora = getattr(vcfg, "lora_config", None) is not None if vcfg is not None else False
            if tp_sz == 4 and not has_lora:
                from .sm70_hc_prefill_peer import is_sm70_hc_sharded_weights_enabled

                stage_on_cpu = is_sm70_hc_sharded_weights_enabled()
        storage_ctx = torch.device("cpu") if stage_on_cpu else nullcontext()
        with storage_ctx:
            if use_combine:
                self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                    self.hyper_hidden_size,
                    [self.hc_lowrank, self.hc_count],
                    padding_size=self.pad_size,
                    bias=False,
                    params_dtype=config.params_dtype,
                    quant_config=None,
                    prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                    return_bias=False,
                    disable_tp=True,
                )
                weight = self.input_mix_weight_down_block_inject.weight
                self._use_hc_down_silu = (
                    weight.shape[1] % 8 == 0
                    and weight.dtype == torch.bfloat16
                    and current_platform.has_device_capability(90)
                )
                self._use_hc_down_silu_sm100 = (
                    not envs.VLLM_BATCH_INVARIANT
                    and hc_down_silu_sm100_supported(
                        weight, self.hc_lowrank, self.hc_count
                    )
                )
                self._use_hc_down_silu_triton = (
                    not envs.VLLM_BATCH_INVARIANT
                    and current_platform.is_device_capability_family(80)
                    and weight.shape[1] % 1024 == 0  # BLOCK_K 128 x split-K 8
                )
                # Measured on A100, A10, L40S, L4 and RTX 3080: the Triton path is
                # never slower than Linear + hc_silu up to these M, and cuBLAS wins
                # at most M above them on the datacenter GPUs.
                self._hc_down_triton_max_m = 32 if weight.shape[1] > 8192 else 64
            else:
                self._use_hc_down_silu_sm100 = False
                self.input_mix_weight_down = ReplicatedLinear(
                    self.hyper_hidden_size,
                    self.hc_lowrank,
                    bias=False,
                    params_dtype=config.params_dtype,
                    quant_config=None,
                    prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                    return_bias=False,
                )
            self.input_mix_weight_up = ReplicatedLinear(
                self.hc_lowrank,
                self.hyper_hidden_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_up"),
                return_bias=False,
            )
        if stage_on_cpu:
            down_mod = (
                self.input_mix_weight_down_block_inject
                if use_combine
                else self.input_mix_weight_down
            )
            for layer in (down_mod, self.input_mix_weight_up):
                layer.weight._vllm_keep_on_cpu = True
        self._hc_shard_down: torch.Tensor | None = None
        self._hc_shard_up: torch.Tensor | None = None
        self._hc_1hop_down_inj: torch.Tensor | None = None
        w_up = self.input_mix_weight_up.weight
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        self._use_hc_up_gate_mix_small_m = not batch_invariant and (
            hc_up_gate_mix_small_m_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_tcgen05 = not batch_invariant and (
            hc_up_gate_mix_tcgen05_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_triton = not batch_invariant and (
            hc_up_gate_mix_triton_supported(w_up, self.hc_count)
        )
        self._sm100_down_min_m = SM100_DOWN_MIN_M.get(
            (self.hidden_size, self.hc_lowrank), 9
        )
        self._hcx_runtime = None
        self._hcx_1hop = None
        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(120)
            or current_platform.is_device_capability_family(80)
        ):
            # CuTe DSL is imported only where the kernel can run.
            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

            # Covers M <= 32, the largest threshold in _up_gate_mix.
            hc_up_gate_mix_small_m.register_warmup(
                self.hidden_size,
                self.hc_lowrank,
                32,
                w_up.dtype,
                # Processed-weight loading builds the model on meta.
                torch.accelerator.current_device_index(),
            )

    def _gather_sharded_down(self) -> torch.Tensor:
        """Gather TP4 sharded FP16 down weight (`pack_mode=0` or `pack_mode=3`, CG-safe)."""
        from vllm.distributed import get_tp_group

        if self._hc_shard_down is not None:
            d_loc = self._hc_shard_down
            if self.use_combine:
                if d_loc.shape[0] == 64:
                    d_pad = d_loc.new_zeros((68, 8192))
                    d_pad[:64].copy_(d_loc)
                else:
                    d_pad = d_loc
                gathered = get_tp_group().all_gather(d_pad, dim=0).view(4, 68, 8192)
                out = d_loc.new_empty((260, 8192))
                out[:256].copy_(gathered[:, :64, :].reshape(256, 8192))
                out[256:260].copy_(gathered[3, 64:68, :])
                return out
            return get_tp_group().all_gather(d_loc, dim=0)

        assert self._hcx_1hop is not None
        wd_fp16, inj_w, _, _ = self._hcx_1hop
        inv = _inv_col_of_lane(wd_fp16.device)
        d64 = (
            wd_fp16[:, :, :, inv, :]
            .view(64, 2, 2, 2, 4, 32, 8)
            .permute(1, 5, 2, 3, 0, 4, 6)
            .reshape(64, 8192)
        )
        if self.use_combine:
            i1 = inj_w.permute(1, 0, 2).reshape(1, 8192)
            local_65 = torch.cat((d64, i1), dim=0)
            gathered = get_tp_group().all_gather(local_65, dim=0).view(4, 65, 8192)
            out = d64.new_empty((260, 8192))
            out[:256].copy_(gathered[:, :64, :].reshape(256, 8192))
            out[256:260].copy_(gathered[:, 64, :])
            return out
        return get_tp_group().all_gather(d64.contiguous(), dim=0)

    def _gather_sharded_up(self) -> torch.Tensor:
        """Gather TP4 sharded FP16 up weight (`[2048, 256]` -> `[8192, 256]`, CG-safe)."""
        from vllm.distributed import get_tp_group

        if self._hc_shard_up is not None:
            gathered = get_tp_group().all_gather(self._hc_shard_up, dim=0)
            return (
                gathered.view(4, 4, 512, 256)
                .transpose(0, 1)
                .contiguous()
                .view(8192, 256)
            )

        assert self._hcx_1hop is not None
        _, _, wu_fp16, _ = self._hcx_1hop
        inv = _inv_col_of_lane(wu_fp16.device)
        u_loc = (
            wu_fp16[:, :, :, inv, :]
            .view(64, 8, 4, 4, 8, 8)
            .permute(3, 0, 4, 1, 2, 5)
            .reshape(2048, 256)
            .contiguous()
        )
        gathered = get_tp_group().all_gather(u_loc, dim=0).view(4, 4, 64, 8, 256)
        return gathered.permute(1, 2, 0, 3, 4).contiguous().view(8192, 256)

    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Down projection + SiLU; also returns injection logits if combined."""
        if self._hc_shard_down is not None or self._hc_1hop_down_inj is not None:
            full_down = self._gather_sharded_down()
            proj = torch.nn.functional.linear(xn, full_down)
            if not self.use_combine:
                return hc_silu(proj, self.hc_count), None
            lowrank = proj[:, : self.hc_lowrank]
            injection = proj[:, self.hc_lowrank : self.hc_lowrank + self.hc_count]
            return hc_silu(lowrank, self.hc_count), injection
        if not self.use_combine:
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None

        num_tokens = xn.shape[0]
        # LoRA wraps the module after __init__; its delta must not be skipped.
        is_plain_linear = isinstance(
            self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
        )
        use_sm100 = self._use_hc_down_silu_sm100 and is_plain_linear
        if use_sm100 and num_tokens >= self._sm100_down_min_m:
            return hc_down_silu_sm100(
                xn, self.input_mix_weight_down_block_inject.weight
            )
        cutedsl_max_m = self._sm100_down_min_m - 1 if use_sm100 else MAX_FUSED_M
        if (
            is_plain_linear
            and self._use_hc_down_silu
            and not envs.VLLM_BATCH_INVARIANT
            and 1 <= num_tokens <= cutedsl_max_m
        ):
            return hc_down_silu(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        if (
            self._use_hc_down_silu_triton
            and 1 <= num_tokens <= self._hc_down_triton_max_m
        ):
            return hc_down_silu_triton(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        down_and_injection = self.input_mix_weight_down_block_inject(xn)
        split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
        lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        return hc_silu(lowrank, self.hc_count), injection

    def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        """Up projection, sigmoid gate and gated mean over the HC streams."""
        if self._hc_shard_up is not None or self._hc_1hop_down_inj is not None:
            full_up = self._gather_sharded_up()
            gate = torch.nn.functional.linear(lowrank, full_up)
            return hc_gate_mix(xn, gate, self.hc_count)
        num_tokens = xn.shape[0]
        w_up = self.input_mix_weight_up.weight
        # LoRA wraps the module after __init__; its delta must not be skipped.
        lora = not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        sm100 = current_platform.is_device_capability_family(100)
        sm90 = current_platform.is_device_capability(90)
        sm120 = current_platform.is_device_capability_family(120)
        sm80 = current_platform.is_device_capability_family(80)

        if not lora and sm100 and self._use_hc_up_gate_mix_tcgen05:
            if num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)

        if not lora and sm120:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if self._use_hc_up_gate_mix_triton and num_tokens > 32:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if not lora and sm90:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if self._use_hc_up_gate_mix_triton and num_tokens >= 512:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if not lora and sm80:
            if self._use_hc_up_gate_mix_small_m and num_tokens < 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if self._use_hc_up_gate_mix_triton and num_tokens >= 32:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        return hc_gate_mix(xn, gate, self.hc_count)

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm. A missing injection applies the block output
        to every stream with unit weight.
        """
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: BlockOutput,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    def materialize_staged_weights_to_device(self, device: torch.device) -> None:
        """Move any CPU-staged replicated HC weights to `device` (fallback path)."""
        down_mod = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        for mod in (down_mod, self.input_mix_weight_up):
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.numel() > 0 and w.device.type == "cpu":
                w.data = w.data.to(device)
                if hasattr(w, "_vllm_keep_on_cpu"):
                    w._vllm_keep_on_cpu = False

    def enable_sm70_partial_inputs(
        self,
        runtime,
        *,
        shard_weights: bool = False,
        tp_rank: int = 0,
    ) -> bool:
        """Prepack FP16 down/up weights for TP4 Volta H=2048 1-hop HCX + optional TP4 sharding."""
        from .sm70_hcx import (
            pack_down_1hop_fp16,
            pack_up_1hop_fp16,
            register_h2048_1hop_device,
        )

        if (
            runtime is None
            or not runtime.enabled
            or not runtime.full
            or self.hidden_size != 2048
            or self.hc_count != 4
            or self.hc_lowrank != 256
            or not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        ):
            return False
        down_mod = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        if not isinstance(down_mod, (MergedColumnParallelLinear, ReplicatedLinear)):
            return False
        down = down_mod.weight
        up = self.input_mix_weight_up.weight
        expected_down = (272, 8192) if self.use_combine else (256, 8192)
        if (
            down.dtype != torch.float16
            or up.dtype != torch.float16
            or tuple(down.shape) != expected_down
            or tuple(up.shape) != (8192, 256)
        ):
            return False
        device = self.hc_norm.weight.device
        if not device.type == "cuda":
            return False
        register_h2048_1hop_device(device)
        down_dev = down.data.to(device)
        if not self.use_combine:
            down_dev = torch.nn.functional.pad(down_dev, (0, 0, 0, 16))
        up_dev = up.data.to(device)
        wd_fp16, inj_w = pack_down_1hop_fp16(down_dev, runtime.logical_rank)
        wu_fp16, wu_empty = pack_up_1hop_fp16(up_dev, runtime.logical_rank)
        self._hcx_runtime = runtime
        if shard_weights and not self._keep_replicated:
            if _supports_h2048_pack_mode3() and runtime.logical_rank == tp_rank:
                # Pack wd_fp16 + inj_w into one contiguous [65, 8192] FP16 buffer so
                # prefill P2P gather reads directly from 1-hop weights (pack_mode=3)
                # and drops duplicate _hc_shard_down/_hc_shard_up (~160 MiB/GPU saved!).
                down_inj_packed = torch.empty(
                    (65, 8192), dtype=torch.float16, device=device
                )
                down_inj_packed[:64].copy_(wd_fp16.reshape(64, 8192))
                down_inj_packed[64].copy_(inj_w.reshape(8192))
                del wd_fp16, inj_w
                wd_fp16 = down_inj_packed[:64].view(64, 8, 4, 32, 8)
                inj_w = down_inj_packed[64].view(64, 4, 32)
                self._hcx_1hop = (wd_fp16, inj_w, wu_fp16, wu_empty)
                self._hc_1hop_down_inj = down_inj_packed
                self._hc_shard_down = None
                self._hc_shard_up = None
            else:
                # Fallback for stale sm70_flashnext without pack_mode=3:
                # store lossless contiguous FP16 local TP4 shards (pack_mode=0).
                self._hcx_1hop = (wd_fp16, inj_w, wu_fp16, wu_empty)
                self._hc_1hop_down_inj = None
                d_rows = 68 if (self.use_combine and tp_rank == 3) else 64
                self._hc_shard_down = (
                    down_dev[tp_rank * 64 : tp_rank * 64 + d_rows].contiguous()
                )
                self._hc_shard_up = (
                    up_dev.view(4, 2048, 256)[:, tp_rank * 512 : (tp_rank + 1) * 512, :]
                    .contiguous()
                    .view(2048, 256)
                )
            for mod in (down_mod, self.input_mix_weight_up):
                mod.register_parameter(
                    "weight",
                    nn.Parameter(
                        torch.empty((0,), dtype=torch.float16, device="cpu"),
                        requires_grad=False,
                    ),
                )
        else:
            self._hcx_1hop = (wd_fp16, inj_w, wu_fp16, wu_empty)
            self._hc_1hop_down_inj = None
            self.materialize_staged_weights_to_device(device)
        del down_dev, up_dev
        return True

    def combine_and_mix_partial(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput | tuple[torch.Tensor, torch.Tensor | None],
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a TP-partial pending block output, fusing AllReduce + HC."""
        if isinstance(prev_block_output, tuple):
            p0, p1 = prev_block_output
        else:
            p0, p1 = prev_block_output, None
        rows = p0.shape[0]
        if (
            self._hcx_runtime is not None
            and self._hcx_1hop is not None
            and prev_injection is not None
            and 1 <= rows <= _hcx_1hop_max_rows()
            and p0.dtype == torch.float16
            and hidden_states.dtype == torch.float16
        ):
            hidden_out, block_input, injection = self._hcx_runtime.run_1hop(
                p0,
                hidden_states,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                self._hcx_1hop,
                secondary=p1,
            )
            return hidden_out, block_input, (injection if self.use_combine else None)
        from . import sm70_hcx

        if (
            prev_injection is not None
            and rows > 0
            and p0.dtype == torch.float16
            and hidden_states.dtype == torch.float16
            and sm70_hcx.can_defer_ll_allreduce(rows)
        ):
            comm = sm70_hcx.get_ll_allreduce_comm()
            if comm is not None:
                combined = comm.allreduce_combine_norm(
                    p0.contiguous(),
                    None if p1 is None else p1.contiguous(),
                    hidden_states,
                    prev_injection,
                    self.hc_norm.weight,
                    self.config.rms_norm_eps,
                )
                if combined is not None:
                    hidden_out, xn = combined
                    lowrank, injection = self._down_and_inject(xn)
                    block_input = self._up_gate_mix(lowrank, xn)
                    return hidden_out, block_input, injection
        from vllm.distributed import tensor_model_parallel_all_reduce

        summed = p0 if p1 is None else (p0 + p1)
        reduced = tensor_model_parallel_all_reduce(summed)
        return self.combine_and_mix(hidden_states, reduced, prev_injection)

    def combine_partial(
        self,
        hidden_states: torch.Tensor,
        block_output: BlockOutput | tuple[torch.Tensor, torch.Tensor | None],
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        """Consume a TP-partial pending block output without the next mix."""
        if isinstance(block_output, tuple):
            p0, p1 = block_output
        else:
            p0, p1 = block_output, None
        rows = p0.shape[0]
        from . import sm70_hcx

        if (
            injection is not None
            and rows > 0
            and p0.dtype == torch.float16
            and hidden_states.dtype == torch.float16
            and sm70_hcx.can_defer_ll_allreduce(rows)
        ):
            comm = sm70_hcx.get_ll_allreduce_comm()
            if comm is not None:
                combined = comm.allreduce_combine(
                    p0.contiguous(),
                    None if p1 is None else p1.contiguous(),
                    hidden_states,
                    injection,
                )
                if combined is not None:
                    return combined
        from vllm.distributed import tensor_model_parallel_all_reduce

        summed = p0 if p1 is None else (p0 + p1)
        reduced = tensor_model_parallel_all_reduce(summed)
        return self.combine(hidden_states, reduced, injection)

    def _unpack_sp_payload(
        self,
        block_output: BlockOutput | tuple[torch.Tensor, torch.Tensor | None],
        expected_padded_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(block_output, tuple):
            p0, p1 = block_output
        elif isinstance(block_output, GatedSharedMoEOutput):
            p0 = block_output.routed + (
                torch.sigmoid(block_output.shared_gate.float()).to(
                    block_output.shared.dtype
                )
                * block_output.shared
            )
            p1 = None
        else:
            p0, p1 = block_output, None
        padding = expected_padded_rows - p0.shape[0]
        if padding > 0:
            p0 = torch.nn.functional.pad(p0, (0, 0, 0, padding))
            if p1 is not None:
                p1 = torch.nn.functional.pad(p1, (0, 0, 0, padding))
        return p0, p1

    def _project_sharded_h2048_1hop(
        self,
        x: torch.Tensor,
        peer,
        *,
        allow_ipc_view: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gather 1-hop packed HC weights over NVLink P2P (pack_mode=3) + fused down/up/AG."""
        assert self._hc_1hop_down_inj is not None and self._hcx_1hop is not None
        x_c = x if x.is_contiguous() else x.contiguous()
        d_c = self._hc_1hop_down_inj
        u_c = self._hcx_1hop[2]
        main_stream = torch.cuda.current_stream(peer.device)
        cur_dyn_key = (int(d_c.data_ptr()), int(u_c.data_ptr()))
        if peer._prev_dyn_key is not None and peer._prev_dyn_key != cur_dyn_key:
            peer._next_dyn_after[peer._prev_dyn_key] = (d_c, u_c)
        peer._prev_dyn_key = cur_dyn_key

        if (
            peer._prefetched_dyn_key == cur_dyn_key
            and peer._prefetched_dyn_buf_idx >= 0
            and peer._w_ready_event is not None
        ):
            buf_idx = peer._prefetched_dyn_buf_idx
            main_stream.wait_event(peer._w_ready_event)
        else:
            if peer._prefetched_dyn_key is not None and peer._w_ready_event is not None:
                main_stream.wait_event(peer._w_ready_event)
            buf_idx = peer._w_buf_idx
            torch.ops.vllm_sm70_fn_prefill.hc_p2p_unpack_gather_weights_h2048_1hop(
                peer.full_down_bufs[buf_idx],
                peer.full_up_bufs[buf_idx],
                d_c,
                u_c,
                *peer.w_ptrs,
                *peer.w_sync,
                peer.w_ep,
                peer.rank,
                0,
                1,
                2,
                3,
                False,
            )
            if peer._w_main_sync_event is not None:
                peer._w_main_sync_event.record(main_stream)
        peer._prefetched_dyn_key = None
        peer._prefetched_dyn_buf_idx = -1

        cur_down = peer.full_down_bufs[buf_idx]
        cur_up = peer.full_up_bufs[buf_idx]
        m = x_c.shape[0]
        down_out = torch.mm(x_c, cur_down.T)
        lora = torch.empty((m, 256), dtype=torch.float16, device=peer.device)
        if self.use_combine:
            injection: torch.Tensor | None = torch.empty(
                (m, 4), dtype=torch.float16, device=peer.device
            )
            torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(
                lora, injection, down_out
            )
        else:
            injection = None
            torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(lora, None, down_out)
        block_input = peer.up_gate_mix_allgather(
            x_c, lora, cur_up, allow_ipc_view=allow_ipc_view
        )
        if peer._w_free_events:
            peer._w_free_events[buf_idx].record(main_stream)

        if (
            peer._async_w_enabled
            and peer._w_prefetch_stream is not None
            and peer._w_ready_event is not None
            and peer._ag_done_event is not None
            and peer._w_main_sync_event is not None
        ):
            next_dyn = peer._next_dyn_after.get(cur_dyn_key)
            next_buf_idx = buf_idx ^ 1
            peer._w_buf_idx = next_buf_idx
            if next_dyn is not None:
                ndown, nup = next_dyn
                peer._ag_done_event.record(main_stream)
                with torch.cuda.stream(peer._w_prefetch_stream):
                    peer._w_prefetch_stream.wait_event(peer._ag_done_event)
                    peer._w_prefetch_stream.wait_event(
                        peer._w_free_events[next_buf_idx]
                    )
                    peer._w_prefetch_stream.wait_event(peer._w_main_sync_event)
                    torch.ops.vllm_sm70_fn_prefill.hc_p2p_unpack_gather_weights_h2048_1hop(
                        peer.full_down_bufs[next_buf_idx],
                        peer.full_up_bufs[next_buf_idx],
                        ndown,
                        nup,
                        *peer.w_ptrs,
                        *peer.w_sync,
                        peer.w_ep,
                        peer.rank,
                        0,
                        1,
                        2,
                        3,
                        True,
                    )
                    peer._w_ready_event.record(peer._w_prefetch_stream)
                peer._prefetched_dyn_key = (int(ndown.data_ptr()), int(nup.data_ptr()))
                peer._prefetched_dyn_buf_idx = next_buf_idx
        return block_input, injection

    def _project_sp(
        self,
        xn: torch.Tensor,
        peer,
        *,
        allow_ipc_view: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if (
            self._hc_1hop_down_inj is not None
            and self._hcx_1hop is not None
            and peer is not None
            and peer.p2p_enabled
            and peer.sharded_weights_enabled
            and not torch.cuda.is_current_stream_capturing()
            and xn.ndim == 2
            and 1 <= xn.shape[0] <= (peer.max_rows + 3) // 4
            and xn.shape[1] == 8192
            and xn.dtype == torch.float16
            and xn.device == peer.device
            and xn.shape[0] * 2048 * 2 <= peer.ag_bank_bytes
        ):
            return self._project_sharded_h2048_1hop(
                xn,
                peer,
                allow_ipc_view=allow_ipc_view,
            )
        if (
            self._hc_shard_down is not None
            and self._hc_shard_up is not None
            and peer is not None
            and peer.can_project_sharded_h2048(
                xn, self._hc_shard_down, self._hc_shard_up
            )
        ):
            return peer.project_sharded_h2048(
                xn,
                self._hc_shard_down,
                self._hc_shard_up,
                use_combine=self.use_combine,
                allow_ipc_view=allow_ipc_view,
            )
        down_mod = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        down_w = getattr(down_mod, "weight", None)
        up_w = getattr(self.input_mix_weight_up, "weight", None)
        m = xn.shape[0]
        if (
            peer is not None
            and peer.p2p_enabled
            and self.hidden_size == 2048
            and self.hc_count == 4
            and self.hc_lowrank == 256
            and isinstance(down_w, torch.Tensor)
            and isinstance(up_w, torch.Tensor)
            and getattr(down_mod, "bias", None) is None
            and getattr(self.input_mix_weight_up, "bias", None) is None
            and xn.dtype == torch.float16
            and down_w.dtype == torch.float16
            and up_w.dtype == torch.float16
            and down_w.ndim == 2
            and down_w.shape[1] == 8192
            and up_w.shape == (8192, 256)
            and not torch.cuda.is_current_stream_capturing()
        ):
            xn_c = xn if xn.is_contiguous() else xn.contiguous()
            down_out = torch.nn.functional.linear(xn_c, down_w)
            lora = torch.empty((m, 256), dtype=torch.float16, device=xn_c.device)
            if self.use_combine:
                injection: torch.Tensor | None = torch.empty(
                    (m, 4), dtype=torch.float16, device=xn_c.device
                )
                torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(
                    lora, injection, down_out
                )
            else:
                injection = None
                torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(
                    lora, None, down_out
                )
            if peer.can_up_gate_mix_allgather(xn_c, lora, up_w):
                block_input = peer.up_gate_mix_allgather(
                    xn_c, lora, up_w, allow_ipc_view=allow_ipc_view
                )
                return block_input, injection
            block_local = torch.empty((m, 2048), dtype=torch.float16, device=xn_c.device)
            torch.ops.vllm_sm70_fn_prefill.hc_up_gate_mix_h2048(
                block_local, xn_c, lora, up_w
            )
            block_input = peer.allgather_rows(block_local, m * peer.world_size)
            return block_input, injection

        lowrank, injection = self._down_and_inject(xn)
        block_local = self._up_gate_mix(lowrank, xn)
        if peer is not None:
            block_input = peer.allgather_rows(block_local, m * peer.world_size)
        else:
            from vllm.distributed import get_tp_group

            block_input = get_tp_group().all_gather(block_local, dim=0)
        return block_input, injection

    def mix_sp(
        self,
        hidden_states: torch.Tensor,
        peer,
        *,
        allow_ipc_view: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Sequence-parallel prefill mix: local norm+down+up+gate-mix + P2P AllGather."""
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )
        block_input, injection = self._project_sp(
            xn, peer, allow_ipc_view=allow_ipc_view
        )
        return hidden_states, block_input, injection

    def combine_sp(
        self,
        hidden_states: torch.Tensor,
        block_output: BlockOutput | tuple[torch.Tensor, torch.Tensor | None],
        injection: torch.Tensor | None,
        peer,
    ) -> torch.Tensor:
        """Sequence-parallel prefill combine: P2P ReduceScatter + HC4 combine."""
        w = peer.world_size if peer is not None else 4
        p0, p1 = self._unpack_sp_payload(block_output, w * hidden_states.shape[0])
        if (
            peer is not None
            and injection is not None
            and peer.can_combine_norm(hidden_states, p0, p1, injection, self.hc_norm.weight)
        ):
            hidden_out, _ = peer.combine_norm(
                hidden_states,
                p0,
                p1,
                injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                normalize=False,
            )
            return hidden_out
        from vllm.distributed import get_tp_group

        summed = p0 if p1 is None else (p0 + p1)
        reduced = get_tp_group().reduce_scatter(summed, dim=0)
        return self.combine(hidden_states, reduced, injection)

    def combine_and_mix_sp(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: BlockOutput | tuple[torch.Tensor, torch.Tensor | None],
        prev_injection: torch.Tensor | None,
        peer,
        *,
        allow_ipc_view: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Sequence-parallel prefill combine+mix: P2P RS+CombineNorm -> local proj+P2P AG."""
        w = peer.world_size if peer is not None else 4
        p0, p1 = self._unpack_sp_payload(prev_block_output, w * hidden_states.shape[0])
        if (
            peer is not None
            and prev_injection is not None
            and peer.can_combine_norm(
                hidden_states, p0, p1, prev_injection, self.hc_norm.weight
            )
        ):
            hidden_out, xn = peer.combine_norm(
                hidden_states,
                p0,
                p1,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                normalize=True,
            )
        else:
            from vllm.distributed import get_tp_group

            summed = p0 if p1 is None else (p0 + p1)
            reduced = get_tp_group().reduce_scatter(summed, dim=0)
            hidden_out, xn = hc_combine_norm(
                hidden_states,
                reduced,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                self.hc_count,
            )
        block_input, injection = self._project_sp(
            xn, peer, allow_ipc_view=allow_ipc_view
        )
        return hidden_out, block_input, injection

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GatedSharedMoEOutput",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
