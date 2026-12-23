# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Volta-native (sm_70) mixed 6/8-bit quantization config and vLLM linear/embedding/MoE loader.

Checkpoint format (`quant_method: "volta_q68"`):
  - `vq8` (`8.25 bpw` @ `G=64`, `8.50 bpw` @ `G=32`):
      * `<prefix>.vq_q8`: `int8    [N, K]`
      * `<prefix>.vq_d` : `float16 [N, K // G]`
      Dequant: `w = int8(vq_q8) * fp16(vq_d)`
  - `vq6` (`6.50 bpw` @ `G=64`, `7.00 bpw` @ `G=32`, asymmetric centered uint6):
      * `<prefix>.vq_q4`: `uint8   [N, K // 2]`  (low nibble = even col, high nibble = odd col)
      * `<prefix>.vq_q2`: `uint8   [N, K // 4]`  (2-bit crumbs, LSB-first per 4 cols)
      * `<prefix>.vq_dm`: `float16 [N, (K // G) * 2]`  (interleaved `[d, m]` per group)
      Dequant: `w = (u6 - 32) * fp16(d) + fp16(m)`

Backed by zero-register-spill Volta `sm_70` CUDA kernels (`vllm.platforms.sm70_vq`) across all
three regimes (decode GEMV -> 1-pass `HMMA.884` GEMM -> coalesced dequant + cuBLAS), plus
native 1-launch persistent EP4 MoE fusion for Qwen4-35B-A3B via `q4sfuse.ep4_moe_gguf`.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import Parameter

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    ModelWeightParameter,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms.sm70_vq import (
    preallocate_vq_scratch,
    vq6_dequant_to_fp16,
    vq6_embedding,
    vq6_gated_linear,
    vq6_linear,
    vq8_dequant_to_fp16,
    vq8_embedding,
    vq8_linear,
)
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
    from vllm.model_executor.layers.quantization import QuantizationMethods
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)

_VALID_SCHEMES = ("vq6", "vq8")
_VALID_GROUP_SIZES = (32, 64)


# ---------------------------------------------------------------------------
# TorchDynamo / CUDA-graph safe custom ops
# ---------------------------------------------------------------------------


def _volta_vq8_linear_impl(
    x: torch.Tensor,
    vq_q8: torch.Tensor,
    vq_d: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    return vq8_linear(x, vq_q8, vq_d, group_size=group_size)


def _volta_vq8_linear_fake(
    x: torch.Tensor,
    vq_q8: torch.Tensor,
    vq_d: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    del vq_d, group_size
    return x.new_empty((*x.shape[:-1], int(vq_q8.shape[0])))


direct_register_custom_op(
    op_name="volta_vq8_linear",
    op_func=_volta_vq8_linear_impl,
    fake_impl=_volta_vq8_linear_fake,
)


def _volta_vq6_linear_impl(
    x: torch.Tensor,
    vq_q4: torch.Tensor,
    vq_q2: torch.Tensor,
    vq_dm: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    return vq6_linear(x, vq_q4, vq_q2, vq_dm, group_size=group_size)


def _volta_vq6_linear_fake(
    x: torch.Tensor,
    vq_q4: torch.Tensor,
    vq_q2: torch.Tensor,
    vq_dm: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    del vq_q2, vq_dm, group_size
    return x.new_empty((*x.shape[:-1], int(vq_q4.shape[0])))


direct_register_custom_op(
    op_name="volta_vq6_linear",
    op_func=_volta_vq6_linear_impl,
    fake_impl=_volta_vq6_linear_fake,
)


def _volta_vq6_gated_linear_impl(
    x: torch.Tensor,
    vq_q4: torch.Tensor,
    vq_q2: torch.Tensor,
    vq_dm: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    return vq6_gated_linear(x, vq_q4, vq_q2, vq_dm, group_size=group_size)


def _volta_vq6_gated_linear_fake(
    x: torch.Tensor,
    vq_q4: torch.Tensor,
    vq_q2: torch.Tensor,
    vq_dm: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    del vq_q2, vq_dm, group_size
    return x.new_empty((*x.shape[:-1], int(vq_q4.shape[0]) // 2))


direct_register_custom_op(
    op_name="volta_vq6_gated_linear",
    op_func=_volta_vq6_gated_linear_impl,
    fake_impl=_volta_vq6_gated_linear_fake,
)


def _volta_vq8_embedding_impl(
    indices: torch.Tensor,
    vq_q8: torch.Tensor,
    vq_d: torch.Tensor,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return vq8_embedding(indices, vq_q8, vq_d, group_size=group_size, dtype=out_dtype)


def _volta_vq8_embedding_fake(
    indices: torch.Tensor,
    vq_q8: torch.Tensor,
    vq_d: torch.Tensor,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    del vq_d, group_size
    return torch.empty(
        (*indices.shape, int(vq_q8.shape[1])), dtype=out_dtype, device=vq_q8.device
    )


direct_register_custom_op(
    op_name="volta_vq8_embedding",
    op_func=_volta_vq8_embedding_impl,
    fake_impl=_volta_vq8_embedding_fake,
)


def _volta_vq6_embedding_impl(
    indices: torch.Tensor,
    vq_q4: torch.Tensor,
    vq_q2: torch.Tensor,
    vq_dm: torch.Tensor,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return vq6_embedding(indices, vq_q4, vq_q2, vq_dm, group_size=group_size, dtype=out_dtype)


def _volta_vq6_embedding_fake(
    indices: torch.Tensor,
    vq_q4: torch.Tensor,
    vq_q2: torch.Tensor,
    vq_dm: torch.Tensor,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    del vq_q2, vq_dm, group_size
    return torch.empty(
        (*indices.shape, int(vq_q4.shape[1]) * 2), dtype=out_dtype, device=vq_q4.device
    )


direct_register_custom_op(
    op_name="volta_vq6_embedding",
    op_func=_volta_vq6_embedding_impl,
    fake_impl=_volta_vq6_embedding_fake,
)


# ---------------------------------------------------------------------------
# Module-name matching helpers
# ---------------------------------------------------------------------------


def _expand_fused_prefixes(
    prefix: str,
    fused_mapping: Mapping[str, list[str]] = MappingProxyType({}),
) -> list[str]:
    if not prefix:
        return [prefix]
    parts = prefix.rsplit(".", 1)
    leaf = parts[-1]
    parent = parts[0] if len(parts) == 2 else ""
    if leaf in fused_mapping:
        out = [prefix]
        for shard_name in fused_mapping[leaf]:
            out.append(f"{parent}.{shard_name}" if parent else shard_name)
        return out
    return [prefix]


def _prefix_matches_any(prefix: str, patterns: set[str] | list[str]) -> bool:
    if not patterns:
        return False
    for pat in patterns:
        if not pat:
            continue
        if prefix == pat:
            return True
        if prefix.startswith(f"{pat}.") or prefix.endswith(f".{pat}"):
            return True
        if f".{pat}." in prefix:
            return True
    return False


def _is_module_skipped(
    prefix: str,
    modules_to_not_convert: list[str],
    fused_mapping: Mapping[str, list[str]] = MappingProxyType({}),
) -> bool:
    if not modules_to_not_convert:
        return False
    cands = _expand_fused_prefixes(prefix, fused_mapping)
    return any(_prefix_matches_any(c, modules_to_not_convert) for c in cands)


def _map_name_list(names: list[str], mapper: "WeightsMapper") -> list[str]:
    """Map HF module names -> vLLM module names while keeping originals as fallback."""
    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        # Append a synthetic `.weight` suffix so WeightsMapper prefix/substr rules fire cleanly.
        mapped_w = mapper.map_name(f"{name}.weight")
        mapped = mapped_w.removesuffix(".weight") if mapped_w is not None else None
        for cand in (mapped, name):
            if cand and cand not in seen:
                seen.add(cand)
                out.append(cand)
    return out


# ---------------------------------------------------------------------------
# QuantizationConfig
# ---------------------------------------------------------------------------


class VoltaQ68Config(QuantizationConfig):
    """Volta-native mixed 6/8-bit (`vq6` + `vq8`) quantization configuration."""

    def __init__(
        self,
        default_scheme: str = "vq6",
        group_size: int = 64,
        vq8_modules: list[str] | None = None,
        vq6_modules: list[str] | None = None,
        modules_to_not_convert: list[str] | None = None,
        expert_schemes: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        if default_scheme not in _VALID_SCHEMES:
            raise ValueError(
                f"VoltaQ68Config: invalid default_scheme={default_scheme!r}; "
                f"expected one of {_VALID_SCHEMES}"
            )
        if int(group_size) not in _VALID_GROUP_SIZES:
            raise ValueError(
                f"VoltaQ68Config: invalid group_size={group_size}; "
                f"expected one of {_VALID_GROUP_SIZES}"
            )
        self.default_scheme = str(default_scheme)
        self.group_size = int(group_size)
        self.vq8_modules: list[str] = list(vq8_modules or [])
        self.vq6_modules: list[str] = list(vq6_modules or [])
        self.modules_to_not_convert: list[str] = list(modules_to_not_convert or [])
        self.expert_schemes: dict[str, str] = dict(expert_schemes or {})

    def __repr__(self) -> str:
        return (
            f"VoltaQ68Config(default_scheme={self.default_scheme!r}, "
            f"group_size={self.group_size}, "
            f"n_vq8={len(self.vq8_modules)}, n_vq6={len(self.vq6_modules)}, "
            f"n_unquant={len(self.modules_to_not_convert)})"
        )

    @classmethod
    def get_name(cls) -> "QuantizationMethods":
        return "volta_q68"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["volta_q68_config.json", "quantize_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "VoltaQ68Config":
        default_scheme = str(config.get("default_scheme", "vq6")).lower()
        group_size = int(config.get("group_size", 64))
        vq8_modules = list(config.get("vq8_modules") or [])
        vq6_modules = list(config.get("vq6_modules") or [])
        modules_to_not_convert = list(
            config.get("modules_to_not_convert")
            or config.get("unquantized_modules")
            or []
        )
        # Also accept explicit `schemes: {prefix: "vq8" | "vq6" | "fp16"}` map.
        schemes = config.get("schemes") or {}
        if isinstance(schemes, dict):
            for k, v in schemes.items():
                vs = str(v).lower()
                if vs == "vq8":
                    vq8_modules.append(k)
                elif vs == "vq6":
                    vq6_modules.append(k)
                elif vs in ("fp16", "bf16", "none", "unquantized"):
                    modules_to_not_convert.append(k)
        expert_schemes = dict(config.get("expert_schemes") or {})
        return cls(
            default_scheme=default_scheme,
            group_size=group_size,
            vq8_modules=vq8_modules,
            vq6_modules=vq6_modules,
            modules_to_not_convert=modules_to_not_convert,
            expert_schemes=expert_schemes,
        )

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        if self.modules_to_not_convert:
            self.modules_to_not_convert = _map_name_list(
                self.modules_to_not_convert, hf_to_vllm_mapper
            )
        if self.vq8_modules:
            self.vq8_modules = _map_name_list(self.vq8_modules, hf_to_vllm_mapper)
        if self.vq6_modules:
            self.vq6_modules = _map_name_list(self.vq6_modules, hf_to_vllm_mapper)

    def resolve_scheme(self, prefix: str) -> str | None:
        """Return `'vq8'`, `'vq6'`, or `None` (unquantized FP16/BF16) for `prefix`."""
        if _is_module_skipped(
            prefix, self.modules_to_not_convert, self.packed_modules_mapping
        ):
            return None
        cands = _expand_fused_prefixes(prefix, self.packed_modules_mapping)
        # Exact match takes precedence over suffix/substring match.
        vq8_set = set(self.vq8_modules)
        vq6_set = set(self.vq6_modules)
        if any(c in vq8_set for c in cands):
            return "vq8"
        if any(c in vq6_set for c in cands):
            return "vq6"
        if any(_prefix_matches_any(c, self.vq8_modules) for c in cands):
            return "vq8"
        if any(_prefix_matches_any(c, self.vq6_modules) for c in cands):
            return "vq6"
        return self.default_scheme

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            scheme = self.resolve_scheme(prefix)
            if scheme is None:
                return UnquantizedLinearMethod()
            in_part = getattr(layer, "input_size_per_partition", None)
            align = 64 if scheme == "vq6" else self.group_size
            if in_part is not None and (int(in_part) < align or int(in_part) % align != 0):
                logger.warning_once(
                    "VoltaQ68: %s input_size_per_partition=%s not aligned to %d; "
                    "falling back to UnquantizedLinearMethod.",
                    prefix,
                    in_part,
                    align,
                )
                return UnquantizedLinearMethod()
            return VoltaQ68LinearMethod(self, scheme=scheme)

        if isinstance(layer, VocabParallelEmbedding):
            scheme = self.resolve_scheme(prefix)
            if scheme is None:
                return UnquantizedEmbeddingMethod()
            if isinstance(layer, ParallelLMHead):
                return VoltaQ68LMHeadMethod(self, scheme=scheme)
            return VoltaQ68EmbeddingMethod(self, scheme=scheme)

        if isinstance(layer, RoutedExperts):
            return VoltaQ68MoEMethod(self, layer.moe_config)

        return None


# ---------------------------------------------------------------------------
# Linear, Embedding, LMHead, and Fallback MoE Methods
# ---------------------------------------------------------------------------


class VoltaQ68LinearMethod(LinearMethodBase):
    """Volta-native VQ8 / VQ6 linear method (TP-sharded, CUDA-graph safe)."""

    def __init__(self, quant_config: VoltaQ68Config, scheme: str) -> None:
        self.quant_config = quant_config
        self.scheme = scheme
        self.group_size = quant_config.group_size
        self.params_dtype = torch.float16

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        self.params_dtype = params_dtype
        n_part = sum(output_partition_sizes)
        k_part = int(input_size_per_partition)
        g = self.group_size
        weight_loader = extra_weight_attrs.get("weight_loader")

        if self.scheme == "vq8":
            if k_part % g != 0:
                raise ValueError(
                    f"VoltaQ68 VQ8 requires K_part ({k_part}) % group_size ({g}) == 0"
                )
            vq_q8 = ModelWeightParameter(
                data=torch.zeros((n_part, k_part), dtype=torch.int8),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            vq_d = GroupQuantScaleParameter(
                data=torch.zeros((n_part, k_part // g), dtype=torch.float16),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("vq_q8", vq_q8)
            layer.register_parameter("vq_d", vq_d)
        else:
            if k_part % 64 != 0 or k_part % g != 0:
                raise ValueError(
                    f"VoltaQ68 VQ6 requires K_part ({k_part}) % 64 == 0 and % group_size ({g}) == 0"
                )
            vq_q4 = ModelWeightParameter(
                data=torch.zeros((n_part, k_part // 2), dtype=torch.uint8),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            vq_q2 = ModelWeightParameter(
                data=torch.zeros((n_part, k_part // 4), dtype=torch.uint8),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            vq_dm = GroupQuantScaleParameter(
                data=torch.zeros((n_part, (k_part // g) * 2), dtype=torch.float16),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("vq_q4", vq_q4)
            layer.register_parameter("vq_q2", vq_q2)
            layer.register_parameter("vq_dm", vq_dm)

        layer._volta_q68_scheme = self.scheme
        layer._volta_q68_group_size = g

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.scheme == "vq8":
            if not layer.vq_q8.is_contiguous():
                layer.vq_q8.data = layer.vq_q8.data.contiguous()
            if not layer.vq_d.is_contiguous():
                layer.vq_d.data = layer.vq_d.data.contiguous()
            if layer.vq_q8.is_cuda:
                preallocate_vq_scratch(layer.vq_q8.device)
        else:
            if not layer.vq_q4.is_contiguous():
                layer.vq_q4.data = layer.vq_q4.data.contiguous()
            if not layer.vq_q2.is_contiguous():
                layer.vq_q2.data = layer.vq_q2.data.contiguous()
            if not layer.vq_dm.is_contiguous():
                layer.vq_dm.data = layer.vq_dm.data.contiguous()
            if layer.vq_q4.is_cuda:
                preallocate_vq_scratch(layer.vq_q4.device)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.scheme == "vq8":
            out = torch.ops.vllm.volta_vq8_linear(
                x, layer.vq_q8, layer.vq_d, self.group_size
            )
        else:
            out = torch.ops.vllm.volta_vq6_linear(
                x, layer.vq_q4, layer.vq_q2, layer.vq_dm, self.group_size
            )
        if bias is not None:
            out = out + bias
        return out


class VoltaQ68EmbeddingMethod(VoltaQ68LinearMethod):
    """Volta-native VQ8 / VQ6 VocabParallelEmbedding method."""

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.scheme == "vq8":
            return torch.ops.vllm.volta_vq8_embedding(
                x, layer.vq_q8, layer.vq_d, self.group_size, self.params_dtype
            )
        return torch.ops.vllm.volta_vq6_embedding(
            x,
            layer.vq_q4,
            layer.vq_q2,
            layer.vq_dm,
            self.group_size,
            self.params_dtype,
        )


class VoltaQ68LMHeadMethod(VoltaQ68EmbeddingMethod):
    """Volta-native VQ8 / VQ6 ParallelLMHead projection method."""

    canonical_lm_head: bool = False
    lm_head_capability: Any = None


class VoltaQ68MoEMethod(FusedMoEMethodBase):
    """Generic fallback VoltaQ68 MoE method (used only when q4sfuse EP4 MoE is inactive)."""

    def __init__(self, quant_config: VoltaQ68Config, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.group_size = quant_config.group_size

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del params_dtype
        g = self.group_size
        w13_scheme = self.quant_config.expert_schemes.get(
            "w13", self.quant_config.default_scheme
        )
        w2_scheme = self.quant_config.expert_schemes.get(
            "w2", self.quant_config.default_scheme
        )
        layer._vq_w13_scheme = w13_scheme
        layer._vq_w2_scheme = w2_scheme

        def _reg(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            p = Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
            set_weight_attrs(p, extra_weight_attrs)
            layer.register_parameter(name, p)

        n13 = 2 * intermediate_size_per_partition
        if w13_scheme == "vq8":
            _reg("w13_vq_q8", (num_experts, n13, hidden_size), torch.int8)
            _reg("w13_vq_d", (num_experts, n13, hidden_size // g), torch.float16)
        else:
            _reg("w13_vq_q4", (num_experts, n13, hidden_size // 2), torch.uint8)
            _reg("w13_vq_q2", (num_experts, n13, hidden_size // 4), torch.uint8)
            _reg("w13_vq_dm", (num_experts, n13, (hidden_size // g) * 2), torch.float16)

        if w2_scheme == "vq8":
            _reg("w2_vq_q8", (num_experts, hidden_size, intermediate_size_per_partition), torch.int8)
            _reg(
                "w2_vq_d",
                (num_experts, hidden_size, intermediate_size_per_partition // g),
                torch.float16,
            )
        else:
            _reg(
                "w2_vq_q4",
                (num_experts, hidden_size, intermediate_size_per_partition // 2),
                torch.uint8,
            )
            _reg(
                "w2_vq_q2",
                (num_experts, hidden_size, intermediate_size_per_partition // 4),
                torch.uint8,
            )
            _reg(
                "w2_vq_dm",
                (num_experts, hidden_size, (intermediate_size_per_partition // g) * 2),
                torch.float16,
            )

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return None

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None",
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        from vllm.model_executor.layers.fused_moe.activation import (
            MoEActivation,
            apply_moe_activation,
        )

        act_enum = MoEActivation.from_str(layer.activation.value)
        out_hidden = torch.zeros_like(x)
        w13_scheme = getattr(layer, "_vq_w13_scheme", self.quant_config.default_scheme)
        w2_scheme = getattr(layer, "_vq_w2_scheme", self.quant_config.default_scheme)
        g = self.group_size

        for tok in range(int(x.shape[0])):
            inp = x[tok : tok + 1]
            acc = torch.zeros_like(inp)
            for slot in range(int(topk_ids.shape[1])):
                e = int(topk_ids[tok, slot].item())
                wt = topk_weights[tok, slot]
                if w13_scheme == "vq8":
                    h13 = vq8_linear(inp, layer.w13_vq_q8[e], layer.w13_vq_d[e], group_size=g)
                else:
                    h13 = vq6_linear(
                        inp,
                        layer.w13_vq_q4[e],
                        layer.w13_vq_q2[e],
                        layer.w13_vq_dm[e],
                        group_size=g,
                    )
                d_mid = h13.shape[-1] // 2
                inter = torch.empty((1, d_mid), dtype=h13.dtype, device=h13.device)
                apply_moe_activation(act_enum, inter, h13)
                if w2_scheme == "vq8":
                    h2 = vq8_linear(inter, layer.w2_vq_q8[e], layer.w2_vq_d[e], group_size=g)
                else:
                    h2 = vq6_linear(
                        inter,
                        layer.w2_vq_q4[e],
                        layer.w2_vq_q2[e],
                        layer.w2_vq_dm[e],
                        group_size=g,
                    )
                acc = acc + h2 * wt
            out_hidden[tok] = acc[0]
        return out_hidden
