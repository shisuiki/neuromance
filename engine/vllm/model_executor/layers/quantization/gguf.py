# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native GGUF quantization config and Volta/CUDA kernel dispatch."""

from collections.abc import Mapping
import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
    from vllm.model_executor.layers.quantization import QuantizationMethods

import torch
from gguf import GGMLQuantizationType as WeightType
from torch.nn.parameter import Parameter, UninitializedParameter

from vllm import _custom_ops as ops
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
from vllm.model_executor.layers.quantization.gguf_layout import GGUFLinearLayout
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.transformers_utils.gguf_tensor_reader import quant_size, quant_type_name
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


class GGUFConfig(QuantizationConfig):
    """Config class for GGUF."""

    def __init__(self, unquantized_modules: list[str] | None = None) -> None:
        super().__init__()
        self.unquantized_modules = unquantized_modules or []
        self.linear_layouts: dict[str, GGUFLinearLayout] = {}
        self.fallback_reasons: dict[str, str] = {}
        self.native_expert_storage = False
        self.canonical_expert_storage = False

    def __repr__(self) -> str:
        return "GGUFConfig()"

    def get_name(self) -> "QuantizationMethods":
        return "gguf"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        if current_platform.has_device_capability(100):
            logger.warning_once("GGUF has precision issues with bfloat16 on Blackwell.")
            return [torch.half, torch.float32]
        return [torch.half, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GGUFConfig":
        return cls()

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg: dict[str, Any], user_quant: str | None, hf_config=None
    ) -> "QuantizationMethods | None":
        if user_quant == "gguf":
            return "gguf"
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        if isinstance(layer, LinearBase):
            if is_layer_skipped_gguf(
                prefix, self.unquantized_modules, self.packed_modules_mapping
            ):
                return UnquantizedLinearMethod()
            method = GGUFLinearMethod(self, self.linear_layouts.get(prefix))
            method.fallback_reason = self.fallback_reasons.get(prefix)
            return method
        if isinstance(layer, VocabParallelEmbedding):
            if is_layer_skipped_gguf(
                prefix, self.unquantized_modules, self.packed_modules_mapping
            ):
                return UnquantizedEmbeddingMethod()
            if isinstance(layer, ParallelLMHead):
                return GGUFLMHeadMethod(self)
            return GGUFEmbeddingMethod(self)
        if isinstance(layer, RoutedExperts):
            return GGUFMoEMethod(self, layer.moe_config)
        return None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        if self.unquantized_modules is not None:
            self.unquantized_modules = hf_to_vllm_mapper.apply_list(
                self.unquantized_modules
            )


def is_layer_skipped_gguf(
    prefix: str,
    unquantized_modules: list[str],
    fused_mapping: Mapping[str, list[str]] = MappingProxyType({}),
) -> bool:
    proj_name = prefix.split(".")[-1]
    if proj_name in fused_mapping:
        shard_prefixes = [
            prefix.replace(proj_name, shard_proj_name)
            for shard_proj_name in fused_mapping[proj_name]
        ]
        is_skipped = None
        for shard_prefix in shard_prefixes:
            is_shard_skipped = any(
                shard_prefix in module_name for module_name in unquantized_modules
            )
            if is_skipped is None:
                is_skipped = is_shard_skipped
            elif is_shard_skipped != is_skipped:
                raise ValueError(
                    f"Detected some but not all shards of {prefix} "
                    "are quantized. All shards of fused layers "
                    "must have the same precision."
                )
    else:
        is_skipped = any(module_name in prefix for module_name in unquantized_modules)

    assert is_skipped is not None
    return is_skipped


UNQUANTIZED_TYPES = {WeightType.F32, WeightType.F16, WeightType.BF16}
STANDARD_QUANT_TYPES = {
    WeightType.Q4_0,
    WeightType.Q4_1,
    WeightType.Q5_0,
    WeightType.Q5_1,
    WeightType.Q8_0,
    WeightType.Q8_1,
}
KQUANT_TYPES = {
    WeightType.Q2_K,
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
}
IMATRIX_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
DEQUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMVQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES


_GGUF_DEQUANT_SCRATCH: dict[tuple[int, torch.dtype], torch.Tensor] = {}
_GGUF_SCRATCH_MAX_ELEMS = 8 * 1024 * 1024  # 16 MiB in FP16


def clear_gguf_dequant_scratch() -> None:
    """Release reusable GGUF FP16 dequant scratch (e.g. after startup profiling)."""
    _GGUF_DEQUANT_SCRATCH.clear()


def _get_gguf_dequant_scratch(
    device: torch.device,
    dtype: torch.dtype,
    min_elems: int,
) -> torch.Tensor | None:
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, dtype)
    buf = _GGUF_DEQUANT_SCRATCH.get(key)
    if buf is not None and buf.numel() >= min_elems:
        return buf
    if torch.cuda.is_current_stream_capturing():
        return None
    alloc_elems = max(min_elems, _GGUF_SCRATCH_MAX_ELEMS)
    buf = torch.empty((alloc_elems,), dtype=dtype, device=device)
    _GGUF_DEQUANT_SCRATCH[key] = buf
    return buf


def _gguf_hmma_min_m() -> int:
    raw = os.environ.get("NEUROMANCE_SM70_GGUF_HMMA_MIN_M", "128").strip()
    try:
        return int(raw)
    except ValueError:
        return 128


def _gguf_dequant_hmma_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
) -> torch.Tensor | None:
    """N-chunked zero-alloc GGML dequant -> cuBLAS FP16 HMMA Tensor Core GEMM."""
    if not hasattr(torch.ops._C, "ggml_dequantize_out"):
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(qweight.shape[0])
    if k <= 0 or n <= 0 or k > _GGUF_SCRATCH_MAX_ELEMS:
        return None
    chunk_n = min(n, _GGUF_SCRATCH_MAX_ELEMS // k)
    if chunk_n < n and chunk_n >= 64:
        chunk_n = (chunk_n // 64) * 64
    chunk_n = max(1, chunk_n)
    scratch = _get_gguf_dequant_scratch(x.device, x.dtype, chunk_n * k)
    if scratch is None:
        return None
    qw = qweight if qweight.is_contiguous() else qweight.contiguous()
    if chunk_n >= n:
        w_fp16 = scratch[: n * k].view(n, k)
        ops.ggml_dequantize_out(qw, w_fp16, qweight_type)
        return torch.mm(x, w_fp16.T)
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for n0 in range(0, n, chunk_n):
        n1 = min(n0 + chunk_n, n)
        cn = n1 - n0
        w_fp16 = scratch[: cn * k].view(cn, k)
        ops.ggml_dequantize_out(qw[n0:n1], w_fp16, qweight_type)
        torch.mm(x, w_fp16.T, out=out[:, n0:n1])
    return out


def _ensure_gguf_cuda_ops() -> None:
    if not hasattr(torch.ops._C, "ggml_dequantize"):
        from vllm.platforms.sm70_gguf import ensure_sm70_gguf_loaded

        ensure_sm70_gguf_loaded()


def _fused_mul_mat_gguf(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    if qweight_type in UNQUANTIZED_TYPES:
        return x @ qweight.T
    _ensure_gguf_cuda_ops()
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        return ops.ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    hmma_min_m = _gguf_hmma_min_m()
    if (
        hmma_min_m > 0
        and x.shape[0] >= hmma_min_m
        and x.dtype == torch.float16
        and x.is_cuda
        and qweight_type in DEQUANT_TYPES
    ):
        res = _gguf_dequant_hmma_gemm(x, qweight, qweight_type)
        if res is not None:
            return res
    if qweight_type in MMQ_QUANT_TYPES:
        return ops.ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    if qweight_type in DEQUANT_TYPES:
        block_size, type_size = quant_size(qweight_type)
        shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
        weight = ops.ggml_dequantize(qweight, qweight_type, *shape, x.dtype)
        return x @ weight.T
    type_name = quant_type_name(qweight_type)
    raise NotImplementedError(f"Unsupported GGUF quantization type: {type_name}")


def _fused_mul_mat_gguf_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
) -> torch.Tensor:
    return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)


direct_register_custom_op(
    op_name="_fused_mul_mat_gguf",
    op_func=_fused_mul_mat_gguf,
    fake_impl=_fused_mul_mat_gguf_fake,
)
fused_mul_mat_gguf = torch.ops.vllm._fused_mul_mat_gguf


def _fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.activation import (
        MoEActivation,
        apply_moe_activation,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    activation_enum = MoEActivation.from_str(activation)

    def act(t: torch.Tensor) -> torch.Tensor:
        d = t.shape[-1] // 2
        out = torch.empty(t.shape[:-1] + (d,), dtype=t.dtype, device=t.device)
        apply_moe_activation(activation_enum, out, t)
        return out

    _ensure_gguf_cuda_ops()
    out_hidden_states = torch.empty_like(x)
    if (
        qweight_type2 in MMQ_QUANT_TYPES
        and qweight_type in MMQ_QUANT_TYPES
        and x.shape[0] > 64
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        block_size = ops.ggml_moe_get_block_size(qweight_type)
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, block_size, E
        )
        out = ops.ggml_moe_a8(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            N,
            top_k,
            num_tokens,
        )
        out = act(out)
        out = ops.ggml_moe_a8(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(
            topk_weights.view(num_tokens, top_k, 1)
        )
        ops.moe_sum(out, out_hidden_states)
    elif qweight_type2 in MMVQ_QUANT_TYPES and qweight_type in MMVQ_QUANT_TYPES:
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        out = ops.ggml_moe_a8_vec(x, w1, topk_ids, top_k, qweight_type, N, num_tokens)
        out = act(out)
        out = ops.ggml_moe_a8_vec(
            out, w2, topk_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(
            topk_weights.view(num_tokens, top_k, 1)
        )
        ops.moe_sum(out, out_hidden_states)
    else:
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                out = act(fused_mul_mat_gguf(inp, w1[ii], qweight_type))
                current_state = fused_mul_mat_gguf(out, w2[ii], qweight_type2).mul_(ww)
                current_hidden_state = (
                    current_state
                    if current_hidden_state is None
                    else current_hidden_state.add_(current_state)
                )
            out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def _fused_moe_gguf_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="_fused_moe_gguf",
    op_func=_fused_moe_gguf,
    fake_impl=_fused_moe_gguf_fake,
)
fused_moe_gguf = torch.ops.vllm._fused_moe_gguf


def _dequantize_gguf_rows(
    quant: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type not in DEQUANT_TYPES:
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    _ensure_gguf_cuda_ops()
    rows = quant.shape[0]
    dequant = ops.ggml_dequantize(quant, qweight_type, hidden_size, rows, dtype)
    return dequant.view(rows, hidden_size)


def _dequantize_gguf_rows_fake(
    quant: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.empty((quant.shape[0], hidden_size), dtype=dtype, device=quant.device)


direct_register_custom_op(
    op_name="dequantize_gguf_rows",
    op_func=_dequantize_gguf_rows,
    fake_impl=_dequantize_gguf_rows_fake,
)
dequantize_gguf_rows = torch.ops.vllm.dequantize_gguf_rows


def _apply_gguf_embedding(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return torch.embedding(qweight, x)
    if qweight_type in DEQUANT_TYPES:
        block_size, type_size = quant_size(qweight_type)
        x_flat = x.flatten()
        assert hidden_size == qweight.shape[1] // type_size * block_size
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = dequantize_gguf_rows(quant, qweight_type, hidden_size, dtype)
        return dequant.view(*x.shape, hidden_size)
    raise NotImplementedError(
        f"Unsupported GGUF quantization type: {WeightType(qweight_type)}"
    )


def _apply_gguf_embedding_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.empty((*x.shape, hidden_size), dtype=dtype, device=x.device)


direct_register_custom_op(
    op_name="_apply_gguf_embedding",
    op_func=_apply_gguf_embedding,
    fake_impl=_apply_gguf_embedding_fake,
)
apply_gguf_embedding = torch.ops.vllm._apply_gguf_embedding


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF."""

    def __init__(
        self, quant_config: GGUFConfig, layout: GGUFLinearLayout | None = None
    ):
        self.quant_config = quant_config
        self.layout = layout
        self.fallback_reason: str | None = None
        self.native_enabled = True
        self.native_admission: dict[str, Any] = {}
        self.canonical_projections = ()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "gguf_layout": self.layout,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def _prepare_dense_weight(self, layer: torch.nn.Module) -> bool:
        """Promote completely unquantized floating projections to UnquantizedLinearMethod."""
        if isinstance(self, GGUFEmbeddingMethod) or self.layout is not None:
            return False
        qweight = layer.qweight
        if qweight.data_container:
            ids = (
                ["q", "k", "v"] if "q" in qweight.shard_id else sorted(qweight.shard_id)
            )
            sources = [
                (
                    qweight.data_container[qweight.shard_id_map[index]],
                    layer.qweight_type.shard_weight_type[index],
                )
                for index in ids
            ]
        else:
            sources = [(qweight, layer.qweight_type.weight_type)]
        if not sources or any(
            source_type not in UNQUANTIZED_TYPES
            or weight.ndim != 2
            or weight.dtype != self.params_dtype
            or not weight.is_floating_point()
            for weight, source_type in sources
        ):
            return False
        expected_n, expected_k = qweight.tensor_shape
        if (
            any(weight.shape[1] != expected_k for weight, _ in sources)
            or sum(weight.shape[0] for weight, _ in sources) != expected_n
        ):
            return False
        weights = [weight.to(qweight.device) for weight, _ in sources]
        weight = weights[0] if len(weights) == 1 else torch.cat(weights, dim=0)
        layer.register_parameter("weight", Parameter(weight.contiguous(), False))
        del layer.qweight
        del layer.qweight_type
        layer.quant_method = UnquantizedLinearMethod()
        layer.quant_method.process_weights_after_loading(layer)
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module):
        if self._prepare_dense_weight(layer):
            return
        if layer.qweight.device.type == "cuda":
            _ensure_gguf_cuda_ops()
        types = layer.qweight_type.shard_weight_type.values() or (
            layer.qweight_type.weight_type,
        )
        for weight_type in types:
            if weight_type not in UNQUANTIZED_TYPES | DEQUANT_TYPES:
                raise ValueError(
                    f"Unsupported GGUF quantization type {quant_type_name(weight_type)} "
                    f"in layer {layer}."
                )
        self._create_padded_weight_param(layer)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            order = ["q", "k", "v"] if "q" in shard_id else sorted(shard_id)
            ordered_tensors = [
                data_container[shard_id_map[index]]
                .to(device=qweight.device)
                .contiguous()
                for index in order
            ]
            ordered_types = [
                layer.qweight_type.shard_weight_type[index] for index in order
            ]
            # Merge consecutive shards with identical quant type, dtype, and
            # packed byte width into one contiguous weight (eliminates redundant
            # quantize_q8_1, .contiguous() copies, and CUDA graph pool leaks).
            merged_weights: list[torch.Tensor] = []
            merged_types: list[int] = []
            for tensor, wtype in zip(ordered_tensors, ordered_types):
                if (
                    merged_weights
                    and merged_types[-1] == wtype
                    and merged_weights[-1].dtype == tensor.dtype
                    and merged_weights[-1].size(1) == tensor.size(1)
                ):
                    merged_weights[-1] = torch.cat(
                        (merged_weights[-1], tensor), dim=0
                    )
                else:
                    merged_weights.append(tensor)
                    merged_types.append(wtype)
            data_container.clear()
            if len(merged_weights) == 1:
                fused_param = Parameter(
                    merged_weights[0].contiguous(), requires_grad=False
                )
                fused_attrs = {
                    k: v
                    for k, v in vars(qweight).items()
                    if k not in ("shard_id", "shard_offset_map")
                }
                fused_attrs["shard_id"] = []
                fused_attrs["shard_offset_map"] = {}
                set_weight_attrs(fused_param, fused_attrs)
                layer.register_parameter("qweight", fused_param)
                layer.qweight_type.weight_type = merged_types[0]
                return
            layer.gguf_shard_weights = torch.nn.ParameterList(
                Parameter(w.contiguous(), requires_grad=False)
                for w in merged_weights
            )
            layer.gguf_shard_types = tuple(merged_types)
            qweight.materialize(
                (0,), dtype=getattr(self, "params_dtype", torch.uint8)
            )
            return

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.layout is not None:
            x = self.layout.input_to_gguf(x)
        if hasattr(layer, "gguf_shard_weights"):
            out = torch.cat(
                [
                    fused_mul_mat_gguf(x, weight, weight_type)
                    for weight, weight_type in zip(
                        layer.gguf_shard_weights, layer.gguf_shard_types
                    )
                ],
                dim=-1,
            )
            if bias is not None:
                out.add_(bias)
            return out

        shard_id = layer.qweight.shard_id
        if shard_id:
            shard_id = ["q", "k", "v"] if "q" in shard_id else sorted(shard_id)
            qweight = layer.qweight
            result = []
            for idx in shard_id:
                start, end, offset = layer.qweight.shard_offset_map[idx]
                qweight_type = layer.qweight_type.shard_weight_type[idx]
                result.append(
                    fused_mul_mat_gguf(
                        x, qweight[start:end, :offset].contiguous(), qweight_type
                    )
                )
            out = torch.cat(result, dim=1)
        else:
            out = fused_mul_mat_gguf(x, layer.qweight, layer.qweight_type.weight_type)
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEMethod(FusedMoEMethodBase):
    """Generic GGUF MoE method backed by SM70 GGML MMQ / MMVQ kernels."""

    def __init__(self, quant_config: GGUFConfig, moe: FusedMoEConfig):
        super().__init__(moe)
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        w13_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": w13_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        w2_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": w2_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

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
        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "Apply router weight on input is not supported for GGUF MoE."
            )
        return fused_moe_gguf(
            x,
            layer.w13_qweight,
            layer.w2_qweight,
            topk_weights,
            topk_ids,
            layer.w13_qweight_type.weight_type,
            layer.w2_qweight_type.weight_type,
            layer.activation.value,
        )


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Embedding method for GGUF."""

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type
        hidden_size = qweight.tensor_shape[1]
        return apply_gguf_embedding(
            x,
            qweight,
            qweight_type,
            hidden_size,
            dtype=self.params_dtype,
        )


class GGUFLMHeadMethod(GGUFEmbeddingMethod):
    """Vocabulary projection method for GGUF ParallelLMHead (hooked by q4sfuse.gguf_dense)."""

    canonical_lm_head: bool = False
    lm_head_capability: Any = None


class GGUFUninitializedParameter(UninitializedParameter):
    cls_to_become = Parameter
    data_container: list[torch.Tensor]
