"""Unsloth Qwen4-35B-A3B-GGUF tensor adapter shim.

Extends `Qwen4ExpAdapter` cleanly to map Unsloth `Qwen4-35B-A3B-GGUF` fused projections
(present in `UD-Q6_K_XL`, `UD-Q8_K_XL`, and `Q8_0`) while remaining 100% backward-compatible
with split-tensor Qwen4Exp GGUFs:
  - `blk.{L}.hc_{attn,ffn}_down_inject.weight` (`[260, 8192]` -> split into
    `input_mix_weight_down.weight` `[:hc_lowrank]` + `block_inject_weight.weight` `[hc_lowrank:]`,
    dequantized to FP16 so `hc_ll_shard` + `enable_sm70_ll_partial_hc` activate on all 80 HC modules).
  - `blk.{L}.attn_qkv_gate.weight` (`[12288, 2048]` -> split into `in_proj_qkv` `[:8192]` +
    `in_proj_z` `[8192:]`, preserving packed `Q8_0` bytes via lossless row-wise `restore()` or
    restoring `BF16` to FP16 on `UD-Q8_K_XL`).
  - `blk.{L}.ssm_beta_alpha.weight` (`[64, 2048]` -> split into `in_proj_b` `[:32]` +
    `in_proj_a` `[32:]`, preserving packed `Q8_0` bytes or restoring `BF16` to FP16).

Opt out with `Q4S_GGUF_ADAPTER=0`.
"""

from __future__ import annotations

from typing import Any

import torch

from ._utils import env_bool, get_logger

log = get_logger("gguf_adapter")

_INSTALLED = False

_FUSED_LAYER_ENTRIES: dict[str, str] = {
    "hc_attn_down_inject.weight": "attn_hyper_connection.input_mix_weight_down_block_inject.weight",
    "hc_ffn_down_inject.weight": "mlp_hyper_connection.input_mix_weight_down_block_inject.weight",
    "attn_qkv_gate.weight": "linear_attn.in_proj_qkvz.weight",
    "ssm_beta_alpha.weight": "linear_attn.in_proj_ba.weight",
}


def enabled() -> bool:
    return env_bool("Q4S_GGUF_ADAPTER", True)


def _classify_gguf_entries(
    name_map: dict[str, str],
) -> tuple[dict[str, str], list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]], tuple[str, str] | None]:
    regular: dict[str, str] = {}
    fused_hc_di: list[tuple[str, str]] = []
    fused_qkvz: list[tuple[str, str]] = []
    fused_ba: list[tuple[str, str]] = []
    table_entry: tuple[str, str] | None = None
    for raw, name in name_map.items():
        if name.endswith("ngram_embedding.weight"):
            table_entry = (raw, name)
        elif name.endswith(".input_mix_weight_down_block_inject.weight"):
            fused_hc_di.append((raw, name))
        elif name.endswith(".linear_attn.in_proj_qkvz.weight"):
            fused_qkvz.append((raw, name))
        elif name.endswith(".linear_attn.in_proj_ba.weight"):
            fused_ba.append((raw, name))
        else:
            regular[raw] = name
    return regular, fused_hc_di, fused_qkvz, fused_ba, table_entry


def _split_presplit_float_ba(
    regular: dict[str, str], tensors: dict[str, Any], floating_types: tuple[Any, ...]
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    float_prefixes = {
        name.removesuffix(".in_proj_qkv.weight")
        for raw, name in regular.items()
        if name.endswith(".linear_attn.in_proj_qkv.weight") and tensors[raw].tensor_type in floating_types
    }
    if not float_prefixes:
        return regular, []
    filtered: dict[str, str] = {}
    promote_ba: list[tuple[str, str]] = []
    for raw, name in regular.items():
        if (
            name.endswith((".linear_attn.in_proj_b.weight", ".linear_attn.in_proj_a.weight"))
            and name.rsplit(".", 2)[0] in float_prefixes
            and tensors[raw].tensor_type not in floating_types
        ):
            promote_ba.append((raw, name))
            continue
        filtered[raw] = name
    return filtered, promote_ba


def _emit_gguf_ple_table(adapter: Any, tensors: dict[str, Any], table_entry: tuple[str, str]):
    raw, name = table_entry
    tensor = tensors[raw]
    constants = adapter.config.gguf_ple_constants
    count = int(constants["ngram_heads_offsets"][-1] + constants["ngram_heads_vocab_sizes"][-1])
    row_dim = int(adapter.config.ple_embed_dim) // (
        (int(adapter.config.ngram_size) - 1) * int(adapter.config.heads_per_ngram)
    )
    t_shape = [int(x) for x in tensor.shape]
    if len(t_shape) != 2 or t_shape[0] != row_dim or t_shape[1] < count:
        raise ValueError(f"GGUF PLE table shape {t_shape} disagrees with hash metadata (expected [{row_dim}, >={count}])")
    yield name.removesuffix(".weight") + ".qweight_type", torch.tensor(int(tensor.tensor_type))
    yield name.removesuffix(".weight") + ".qweight", torch.from_numpy(tensor.data)
    prefix = name.removesuffix(".ngram_embedding.weight")
    for constant, values in constants.items():
        yield f"{prefix}.{constant}", torch.tensor(values, dtype=torch.int64)


def _emit_fused_qkvz_ba_and_hc(
    adapter: Any,
    tensors: dict[str, Any],
    fused_hc_di: list[tuple[str, str]],
    fused_qkvz: list[tuple[str, str]],
    fused_ba: list[tuple[str, str]],
    dtype: torch.dtype,
    floating_types: tuple[Any, ...],
    dtype_to_gguf: dict[torch.dtype, int],
):
    float_qkvz_prefixes: set[str] = set()
    for raw, name in fused_qkvz:
        tensor = tensors[raw]
        is_float = tensor.tensor_type in floating_types
        prefix = name.removesuffix(".in_proj_qkvz.weight")
        if is_float:
            float_qkvz_prefixes.add(prefix)
        st = dtype_to_gguf[dtype] if is_float else int(tensor.tensor_type)
        yield prefix + ".in_proj_qkv.qweight_type", torch.tensor(st)
        yield prefix + ".in_proj_z.qweight_type", torch.tensor(st)

    for raw, name in fused_ba:
        tensor = tensors[raw]
        prefix = name.removesuffix(".in_proj_ba.weight")
        promote_fp = (tensor.tensor_type in floating_types) or (prefix in float_qkvz_prefixes)
        st = dtype_to_gguf[dtype] if promote_fp else int(tensor.tensor_type)
        yield prefix + ".in_proj_b.qweight_type", torch.tensor(st)
        yield prefix + ".in_proj_a.qweight_type", torch.tensor(st)

    lora_rank, hc_count = int(adapter.config.hc_lowrank), int(adapter.config.hc_count)
    for raw, name in fused_hc_di:
        w = adapter._dense(tensors[raw], dtype)
        if int(w.shape[0]) != lora_rank + hc_count:
            raise ValueError(f"q4sfuse.gguf_adapter: unexpected {raw} shape {tuple(w.shape)} (expected rows={lora_rank + hc_count})")
        prefix = name.removesuffix(".input_mix_weight_down_block_inject.weight")
        yield prefix + ".input_mix_weight_down.weight", w[:lora_rank].contiguous()
        yield prefix + ".block_inject_weight.weight", w[lora_rank:].contiguous()

    qk_dim = int(adapter.config.linear_key_head_dim) * int(adapter.config.linear_num_key_heads) * 2
    v_dim = int(adapter.config.linear_value_head_dim) * int(adapter.config.linear_num_value_heads)
    qkv_rows, z_rows = qk_dim + v_dim, v_dim
    for raw, name in fused_qkvz:
        tensor = tensors[raw]
        w = adapter._dense(tensor, dtype) if tensor.tensor_type in floating_types else torch.from_numpy(tensor.data.copy())
        if int(w.shape[0]) != qkv_rows + z_rows:
            raise ValueError(f"q4sfuse.gguf_adapter: unexpected {raw} shape {tuple(w.shape)} (expected rows={qkv_rows + z_rows})")
        prefix = name.removesuffix(".in_proj_qkvz.weight")
        yield prefix + ".in_proj_qkv.qweight", adapter.restore(prefix + ".in_proj_qkv.weight", w[:qkv_rows]).contiguous()
        yield prefix + ".in_proj_z.qweight", adapter.restore(prefix + ".in_proj_z.weight", w[qkv_rows : qkv_rows + z_rows]).contiguous()

    nv = int(adapter.config.linear_num_value_heads)
    for raw, name in fused_ba:
        tensor = tensors[raw]
        prefix = name.removesuffix(".in_proj_ba.weight")
        promote_fp = (tensor.tensor_type in floating_types) or (prefix in float_qkvz_prefixes)
        w = adapter._dense(tensor, dtype) if promote_fp else torch.from_numpy(tensor.data.copy())
        if int(w.shape[0]) != 2 * nv:
            raise ValueError(f"q4sfuse.gguf_adapter: unexpected {raw} shape {tuple(w.shape)} (expected rows={2 * nv})")
        yield prefix + ".in_proj_b.qweight", adapter.restore(prefix + ".in_proj_b.weight", w[:nv]).contiguous()
        yield prefix + ".in_proj_a.qweight", adapter.restore(prefix + ".in_proj_a.weight", w[nv : 2 * nv]).contiguous()


def _install_gdn_prefill_guard() -> None:
    try:
        import vllm._prefill_custom_ops as _pco

        if hasattr(_pco, "maybe_gdn_input_prefill") and not getattr(_pco.maybe_gdn_input_prefill, "_q4s_gguf_guarded", False):
            orig = _pco.maybe_gdn_input_prefill

            def _guarded(attn: Any, hidden_states: torch.Tensor, num_tokens: int, side: Any, layer_name: str):
                if (
                    getattr(getattr(attn, "in_proj_qkvz", None), "weight", None) is None
                    or getattr(getattr(attn, "in_proj_ba", None), "weight", None) is None
                ):
                    return None
                return orig(attn, hidden_states, num_tokens, side, layer_name)

            _guarded._q4s_gguf_guarded = True  # type: ignore[attr-defined]
            _pco.maybe_gdn_input_prefill = _guarded
    except Exception:
        pass


def _install_ple_prefetch_guard() -> None:
    try:
        import vllm.models.qwen4_exp.nvidia.ple_layer as _ple_mod

        ple_cls = getattr(_ple_mod, "Qwen4ExpPLELayer", None)
        if (
            ple_cls is not None
            and hasattr(ple_cls, "_supports_sm70_ple_prefetch")
            and not getattr(ple_cls, "_q4s_gguf_prefetch_guarded", False)
        ):
            orig = ple_cls._supports_sm70_ple_prefetch

            def _guarded(self: Any) -> bool:
                ple_emb = getattr(self, "ple_embedding", None)
                table = getattr(ple_emb, "ngram_embedding", None) if ple_emb is not None else None
                if table is not None and not hasattr(table, "weight_scale") and getattr(table, "_q4s_uva_table", None) is None:
                    return False
                return orig(self)

            ple_cls._supports_sm70_ple_prefetch = _guarded
            ple_cls._q4s_gguf_prefetch_guarded = True
    except Exception:
        pass


def _install_mm_pp_guard() -> None:
    try:
        from vllm.model_executor.model_loader import gguf_multimodal as _gguf_mm

        mm_cls = getattr(_gguf_mm, "GGUFMultiModalWeights", None)
        if mm_cls is None or getattr(mm_cls, "_q4s_pp_guarded", False):
            return
        orig = mm_cls.load

        def _pp_safe_mm_load(self: Any, model: torch.nn.Module) -> set[str]:
            try:
                from vllm.distributed import get_pp_group

                pp = get_pp_group()
                if pp.world_size > 1 and not pp.is_first_rank:
                    towers = tuple(name + "." for name in getattr(model, "_tower_model_names", ()) if name)
                    if towers and not any(name.startswith(towers) for name, _ in model.named_parameters()):
                        return set()
            except Exception:
                pass
            return orig(self, model)

        mm_cls.load = _pp_safe_mm_load  # type: ignore[method-assign]
        mm_cls._q4s_pp_guarded = True
    except Exception:
        pass


def install() -> None:
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    _INSTALLED = True

    try:
        import gguf
        from vllm.model_executor.model_loader.gguf_adapters.qwen4exp import Qwen4ExpAdapter
    except Exception as exc:
        log.debug("q4sfuse.gguf_adapter: Qwen4ExpAdapter unavailable (%s)", exc)
        return

    if getattr(Qwen4ExpAdapter, "_q4s_unsloth_patched", False):
        return

    Qwen4ExpAdapter.layer_names = {**Qwen4ExpAdapter.layer_names, **_FUSED_LAYER_ENTRIES}
    orig_weights = Qwen4ExpAdapter.weights
    floating_types = (
        gguf.GGMLQuantizationType.F32,
        gguf.GGMLQuantizationType.F16,
        gguf.GGMLQuantizationType.BF16,
    )
    dtype_to_gguf = {
        torch.float16: int(gguf.GGMLQuantizationType.F16),
        torch.float32: int(gguf.GGMLQuantizationType.F32),
        torch.bfloat16: int(gguf.GGMLQuantizationType.BF16),
    }

    def _patched_weights(self: Any, tensors: dict[str, Any], name_map: dict[str, str], dtype: torch.dtype):
        regular, fused_hc_di, fused_qkvz, fused_ba, table_entry = _classify_gguf_entries(name_map)
        regular, promote_ba = _split_presplit_float_ba(regular, tensors, floating_types)
        yield from orig_weights(self, tensors, regular, dtype)

        for _raw, name in promote_ba:
            yield name.removesuffix(".weight") + ".qweight_type", torch.tensor(dtype_to_gguf[dtype])
        for raw, name in promote_ba:
            yield name.removesuffix(".weight") + ".qweight", self.restore(name, self._dense(tensors[raw], dtype)).contiguous()

        if table_entry is not None:
            yield from _emit_gguf_ple_table(self, tensors, table_entry)
        yield from _emit_fused_qkvz_ba_and_hc(
            self, tensors, fused_hc_di, fused_qkvz, fused_ba, dtype, floating_types, dtype_to_gguf
        )

    Qwen4ExpAdapter.weights = _patched_weights
    Qwen4ExpAdapter._q4s_unsloth_patched = True

    _install_gdn_prefill_guard()
    _install_ple_prefetch_guard()
    _install_mm_pp_guard()

    log.info(
        "q4sfuse.gguf_adapter: enabled Unsloth Qwen4-35B-A3B-GGUF fused tensor adapter "
        "(hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha)"
    )
