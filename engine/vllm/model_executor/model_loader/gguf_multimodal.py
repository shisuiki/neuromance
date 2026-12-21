# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multimodal tower weights accompanying a native GGUF language checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

logger = init_logger(__name__)

_WEIGHT_SUFFIXES = (
    ".weight",
    ".weight_packed",
    ".weight_scale",
    ".weight_min",
)
_LANGUAGE_PREFIXES = ("model.", "language_model.", "lm_head.")


def _strip_weight_suffix(name: str) -> str | None:
    for suffix in _WEIGHT_SUFFIXES:
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return None


def _is_language_name(name: str) -> bool:
    return name == "lm_head" or name.startswith(_LANGUAGE_PREFIXES)


def _resolve_target_dtype(
    model: torch.nn.Module, dtype: torch.dtype | None
) -> torch.dtype:
    if dtype is not None:
        return dtype
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and vllm_config.model_config is not None:
        return vllm_config.model_config.dtype
    default_dtype = torch.get_default_dtype()
    if default_dtype.is_floating_point:
        return default_dtype
    for param in model.parameters():
        if param.is_floating_point():
            return param.dtype
    return torch.float16


class GGUFMultiModalWeights:
    """Keep tower weights separate from the native language adapter's layout."""

    def __init__(self, path: str):
        if not isinstance(path, str) or not path:
            raise ValueError("multimodal_safetensors must be a local safetensors file")
        self.path = Path(path)
        if self.path.suffix != ".safetensors" or not self.path.is_file():
            raise ValueError("multimodal_safetensors must be a local safetensors file")
        with safe_open(self.path, framework="pt", device="cpu") as reader:
            self.names = list(reader.keys())
            self.dtypes = {
                name: reader.get_slice(name).get_dtype() for name in self.names
            }
        if not self.names:
            raise ValueError("The multimodal checkpoint contains no weights")

    def has_quantized_weights(self) -> bool:
        return any(
            name.endswith(".weight_packed") or dtype == "I8"
            for name, dtype in self.dtypes.items()
        )

    def mapped_names(self, mapper) -> list[str]:
        return mapper.apply_list(self.names) if mapper is not None else list(self.names)

    def unquantized_modules(self, mapper) -> list[str]:
        candidates: list[str] = []
        if mapper is not None and hasattr(mapper, "get_rename_mapper"):
            candidates.extend(mapper.get_rename_mapper().apply_list(self.names))
        candidates.extend(self.mapped_names(mapper))

        seen: set[str] = set()
        result: list[str] = []
        for name in candidates:
            if _is_language_name(name):
                continue
            module_name = _strip_weight_suffix(name)
            if module_name is None or module_name in seen:
                continue
            seen.add(module_name)
            result.append(module_name)
        return result

    def load(
        self,
        model: torch.nn.Module,
        dtype: torch.dtype | None = None,
    ) -> set[str]:
        mapper = getattr(model, "hf_to_vllm_mapper", None)
        towers = tuple(
            name + "." for name in getattr(model, "_tower_model_names", ()) if name
        )
        if not towers:
            raise ValueError(
                "Multimodal weights must belong only to active model towers"
            )

        tower_entries: list[tuple[str, str, Any]] = []
        skipped_non_tower = 0
        for raw_name in self.names:
            if mapper is not None:
                mapped_res = mapper._map_name_with_shard(raw_name)
                if mapped_res is None:
                    continue
                mapped_name, shard_id = mapped_res
            else:
                mapped_name, shard_id = raw_name, None
            if not mapped_name.startswith(towers):
                skipped_non_tower += 1
                continue
            tower_entries.append((raw_name, mapped_name, shard_id))

        if not tower_entries:
            raise ValueError(
                "Multimodal weights must belong only to active model towers"
            )
        if skipped_non_tower:
            logger.info(
                "Skipping %d non-tower tensors in multimodal safetensors %s",
                skipped_non_tower,
                self.path.name,
            )

        seen_keys: set[tuple[str, Any]] = set()
        for _, mapped_name, shard_id in tower_entries:
            shard_key = tuple(shard_id) if isinstance(shard_id, list) else shard_id
            key = (mapped_name, shard_key)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate multimodal weight mapping for {mapped_name!r} "
                    f"(shard_id={shard_id!r})"
                )
            seen_keys.add(key)

        expected = {
            name for name, _ in model.named_parameters() if name.startswith(towers)
        }
        mapped_set = {mapped_name for _, mapped_name, _ in tower_entries}
        if mapped_set != expected:
            raise ValueError(
                "Incomplete or unexpected multimodal weights: "
                f"missing={sorted(expected - mapped_set)}, "
                f"unexpected={sorted(mapped_set - expected)}"
            )

        target_dtype = _resolve_target_dtype(model, dtype)
        param_map = {
            name: param
            for name, param in model.named_parameters()
            if name.startswith(towers)
        }

        def _prepare_tensor(tensor: torch.Tensor, mapped_name: str) -> torch.Tensor:
            # Keep packed INT4 (uint8) and quantized INT8 (int8) tensors intact.
            if not tensor.is_floating_point():
                return tensor
            if tensor.dtype == torch.bfloat16:
                param = param_map.get(mapped_name)
                dest_dtype = (
                    param.dtype
                    if param is not None and param.is_floating_point()
                    else target_dtype
                )
                if dest_dtype != torch.bfloat16:
                    tensor = tensor.to(dest_dtype)
            return tensor

        with safe_open(self.path, framework="pt", device="cpu") as reader:
            if callable(getattr(model, "load_weights", None)):
                return model.load_weights(
                    (
                        raw_name,
                        _prepare_tensor(reader.get_tensor(raw_name), mapped_name),
                    )
                    for raw_name, mapped_name, _ in tower_entries
                )

            loaded: set[str] = set()
            for raw_name, mapped_name, shard_id in tower_entries:
                tensor = _prepare_tensor(reader.get_tensor(raw_name), mapped_name)
                param = param_map[mapped_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if shard_id is not None:
                    weight_loader(param, tensor, shard_id)
                else:
                    weight_loader(param, tensor)
                loaded.add(mapped_name)
            return loaded


def native_gguf_language_model(model, adapter):
    """Resolve the model-declared scope without changing adapter tensor names."""
    prefix = getattr(adapter, "language_model_prefix", "")
    return model.get_submodule(prefix) if prefix else model


def qualify_native_gguf_names(names, adapter):
    prefix = getattr(adapter, "language_model_prefix", "")
    return {
        f"{prefix}.{name}" if prefix else name: value for name, value in names.items()
    }
