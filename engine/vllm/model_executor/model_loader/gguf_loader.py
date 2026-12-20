# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, cast

import gguf
import regex as re
import torch
import torch.nn as nn

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.gguf_multimodal import (
    GGUFMultiModalWeights,
    native_gguf_language_model,
    qualify_native_gguf_names,
)
from vllm.model_executor.model_loader.utils import (
    get_model_architecture,
    initialize_model,
    process_weights_after_loading,
)
from vllm.model_executor.model_loader.weight_utils import (
    download_gguf,
    get_gguf_extra_tensor_names,
    get_gguf_weight_type_map,
    gguf_quant_weights_iterator,
    gguf_quant_weights_iterator_multi,
)
from vllm.transformers_utils.gguf_utils import detect_gguf_multimodal
from vllm.utils.torch_utils import set_default_torch_dtype

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.gguf import GGUFConfig

logger = init_logger(__name__)


class GGUFModelLoader(BaseModelLoader):
    """Model loader that loads single or sharded GGUF files (plus optional vision towers)."""

    _gguf_prepared_model_config: ModelConfig | None = None
    _gguf_prepared_weights_map: dict[str, str]

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        extra = load_config.model_loader_extra_config or {}
        if set(extra) - {"multimodal_safetensors"}:
            raise ValueError(
                f"Model loader extra config is not supported for "
                f"load format {load_config.load_format}"
            )
        self.multimodal_weights: GGUFMultiModalWeights | None = None
        if "multimodal_safetensors" in extra:
            self.multimodal_weights = GGUFMultiModalWeights(
                extra["multimodal_safetensors"]
            )

    def _prepare_weights(self, model_config: ModelConfig):
        model_name_or_path = model_config.model
        if os.path.isfile(model_name_or_path):
            return model_name_or_path
        if "/" in model_name_or_path and model_name_or_path.endswith(".gguf"):
            from vllm.transformers_utils.gguf_files import resolve_gguf_file

            return str(
                resolve_gguf_file(
                    model_name_or_path,
                    revision=model_config.revision,
                    cache_dir=self.load_config.download_dir,
                )
            )
        if "/" in model_name_or_path and ":" in model_name_or_path:
            repo_id, quant_type = model_name_or_path.rsplit(":", 1)
            return download_gguf(
                repo_id,
                quant_type,
                cache_dir=self.load_config.download_dir,
                revision=model_config.revision,
                ignore_patterns=self.load_config.ignore_patterns,
            )

        raise ValueError(
            f"Unrecognised GGUF reference: {model_name_or_path} "
            "(expected local file, <repo_id>/<filename>.gguf, "
            "or <repo_id>:<quant_type>)"
        )

    @staticmethod
    def _get_all_gguf_files(model_path: str) -> list[str]:
        from vllm.transformers_utils.gguf_files import gguf_shard_paths

        return [str(path) for path in gguf_shard_paths(model_path)]

    def _get_gguf_weights_map(self, model_config: ModelConfig):
        config = model_config.hf_config
        text_config = config.get_text_config()
        if text_config.model_type == "qwen4_exp_text":
            from vllm.transformers_utils.gguf_config import load_gguf_config

            native_config = load_gguf_config(self._prepare_weights(model_config))
            for key in (
                "gguf_architecture",
                "gguf_ple_constants",
                "gguf_ple_eos_token_id",
            ):
                if not hasattr(text_config, key) and hasattr(native_config, key):
                    setattr(text_config, key, getattr(native_config, key))

        from vllm.transformers_utils.gguf_files import (
            gguf_shard_paths,
            gguf_tensor_index,
        )

        from .gguf_adapters import get_gguf_adapter

        if (
            adapter := get_gguf_adapter(
                config, tp_size=getattr(self, "_gguf_tp_size", 1)
            )
        ) is not None:
            local = self._prepare_weights(model_config)
            self._native_adapter = adapter
            self._native_tensors = gguf_tensor_index(gguf_shard_paths(local))
            if hasattr(adapter, "expand_shared_inputs"):
                self._native_tensors = adapter.expand_shared_inputs(
                    self._native_tensors
                )
            return adapter.build_name_map(self._native_tensors)

        model_type = config.model_type
        is_multimodal = (
            hasattr(config, "vision_config") and config.vision_config is not None
        )
        gguf_to_hf_name_map = {}
        sideload_params: list[re.Pattern] = []
        if model_type == "cohere":
            model_type = "command-r"
        if model_type == "gemma3_text":
            model_type = "gemma3"
        if model_type in ("deepseek_v3", "deepseek_v2"):
            model_type = "deepseek2"
            for idx in range(config.num_hidden_layers):
                gguf_to_hf_name_map[f"blk.{idx}.exp_probs_b.bias"] = (
                    f"model.layers.{idx}.mlp.gate.e_score_correction_bias"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_down_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.down_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_gate_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.gate_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_up_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.up_proj.weight"
                )
                sideload_params.append(
                    re.compile(
                        f"model\\.layers\\.{idx}"
                        r"\.mlp\.experts\.[0-9]+\.(gate|up|down)_proj\.weight"
                    )
                )
        if model_type in ("qwen2_moe", "qwen3_moe"):
            model_type = model_type.replace("_", "")
            for idx in range(config.num_hidden_layers):
                gguf_to_hf_name_map[f"blk.{idx}.ffn_down_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.down_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_gate_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.gate_proj.weight"
                )
                gguf_to_hf_name_map[f"blk.{idx}.ffn_up_exps.weight"] = (
                    f"model.layers.{idx}.mlp.experts.0.up_proj.weight"
                )
                sideload_params.append(
                    re.compile(
                        f"model\\.layers\\.{idx}"
                        r"\.mlp\.experts\.[0-9]+\.(gate|up|down)_proj\.weight"
                    )
                )

        arch = None
        for key, value in gguf.MODEL_ARCH_NAMES.items():
            if value == model_type:
                arch = key
                break
        if arch is None:
            raise RuntimeError(f"Unknown gguf model_type: {model_type}")
        text_num_layers = text_config.num_hidden_layers
        text_name_map = gguf.get_tensor_name_map(arch, text_num_layers)

        if is_multimodal:
            mm_proj_arch = gguf.MODEL_ARCH.MMPROJ
            vision_num_layers = config.vision_config.num_hidden_layers
            vision_name_map = gguf.get_tensor_name_map(mm_proj_arch, vision_num_layers)
        else:
            vision_name_map = None

        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

        auto_cls = (
            AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM
        )
        with torch.device("meta"):
            dummy_model = auto_cls.from_config(
                config, trust_remote_code=model_config.trust_remote_code
            )

        state_dict = dummy_model.state_dict()
        if hf_checkpoint_map := getattr(
            dummy_model, "_checkpoint_conversion_mapping", None
        ):

            def revert_hf_rename(name: str) -> str:
                for original_name, hf_name in hf_checkpoint_map.items():
                    if hf_name in name:
                        name = name.replace(hf_name, original_name).lstrip("^")
                return name

            state_dict = {
                revert_hf_rename(name): tensor for name, tensor in state_dict.items()
            }

        def find_hf_name_in_tensor_map(hf_name: str) -> str | None:
            if is_multimodal and hf_name.startswith("model."):
                hf_name = hf_name[6:]
            if hf_name.startswith("language_model."):
                hf_name = hf_name[15:]
                if is_multimodal:
                    hf_name = "model." + hf_name

            if hf_name.endswith((".weight", ".bias")):
                base_name, suffix = hf_name.rsplit(".", 1)
            else:
                base_name, suffix = hf_name, ""
                if base_name.endswith("_weight"):
                    base_name = base_name[:-7]
                    suffix = "weight"

            gguf_name = None
            if vision_name_map is not None:
                gguf_name = vision_name_map.get_name(base_name)
            if gguf_name is None:
                gguf_name = text_name_map.get_name(base_name)
            if gguf_name is None:
                return None
            return gguf_name + "." + suffix

        unmapped_params = []
        for hf_name in state_dict:
            gguf_name_with_suffix = find_hf_name_in_tensor_map(hf_name)
            if gguf_name_with_suffix is not None:
                gguf_to_hf_name_map[gguf_name_with_suffix] = hf_name
            elif hf_name not in gguf_to_hf_name_map.values():
                unmapped_params.append(hf_name)

        if unmapped_params:
            unmapped_params = list(
                filter(
                    lambda x: not any(re.fullmatch(p, x) for p in sideload_params),
                    unmapped_params,
                )
            )
        if unmapped_params:
            raise RuntimeError(
                f"Failed to map GGUF parameters ({len(unmapped_params)}): "
                f"{unmapped_params}"
            )
        return gguf_to_hf_name_map

    def _get_gguf_weight_type(
        self,
        model_config: ModelConfig,
        model_name_or_path: str,
        gguf_to_hf_name_map: dict[str, str],
    ) -> dict[str, str]:
        if (tensors := getattr(self, "_native_tensors", None)) is not None:
            from vllm.transformers_utils.gguf_tensor_reader import quant_type_name

            return {
                name: quant_type_name(tensors[raw].tensor_type)
                for raw, name in gguf_to_hf_name_map.items()
            }
        gguf_files = self._get_all_gguf_files(model_name_or_path)
        weight_type_map = {}
        for f in gguf_files:
            weight_type_map.update(get_gguf_weight_type_map(f, gguf_to_hf_name_map))
        is_multimodal = hasattr(model_config.hf_config, "vision_config")
        if (
            is_multimodal
            and getattr(self, "_native_adapter", None) is None
            and getattr(self, "multimodal_weights", None) is None
        ):
            mmproj_file = detect_gguf_multimodal(model_name_or_path)
            assert mmproj_file is not None, (
                "Could not find mm_proj file for multimodal GGUF model"
            )
            weight_type_map.update(
                get_gguf_weight_type_map(mmproj_file, gguf_to_hf_name_map)
            )
        return weight_type_map

    def _get_weights_iterator(
        self,
        model_config: ModelConfig,
        model_name_or_path: str,
        gguf_to_hf_name_map: dict[str, str],
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        if (adapter := getattr(self, "_native_adapter", None)) is not None:
            yield from adapter.weights(
                self._native_tensors, gguf_to_hf_name_map, model_config.dtype
            )
            return
        hf_config = model_config.hf_config
        is_multimodal = hasattr(hf_config, "vision_config")
        if is_multimodal:
            mmproj_file = detect_gguf_multimodal(model_name_or_path)
            assert mmproj_file is not None, (
                "Could not find mm_proj file for multimodal GGUF model"
            )
            yield from gguf_quant_weights_iterator(mmproj_file, gguf_to_hf_name_map)

        gguf_files = self._get_all_gguf_files(model_name_or_path)
        if len(gguf_files) > 1:
            yield from gguf_quant_weights_iterator_multi(
                gguf_files, gguf_to_hf_name_map
            )
        else:
            yield from gguf_quant_weights_iterator(
                model_name_or_path, gguf_to_hf_name_map
            )

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(model_config)

    def get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
        *,
        skip_weight: Callable[[str], bool] | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        local_model_path = self._prepare_weights(model_config)
        if getattr(self, "_gguf_prepared_model_config", None) is model_config:
            gguf_weights_map = self._gguf_prepared_weights_map.copy()
        else:
            gguf_weights_map = self._get_gguf_weights_map(model_config)
            self._gguf_prepared_model_config = model_config
            self._gguf_prepared_weights_map = gguf_weights_map
        adapter = getattr(self, "_native_adapter", None)
        language_prefix = getattr(adapter, "language_model_prefix", "")
        weight_prefix = ""
        if (
            language_prefix
            and model is not None
            and any(name == language_prefix for name, _ in model.named_modules())
        ):
            weight_prefix = language_prefix + "."
        if skip_weight is not None:
            gguf_weights_map = {
                raw: name
                for raw, name in gguf_weights_map.items()
                if not skip_weight(weight_prefix + name)
            }
        for name, tensor in self._get_weights_iterator(
            model_config, local_model_path, gguf_weights_map
        ):
            yield weight_prefix + name, tensor

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        model.load_weights(self.get_all_weights(model_config, model))

    def _stage_weights_map(self, adapter, model, name_map):
        from vllm.distributed import get_pp_group
        from vllm.model_executor.models.utils import is_pp_missing_parameter

        pp = get_pp_group()
        if pp.world_size == 1:
            return name_map
        keep = getattr(adapter, "keep_on_stage", None)
        result = {
            raw: name
            for raw, name in name_map.items()
            if not is_pp_missing_parameter(name, model)
            and (keep is None or keep(raw, pp.is_first_rank, pp.is_last_rank))
        }
        self._gguf_prepared_weights_map = result
        return result

    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        device_config = vllm_config.device_config
        self._gguf_tp_size = vllm_config.parallel_config.tensor_parallel_size
        local_model_path = self._prepare_weights(model_config)
        gguf_weights_map = self._get_gguf_weights_map(model_config)
        self._gguf_prepared_model_config = model_config
        self._gguf_prepared_weights_map = gguf_weights_map

        gguf_files = self._get_all_gguf_files(local_model_path)
        all_extra_names = set(gguf_weights_map.values())
        for f in gguf_files:
            all_extra_names.intersection_update(
                get_gguf_extra_tensor_names(f, gguf_weights_map)
            )
        if "lm_head.weight" in all_extra_names:
            model_config.hf_config.update({"tie_word_embeddings": True})

        weight_type_map = self._get_gguf_weight_type(
            model_config, local_model_path, gguf_weights_map
        )
        adapter = getattr(self, "_native_adapter", None)
        unquant_names = [
            name.removesuffix(".weight")
            for name, weight_type in weight_type_map.items()
            if weight_type in ("F32", "F16", "BF16")
            and name.endswith(".weight")
            and (adapter is None or not adapter.is_linear(name))
        ]
        if adapter is not None:
            quant_config = cast("GGUFConfig", vllm_config.quant_config)
            for raw, name in gguf_weights_map.items():
                adapter.needs_dense_fallback(name, self._native_tensors[raw])
            quant_config.fallback_reasons = qualify_native_gguf_names(
                adapter.fallback_reasons, adapter
            )
            quant_config.linear_layouts = qualify_native_gguf_names(
                adapter.linear_layouts(gguf_weights_map), adapter
            )
            quant_config.native_expert_storage = getattr(
                adapter, "native_expert_storage", False
            )
            quant_config.canonical_expert_storage = False
            adapter.canonical_expert_storage = False
            adapter.preserve_expert_blocks = quant_config.native_expert_storage
            if "output.weight" not in self._native_tensors:
                model_config.hf_config.tie_word_embeddings = True

        multimodal_weights = getattr(self, "multimodal_weights", None)
        if multimodal_weights is not None:
            model_class, _ = get_model_architecture(model_config)
            unquant_names.extend(
                multimodal_weights.unquantized_modules(
                    getattr(model_class, "hf_to_vllm_mapper", None)
                )
            )
        elif (
            adapter is not None
            and bool(getattr(adapter, "language_model_prefix", ""))
            and model_config.multimodal_config is not None
            and any(
                model_config.multimodal_config.get_limit_per_prompt(modality) > 0
                for modality in ("image", "video")
            )
        ):
            raise ValueError(
                "This native GGUF checkpoint contains language weights only; "
                "provide multimodal_safetensors or enable language_model_only"
            )

        if TYPE_CHECKING:
            vllm_config.quant_config = cast(GGUFConfig, vllm_config.quant_config)
        vllm_config.quant_config.unquantized_modules.extend(unquant_names)

        target_device = torch.device(device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = initialize_model(
                    vllm_config=vllm_config, model_config=model_config, prefix=prefix
                )
            model._gguf_model_path = local_model_path
            weight_model = native_gguf_language_model(model, adapter)
            weight_model._gguf_model_path = local_model_path
            if adapter is not None:
                gguf_weights_map = self._stage_weights_map(
                    adapter, weight_model, gguf_weights_map
                )
            self.load_weights(weight_model, model_config)
            if multimodal_weights is not None:
                loaded = multimodal_weights.load(model)
                logger.info("Loaded %d multimodal safetensors weights", len(loaded))

            process_weights_after_loading(model, model_config, target_device)
        return model
