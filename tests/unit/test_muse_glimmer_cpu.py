import dataclasses
import logging
import os
import sys
import tempfile
import types
from collections import namedtuple
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

import importlib.util
from pathlib import Path

HONEYCOMB_ENGINE = str(Path(__file__).resolve().parents[2] / "engine")
if importlib.util.find_spec("vllm") is None and HONEYCOMB_ENGINE not in sys.path:
    sys.path.append(HONEYCOMB_ENGINE)

# Minimal stubs for optional host packages absent on macOS CPU dev box
import importlib.machinery
class _StubModule(types.ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        val = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(self, name, val)
        return val

def _stub_pkg(name: str, attrs: dict | None = None):
    m = _StubModule(name)
    m.__path__ = []
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in (attrs or {}).items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m

for _pkg in ("psutil", "cloudpickle", "msgspec", "zmq", "zmq.asyncio", "ray", "cbor2", "pybase64", "blake3", "prometheus_client", "torch._opaque_base", "cachetools", "einops", "PIL", "PIL.Image", "cpuinfo", "pynvml", "gguf", "gguf.constants", "gguf.quants", "llguidance", "xgrammar", "outlines", "compressed_tensors", "compressed_tensors.quantization", "compressed_tensors.config", "openai_harmony", "mistral_common", "opentelemetry", "opentelemetry.trace", "opentelemetry.context", "opentelemetry.baggage", "opentelemetry.propagate", "opentelemetry.semconv", "opentelemetry.semconv.trace", "setproctitle", "ninja", "scipy", "scipy.spatial"):
    try:
        __import__(_pkg)
    except ImportError:
        if _pkg == "cpuinfo":
            _stub_pkg("cpuinfo", {"get_cpu_info": lambda: {"brand_raw": "Apple"}})
        elif _pkg == "gguf":
            _stub_pkg("gguf", {
                "GGUFReader": object,
                "GGUFValueType": types.SimpleNamespace(
                    UINT8=0, INT8=1, UINT16=2, INT16=3, UINT32=4, INT32=5,
                    FLOAT32=6, BOOL=7, STRING=8, ARRAY=9, UINT64=10, INT64=11, FLOAT64=12,
                ),
                "ReaderField": object,
                "GGMLQuantizationType": types.SimpleNamespace(
                    F32=0, F16=1, Q4_0=2, Q4_1=3, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, BF16=30,
                    _member_names_=["F32", "F16", "Q4_0", "Q4_1", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "BF16"],
                ),
                "GGML_QUANT_SIZES": {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2)},
            })
        elif _pkg == "gguf.constants":
            _gc = _stub_pkg("gguf.constants", {"Keys": object, "VisionProjectorType": object})
            sys.modules["gguf"].constants = _gc
        elif _pkg == "gguf.quants":
            _gq = _stub_pkg("gguf.quants", {"GGMLQuantizationType": sys.modules["gguf"].GGMLQuantizationType})
            sys.modules["gguf"].quants = _gq
        elif _pkg == "cachetools":
            _stub_pkg("cachetools", {"LRUCache": dict, "TTLCache": dict, "cached": lambda *a, **k: (lambda f: f)})
        elif _pkg == "einops":
            _stub_pkg("einops", {"rearrange": lambda x, *a, **k: x, "repeat": lambda x, *a, **k: x})
        elif _pkg == "PIL":
            _stub_pkg("PIL", {})
        elif _pkg == "PIL.Image":
            _img = _stub_pkg("PIL.Image", {"Image": type("Image", (), {})})
            sys.modules["PIL"].Image = _img
        elif _pkg == "torch._opaque_base":
            class _OpaqueBase:
                def __repr__(self):
                    return f"{type(self).__name__}()"
            _stub_pkg("torch._opaque_base", {"OpaqueBase": _OpaqueBase})
            import torch._library.opaque_object as _oo
            _orig_reg = _oo.register_opaque_type
            _oo.register_opaque_type = lambda cls, typ="value", **kw: _orig_reg(cls, typ=typ)
        elif _pkg == "psutil":
            class _Proc:
                def __init__(self, *a, **k):
                    pass
                def memory_info(self):
                    return types.SimpleNamespace(rss=0)
            _stub_pkg("psutil", {
                "virtual_memory": lambda: types.SimpleNamespace(total=16 * 1024**3, available=8 * 1024**3),
                "cpu_count": lambda logical=True: 4,
                "Process": _Proc,
            })
        elif _pkg == "msgspec":
            class _Struct:
                def __init_subclass__(cls, **kwargs):
                    pass
                def __init__(self, *a, **k):
                    for kk, vv in k.items():
                        setattr(self, kk, vv)
            _stub_pkg("msgspec", {
                "Struct": _Struct,
                "UNSET": object(),
                "UnsetType": type(object()),
                "field": lambda **k: None,
                "msgpack": types.SimpleNamespace(Encoder=object, Decoder=object, Ext=object),
                "json": types.SimpleNamespace(encode=lambda x: b"{}", decode=lambda x: {}),
            })
        elif _pkg == "zmq":
            _stub_pkg("zmq", {"Context": object, "Socket": object, "Frame": type("Frame", (), {}), "PUSH": 0, "PULL": 1, "DEALER": 2, "ROUTER": 3, "PUB": 4, "SUB": 5, "REQ": 6, "REP": 7, "XPUB": 8, "XSUB": 9, "PAIR": 10, "IPC_PATH_MAX_LEN": 100})
        elif _pkg == "prometheus_client":
            class _Metric:
                def __init__(self, *a, **k): pass
                def labels(self, *a, **k): return self
                def inc(self, *a, **k): pass
                def set(self, *a, **k): pass
                def observe(self, *a, **k): pass
            _stub_pkg("prometheus_client", {
                "Counter": _Metric, "Gauge": _Metric, "Histogram": _Metric,
                "Info": _Metric, "Summary": _Metric,
                "CollectorRegistry": _Metric, "REGISTRY": _Metric(),
            })
        elif _pkg == "zmq.asyncio":
            _zmqa = _stub_pkg("zmq.asyncio", {"Context": object, "Socket": object})
            sys.modules["zmq"].asyncio = _zmqa
        else:
            _stub_pkg(_pkg)


def test_configs():
    from transformers import AutoConfig

    from vllm.transformers_utils import configs as vllm_configs
    from vllm.transformers_utils.configs.muse_glimmer import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
        MuseGlimmerVisionConfig,
        register_muse_glimmer_configs,
    )

    register_muse_glimmer_configs()

    # Access via configs/__init__.py (prefers installed transformers if present, else fallback)
    assert vllm_configs.MuseGlimmerConfig.__name__ == "MuseGlimmerConfig"
    assert vllm_configs.MuseGlimmerTextConfig.__name__ == "MuseGlimmerTextConfig"
    assert vllm_configs.MuseGlimmerVisionConfig.__name__ == "MuseGlimmerVisionConfig"

    cfg = MuseGlimmerConfig()
    assert cfg.image_token_id == 200092
    assert cfg.video_token_id == 200091
    assert cfg.out_hidden_size == 6144
    assert cfg.projector_hidden_size == 4096
    assert cfg.use_ij_pos_encoding is True
    assert cfg.video_compression_ratio == 4
    assert cfg.vision_config.use_ij_pos_encoding is True
    assert cfg.vision_config.video_compression_ratio == 4

    text = cfg.get_text_config()
    assert isinstance(text, MuseGlimmerTextConfig)
    assert text.post_norm_eps == 1e-8
    assert text.qk_scale_factor == 3.87
    assert abs(text.output_multiplier - 0.1961161345243454) < 1e-12
    assert text.final_logit_softcapping == 20.0
    assert text.sliding_window == 2048
    assert text.hidden_activation == "silu"
    assert text.tie_word_embeddings is False
    assert len(text.layer_types) == text.num_hidden_layers
    assert len(text.layer_rope_theta) == text.num_hidden_layers
    assert text.layer_types[0] == "sliding_attention"
    assert text.layer_types[3] == "full_attention"
    assert text.layer_rope_theta[0] == text.rope_theta
    assert text.layer_rope_theta[3] == 0.0

    text.standardize_rope_params()
    text.validate_rope()

    # Test AutoConfig.for_model registration (native transformers or fallback)
    auto_cfg = AutoConfig.for_model("muse_glimmer")
    assert type(auto_cfg).__name__ == "MuseGlimmerConfig"
    print("PASS: test_configs")


def test_gguf_config():
    # Stub gguf if absent in local macOS Python environment
    if "gguf" not in sys.modules:
        fake_gguf = types.ModuleType("gguf")
        fake_gguf.GGUFReader = object
        fake_gguf.GGUFValueType = types.SimpleNamespace(
            UINT8=0,
            INT8=1,
            UINT16=2,
            INT16=3,
            UINT32=4,
            INT32=5,
            FLOAT32=6,
            BOOL=7,
            STRING=8,
            ARRAY=9,
            UINT64=10,
            INT64=11,
            FLOAT64=12,
        )
        fake_gguf.ReaderField = object
        fake_gguf.GGMLQuantizationType = None
        sys.modules["gguf"] = fake_gguf

    from vllm.transformers_utils.gguf_config import (
        _ARCHITECTURES,
        _muse_glimmer_config,
        gguf_config_dict,
        gguf_config_from_metadata,
    )

    assert "muse-glimmer" in _ARCHITECTURES

    metadata = {
        "general.architecture": "muse-glimmer",
        "muse-glimmer.block_count": 52,
        "muse-glimmer.embedding_length": 6656,
        "muse-glimmer.feed_forward_length": 19968,
        "muse-glimmer.attention.head_count": 32,
        "muse-glimmer.attention.head_count_kv": 4,
        "muse-glimmer.attention.key_length": 256,
        "muse-glimmer.context_length": 131072,
        "muse-glimmer.attention.layer_norm_rms_epsilon": 1e-5,
        "muse-glimmer.logit_scale": 0.1961161345243454,
        "muse-glimmer.final_logit_softcapping": 20.0,
        "muse-glimmer.attention.sliding_window": 2048,
        "muse-glimmer.attention.sliding_window_pattern": 4,
        "muse-glimmer.rope.freq_base": 500000.0,
        "muse-glimmer.vocab_size": 202048,
        "tokenizer.ggml.bos_token_id": 200000,
        "tokenizer.ggml.eos_token_id": 200001,
    }
    d = gguf_config_dict(metadata)
    assert d == _muse_glimmer_config(metadata)
    assert d["architectures"] == ["MuseGlimmerForCausalLM"]
    assert d["hidden_activation"] == "silu"
    assert d["tie_word_embeddings"] is False
    assert d["post_norm_eps"] == 1e-8
    assert d["qk_scale_factor"] == 3.87
    assert abs(d["output_multiplier"] - 0.1961161345243454) < 1e-12
    assert d["final_logit_softcapping"] == 20.0
    assert d["sliding_window"] == 2048
    assert d["layer_types"][:4] == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert d["layer_rope_theta"][:4] == [500000.0, 500000.0, 500000.0, 0.0]

    # Boolean array sliding_window_pattern
    metadata_arr = dict(metadata)
    metadata_arr["muse-glimmer.attention.sliding_window_pattern"] = [
        (i + 1) % 4 != 0 for i in range(52)
    ]
    cfg = gguf_config_from_metadata(metadata_arr)
    assert cfg.num_hidden_layers == 52
    assert cfg.layer_types == d["layer_types"]
    assert cfg.layer_rope_theta == d["layer_rope_theta"]
    cfg.standardize_rope_params()
    cfg.validate_rope()
    print("PASS: test_gguf_config")


def test_gguf_adapter():
    from vllm.model_executor.model_loader.gguf_adapters import (
        GGUFAdapter,
        get_gguf_adapter,
    )
    from vllm.model_executor.model_loader.gguf_adapters.muse_glimmer import (
        MuseGlimmerAdapter,
        _neox_permute_rows,
    )
    from vllm.transformers_utils.configs.muse_glimmer import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
    )

    assert issubclass(MuseGlimmerAdapter, GGUFAdapter)
    cfg = MuseGlimmerConfig(
        text_config=MuseGlimmerTextConfig(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=19968,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    adapter = get_gguf_adapter(cfg, tp_size=4)
    assert isinstance(adapter, MuseGlimmerAdapter)
    assert adapter.architectures == ("muse-glimmer",)
    assert adapter.language_model_prefix == ""
    assert adapter.packed_embeddings is True
    assert adapter.supports_qweight_type is True
    assert adapter.unquantized_modules() == [
        "vision_encoder",
        "vision_adapter",
        "vision_projection",
    ]

    FakeTensor = namedtuple("FakeTensor", ["name", "tensor_type", "shape", "data"])

    # Build a synthetic 2-layer GGUF tensor map (2 * 14 + 3 = 31 tensors)
    q_neox = np.arange(4 * 8 * 17, dtype=np.uint8).reshape(4 * 8, 17)
    # Apply llama.cpp GGML unpermute (inverse of our NEOX permute)
    q_ggml = (
        torch.from_numpy(q_neox)
        .view(4, 2, 4, 17)
        .transpose(1, 2)
        .reshape(32, 17)
        .numpy()
    )
    k_neox = np.arange(2 * 8 * 17, dtype=np.uint8).reshape(2 * 8, 17)
    k_ggml = (
        torch.from_numpy(k_neox)
        .view(2, 2, 4, 17)
        .transpose(1, 2)
        .reshape(16, 17)
        .numpy()
    )

    tensors = {
        "token_embd.weight": FakeTensor(
            "token_embd.weight", 8, np.array([128, 64]), np.zeros((64, 136), np.uint8)
        ),
        "output_norm.weight": FakeTensor(
            "output_norm.weight",
            0,
            np.array([128]),
            np.full((128,), 2.5, dtype=np.float32),
        ),
        "output.weight": FakeTensor(
            "output.weight", 14, np.array([128, 64]), np.zeros((64, 210), np.uint8)
        ),
    }
    for i in range(2):
        # Layer 0: ffn_down is Q8_0 (type 8, block 32 -> 4992 % 32 == 0, native!)
        # Layer 1: ffn_down is Q6_K (type 14, block 256 -> 4992 % 256 != 0, requant!)
        down_type = 8 if i == 0 else 14
        down_cols = (19968 // 32) * 34 if i == 0 else (19968 // 256) * 210
        tensors.update(
            {
                f"blk.{i}.attn_norm.weight": FakeTensor(
                    f"blk.{i}.attn_norm.weight",
                    0,
                    np.array([128]),
                    np.full((128,), 1.25, dtype=np.float32),
                ),
                f"blk.{i}.post_attention_norm.weight": FakeTensor(
                    f"blk.{i}.post_attention_norm.weight",
                    0,
                    np.array([128]),
                    np.full((128,), 1.5, dtype=np.float32),
                ),
                f"blk.{i}.ffn_norm.weight": FakeTensor(
                    f"blk.{i}.ffn_norm.weight",
                    0,
                    np.array([128]),
                    np.full((128,), 1.75, dtype=np.float32),
                ),
                f"blk.{i}.post_ffw_norm.weight": FakeTensor(
                    f"blk.{i}.post_ffw_norm.weight",
                    0,
                    np.array([128]),
                    np.full((128,), 2.0, dtype=np.float32),
                ),
                f"blk.{i}.attn_q_norm.weight": FakeTensor(
                    f"blk.{i}.attn_q_norm.weight",
                    0,
                    np.array([8]),
                    np.full((8,), 3.87, dtype=np.float32),
                ),
                f"blk.{i}.attn_k_norm.weight": FakeTensor(
                    f"blk.{i}.attn_k_norm.weight",
                    0,
                    np.array([8]),
                    np.full((8,), 1.0, dtype=np.float32),
                ),
                f"blk.{i}.attn_q.weight": FakeTensor(
                    f"blk.{i}.attn_q.weight", 8, np.array([128, 32]), q_ggml.copy()
                ),
                f"blk.{i}.attn_k.weight": FakeTensor(
                    f"blk.{i}.attn_k.weight", 8, np.array([128, 16]), k_ggml.copy()
                ),
                f"blk.{i}.attn_v.weight": FakeTensor(
                    f"blk.{i}.attn_v.weight",
                    8,
                    np.array([128, 16]),
                    np.zeros((16, 17), np.uint8),
                ),
                f"blk.{i}.attn_gate.weight": FakeTensor(
                    f"blk.{i}.attn_gate.weight",
                    8,
                    np.array([128, 32]),
                    np.zeros((32, 17), np.uint8),
                ),
                f"blk.{i}.attn_output.weight": FakeTensor(
                    f"blk.{i}.attn_output.weight",
                    8,
                    np.array([2048, 128]),
                    np.zeros((128, 2048 // 32 * 34), np.uint8),
                ),
                f"blk.{i}.ffn_gate.weight": FakeTensor(
                    f"blk.{i}.ffn_gate.weight",
                    8,
                    np.array([128, 16]),
                    np.zeros((16, 17), np.uint8),
                ),
                f"blk.{i}.ffn_up.weight": FakeTensor(
                    f"blk.{i}.ffn_up.weight",
                    8,
                    np.array([128, 16]),
                    np.zeros((16, 17), np.uint8),
                ),
                f"blk.{i}.ffn_down.weight": FakeTensor(
                    f"blk.{i}.ffn_down.weight",
                    down_type,
                    np.array([19968, 4]),
                    np.zeros((4, down_cols), np.uint8),
                ),
            }
        )

    name_map = adapter.build_name_map(tensors)
    # 31 total - 4 dropped QK norms = 27 mapped tensors
    assert len(name_map) == 27
    assert not any("q_norm" in v or "k_norm" in v for v in name_map.values())
    assert (
        name_map["blk.0.attn_gate.weight"]
        == "model.layers.0.self_attn.output_gate_proj.weight"
    )
    assert adapter.needs_q8_requant(
        "model.layers.0.mlp.down_proj.weight", tensors["blk.0.ffn_down.weight"]
    ) is False
    assert adapter.needs_q8_requant(
        "model.layers.1.mlp.down_proj.weight", tensors["blk.1.ffn_down.weight"]
    ) is True
    assert adapter.needs_dense_fallback(
        "model.layers.1.mlp.down_proj.weight", tensors["blk.1.ffn_down.weight"]
    ) is False

    # Mock gguf.quants for layer 1 Q6_K -> Q8_0 requant test
    import vllm.model_executor.model_loader.gguf_adapters.muse_glimmer as mg_mod

    class _MockWeightType:
        F32 = 0
        F16 = 1
        Q8_0 = 8
        Q6_K = 14
        BF16 = 30

    class _MockQuants:
        @staticmethod
        def dequantize(data, qtype):
            return np.zeros((data.shape[0], 19968), dtype=np.float32)

        @staticmethod
        def quantize(data, qtype):
            assert qtype == _MockWeightType.Q8_0
            return np.full(
                (data.shape[0], (data.shape[1] // 32) * 34), 7, dtype=np.uint8
            )

    class _MockGGUF:
        quants = _MockQuants()

    with (
        patch.object(mg_mod, "gguf", _MockGGUF()),
        patch.object(mg_mod, "WeightType", _MockWeightType),
        patch.object(
            mg_mod,
            "_quant_size",
            lambda q: {0: (1, 4), 1: (1, 2), 8: (32, 34), 14: (256, 210), 30: (1, 2)}[
                int(q)
            ],
        ),
    ):
        emitted = list(adapter.weights(tensors, name_map, torch.float16))

    emitted_dict = dict(emitted)
    # Verify qweight_type precedes qweight for every linear
    keys = [k for k, _ in emitted]
    for k in keys:
        if k.endswith(".qweight"):
            qt = k.removesuffix(".qweight") + ".qweight_type"
            assert keys.index(qt) < keys.index(k), f"{qt} did not precede {k}"

    # Verify packed embedding
    assert emitted_dict["model.embed_tokens.qweight_type"].item() == 8
    assert emitted_dict["model.embed_tokens.qweight"].dtype == torch.uint8

    # Verify final norm UNSHIFTED and FP32
    norm = emitted_dict["model.norm.weight"]
    assert norm.dtype == torch.float32
    assert torch.allclose(norm, torch.full((128,), 2.5, dtype=torch.float32))

    # Verify sandwich norms SHIFTED by -1.0 and cast to FP16
    assert emitted_dict["model.layers.0.input_layernorm.weight"].dtype == torch.float16
    assert torch.allclose(
        emitted_dict["model.layers.0.input_layernorm.weight"],
        torch.full((128,), 0.25, dtype=torch.float16),
    )
    assert torch.allclose(
        emitted_dict["model.layers.0.post_feedforward_layernorm.weight"],
        torch.full((128,), 1.0, dtype=torch.float16),
    )

    # Verify NEOX permutation bit-exact restoration!
    assert torch.equal(
        emitted_dict["model.layers.0.self_attn.q_proj.qweight"],
        torch.from_numpy(q_neox),
    )
    assert torch.equal(
        emitted_dict["model.layers.0.self_attn.k_proj.qweight"],
        torch.from_numpy(k_neox),
    )

    # Verify layer 1 down_proj was requantized to Q8_0 (type 8)
    assert emitted_dict["model.layers.1.mlp.down_proj.qweight_type"].item() == 8
    assert emitted_dict["model.layers.1.mlp.down_proj.qweight"].shape == (
        4,
        (19968 // 32) * 34,
    )
    assert emitted_dict["model.layers.1.mlp.down_proj.qweight"].dtype == torch.uint8
    print("PASS: test_gguf_adapter")


def test_vision_affine():
    from vllm.model_executor.layers.quantization.vision_affine import (
        VisionAffineLinear,
        _get_vision_dequant_scratch,
        dequant_int4_affine_g32,
        dequant_int8_sym_g32,
    )

    torch.manual_seed(0)
    N, K = 64, 128
    G = 32
    q_lo = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8)
    q_hi = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8)
    packed = q_lo | (q_hi << 4)
    scale = torch.randn(N, K // G, dtype=torch.float16) * 0.1
    wmin = torch.randn(N, K // G, dtype=torch.float16) * 0.1

    out_lo_hi = dequant_int4_affine_g32(packed, scale, wmin, nibble_order="lo_hi")
    expected_q = torch.stack([q_lo, q_hi], dim=-1).reshape(N, K).float()
    expected = (
        expected_q * scale.float().repeat_interleave(G, dim=1)
        + wmin.float().repeat_interleave(G, dim=1)
    ).half()
    assert torch.equal(out_lo_hi, expected)

    out_hi_lo = dequant_int4_affine_g32(packed, scale, wmin, nibble_order="hi_lo")
    expected_q2 = torch.stack([q_hi, q_lo], dim=-1).reshape(N, K).float()
    expected2 = (
        expected_q2 * scale.float().repeat_interleave(G, dim=1)
        + wmin.float().repeat_interleave(G, dim=1)
    ).half()
    assert torch.equal(out_hi_lo, expected2)

    w_i8 = torch.randint(-128, 128, (N, K), dtype=torch.int8)
    out_i8 = dequant_int8_sym_g32(w_i8, scale)
    expected_i8 = (w_i8.float() * scale.float().repeat_interleave(G, dim=1)).half()
    assert torch.equal(out_i8, expected_i8)

    # Scratch buffer reuse
    s1 = _get_vision_dequant_scratch(torch.device("cpu"), 2048, torch.float16)
    s2 = _get_vision_dequant_scratch(torch.device("cpu"), 1024, torch.float16)
    assert s1.data_ptr() == s2.data_ptr()

    # TP4 ColumnParallel (tp_dim=0) & RowParallel (tp_dim=1) equivalence test!
    x = torch.randn(5, K, dtype=torch.float16)
    bias = torch.randn(N, dtype=torch.float16)
    ref_w_bf16 = dequant_int4_affine_g32(
        packed, scale.bfloat16().half(), wmin.bfloat16().half(), nibble_order="lo_hi"
    )
    ref_int4 = torch.nn.functional.linear(x, ref_w_bf16, bias.bfloat16().half())

    col_outs = []
    for rank in range(4):
        layer = VisionAffineLinear(
            K,
            N,
            "int4_affine",
            bias=True,
            tp_dim=0,
            params_dtype=torch.float16,
            tp_rank=rank,
            tp_size=4,
        )
        layer.weight_packed.weight_loader(layer.weight_packed, packed)
        layer.weight_scale.weight_loader(layer.weight_scale, scale.bfloat16())
        layer.weight_min.weight_loader(layer.weight_min, wmin.bfloat16())
        layer.bias.weight_loader(layer.bias, bias.bfloat16())
        col_outs.append(layer(x))
    assert torch.allclose(torch.cat(col_outs, dim=-1), ref_int4, atol=1e-3, rtol=1e-3)

    # RowParallel (tp_dim=1) with int8_symmetric: simulate all-reduce by summing partials + bias once
    ref_int8 = torch.nn.functional.linear(x, out_i8, bias)
    partials = []
    for rank in range(4):
        layer = VisionAffineLinear(
            K,
            N,
            "int8_symmetric",
            bias=True,
            tp_dim=1,
            params_dtype=torch.float16,
            reduce_results=False,
            tp_rank=rank,
            tp_size=4,
        )
        layer.weight.weight_loader(layer.weight, w_i8)
        layer.weight_scale.weight_loader(layer.weight_scale, scale)
        layer.bias.weight_loader(layer.bias, bias)
        # Without reduce_results, layer adds bias on each rank; verify raw partial without bias
        x_chunk = x[:, rank * (K // 4) : (rank + 1) * (K // 4)]
        w_deq = layer._dequant_weight()
        partials.append(torch.nn.functional.linear(x_chunk, w_deq, None))
    summed = sum(partials) + bias
    assert torch.allclose(summed, ref_int8, atol=2e-2, rtol=1e-2)
    print("PASS: test_vision_affine")


def test_gguf_multimodal_and_muse_glimmer():
    from vllm.model_executor.layers.quantization.vision_affine import VisionAffineLinear
    from vllm.model_executor.model_loader.gguf_multimodal import GGUFMultiModalWeights
    from vllm.model_executor.models.muse_glimmer import (
        MuseGlimmerForCausalLM,
        MuseGlimmerVisionAdapter,
        MuseGlimmerVisionEncoder,
        _build_muse_glimmer_mapper,
        _inspect_quantized_vision_shard,
    )
    from vllm.transformers_utils.configs.muse_glimmer import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
        MuseGlimmerVisionConfig,
    )

    # Verify mapper rules on BOTH split_vision_qkv=False and split_vision_qkv=True
    m_split = _build_muse_glimmer_mapper(split_vision_qkv=True)
    # Vision Q/K/V stay split
    assert m_split._map_name_with_shard(
        "model.vision_tower.layers.0.attn.q_proj.weight_packed"
    ) == ("vision_encoder.transformer.0.attn.q_proj.weight_packed", None)
    assert m_split._map_name_with_shard(
        "model.vision_tower.layers.0.attn.v_proj.weight"
    ) == ("vision_encoder.transformer.0.attn.v_proj.weight", None)
    assert m_split._map_name_with_shard(
        "model.vision_tower.layers.0.attn.proj.weight_packed"
    ) == ("vision_encoder.transformer.0.attn.o_proj.weight_packed", None)
    assert m_split._map_name_with_shard(
        "model.vision_tower.layers.0.mlp.fc1.weight_packed"
    ) == ("vision_encoder.transformer.0.mlp.c_fc.weight_packed", None)
    assert m_split._map_name_with_shard(
        "model.vision_tower.layers.0.mlp.fc2.weight"
    ) == ("vision_encoder.transformer.0.mlp.c_proj.weight", None)
    assert m_split._map_name_with_shard(
        "model.vision_tower.patch_embedder.patch_embedding.weight"
    ) == ("vision_encoder.conv1_linear.weight", None)
    assert m_split._map_name_with_shard(
        "model.vision_tower.patch_embedder.position_embedding_table.weight"
    ) == ("vision_encoder.positional_embedding_vlm", None)
    assert m_split._map_name_with_shard("model.vision_adapter.fc1.weight") == (
        "vision_adapter.c_fc.weight",
        None,
    )
    assert m_split._map_name_with_shard("model.vision_projection.weight") == (
        "vision_projection.weight",
        None,
    )
    # Text attention Q/K/V STILL merge into qkv_proj, and output_gate_proj does NOT collide with mlp.gate_proj!
    assert m_split._map_name_with_shard(
        "model.layers.0.self_attn.q_proj.qweight"
    ) == ("model.layers.0.self_attn.qkv_proj.qweight", "q")
    assert m_split._map_name_with_shard(
        "model.layers.0.self_attn.output_gate_proj.qweight"
    ) == ("model.layers.0.self_attn.output_gate_proj.qweight", None)
    assert m_split._map_name_with_shard(
        "model.layers.0.mlp.gate_proj.qweight"
    ) == ("model.layers.0.mlp.gate_up_proj.qweight", 0)

    # Create a tiny synthetic INT4/INT8 quantized vision safetensors shard on disk
    H, I, HEADS = 64, 128, 4
    G = 32
    PATCH_DIM = 1 * 3 * 2 * 2
    OUT_H = H * 4  # merge_size=2 -> 256
    PROJ_H = 64
    TEXT_H = 64
    shard = {
        "model.vision_tower.patch_embedder.patch_embedding.weight": torch.randn(
            H, PATCH_DIM, dtype=torch.bfloat16
        ),
        "model.vision_tower.patch_embedder.position_embedding_table.weight": torch.randn(
            4 * 4, H, dtype=torch.bfloat16
        ),
        "model.vision_tower.ln_pre.weight": torch.ones(H, dtype=torch.bfloat16),
        "model.vision_tower.ln_pre.bias": torch.zeros(H, dtype=torch.bfloat16),
        "model.vision_tower.ln_post.weight": torch.ones(H, dtype=torch.bfloat16),
        "model.vision_tower.ln_post.bias": torch.zeros(H, dtype=torch.bfloat16),
        "model.vision_tower.layers.0.norm1.weight": torch.ones(H, dtype=torch.bfloat16),
        "model.vision_tower.layers.0.norm1.bias": torch.zeros(H, dtype=torch.bfloat16),
        "model.vision_tower.layers.0.norm2.weight": torch.ones(H, dtype=torch.bfloat16),
        "model.vision_tower.layers.0.norm2.bias": torch.zeros(H, dtype=torch.bfloat16),
        # INT4 q/k/o, INT8 v
        "model.vision_tower.layers.0.attn.q_proj.weight_packed": torch.randint(
            0, 256, (H, H // 2), dtype=torch.uint8
        ),
        "model.vision_tower.layers.0.attn.q_proj.weight_scale": torch.ones(
            H, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.q_proj.weight_min": torch.zeros(
            H, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.q_proj.bias": torch.zeros(
            H, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.k_proj.weight_packed": torch.randint(
            0, 256, (H, H // 2), dtype=torch.uint8
        ),
        "model.vision_tower.layers.0.attn.k_proj.weight_scale": torch.ones(
            H, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.k_proj.weight_min": torch.zeros(
            H, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.k_proj.bias": torch.zeros(
            H, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.v_proj.weight": torch.randint(
            -128, 128, (H, H), dtype=torch.int8
        ),
        "model.vision_tower.layers.0.attn.v_proj.weight_scale": torch.ones(
            H, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.v_proj.bias": torch.zeros(
            H, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.proj.weight_packed": torch.randint(
            0, 256, (H, H // 2), dtype=torch.uint8
        ),
        "model.vision_tower.layers.0.attn.proj.weight_scale": torch.ones(
            H, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.proj.weight_min": torch.zeros(
            H, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.attn.proj.bias": torch.zeros(
            H, dtype=torch.bfloat16
        ),
        # MLP: c_fc INT4, c_proj INT8
        "model.vision_tower.layers.0.mlp.fc1.weight_packed": torch.randint(
            0, 256, (I, H // 2), dtype=torch.uint8
        ),
        "model.vision_tower.layers.0.mlp.fc1.weight_scale": torch.ones(
            I, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.mlp.fc1.weight_min": torch.zeros(
            I, H // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.mlp.fc1.bias": torch.zeros(
            I, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.mlp.fc2.weight": torch.randint(
            -128, 128, (H, I), dtype=torch.int8
        ),
        "model.vision_tower.layers.0.mlp.fc2.weight_scale": torch.ones(
            H, I // G, dtype=torch.bfloat16
        ),
        "model.vision_tower.layers.0.mlp.fc2.bias": torch.zeros(
            H, dtype=torch.bfloat16
        ),
        # Adapter & projection
        "model.vision_adapter.fc1.weight": torch.randn(
            PROJ_H, OUT_H, dtype=torch.bfloat16
        ),
        "model.vision_adapter.fc2.weight": torch.randn(
            PROJ_H, PROJ_H, dtype=torch.bfloat16
        ),
        "model.vision_projection.weight": torch.randn(
            TEXT_H, PROJ_H, dtype=torch.bfloat16
        ),
        # Extra non-tower key (simulates raw HF shard 4 containing a text key)
        "model.language_model.norm.weight": torch.ones(TEXT_H, dtype=torch.float32),
    }

    with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
        shard_path = f.name
    try:
        save_file(shard, shard_path)
        mm_weights = GGUFMultiModalWeights(shard_path)
        assert mm_weights.has_quantized_weights() is True

        unq = mm_weights.unquantized_modules(MuseGlimmerForCausalLM.hf_to_vllm_mapper)
        assert "vision_encoder.transformer.0.attn.q_proj" in unq
        assert "vision_encoder.transformer.0.mlp.c_fc" in unq
        assert "vision_adapter.c_fc" in unq
        assert "vision_projection" in unq
        # Non-tower language key MUST NOT be in unquantized_modules!
        assert not any(m.startswith("model.") for m in unq)

        # Inspect header via _inspect_quantized_vision_shard
        fake_vllm_cfg = types.SimpleNamespace(
            load_config=types.SimpleNamespace(
                model_loader_extra_config={"multimodal_safetensors": shard_path}
            )
        )
        qinfo = _inspect_quantized_vision_shard(fake_vllm_cfg)
        assert qinfo is not None
        assert qinfo["vision_encoder.transformer.0.attn.q_proj"] == (
            "int4_affine",
            True,
            32,
        )
        assert qinfo["vision_encoder.transformer.0.attn.v_proj"] == (
            "int8_symmetric",
            True,
            32,
        )
        assert qinfo["vision_encoder.transformer.0.mlp.c_fc"] == (
            "int4_affine",
            True,
            32,
        )
        assert qinfo["vision_encoder.transformer.0.mlp.c_proj"] == (
            "int8_symmetric",
            True,
            32,
        )

        # Build dummy container with quantized vision encoder + adapter + projection and load via GGUFMultiModalWeights!
        cfg_15 = MuseGlimmerConfig(
            text_config=MuseGlimmerTextConfig(hidden_size=TEXT_H, num_hidden_layers=1),
            vision_config=MuseGlimmerVisionConfig(
                hidden_size=H,
                intermediate_size=I,
                num_hidden_layers=1,
                num_attention_heads=HEADS,
                patch_size=2,
                patch_temporal=1,
                merge_size=2,
                pos_emb_height=4,
                pos_emb_width=4,
                layer_types=["full_attention"],
                use_ij_pos_encoding=True,
                video_compression_ratio=4,
            ),
            out_hidden_size=OUT_H,
            projector_hidden_size=PROJ_H,
        )

        # Verify use_ij_pos_encoding layout differs from 1.0 swapped layout on non-square grid (4, 8)
        class _DummyTowerHost(torch.nn.Module):
            _tower_model_names = (
                "vision_encoder",
                "vision_adapter",
                "vision_projection",
            )
            hf_to_vllm_mapper = _build_muse_glimmer_mapper(split_vision_qkv=True)

            def __init__(self):
                super().__init__()
                self.vision_encoder = MuseGlimmerVisionEncoder(
                    cfg_15,
                    prefix="vision_encoder",
                    quantized_vision=True,
                    vision_quant_info=qinfo,
                )
                self.vision_adapter = MuseGlimmerVisionAdapter(
                    cfg_15,
                    prefix="vision_adapter",
                    vision_quant_info=qinfo,
                )
                self.vision_projection = torch.nn.Linear(PROJ_H, TEXT_H, bias=False)

        with torch.no_grad():
            from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

            old_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.float16)
            try:
                with (
                    set_current_vllm_config(
                        VllmConfig(device_config=DeviceConfig(device="cpu"))
                    ),
                    patch(
                        "vllm.model_executor.models.muse_glimmer.is_vit_use_data_parallel",
                        return_value=True,
                    ),
                    patch(
                        "vllm.model_executor.models.muse_glimmer.get_tensor_model_parallel_world_size",
                        return_value=1,
                    ),
                    patch(
                        "vllm.model_executor.models.muse_glimmer.MMEncoderAttention",
                        return_value=types.SimpleNamespace(attn_backend=None),
                    ),
                ):
                    host = _DummyTowerHost()
            finally:
                torch.set_default_dtype(old_dtype)

            assert isinstance(
                host.vision_encoder.transformer[0].attn.q_proj, VisionAffineLinear
            )
            assert isinstance(
                host.vision_encoder.transformer[0].attn.v_proj, VisionAffineLinear
            )
            assert (
                host.vision_encoder.transformer[0].attn.v_proj.quant_scheme
                == "int8_symmetric"
            )
            assert isinstance(
                host.vision_encoder.transformer[0].mlp.c_fc, VisionAffineLinear
            )
            assert isinstance(
                host.vision_encoder.transformer[0].mlp.c_proj, VisionAffineLinear
            )

            loaded = mm_weights.load(host, dtype=torch.float16)
            assert len(loaded) == len(shard) - 1  # minus skipped language norm
            # Verify BF16 scales were cast to FP16 while uint8/int8 stayed uint8/int8
            assert (
                host.vision_encoder.transformer[0].attn.q_proj.weight_packed.dtype
                == torch.uint8
            )
            assert (
                host.vision_encoder.transformer[0].attn.q_proj.weight_scale.dtype
                == torch.float16
            )
            assert (
                host.vision_encoder.transformer[0].attn.v_proj.weight.dtype
                == torch.int8
            )
            assert host.vision_encoder.conv1_linear.weight.dtype == torch.float16

            # Test use_ij_pos_encoding=True vs False on non-square grid (2, 4)
            idx_15, w_15 = host.vision_encoder._get_pos_emb_layout(2, 4)
            host.vision_encoder.config.use_ij_pos_encoding = False
            idx_10, w_10 = host.vision_encoder._get_pos_emb_layout(2, 4)
            assert not np.array_equal(idx_15, idx_10)

            # Test video_compression_ratio == 4 2x2 avg pool math:
            # 1 group of 4x4 patches -> 2x2 avg pool -> 2x2 -> merge_size=2 pixel shuffle -> 1 token of 4*H!
            host.vision_encoder.config.use_ij_pos_encoding = True
            grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
            # Patch transformer block to identity so we test exact avg_pool + pixel_shuffle
            host.vision_encoder.transformer = torch.nn.ModuleList([])
            host.vision_encoder.layer_types = []
            host.vision_encoder.ln_pre = torch.nn.Identity()
            host.vision_encoder.ln_post = torch.nn.Identity()
            host.vision_encoder.positional_embedding_vlm.zero_()
            host.vision_encoder.conv1_linear.weight.zero_()
            host.vision_encoder.conv1_linear.weight[:, 0] = 1.0
            # Mock _get_attention_metadata
            host.vision_encoder._get_attention_metadata = lambda *a, **k: (
                None,
                None,
                None,
            )
            vals = torch.zeros((16, PATCH_DIM), dtype=torch.float16)
            vals[:, 0] = torch.arange(16, dtype=torch.float16)
            with patch("vllm.utils.torch_utils.PIN_MEMORY", False):
                out_img = host.vision_encoder(vals, grid_thw, is_video=False)
                out_vid = host.vision_encoder(vals, grid_thw, is_video=True)
            assert out_img.shape == (4, OUT_H)  # 4x4 / 2^2 = 4 tokens
            assert out_vid.shape == (1, OUT_H)  # 4x4 / (4 * 2^2) = 1 token!
            # Top-left 2x2 block of 4x4 grid has values [0, 1, 4, 5] -> mean = 2.5!
            # Pixel shuffle packs 4 pooled cells [2.5, 4.5, 10.5, 12.5] into channel 0..3!
            assert torch.allclose(
                out_vid[0, :4].float(), torch.tensor([2.5, 4.5, 10.5, 12.5])
            )
    finally:
        os.unlink(shard_path)
    print("PASS: test_gguf_multimodal_and_muse_glimmer")


def test_dflash2_fixes():
    # 1. ModelOptNvFp4Config.get_min_capability()
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    with patch("vllm.platforms.sm70_marlin.is_sm70_marlin_enabled", return_value=True):
        assert ModelOptNvFp4Config.get_min_capability() == 70
    with patch("vllm.platforms.sm70_marlin.is_sm70_marlin_enabled", return_value=False):
        assert ModelOptNvFp4Config.get_min_capability() == 75

    # 2. get_draft_load_config()
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader.utils import get_draft_load_config

    lc = LoadConfig(
        load_format="gguf",
        model_loader_extra_config={
            "multimodal_safetensors": "/tmp/model-00004-of-00004.safetensors",
            "other_flag": 1,
        },
    )
    fake_vllm_cfg = types.SimpleNamespace(
        load_config=lc,
        speculative_config=types.SimpleNamespace(
            draft_load_config=None,
            draft_model_config=types.SimpleNamespace(
                model="/models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
            ),
        ),
    )
    draft_lc = get_draft_load_config(fake_vllm_cfg)
    assert draft_lc.load_format == "auto"
    assert "multimodal_safetensors" not in draft_lc.model_loader_extra_config
    assert draft_lc.model_loader_extra_config == {"other_flag": 1}

    # Also test stripping multimodal_safetensors even when load_format="auto"
    lc_auto = LoadConfig(
        load_format="auto",
        model_loader_extra_config={"multimodal_safetensors": "/tmp/vision.safetensors"},
    )
    fake_vllm_cfg.load_config = lc_auto
    draft_lc_auto = get_draft_load_config(fake_vllm_cfg)
    assert draft_lc_auto.load_format == "auto"
    assert "multimodal_safetensors" not in draft_lc_auto.model_loader_extra_config

    # 3. dflash_context_fc uses ColumnParallelLinear(gather_output=True) when TP>1 & 32-aligned
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear
    from vllm.model_executor.models.qwen3_dflash import dflash_context_fc

    fake_tp_group = types.SimpleNamespace(world_size=4, rank_in_group=2)
    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))),
        patch("vllm.distributed.parallel_state._TP", fake_tp_group),
    ):
        fc_tp4 = dflash_context_fc(
            input_size=256,
            output_size=6656,  # 6656 / 4 = 1664, 1664 % 32 == 0
            quant_config=None,
            prefix="model.fc",
            params_dtype=torch.float16,
        )
        assert isinstance(fc_tp4, ColumnParallelLinear)
        assert fc_tp4.gather_output is True
        assert fc_tp4.output_size_per_partition == 1664

        # Verify ModelOptNvFp4Config + ColumnParallelLinear weight/scale/scale_2 loading!
        nvfp4_cfg = ModelOptNvFp4Config(
            quant_method="W4A16_NVFP4",
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
        )
        with patch(
            "vllm.model_executor.layers.quantization.modelopt.init_nvfp4_linear_kernel",
            return_value=types.SimpleNamespace(
                supports_pre_processed_weights=True,
                process_weights_after_loading=lambda layer: None,
                input_quant_key=lambda: None,
            ),
        ):
            fc_nvfp4 = dflash_context_fc(
                input_size=256,
                output_size=256,  # 256 / 4 = 64, 64 % 32 == 0
                quant_config=nvfp4_cfg,
                prefix="model.fc",
                params_dtype=torch.float16,
            )
            assert isinstance(fc_nvfp4, ColumnParallelLinear)
            assert fc_nvfp4.gather_output is True
            assert tuple(fc_nvfp4.weight.shape) == (64, 128)
            assert tuple(fc_nvfp4.weight_scale.shape) == (64, 16)
            assert tuple(fc_nvfp4.weight_scale_2.shape) == (1,)
            # Load full checkpoint tensors on rank 2 and check slicing + scalar broadcast
            full_w = torch.arange(256 * 128, dtype=torch.int64).reshape(256, 128).to(torch.uint8)
            full_s = torch.ones((256, 16), dtype=torch.float8_e4m3fn)
            scalar_s2 = torch.tensor(0.125, dtype=torch.float32)
            fc_nvfp4.weight.weight_loader(fc_nvfp4.weight, full_w)
            fc_nvfp4.weight_scale.weight_loader(fc_nvfp4.weight_scale, full_s)
            fc_nvfp4.weight_scale_2.weight_loader(fc_nvfp4.weight_scale_2, scalar_s2)
            assert torch.equal(fc_nvfp4.weight.data, full_w[128:192])
            assert fc_nvfp4.weight_scale_2.item() == 0.125

        # Non-32-aligned per-rank output falls back to ReplicatedLinear
        fc_unaligned = dflash_context_fc(
            input_size=256,
            output_size=80,  # 80 / 4 = 20, 20 % 32 != 0
            quant_config=None,
            prefix="model.fc",
            params_dtype=torch.float16,
        )
        assert isinstance(fc_unaligned, ReplicatedLinear)

    # 4. DFlash2 FP16 overflow fix in _score_edges_reference (CPU path)
    from vllm.model_executor.models.qwen3_dflash2 import _score_edges_reference

    pred = torch.full((16, 32), 400.0, dtype=torch.float16)
    succ = torch.full((16, 32), 2.0, dtype=torch.float16)
    cand = torch.zeros((1, 2, 4), dtype=torch.long)
    unary = torch.zeros((1, 2, 4), dtype=torch.float16)
    hidden = torch.full((1, 2, 32), 400.0, dtype=torch.float16)
    anchor = torch.zeros((1,), dtype=torch.long)
    # 400 * 400 = 160000 > FP16 max (65504) -> would overflow without FP32 compute!
    scores = _score_edges_reference(pred, succ, cand, unary, hidden, anchor, 4)
    assert torch.isfinite(scores).all()
    assert torch.allclose(scores, torch.full_like(scores, 400.0 * 400.0 * 2.0 * 32.0))
    print("PASS: test_dflash2_fixes")


def test_muse_glimmer_bringup_regressions():
    # 1. 4D-padded GGUF tensors ((1, 1, rows, cols) and (1, 1, 1, dim)) squeeze cleanly
    from vllm.model_executor.model_loader.gguf_adapters.muse_glimmer import (
        MuseGlimmerAdapter,
        _pack_q8_0_torch,
        _squeeze_leading_ones,
    )

    arr2d = np.arange(8 * 34, dtype=np.uint8).reshape(1, 1, 8, 34)
    arr1d = np.ones((1, 1, 1, 64), dtype=np.float32) * 2.5
    assert _squeeze_leading_ones(arr2d, 2).shape == (8, 34)
    assert _squeeze_leading_ones(arr1d, 1).shape == (64,)

    # Vectorized Q8_0 packing produces valid 34-byte blocks (2B fp16 scale + 32B int8)
    w_src = torch.linspace(-1.0, 1.0, 4 * 64, dtype=torch.float32).reshape(4, 64)
    packed_q8 = _pack_q8_0_torch(w_src)
    assert packed_q8.dtype == torch.uint8
    assert tuple(packed_q8.shape) == (4, 2 * 34)

    FakeTensor = namedtuple("FakeTensor", ["name", "tensor_type", "shape", "data"])
    cfg = types.SimpleNamespace(
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        qk_scale_factor=3.87,
    )
    adapter = MuseGlimmerAdapter(cfg, tp_size=1)
    qtype_q8 = 8
    qtype_f32 = 0
    tensors = {
        "output_norm.weight": FakeTensor(
            "output_norm.weight", qtype_f32, np.array([64, 1, 1, 1]), arr1d
        ),
        "output.weight": FakeTensor(
            "output.weight", qtype_q8, np.array([32, 8, 1, 1]), arr2d
        ),
    }
    nm = adapter.build_name_map(tensors)
    emitted = dict(adapter.weights(tensors, nm, torch.float16))
    assert emitted["lm_head.qweight_type"].dtype == torch.uint8
    assert tuple(emitted["lm_head.qweight"].shape) == (8, 34)
    assert tuple(emitted["model.norm.weight"].shape) == (64,)
    assert emitted["model.norm.weight"].dtype == torch.float32

    # 2. VisionAffineLinear FP32 compute path handles >65504 activations without FP16 overflow
    from vllm.model_executor.layers.quantization.vision_affine import VisionAffineLinear

    lin = VisionAffineLinear(
        64, 16, "int8_symmetric", bias=True, group_size=32, params_dtype=torch.float16
    )
    lin.weight.data.fill_(100)
    lin.weight_scale.data.fill_(1.0)
    lin.bias.data.zero_()
    big_x = torch.full((2, 64), 40.0, dtype=torch.float16)  # 64 * 100 * 40 = 256,000 > 65504
    out_fp32 = lin(big_x, compute_dtype=torch.float32)
    assert out_fp32.dtype == torch.float32
    assert torch.isfinite(out_fp32).all()
    assert torch.allclose(out_fp32, torch.full_like(out_fp32, 256000.0))

    # 3. _flashinfer_topk returns None on SM70 (< SM80) to avoid radix_topk resource failure
    from vllm.model_executor.layers import logits_processor as lp

    lp._flashinfer_topk.cache_clear()
    fake_plat = types.SimpleNamespace(
        is_cuda=lambda: True,
        has_device_capability=lambda cc: cc <= 75,
    )
    with patch.object(lp, "current_platform", fake_plat):
        assert lp._flashinfer_topk() is None
    lp._flashinfer_topk.cache_clear()
    print("PASS: test_muse_glimmer_bringup_regressions")


if __name__ == "__main__":
    test_configs()
    test_gguf_config()
    test_gguf_adapter()
    test_vision_affine()
    test_gguf_multimodal_and_muse_glimmer()
    test_dflash2_fixes()
    test_muse_glimmer_bringup_regressions()
    print("ALL CPU UNIT TESTS PASSED!")
