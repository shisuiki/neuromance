"""CPU unit tests for neuromance_kv.pd_api_hook (request parser adjustments & stream/final stitch)."""

from __future__ import annotations

import asyncio
import importlib.machinery
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages" / "neuromance-kv"))


@pytest.fixture
def pd_api_env(monkeypatch: pytest.MonkeyPatch):
    """Provide isolated vllm.outputs + pd_shm_connector stubs without polluting global sys.modules."""
    vllm_mod = sys.modules.get("vllm")
    if vllm_mod is None:
        vllm_mod = types.ModuleType("vllm")
        vllm_mod.__spec__ = importlib.machinery.ModuleSpec("vllm", None)
        vllm_mod.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", vllm_mod)

    @dataclass
    class _CompletionOutput:
        index: int
        text: str
        token_ids: list[int]
        cumulative_logprob: float | None = None
        logprobs: Any = None
        finish_reason: str | None = None

    @dataclass
    class _RequestOutput:
        request_id: str
        prompt: str | None
        prompt_token_ids: list[int]
        prompt_logprobs: Any
        outputs: list[_CompletionOutput]
        finished: bool
        metrics: Any = None
        kv_transfer_params: Any = None

    out_mod = types.ModuleType("vllm.outputs")
    out_mod.CompletionOutput = _CompletionOutput
    out_mod.RequestOutput = _RequestOutput
    monkeypatch.setitem(sys.modules, "vllm.outputs", out_mod)

    # Stub kv_connector.v1 so pd_api_hook's cleanup_pd_slot import succeeds even without full vllm.
    for mod_name in (
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = []
            monkeypatch.setitem(sys.modules, mod_name, m)
    v1_mod = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1"]
    if not hasattr(v1_mod, "KVConnectorBase_V1"):
        monkeypatch.setattr(v1_mod, "KVConnectorBase_V1", type("_KVConnectorBase_V1", (), {}), raising=False)
        monkeypatch.setattr(v1_mod, "KVConnectorRole", type("_KVConnectorRole", (), {}), raising=False)
        monkeypatch.setattr(v1_mod, "SupportsHMA", type("_SupportsHMA", (), {}), raising=False)
    base_mod = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.base"]
    if not hasattr(base_mod, "KVConnectorMetadata"):
        monkeypatch.setattr(base_mod, "KVConnectorMetadata", type("_KVConnectorMetadata", (), {}), raising=False)

    import neuromance_kv.pd_api_hook as hook_mod

    return hook_mod, _CompletionOutput, _RequestOutput


class _StubTokenizer:
    _VOCAB = {
        10: "The",
        11: " weather",
        12: "\n",
        248069: "</think>",
        248058: "<tool_call>",
        248059: "</tool_call>",
        20: "<function=get_weather><parameter=city>Tokyo</parameter></function>",
    }
    _SPECIAL = {248069, 248058, 248059}

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        parts = []
        for tid in ids:
            if skip_special_tokens and tid in self._SPECIAL:
                continue
            parts.append(self._VOCAB.get(tid, ""))
        return "".join(parts)


class _FakeQwen3ReasoningParser:
    def __init__(self, tokenizer: Any, model_config: Any = None, chat_template_kwargs: Any = None):
        self.tokenizer = tokenizer
        self.chat_template_kwargs = chat_template_kwargs

    def adjust_request(self, request: Any) -> Any:
        request.skip_special_tokens = False
        request.spaces_between_special_tokens = False
        return request


class _FakeToolParser:
    def __init__(self, tokenizer: Any, tools: Any = None):
        self.tools = tools

    def adjust_request(self, request: Any) -> Any:
        request._tool_adjusted = True
        return request


def test_apply_parser_request_adjustments_sets_skip_special_false(pd_api_env):
    hook_mod, _, _ = pd_api_env
    req = types.SimpleNamespace(
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
        tool_choice="auto",
        tools=[{"type": "function"}],
        chat_template_kwargs={"enable_thinking": True},
        reasoning_effort="high",
    )
    serving = types.SimpleNamespace(
        renderer=types.SimpleNamespace(tokenizer=_StubTokenizer()),
        model_config=None,
        reasoning_parser_cls=_FakeQwen3ReasoningParser,
        tool_parser=_FakeToolParser,
    )
    hook_mod._apply_parser_request_adjustments(serving, req)
    assert req.skip_special_tokens is False
    assert req.spaces_between_special_tokens is False
    assert getattr(req, "_tool_adjusted", False) is True


def test_wrap_pd_generator_final_only_preserves_special_tokens_and_cleans_shm(
    pd_api_env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    hook_mod, CompletionOutput, RequestOutput = pd_api_env
    pd_id = "pd_hook_final_test"
    sdir = tmp_path / pd_id
    sdir.mkdir(parents=True)
    (sdir / "tokens.json").write_text("{}", encoding="utf-8")

    tok = _StubTokenizer()
    orig_prompt = [1, 2, 3, 4]

    async def _gen():
        yield RequestOutput(
            request_id="r1",
            prompt=None,
            prompt_token_ids=orig_prompt + [10],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=" weather</think><tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>",
                    token_ids=[11, 248069, 248058, 20, 248059],
                    finish_reason="stop",
                )
            ],
            finished=True,
        )

    monkeypatch.setenv("HONEYCOMB_PD_SHM_DIR", str(tmp_path))
    wrapped = hook_mod._wrap_pd_generator(
        _gen(),
        pd_id=pd_id,
        orig_prompt_ids=orig_prompt,
        first_token_id=10,
        tokenizer=tok,
        is_stream=False,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        cleanup_shm=True,
    )

    async def _collect():
        return [item async for item in wrapped]

    items = asyncio.run(_collect())
    assert len(items) == 1
    out0 = items[0].outputs[0]
    assert items[0].prompt_token_ids == orig_prompt
    assert out0.token_ids == [10, 11, 248069, 248058, 20, 248059]
    assert out0.text.startswith("The weather</think><tool_call>")
    assert out0.text.endswith("</tool_call>")
    assert not sdir.exists()


def test_wrap_pd_generator_stream_prepends_first_token_and_passes_special_deltas(
    pd_api_env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    hook_mod, CompletionOutput, RequestOutput = pd_api_env
    pd_id = "pd_hook_stream_test"
    sdir = tmp_path / pd_id
    sdir.mkdir(parents=True)

    tok = _StubTokenizer()
    orig_prompt = [1, 2, 3]

    async def _gen():
        chunks = [
            ([11], " weather", False, None),
            ([248069], "</think>", False, None),
            (
                [248058, 20, 248059],
                "<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>",
                True,
                "stop",
            ),
        ]
        for tids, txt, fin, fr in chunks:
            yield RequestOutput(
                request_id="r2",
                prompt=None,
                prompt_token_ids=orig_prompt + [10],
                prompt_logprobs=None,
                outputs=[CompletionOutput(index=0, text=txt, token_ids=tids, finish_reason=fr)],
                finished=fin,
            )

    monkeypatch.setenv("HONEYCOMB_PD_SHM_DIR", str(tmp_path))
    wrapped = hook_mod._wrap_pd_generator(
        _gen(),
        pd_id=pd_id,
        orig_prompt_ids=orig_prompt,
        first_token_id=10,
        tokenizer=tok,
        is_stream=True,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        cleanup_shm=True,
    )

    async def _collect():
        return [item async for item in wrapped]

    items = asyncio.run(_collect())
    assert len(items) == 4
    assert items[0].outputs[0].text == "The"
    assert items[0].outputs[0].token_ids == [10]
    full_text = "".join(it.outputs[0].text for it in items)
    assert full_text == (
        "The weather</think><tool_call>"
        "<function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>"
    )
    assert all(it.prompt_token_ids == orig_prompt for it in items)
    assert not sdir.exists()
