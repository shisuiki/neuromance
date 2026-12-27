"""NEUROMANCE API-server hook for Disaggregated Prefill (`P`) -> Decode (`PP2-D`).

Zero edits to 1Cat-vLLM site-packages. Installed automatically in the API server process
when `neuromance_kv.register()` runs (and completely inert unless a request carries
`kv_transfer_params={"do_remote_prefill": True, "pd_id": "..."}`).

What this solves cleanly on `PP2-D` (`1cat_161`, `DECODE_ONLY_NO_VIT=1`):
  1. **Zero re-tokenization & Zero Vision on D**: reads exact `prompt_token_ids` (`L` tokens,
     including any `<|image_pad|>` placeholders already computed on `P`!) and `first_token_id`
     (`T_L`) from `/dev/shm/honeycomb_pd/<pd_id>/tokens.json` and passes
     `{"prompt_token_ids": prompt_token_ids + [first_token_id]}` (`L + 1` tokens) directly to
     the engine. `HoneycombPDConnector` matches `L` tokens, so `PP2-D` schedules ONLY 1 decode
     token (`T_L`) directly in FULL decode CUDA graphs + `DFly2-KV`!
  2. **100% Native `qwen3` Reasoning & `qwen3_coder` Tool-Call Continuity**: prepends
     `first_token_id` (`T_L`) onto the engine's `RequestOutput` stream BEFORE OpenAI chat /
     completion streaming (`DELTA`) or non-streaming (`FINAL_ONLY`) parsers see token 0, while
     restoring `prompt_token_ids = prompt_token_ids[:L]` so `usage.prompt_tokens == L` and
     `usage.completion_tokens == 1 + d_tokens`.
  3. **Zero-Race `/dev/shm` Slot Cleanup**: deletes `/dev/shm/honeycomb_pd/<pd_id>/` as soon as
     the first decode output arrives from `PP2-D` (guaranteeing all 8 PP2xTP4 workers have
     completed `start_load_kv`), or in `finally:` on abort.
"""

from __future__ import annotations

import copy
import logging
import os
from collections.abc import AsyncGenerator
from typing import Any

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)

_INSTALLED = False


def _extract_pd_id(request: Any) -> str | None:
    kvp = getattr(request, "kv_transfer_params", None)
    if isinstance(kvp, dict) and kvp.get("do_remote_prefill"):
        pd_id = str(kvp.get("pd_id") or "").strip()
        if pd_id:
            return pd_id
    return None


def _decode_tokens_clean(
    tokenizer: Any,
    token_ids: list[int],
    *,
    skip_special_tokens: bool = True,
    spaces_between_special_tokens: bool = True,
) -> str:
    try:
        return tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
        )
    except TypeError:
        return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


def _wrap_pd_generator(
    gen: AsyncGenerator[Any, None],
    *,
    pd_id: str,
    orig_prompt_ids: list[int],
    first_token_id: int,
    tokenizer: Any,
    is_stream: bool,
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
    cleanup_shm: bool = True,
) -> AsyncGenerator[Any, None]:
    from vllm.outputs import CompletionOutput, RequestOutput
    from .pd_shm_connector import cleanup_pd_slot

    async def _wrapped() -> AsyncGenerator[Any, None]:
        cleaned = False
        first_emitted = False
        first_text = _decode_tokens_clean(
            tokenizer,
            [int(first_token_id)],
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
        )
        # Rare split multi-byte UTF-8 across token 0 | token 1 boundary.
        split_utf8_pending = first_text.endswith("\ufffd")

        def _do_cleanup() -> None:
            nonlocal cleaned
            if cleanup_shm and not cleaned:
                cleaned = True
                cleanup_pd_slot(pd_id)

        try:
            async for res in gen:
                # As soon as PP2-D yields its first step, all 8 workers finished start_load_kv!
                _do_cleanup()

                if not getattr(res, "outputs", None):
                    yield res
                    continue

                if is_stream:
                    # Emit synthetic token-0 delta right before D's first delta chunk so
                    # reasoning_parser / tool_call_parser see the exact full stream from token 0!
                    # PP2-D's own IncrementalDetokenizer already primed its DecodeStream with
                    # `orig_prompt_ids + [first_token_id]` and adjusted skip_special_tokens, so
                    # subsequent `out0.text` chunks are ALREADY exact (incl. </think>, <tool_call>,
                    # </tool_call>, and stop-string stripping) — pass them through untouched!
                    if not first_emitted:
                        first_emitted = True
                        emit_text = "" if split_utf8_pending else first_text
                        first_co = CompletionOutput(
                            index=0,
                            text=emit_text,
                            token_ids=[int(first_token_id)],
                            cumulative_logprob=None,
                            logprobs=None,
                            finish_reason=None,
                        )
                        first_ro = RequestOutput(
                            request_id=res.request_id,
                            prompt=res.prompt,
                            prompt_token_ids=orig_prompt_ids,
                            prompt_logprobs=res.prompt_logprobs,
                            outputs=[first_co],
                            finished=False,
                            metrics=res.metrics,
                            kv_transfer_params=None,
                        )
                        yield first_ro

                    out0 = res.outputs[0]
                    if split_utf8_pending and out0.token_ids:
                        split_utf8_pending = False
                        stitched = _decode_tokens_clean(
                            tokenizer,
                            [int(first_token_id), *[int(t) for t in out0.token_ids]],
                            skip_special_tokens=skip_special_tokens,
                            spaces_between_special_tokens=spaces_between_special_tokens,
                        )
                        out0 = copy.copy(out0)
                        out0.text = stitched
                    res = copy.copy(res)
                    res.prompt_token_ids = orig_prompt_ids
                    res.outputs = [out0, *res.outputs[1:]]
                    yield res
                else:
                    # FINAL_ONLY: prepend first_token_id and preserve PP2-D's exact detokenized
                    # `out0.text` (which already preserves </think>/<tool_call> and strips EOS).
                    out0 = copy.copy(res.outputs[0])
                    d_ids = [int(t) for t in out0.token_ids]
                    merged_ids = [int(first_token_id), *d_ids]
                    out0.token_ids = merged_ids
                    if split_utf8_pending and d_ids:
                        # Stitch only the leading UTF-8 boundary, preserving trailing stop stripping.
                        d_first_only = _decode_tokens_clean(
                            tokenizer,
                            [d_ids[0]],
                            skip_special_tokens=skip_special_tokens,
                            spaces_between_special_tokens=spaces_between_special_tokens,
                        )
                        pair_txt = _decode_tokens_clean(
                            tokenizer,
                            [int(first_token_id), d_ids[0]],
                            skip_special_tokens=skip_special_tokens,
                            spaces_between_special_tokens=spaces_between_special_tokens,
                        )
                        if d_first_only and out0.text.startswith(d_first_only):
                            out0.text = pair_txt + out0.text[len(d_first_only) :]
                        else:
                            out0.text = first_text + out0.text
                    else:
                        out0.text = first_text + out0.text
                    res = copy.copy(res)
                    res.prompt_token_ids = orig_prompt_ids
                    res.outputs = [out0, *res.outputs[1:]]
                    yield res
        finally:
            _do_cleanup()

    return _wrapped()


def _instantiate_and_adjust(
    cls: Any, request: Any, ctor_attempts: list[tuple[tuple[Any, ...], dict[str, Any]]]
) -> None:
    parser = None
    for args, kwargs in ctor_attempts:
        try:
            parser = cls(*args, **kwargs)
            break
        except TypeError:
            continue
    adj = getattr(parser, "adjust_request", None) if parser is not None else None
    if callable(adj):
        adj(request=request)


def _apply_parser_request_adjustments(serving_chat: Any, request: Any) -> None:
    """Apply reasoning_parser & tool_parser request adjustments skipped by render_chat bypass."""
    renderer = getattr(serving_chat, "renderer", None)
    tokenizer = getattr(renderer, "tokenizer", None) if renderer is not None else None
    if tokenizer is None:
        return
    render_svc = getattr(serving_chat, "openai_serving_render", None)

    chat_kwargs: dict[str, Any] = {}
    try:
        eff_fn = getattr(serving_chat, "_effective_chat_template_kwargs", None)
        if callable(eff_fn):
            chat_kwargs = dict(eff_fn(request) or {})
        elif getattr(request, "chat_template_kwargs", None):
            chat_kwargs = dict(request.chat_template_kwargs)
    except Exception:
        chat_kwargs = dict(getattr(request, "chat_template_kwargs", None) or {})
    if getattr(request, "reasoning_effort", None) and "reasoning_effort" not in chat_kwargs:
        chat_kwargs["reasoning_effort"] = request.reasoning_effort

    rp_cls = getattr(serving_chat, "reasoning_parser_cls", None) or (
        getattr(render_svc, "reasoning_parser", None) if render_svc is not None else None
    )
    if rp_cls is not None:
        _instantiate_and_adjust(
            rp_cls,
            request,
            [
                ((tokenizer,), {"model_config": getattr(serving_chat, "model_config", None), "chat_template_kwargs": chat_kwargs}),
                ((tokenizer,), {"chat_template_kwargs": chat_kwargs}),
                ((tokenizer,), {}),
            ],
        )

    tp_cls = getattr(serving_chat, "tool_parser", None) or (
        getattr(render_svc, "tool_parser", None) if render_svc is not None else None
    )
    if tp_cls is not None and getattr(request, "tool_choice", "none") != "none":
        _instantiate_and_adjust(
            tp_cls,
            request,
            [((tokenizer, getattr(request, "tools", None)), {}), ((tokenizer,), {})],
        )


def _env_flag_enabled(primary: str, fallback: str, default: str = "1") -> bool:
    raw = os.environ.get(primary)
    if raw is None or not raw.strip():
        raw = os.environ.get(fallback, default)
    return (raw or default).strip().lower() not in ("0", "false", "no", "off")


def _make_pd_engine_proxy(
    orig_ec: Any, request: Any, tokenizer: Any, cleanup_shm: bool
) -> Any:
    class _PDGenProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(orig_ec, name)

        def generate(self_p: Any, prompt: Any, sampling_params: Any, *args: Any, **kwargs: Any):
            gen = orig_ec.generate(prompt, sampling_params, *args, **kwargs)
            handoff = getattr(request, "_honeycomb_pd_handoff", None)
            if handoff is None:
                return gen
            h_pd_id, orig_ptids, ftok = handoff
            return _wrap_pd_generator(
                gen,
                pd_id=h_pd_id,
                orig_prompt_ids=orig_ptids,
                first_token_id=ftok,
                tokenizer=tokenizer,
                is_stream=bool(getattr(request, "stream", False)),
                skip_special_tokens=bool(
                    getattr(sampling_params, "skip_special_tokens", True)
                ),
                spaces_between_special_tokens=bool(
                    getattr(sampling_params, "spaces_between_special_tokens", True)
                ),
                cleanup_shm=cleanup_shm,
            )

    return _PDGenProxy()


def _patch_serving_class(
    cls: Any,
    *,
    render_attr: str,
    create_attr: str,
    is_chat: bool,
    cleanup_shm: bool,
) -> None:
    if getattr(cls, "_honeycomb_pd_patched", False):
        return
    from .pd_shm_connector import read_pd_tokens

    orig_render = getattr(cls, render_attr)
    orig_create = getattr(cls, create_attr)

    async def _pd_render(self: Any, request: Any):
        pd_id = _extract_pd_id(request)
        if not pd_id:
            return await orig_render(self, request)
        err = await self._check_model(request)
        if err is not None:
            return err
        if self.engine_client.errored:
            raise self.engine_client.dead_error
        tok_info = read_pd_tokens(pd_id)
        if tok_info is None or tok_info.get("first_token_id") is None:
            if is_chat:
                logger.warning(
                    "pd_api_hook: missing tokens.json for pd_id=%s; falling back to local render",
                    pd_id,
                )
            return await orig_render(self, request)
        ptids = [int(t) for t in tok_info["prompt_token_ids"]]
        ftok = int(tok_info["first_token_id"])
        if is_chat:
            # Mirror OpenAIServingRender.preprocess_chat parser request adjustments
            # (e.g. qwen3_reasoning_parser keeps </think>/<tool_call> intact!).
            _apply_parser_request_adjustments(self, request)
        setattr(request, "_honeycomb_pd_handoff", (pd_id, ptids, ftok))
        prompts = [{"prompt_token_ids": ptids + [ftok]}]
        return ([], prompts) if is_chat else prompts

    async def _pd_create(self: Any, request: Any, raw_request: Any = None):
        if not _extract_pd_id(request):
            return await orig_create(self, request, raw_request)
        # Bind shallow view of `self` with proxied engine_client (task-local, 100% async-safe!).
        view = copy.copy(self)
        view.engine_client = _make_pd_engine_proxy(
            self.engine_client, request, self.renderer.tokenizer, cleanup_shm
        )
        return await orig_create(view, request, raw_request)

    setattr(cls, render_attr, _pd_render)
    setattr(cls, create_attr, _pd_create)
    cls._honeycomb_pd_patched = True


def install_pd_decode_api_hook() -> bool:
    """Install API-server PD hooks on OpenAIServingChat & OpenAIServingCompletion (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if not _env_flag_enabled("NEUROMANCE_PD_API_HOOK", "HONEYCOMB_PD_API_HOOK"):
        return False

    try:
        from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    except Exception:
        return False

    cleanup_shm = _env_flag_enabled("NEUROMANCE_PD_CLEANUP_SHM", "HONEYCOMB_PD_CLEANUP_SHM")
    _patch_serving_class(
        OpenAIServingChat,
        render_attr="render_chat_request",
        create_attr="_create_chat_completion",
        is_chat=True,
        cleanup_shm=cleanup_shm,
    )

    try:
        from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

        comp_create = (
            "_create_completion"
            if hasattr(OpenAIServingCompletion, "_create_completion")
            else "create_completion"
        )
        _patch_serving_class(
            OpenAIServingCompletion,
            render_attr="render_completion_request",
            create_attr=comp_create,
            is_chat=False,
            cleanup_shm=cleanup_shm,
        )
    except Exception:
        pass

    _INSTALLED = True
    logger.info("neuromance_kv.pd_api_hook: installed OpenAI Chat & Completion PD handoff hooks")
    return True
