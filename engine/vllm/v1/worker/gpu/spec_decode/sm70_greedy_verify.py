# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy speculative verification and greedy decode from TP-local argmax ids.

Equivalent to ``rejection_sample`` when every request is greedy (T == 0) with
no logprobs, logit bias, penalties, bad words, thinking budget, or grammar
masks: each output row holds the target argmax up to and including the first
draft mismatch (or bonus position), avoiding the full-vocabulary AllGather.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.platforms.volta import is_volta_gpu
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)


@triton.jit
def _greedy_verify_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    target_ptr,
    draft_ptr,
    cu_num_logits_ptr,
):
    req = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + req)
    end = tl.load(cu_num_logits_ptr + req + 1)
    accepted = True
    count = 0
    for i in range(end - start):
        target = tl.load(target_ptr + start + i)
        tl.store(sampled_ptr + req * sampled_stride + i, target)
        if i < end - start - 1:
            draft = tl.load(draft_ptr + start + i + 1)
            accepted &= target == draft
            count += accepted.to(tl.int32)
    tl.store(num_sampled_ptr + req, count + 1)


def greedy_verify(
    target_ids: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = cu_num_logits.shape[0] - 1
    sampled = target_ids.new_zeros(
        (num_reqs, num_speculative_steps + 1), dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    if num_reqs > 0:
        _greedy_verify_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            target_ids.to(torch.int64),
            draft_sampled.to(torch.int64),
            cu_num_logits,
            num_warps=1,
        )
    return sampled, num_sampled


def greedy_capability(device: torch.device, has_lora: bool) -> bool:
    return bool(device.type == "cuda" and is_volta_gpu(device) and not has_lora)


def maybe_sample_greedy(
    model: Any,
    sampler: Any,
    rejection_sampler: Any,
    capability_enabled: bool,
    sample_hidden_states: torch.Tensor,
    input_batch: InputBatch,
    grammar_output: GrammarOutput | None,
) -> SamplerOutput | None:
    if (
        not capability_enabled
        or grammar_output is not None
        or input_batch.has_structured_output_reqs
        or input_batch.num_reqs <= 0
        or not hasattr(model, "get_top_tokens")
    ):
        return None

    # 1. Greedy speculative verification (any batch size B >= 1).
    if (
        input_batch.num_draft_tokens > 0
        and rejection_sampler is not None
        and getattr(rejection_sampler, "synthetic_conditional_rates", None) is None
        and rejection_sampler.sampler.can_use_sm70_greedy_token_fastpath(input_batch)
    ):
        target_ids = model.get_top_tokens(sample_hidden_states).view(-1)
        sampled, raw_num_sampled = greedy_verify(
            target_ids,
            input_batch.input_ids[input_batch.logits_indices],
            input_batch.cu_num_logits,
            rejection_sampler.num_speculative_steps,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            raw_num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            rejection_sampler.sampler.req_states.prefill_len.gpu,
        )
        logger.info_once("SM70 greedy MTP verification from TP-local argmax.")
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    # 2. Greedy non-spec decode (any batch size B >= 1, no active prefills).
    if (
        input_batch.num_draft_tokens == 0
        and sampler is not None
        and not np.any(input_batch.is_prefilling_np)
        and sampler.can_use_sm70_greedy_token_fastpath(input_batch)
    ):
        sampled = model.get_top_tokens(sample_hidden_states)
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_empty(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
            single_token=True,
        )
        logger.info_once("SM70 MRv2 greedy TP-local argmax decode enabled.")
        return SamplerOutput(
            sampled_token_ids=sampled.view(-1, 1),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    return None
