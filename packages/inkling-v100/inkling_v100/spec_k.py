# SPDX-License-Identifier: Apache-2.0
"""Adaptive speculative verify-width K(C) controller for Inkling-2-Mini (DFly2-KV) on 1Cat-vLLM v1.5.5b.

Configured via `INKLING_SPEC_K="K1@n1,K2@n2,..."` (same syntax as `q27fuse.spec_k`), e.g.:
  - Static sweep:  `INKLING_SPEC_K="3@1"` (always verify K=3 draft tokens)
  - Adaptive K(C): `INKLING_SPEC_K="7@1,5@2,3@4"` (shrink K as concurrency rises)

Zero edits to 1Cat-vLLM site-packages:
  1. AsyncScheduler._update_after_schedule: sets `_spec_token_placeholders = (-1,) * k`
     for the step's active request count `num_reqs`.
  2. Target CudaGraphManager._init_candidates: adds FULL uniform-decode graphs for
     `q = k + 1` tokens/req over every active `(k, lo, hi)` range.
  3. Inkling2DFly2Speculator: runs only `k_eff` Stage C head slots inside per-(B_pad, k)
     FULL draft graphs (skipping drafting completely when `k == 0`) and reports `k` via
     `next_num_draft_tokens()`.
"""

from __future__ import annotations

import logging
import os

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.inkling_v100.spec_k")
except Exception:
    log = logging.getLogger("inkling_v100.spec_k")


def spec_k_config() -> list[tuple[int, int]] | None:
    """Return sorted `[(min_reqs, k)]` from `INKLING_SPEC_K`, or None if unset."""
    raw = os.environ.get("INKLING_SPEC_K", "").strip()
    if not raw or raw == "0":
        return None
    ent: list[tuple[int, int]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        k_s, n_s = part.split("@")
        ent.append((int(n_s), int(k_s)))
    ent.sort()
    assert ent and all(n >= 1 and k >= -1 for n, k in ent), (
        f"INKLING_SPEC_K={raw!r}: expected 'K@n,...' with K >= 0, n >= 1"
    )
    return ent


def k_for(num_reqs: int, max_k: int, cfg: list[tuple[int, int]] | None) -> int:
    if cfg is None:
        return max_k
    k = -1
    for n, kk in cfg:
        if num_reqs >= n:
            k = kk
    return max_k if k == -1 else min(k, max_k)


def k_ranges(
    cfg: list[tuple[int, int]], max_k: int, max_reqs: int
) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    lo0 = cfg[0][0]
    if lo0 > 1:
        out.append((max_k, 1, min(lo0 - 1, max_reqs)))
    for i, (n, k) in enumerate(cfg):
        hi = cfg[i + 1][0] - 1 if i + 1 < len(cfg) else max_reqs
        if n <= min(hi, max_reqs):
            out.append((max_k if k == -1 else min(k, max_k), n, min(hi, max_reqs)))
    return out


_CAPTURE_BASE = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20})


def capture_counts(lo: int, hi: int) -> list[int]:
    """Capture dense low-concurrency and 8-step buckets covering [lo, hi] (fine buckets VRAM-guarded in dfly2.py)."""
    return sorted({b for b in range(lo, hi + 1) if b in _CAPTURE_BASE or b % 8 == 0} | {lo, hi})


def apply_spec_k() -> None:
    cfg = spec_k_config()
    if cfg is None:
        return
    _patch_scheduler(cfg)
    _patch_target_graphs(cfg)
    log.info(
        "inkling_v100: adaptive spec K(C) enabled: %s",
        ", ".join(f"{'K' if k == -1 else k}@{n}" for n, k in cfg),
    )


def _patch_scheduler(cfg: list[tuple[int, int]]) -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    if getattr(AsyncScheduler, "_inkling_spec_k", False):
        return
    orig = AsyncScheduler._update_after_schedule

    def _update_after_schedule(self, scheduler_output):
        max_k = self.num_spec_tokens
        if max_k >= 1:
            n_reqs = (
                len(self.running)
                if getattr(self, "_split_mtp_phase_pure", False) and hasattr(self, "running")
                else len(scheduler_output.num_scheduled_tokens)
            )
            k = k_for(n_reqs, max_k, cfg)
            if hasattr(scheduler_output, "num_spec_tokens_to_schedule"):
                scheduler_output.num_spec_tokens_to_schedule = k
            elif hasattr(self, "_spec_token_placeholders"):
                if len(self._spec_token_placeholders) != k:
                    self._spec_token_placeholders = (-1,) * k
        orig(self, scheduler_output)

    AsyncScheduler._update_after_schedule = _update_after_schedule
    AsyncScheduler._inkling_spec_k = True  # type: ignore[attr-defined]


def _patch_target_graphs(cfg: list[tuple[int, int]]) -> None:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import cudagraph_utils as CU

    if getattr(CU.CudaGraphManager, "_inkling_spec_k", False):
        return
    orig = CU.CudaGraphManager._init_candidates

    def _add_uniform(self, mode, q: int, reqs: list[int]) -> int:
        descs = self._capture_descs.setdefault(mode, [])
        max_num_tokens = int(
            getattr(
                self,
                "max_num_tokens",
                self.vllm_config.scheduler_config.max_num_batched_tokens,
            )
        )
        have = {
            d.num_tokens
            for d in descs
            if d.uniform_token_count == q and getattr(d, "attention_context_bucket", None) is None
        }
        new = [
            CU.BatchExecutionDescriptor(
                cg_mode=mode, num_tokens=q * b, num_reqs=b, uniform_token_count=q
            )
            for b in reqs
            if q * b not in have and q * b <= max_num_tokens
        ]
        if not new:
            return 0
        top = max(d.num_tokens for d in new)
        if len(self._candidates) <= top:
            self._candidates.extend([] for _ in range(top + 1 - len(self._candidates)))
        sizes = sorted(have | {d.num_tokens for d in new})
        for d in new:
            lo = max([t for t in sizes if t < d.num_tokens], default=0)
            for i in range(lo + 1, d.num_tokens + 1):
                self._candidates[i] = [d] + [
                    c
                    for c in self._candidates[i]
                    if not (c.uniform_token_count == q and c.num_tokens > d.num_tokens)
                ]
        descs.extend(new)
        descs.sort(key=lambda d: d.num_tokens, reverse=True)
        return len(new)

    def _init_candidates(self):
        # Only patch the target model's ModelCudaGraphManager (not DFlashCudaGraphManager).
        sc = self.vllm_config.speculative_config
        is_target_dfly2 = (
            isinstance(self, CU.ModelCudaGraphManager)
            and sc is not None
            and sc.method in ("dflash", "draft_model")
        )
        max_k = sc.num_speculative_tokens if is_target_dfly2 else 0
        rng = k_ranges(cfg, max_k, self.max_num_reqs) if is_target_dfly2 else []
        if hasattr(self, "decode_max_reqs"):
            if is_target_dfly2 and rng:
                new_dmr: dict[int, int] = {}
                allowed_by_q: dict[int, set[int]] = {}
                for k, lo, hi in rng:
                    q = k + 1
                    hi_c = min(hi, self.max_num_reqs)
                    if 1 <= q <= self.decode_query_len and lo <= hi_c:
                        if hi_c > new_dmr.get(q, 0):
                            new_dmr[q] = hi_c
                        # Keep low-B transition sizes (down to B=1 when lo<=4) so draining
                        # batches carrying prior-step drafts never miss FULL CUDA graphs.
                        lo_c = 1 if lo <= 4 else lo
                        allowed_by_q.setdefault(q, set()).update(capture_counts(lo_c, hi_c))
                if new_dmr:
                    # Always keep compact q=1 FULL decode graphs (draft-free / first step).
                    q1_max = min(self.max_num_reqs, 16)
                    if 1 not in new_dmr:
                        new_dmr[1] = q1_max
                        allowed_by_q[1] = {
                            b for b in (1, 2, 4, 8, 16) if b <= q1_max
                        } | {q1_max}
                    self.decode_max_reqs = new_dmr
                    self.decode_query_len = max(new_dmr)
                orig(self)
                decode_mode = self.cudagraph_mode.decode_mode() if self.cudagraph_mode else None
                if (
                    decode_mode is not None
                    and decode_mode in self._capture_descs
                    and allowed_by_q
                ):
                    orig_descs = self._capture_descs[decode_mode]
                    kept_descs = []
                    kept_decode_descs = []
                    for desc in orig_descs:
                        q = desc.uniform_token_count
                        if q is None:
                            kept_descs.append(desc)
                            continue
                        counts_q = allowed_by_q.get(q)
                        if (
                            counts_q is not None
                            and desc.num_reqs is not None
                            and desc.num_reqs in counts_q
                        ):
                            kept_descs.append(desc)
                            kept_decode_descs.append(desc)
                    if len(kept_descs) != len(orig_descs):
                        self._capture_descs[decode_mode] = kept_descs
                        if hasattr(self, "_decode_descs"):
                            self._decode_descs.clear()
                            decode_groups: dict[tuple[int, int, int], list] = {}
                            for desc in kept_decode_descs:
                                key = (
                                    desc.uniform_token_count,
                                    desc.num_active_loras,
                                    desc.num_ubatches,
                                )
                                decode_groups.setdefault(key, []).append(desc)
                            for decode_key, decode_group in decode_groups.items():
                                table = []
                                for desc in sorted(decode_group, key=lambda d: d.num_tokens):
                                    table.extend([desc] * (desc.num_reqs + 1 - len(table)))
                                self._decode_descs[decode_key] = table
                        log.info(
                            "inkling_v100 spec_k: filtered target %s decode graphs %d -> %d (max_tokens=%d)",
                            decode_mode.name,
                            len(orig_descs),
                            len(kept_descs),
                            max((d.num_tokens for d in kept_descs), default=0),
                        )
                return
            orig(self)
            return
        if is_target_dfly2 and hasattr(self, "decode_query_lens"):
            for k, _, _ in rng:
                q = k + 1
                if 1 <= q <= self.decode_query_len and q not in self.decode_query_lens:
                    self.decode_query_lens = (*self.decode_query_lens, q)
        orig(self)
        mode = self.cudagraph_mode.decode_mode() if self.cudagraph_mode else None
        if not (
            is_target_dfly2
            and mode == CUDAGraphMode.FULL
            and self.cudagraph_mode.separate_routine()
            and self._candidates
        ):
            return
        for k, lo, hi in rng:
            added = _add_uniform(self, mode, k + 1, capture_counts(lo, hi))
            if added:
                log.info(
                    "inkling_v100 spec_k: target added %d FULL q=%d decode graphs (%d..%d reqs)",
                    added,
                    k + 1,
                    lo,
                    hi,
                )

    CU.CudaGraphManager._init_candidates = _init_candidates
    CU.CudaGraphManager._inkling_spec_k = True  # type: ignore[attr-defined]

    if os.environ.get("INKLING_SPEC_K_LOG_DISPATCH", "1") != "0":
        orig_dispatch = CU.CudaGraphManager.dispatch

        def _dispatch(
            self,
            num_reqs: int,
            num_tokens: int,
            uniform_token_count: int | None,
            *args,
            **kwargs,
        ):
            desc = orig_dispatch(
                self, num_reqs, num_tokens, uniform_token_count, *args, **kwargs
            )
            if isinstance(self, CU.ModelCudaGraphManager) and uniform_token_count is not None:
                seen = getattr(self, "_spec_k_seen_dispatch", None)
                if seen is None:
                    seen = set()
                    self._spec_k_seen_dispatch = seen
                key = (desc.cg_mode.name, uniform_token_count, desc.num_reqs, desc.num_tokens)
                if key not in seen:
                    seen.add(key)
                    log.info(
                        "inkling_v100 spec_k dispatch: reqs=%d toks=%d q=%d -> %s (padded reqs=%s toks=%d)",
                        num_reqs,
                        num_tokens,
                        uniform_token_count,
                        desc.cg_mode.name,
                        desc.num_reqs,
                        desc.num_tokens,
                    )
            return desc

        CU.CudaGraphManager.dispatch = _dispatch
