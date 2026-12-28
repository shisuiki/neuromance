"""q27fuse.spec_k - Batch-adaptive speculative draft length K(C) for DFly2-KV on Qwen3.8-27B.

Q27_SPEC_K="K1@n1,K2@n2,...": from n_i requests per step up, draft K_i tokens (the entry with the largest n_i not above
the step's request count; below the first n_i the server's own K). E.g. "5@1,3@4,2@17". The server must start with
num_speculative_tokens >= every K_i (larger K_i are clamped to it). K_i = 0 is a draft-free step: plain decoding of one
token per request.

The verify step checks k + 1 positions per request. Both scheduler and workers derive k from the active request count:
  - scheduler (AsyncScheduler._update_after_schedule): sets placeholder count to k;
  - drafter (Q27DFly2Speculator): runs only k Stage C slots inside per-(B_pad, k) FULL CUDA graphs and reports k via
    next_num_draft_tokens();
  - CUDA graphs (CudaGraphManager._init_candidates): captures FULL uniform-decode graphs of k + 1 tokens per request
    over the request counts that use k.
Target verification remains exact across every k."""
import logging
import os

log = logging.getLogger("q27fuse")


def config():
    """[(n, k)] ascending in n; k = -1 stands for the server's K"""
    v = os.environ.get("Q27_SPEC_K", "").strip()
    if not v:
        return None
    if ":" in v:                                            # legacy "k:n"
        k, n = (int(x) for x in v.split(":"))
        ent = [(1, -1), (n, k)]
    else:
        ent = []
        for part in v.split(","):
            k, n = part.split("@")
            ent.append((int(n), int(k)))
    ent.sort()
    assert ent and all(n >= 1 and k >= -1 for n, k in ent), f"Q27_SPEC_K={v!r}: K@n entries, K >= 0, n >= 1"
    return ent


def k_for(num_reqs: int, K: int, cfg) -> int:
    k = -1
    for n, kk in cfg:
        if num_reqs >= n:
            k = kk
    return K if k == -1 else min(k, K)


def ranges(cfg, K, max_reqs):
    """[(k, first request count, last request count)] for every entry, k resolved against the server's K"""
    out = []
    lo0 = cfg[0][0]
    if lo0 > 1:
        out.append((K, 1, min(lo0 - 1, max_reqs)))
    for i, (n, k) in enumerate(cfg):
        hi = cfg[i + 1][0] - 1 if i + 1 < len(cfg) else max_reqs
        if n <= min(hi, max_reqs):
            out.append((K if k == -1 else min(k, K), n, min(hi, max_reqs)))
    return out


_CAPTURE_BASE = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20})


def capture_counts(lo, hi):
    """request counts that get a graph inside [lo, hi]: dense small buckets 1..8, 10, 12, 14, 16, 20, then every 8th,
    and hi (batches in between pad up to the next one); optional fine buckets are guarded by free VRAM headroom"""
    return sorted({b for b in range(lo, hi + 1) if b in _CAPTURE_BASE or b % 8 == 0} | {hi})


def apply():
    cfg = config()
    if cfg is None:
        return
    _patch_scheduler(cfg)
    _patch_graphs(cfg)
    try:
        _patch_greedy()
    except (ImportError, AttributeError):
        pass
    log.warning("q27fuse: adaptive draft length by requests per step %s (Q27_SPEC_K)",
                ", ".join(f"{'K' if k == -1 else k} from {n}" for n, k in cfg))


def _patch_scheduler(cfg):
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    if getattr(AsyncScheduler, "_q27_spec_k", False):
        return
    orig = AsyncScheduler._update_after_schedule

    def _update_after_schedule(self, scheduler_output):
        K = self.num_spec_tokens
        if K >= 1:
            if getattr(self, "_split_mtp_phase_pure", False):
                n_reqs = len(self.running) or len(scheduler_output.num_scheduled_tokens)
            else:
                n_reqs = len(scheduler_output.num_scheduled_tokens)
            k = k_for(n_reqs, K, cfg)
            if hasattr(scheduler_output, "num_spec_tokens_to_schedule"):
                scheduler_output.num_spec_tokens_to_schedule = k
            elif hasattr(self, "_spec_token_placeholders"):
                if len(self._spec_token_placeholders) != k:
                    self._spec_token_placeholders = (-1,) * k
        orig(self, scheduler_output)

    AsyncScheduler._update_after_schedule = _update_after_schedule
    AsyncScheduler._q27_spec_k = True


def _patch_greedy():
    """Draft-free steps of several requests take 1Cat's greedy token fast path (TP-local argmax + cross-device top-1,
    model.get_top_tokens) instead of the full sampler: 1Cat gates the no-draft fast path on a single request, so a K = 0
    step of 48 requests ran the Gumbel sampler over the gathered logits (0.37 ms + 0.18 ms of logits processing at C 48,
    trace k0t). The eligibility test is 1Cat's own (sampler.can_use_sm70_greedy_token_fastpath: every request greedy, no
    logprobs, logit bias, penalties or bad words), under which the argmax equals the sampler's token."""
    from vllm.v1.worker.gpu import model_runner as MR
    from vllm.v1.worker.gpu.spec_decode import sm70_greedy_verify as GV
    if getattr(GV, "_q27_spec_k", False):
        return
    orig = MR.maybe_sample_greedy

    def maybe_sample_greedy(model, sampler, rejection_sampler, capability_enabled, verify_enabled,
                            sample_hidden_states, input_batch, grammar_output, sampler_output, cached_logits):
        n = input_batch.num_reqs
        if (sampler_output is None and cached_logits is None and n > 1 and input_batch.num_draft_tokens == 0
                and input_batch.num_tokens == n and not input_batch.is_prefilling_np[:n].any()
                and grammar_output is None and capability_enabled and hasattr(model, "get_top_tokens")
                and sampler is not None and sampler.can_use_sm70_greedy_token_fastpath(input_batch)):
            sampled = model.get_top_tokens(sample_hidden_states)
            return GV.SamplerOutput(sampled_token_ids=sampled.view(-1, 1), logprobs_tensors=None, num_nans=None,
                                    num_sampled=input_batch.seq_lens.new_ones(n))
        return orig(model, sampler, rejection_sampler, capability_enabled, verify_enabled, sample_hidden_states,
                    input_batch, grammar_output, sampler_output, cached_logits)

    MR.maybe_sample_greedy = maybe_sample_greedy
    GV._q27_spec_k = True


def _patch_graphs(cfg):
    from vllm.v1.worker.gpu import cudagraph_utils as CU
    from vllm.config.compilation import CUDAGraphMode
    if getattr(CU.CudaGraphManager, "_q27_spec_k", False):
        return
    orig = CU.CudaGraphManager._init_candidates

    def add(self, mode, q, reqs):
        """FULL uniform-decode descriptors of q tokens per request for these request counts, where missing; batches of
        q-token requests between two such sizes pad up to the next one"""
        descs = self._capture_descs.setdefault(mode, [])
        have = {d.num_tokens for d in descs if d.uniform_token_count == q and getattr(d, "attention_context_bucket", None) is None}
        new = [CU.BatchExecutionDescriptor(cg_mode=mode, num_tokens=q * b, num_reqs=b, uniform_token_count=q)
               for b in reqs if q * b not in have]
        if not new:
            return 0
        top = max(d.num_tokens for d in new)
        if len(self._candidates) <= top:
            self._candidates.extend([] for _ in range(top + 1 - len(self._candidates)))
        sizes = sorted(have | {d.num_tokens for d in new})
        for d in new:
            lo = max([t for t in sizes if t < d.num_tokens], default=0)
            for i in range(lo + 1, d.num_tokens + 1):
                self._candidates[i] = [d] + [c for c in self._candidates[i]
                                             if not (c.uniform_token_count == q and c.num_tokens > d.num_tokens)]
        descs.extend(new)
        descs.sort(key=lambda d: d.num_tokens, reverse=True)
        return len(new)

    def _init_candidates(self):
        """Target verifier (decode_query_len = K + 1): FULL graphs of k + 1 tokens per request for
        the request counts that use k."""
        sc = self.vllm_config.speculative_config
        is_spec = sc is not None and sc.method == "mtp"
        K = sc.num_speculative_tokens if is_spec else 0
        rng = ranges(cfg, K, self.max_num_reqs) if is_spec else []
        verifier = is_spec and isinstance(self, CU.ModelCudaGraphManager) and self.decode_query_len == K + 1
        if hasattr(self, "decode_max_reqs"):
            tier_bounds: dict[int, list[tuple[int, int]]] = {}
            if verifier and rng:
                new_max: dict[int, int] = {}
                for k, lo, hi in rng:
                    q = k + 1
                    if 1 <= q <= self.decode_query_len:
                        hi_c = min(hi, self.max_num_reqs)
                        # Keep low-B transition sizes (down to B=1 when lo<=4) so draining
                        # batches carrying prior-step drafts stay on exact FULL CUDA graphs.
                        lo_c = 1 if lo <= 4 else min(lo, hi_c)
                        tier_bounds.setdefault(q, []).append((lo_c, hi_c))
                        if hi_c > new_max.get(q, 0):
                            new_max[q] = hi_c
                if new_max:
                    # Always preserve compact q=1 FULL decode graphs (draft-free / first step).
                    q1_max = min(self.max_num_reqs, 16)
                    if 1 not in new_max:
                        new_max[1] = q1_max
                        tier_bounds.setdefault(1, []).append((1, q1_max))
                    self.decode_max_reqs = new_max
            orig(self)
            if verifier and tier_bounds and not getattr(self, "varlen_decode", False):
                decode_mode = self.cudagraph_mode.decode_mode() if self.cudagraph_mode else None
                if decode_mode in self._capture_descs:
                    q1_explicit = any(k == 0 for k, _, _ in rng)
                    q1_keep = {1, 2, 4, 8, 16, min(self.max_num_reqs, 16)}

                    def _keep_desc(d) -> bool:
                        if d.uniform_token_count is None or d.num_reqs is None:
                            return True
                        bounds = tier_bounds.get(d.uniform_token_count)
                        if not bounds:
                            return False
                        if d.uniform_token_count == 1 and not q1_explicit:
                            return d.num_reqs in q1_keep
                        return any(lo <= d.num_reqs <= hi for lo, hi in bounds)

                    prev_descs = self._capture_descs[decode_mode]
                    kept_descs = [d for d in prev_descs if _keep_desc(d)]
                    if len(kept_descs) != len(prev_descs):
                        self._capture_descs[decode_mode] = kept_descs
                        if hasattr(self, "_decode_descs"):
                            from collections import defaultdict
                            decode_groups: dict[tuple[int, int, int], list] = defaultdict(list)
                            for d in kept_descs:
                                if d.uniform_token_count is not None and d.num_reqs is not None:
                                    decode_groups[
                                        (d.uniform_token_count, d.num_active_loras, d.num_ubatches)
                                    ].append(d)
                            self._decode_descs.clear()
                            for decode_key, decode_group in decode_groups.items():
                                table = []
                                for d in sorted(decode_group, key=lambda x: x.num_tokens):
                                    table.extend([d] * (d.num_reqs + 1 - len(table)))
                                self._decode_descs[decode_key] = table
                        log.warning(
                            "q27fuse spec_k: pruned %s FULL decode graphs %d -> %d (%s)",
                            type(self).__name__,
                            len(prev_descs),
                            len(kept_descs),
                            ", ".join(
                                f"q={q}:{[d.num_reqs for d in sorted(kept_descs, key=lambda x: x.num_tokens) if d.uniform_token_count == q]}"
                                for q in sorted(tier_bounds)
                            ),
                        )
            return
        if verifier and hasattr(self, "decode_query_lens"):
            for k, _, _ in rng:
                if 1 < k + 1 < self.decode_query_len and (k + 1) not in self.decode_query_lens:
                    self.decode_query_lens = (*self.decode_query_lens, k + 1)
        orig(self)
        mode = self.cudagraph_mode.decode_mode() if self.cudagraph_mode else None
        if not (verifier and mode == CUDAGraphMode.FULL and self.cudagraph_mode.separate_routine() and self._candidates):
            return
        for k, lo, hi in rng:
            n = add(self, mode, k + 1, capture_counts(lo, hi))   # k = 0: 1-token (draft-free) target steps
            if n:
                log.warning("q27fuse: %s adds %d FULL %d-token decode graphs (%d..%d requests)",
                            type(self).__name__, n, k + 1, lo, hi)

    CU.CudaGraphManager._init_candidates = _init_candidates
    CU.CudaGraphManager._q27_spec_k = True
    if os.environ.get("Q27_SPEC_K_DEBUG") == "1":
        # which graph each manager hands out, per (manager, request count, uniform query length): the first time each
        # combination occurs and a running count every 2000 dispatches
        import collections
        seen = collections.Counter()
        orig_dispatch = CU.CudaGraphManager.dispatch

        def dispatch(self, num_reqs, num_tokens, uniform_token_count, *args, **kwargs):
            d = orig_dispatch(self, num_reqs, num_tokens, uniform_token_count, *args, **kwargs)
            key = (type(self).__name__, num_reqs, num_tokens, uniform_token_count, str(d.cg_mode), d.num_tokens,
                   d.num_reqs, d.uniform_token_count)
            seen[key] += 1
            if seen[key] == 1:
                log.warning("q27 spec-k dispatch: %s reqs=%d tokens=%d uniform=%s -> %s tokens=%d reqs=%s uniform=%s", *key)
            if sum(seen.values()) % 2000 == 0:
                log.warning("q27 spec-k dispatch counts: %s", seen.most_common(8))
            return d

        CU.CudaGraphManager.dispatch = dispatch
