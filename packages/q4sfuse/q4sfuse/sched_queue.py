"""q4sfuse.sched_queue - Prefix-aware Aging-SRPT, non-HOL admission, and short-turn co-admission.

Runtime scheduler hooks for 1Cat-vLLM v1.6.1 (zero edits to vLLM site-packages; opt out via
`Q4S_SCHED_QUEUE=0`). Strictly inert unless `Scheduler.policy == SchedulingPolicy.FCFS`.

Addresses five queuing / TTFT bottlenecks observed on V100-16GB hybrid Qwen4-35B-A3B serving:
  1. **LPM + Aging-SRPT waiting queue ordering**: prioritizes short/cached follow-up turns
     (`uncached <= Q4S_SCHED_SHORT_TURN_TOK`, default 1024) ahead of cold 20-30K prompts,
     groups longer prompts within coarse aging-adjusted cost buckets by shared prefix hash
     (SGLang LPM locality), and promotes requests waiting `>= Q4S_SCHED_HARD_AGE_S` (default 8s)
     to strict FCFS Tier 0 to bound tail TTFT (`p95`). Uses a pure read-only prefix-cache peek
     (zero mutations to `PartialPrefixCache` LRU / `hit_count` / `prefix_cache_stats`).
  2. **Non-HOL-blocking KV admission**: demotes waiting requests whose estimated KV block demand
     exceeds currently free blocks behind fitting requests so vLLM's `allocate_slots(...) is None`
     -> `break` does not block ready turns behind an un-fittable cold prompt. Applies a soft
     free-block watermark as a priority tiebreaker (never deadlocks or stalls when KV is available).
  3. **Short-turn co-admission / alternating yield past running long prefills**: under
     `_split_mtp_phase_pure`, a running long prefill otherwise consumes the full concurrent
     prefill cap (`2048`/`4096`) for 5-10 consecutive prefill phases before waiting short turns
     execute. Co-admits ready short turns in the same step when budget headroom allows, or
     alternates a fast 1-step yield (1:1 anti-starvation cooldown) so cached Turn-2/3 follow-ups
     enter decode within one prefill cycle.
  4. **Burst ramp-up**: when `<= 2` decoders are active and `>= 3` requests are queued with open
     running slots, tightens `_split_mtp_decode_steps_due` from 4 to 2 so concurrency ramps up
     faster without affecting steady-state (`B >= 3`) decode ITL.
  5. **Dynamic `PartialPrefixCache` pressure yield**: when waiting requests exist and free GPU
     blocks drop below `Q4S_SCHED_PPC_PRESSURE_PCT` (default 20%), evicts only mature cold unhit
     partial-prefix entries (strictly respecting `hc_ll_chunk64`'s async CoW grace window).
"""

from __future__ import annotations

import math
import time
from typing import Any

from ._utils import env_bool, env_float, env_int, get_logger

log = get_logger("sched_queue")

_INSTALLED = False

# Must stay >= hc_ll_chunk64._PARTIAL_INFLIGHT_STEPS (3) so we never reclaim an entry whose
# async GPU CoW block copy is still in flight.
_MIN_INFLIGHT_SAFE_STEPS = 3
_DEFAULT_COLD_GRACE_STEPS = 32


def enabled() -> bool:
    return env_bool("Q4S_SCHED_QUEUE", True)


def load_config() -> dict[str, Any]:
    return {
        "short_turn_tok": env_int("Q4S_SCHED_SHORT_TURN_TOK", 1024, min_val=64),
        "short_reserve_cap": env_int("Q4S_SCHED_SHORT_RESERVE_CAP", 2048, min_val=128),
        "aging_tau_s": env_float("Q4S_SCHED_AGING_TAU_S", 2.0, min_val=0.1),
        "hard_age_s": env_float("Q4S_SCHED_HARD_AGE_S", 8.0, min_val=0.5),
        "lpm_bucket": env_int("Q4S_SCHED_LPM_BUCKET", 2048, min_val=256),
        "watermark_pct": env_int("Q4S_SCHED_WATERMARK_PCT", 5, min_val=0),
        "short_coadmit": env_bool("Q4S_SCHED_SHORT_COADMIT", True),
        "burst_ramp": env_bool("Q4S_SCHED_BURST_RAMP", True),
        "ppc_pressure_pct": env_int("Q4S_SCHED_PPC_PRESSURE_PCT", 20, min_val=0),
        "pp_phase_interleave": env_bool("Q4S_PP_PHASE_INTERLEAVE", True),
        "pp_prefill_cap": env_int("Q4S_PP_PREFILL_CAP", 4096, min_val=512),
        "pp_long_prefill_cap": env_int("Q4S_PP_LONG_PREFILL_CAP", 2048, min_val=512),
        "pp_decode_rounds": env_int("Q4S_PP_DECODE_ROUNDS", 4, min_val=1),
    }


def _prefill_remaining(req: Any) -> int:
    num_prompt = int(getattr(req, "num_prompt_tokens", 0) or 0)
    num_tokens = int(getattr(req, "num_tokens", num_prompt) or num_prompt)
    num_comp = int(getattr(req, "num_computed_tokens", 0) or 0)
    return max(0, max(num_prompt, num_tokens - 1) - num_comp)


def _is_waiting_blocked(scheduler: Any, req: Any) -> bool:
    is_blocked_fn = getattr(scheduler, "_is_blocked_waiting_status", None)
    if callable(is_blocked_fn):
        try:
            if is_blocked_fn(req.status):
                return True
        except Exception:
            pass
    sched_cfg = getattr(scheduler, "scheduler_config", None)
    if getattr(sched_cfg, "async_scheduling", False):
        status_name = getattr(getattr(req, "status", None), "name", str(getattr(req, "status", "")))
        if status_name == "PREEMPTED" and int(getattr(req, "num_in_flight_steps", 0) or 0) > 0:
            return True
    return False


def _peek_partial_hit_length(kcm: Any, req: Any, hit_length: int, max_length: int) -> int:
    """Pure read-only lookup into PartialPrefixCache (zero LRU / hit_count / stats mutations)."""
    cache = getattr(kcm, "partial_cache", None)
    if cache is None:
        return hit_length
    entries = getattr(cache, "entries", None)
    by_parent = getattr(cache, "by_parent", None)
    if not entries or not by_parent:
        return hit_length

    hashes = getattr(req, "block_hashes", None)
    tokens = getattr(req, "all_token_ids", None)
    if hashes is None or tokens is None:
        return hit_length

    partial_bs = int(getattr(kcm, "partial_block_size", 0) or 0)
    hash_bs = int(getattr(kcm, "hash_block_size", 0) or 0)
    if partial_bs <= 0 or hash_bs <= 0:
        return hit_length
    ratio = partial_bs // hash_bs
    if ratio <= 0:
        return hit_length

    lora_req = getattr(req, "lora_request", None)
    lora_id = lora_req.lora_int_id if lora_req is not None else 0
    cache_salt = getattr(req, "cache_salt", None)
    mm_features = getattr(req, "mm_features", None)
    cur_step = int(getattr(kcm, "_step", 0) or 0)

    best_len = hit_length
    max_nb = min(len(hashes) // ratio, max_length // partial_bs)
    min_nb = hit_length // partial_bs
    tail_mm_fn = None
    if mm_features:
        try:
            from vllm.v1.core.partial_prefix_cache import tail_mm_items

            tail_mm_fn = tail_mm_items
        except Exception:
            tail_mm_fn = None

    for num_blocks in range(max_nb, min_nb - 1, -1):
        parent = hashes[num_blocks * ratio - 1] if num_blocks else None
        keys = by_parent.get(parent)
        if not keys:
            continue
        block_start = num_blocks * partial_bs
        for key in keys:
            entry = entries.get(key)
            if entry is None:
                continue
            if (
                entry.ready_step >= cur_step
                or entry.length > max_length
                or entry.length <= best_len
                or key[2] != cache_salt
                or key[3] != lora_id
            ):
                continue
            tail = key[1]
            if tuple(tokens[block_start : block_start + len(tail)]) != tail:
                continue
            if not mm_features:
                if not key[4]:
                    best_len = entry.length
            elif tail_mm_fn is not None:
                if key[4] == tail_mm_fn(mm_features, block_start, block_start + len(tail)):
                    best_len = entry.length
        if best_len > hit_length:
            break
    return best_len


def peek_waiting_request(kcm: Any, req: Any) -> tuple[int, Any]:
    """Return `(cached_tokens, prefix_group_key)` without mutating KVCacheManager or Request."""
    num_tokens = int(getattr(req, "num_tokens", 0) or 0)
    num_comp = int(getattr(req, "num_computed_tokens", 0) or 0)
    hashes = getattr(req, "block_hashes", None) or ()

    if num_comp > 0:
        cached = min(num_comp, max(0, num_tokens - 1))
    elif (
        kcm is None
        or not getattr(kcm, "enable_caching", False)
        or getattr(req, "skip_reading_prefix_cache", False)
        or num_tokens <= 1
    ):
        cached = 0
    else:
        max_hit = num_tokens - 1
        coord = getattr(kcm, "coordinator", None)
        if coord is not None and hasattr(coord, "find_longest_cache_hit"):
            prev_spb = getattr(coord, "shared_prefix_boundary", 0)
            try:
                hit = coord.find_longest_cache_hit(hashes, max_hit)
                cached = int(hit[1]) if isinstance(hit, tuple) and len(hit) >= 2 else int(hit or 0)
            except Exception:
                cached = 0
            finally:
                if hasattr(coord, "shared_prefix_boundary"):
                    coord.shared_prefix_boundary = prev_spb
        else:
            cached = 0
        cached = _peek_partial_hit_length(kcm, req, int(cached), max_hit)

    # Prefix locality key: deepest matched full-block hash when cached > 0, else first block hash
    # so cold sibling agents sharing a system prompt still group cleanly for LPM prefix warming.
    prefix_key: Any = None
    if hashes:
        hash_bs = int(getattr(kcm, "hash_block_size", 0) or 0) if kcm is not None else 0
        if cached > 0 and hash_bs > 0:
            idx = min(len(hashes) - 1, max(0, (cached // hash_bs) - 1))
            prefix_key = hashes[idx]
        else:
            prefix_key = hashes[0]
    return int(cached), prefix_key


def estimate_req_blocks(
    kcm: Any,
    req: Any,
    cached_tokens: int,
    *,
    full_sequence_must_fit: bool,
    lookahead_tokens: int,
    fallback_block_size: int = 2048,
) -> int:
    """Conservatively estimate physical KV blocks required to admit `req`."""
    num_tokens = int(getattr(req, "num_tokens", 0) or 0)
    if num_tokens <= 0:
        return 1
    target_tokens = (
        num_tokens + max(0, lookahead_tokens)
        if full_sequence_must_fit
        else min(num_tokens, cached_tokens + fallback_block_size) + max(0, lookahead_tokens)
    )

    coord = getattr(kcm, "coordinator", None) if kcm is not None else None
    managers = getattr(coord, "single_type_managers", None) if coord is not None else None
    if managers:
        total = 0
        for mgr in managers:
            bs = int(getattr(mgr, "block_size", fallback_block_size) or fallback_block_size)
            cls_name = type(mgr).__name__
            if "FullAttention" in cls_name or "MLA" in cls_name:
                need_full = math.ceil(target_tokens / bs)
                have_full = cached_tokens // bs
                total += max(1, need_full - have_full)
            else:
                # Mamba / GDN / sliding-window state group: 1 active block (+1 if partial CoW).
                total += 2 if (cached_tokens > 0 and cached_tokens % bs != 0) else 1
        return max(1, total)

    bs = max(1, fallback_block_size)
    need = math.ceil(target_tokens / bs) - (cached_tokens // bs)
    return max(1, need)


def maybe_release_partial_cache_pressure(
    scheduler: Any,
    *,
    pressure_pct: int,
) -> int:
    """Evict mature cold unhit PartialPrefixCache entries when waiting requests face low KV."""
    if pressure_pct <= 0:
        return 0
    if not (scheduler.waiting or getattr(scheduler, "skipped_waiting", None)):
        return 0
    if len(scheduler.running) >= scheduler.max_num_running_reqs:
        return 0

    kcm = getattr(scheduler, "kv_cache_manager", None)
    if kcm is None:
        return 0
    cache = getattr(kcm, "partial_cache", None)
    pool = getattr(kcm, "block_pool", None)
    if cache is None or pool is None:
        return 0
    entries = getattr(cache, "entries", None)
    if not entries or len(entries) <= 1:
        return 0

    num_gpu_blocks = int(getattr(pool, "num_gpu_blocks", 0) or 0)
    if num_gpu_blocks <= 0:
        return 0
    target_free = max(4, (num_gpu_blocks * pressure_pct) // 100)
    cur_free = int(pool.get_num_free_blocks())
    if cur_free >= target_free:
        return 0

    cur_step = int(getattr(kcm, "_step", 0) or 0)
    grace = _DEFAULT_COLD_GRACE_STEPS
    try:
        from . import hc_ll_chunk64

        grace = max(
            _MIN_INFLIGHT_SAFE_STEPS,
            int(getattr(hc_ll_chunk64, "_PARTIAL_COLD_GRACE_STEPS", _DEFAULT_COLD_GRACE_STEPS)),
        )
    except Exception:
        pass

    evicted = 0
    # Snapshot keys in LRU order (OrderedDict head = oldest); stop once target_free is restored
    # or only 1 entry remains.
    for key, entry in list(entries.items()):
        if len(cache.entries) <= 1:
            break
        if int(pool.get_num_free_blocks()) >= target_free:
            break
        if getattr(entry, "hit_count", 0) != 0:
            continue
        created = getattr(entry, "_q4s_created_step", None)
        if created is not None:
            if (cur_step - int(created)) < grace:
                continue
        else:
            ready_step = int(getattr(entry, "ready_step", cur_step) or cur_step)
            if (cur_step - ready_step) < _MIN_INFLIGHT_SAFE_STEPS:
                continue
        remove_fn = getattr(cache, "remove", None) or getattr(cache, "_remove", None)
        if remove_fn is None:
            break
        if remove_fn(key) is not False:
            evicted += 1
    return evicted


def order_waiting_requests(
    scheduler: Any,
    requests: list[Any],
    *,
    now: float,
    cfg: dict[str, Any],
) -> tuple[list[Any], dict[str, dict[str, Any]], int]:
    """Compute non-HOL, LPM + Aging-SRPT ordering for `requests`.

    Returns `(ordered_requests, meta_by_req_id, num_demoted_non_hol)`.
    """
    kcm = getattr(scheduler, "kv_cache_manager", None)
    pool = getattr(kcm, "block_pool", None) if kcm is not None else None
    cache_cfg = getattr(scheduler, "cache_config", None)
    block_size = int(getattr(cache_cfg, "block_size", 2048) or 2048)
    full_seq_must_fit = bool(getattr(scheduler, "scheduler_reserve_full_isl", False))
    lookahead = int(getattr(scheduler, "num_lookahead_tokens", 0) or 0)

    if pool is not None and hasattr(pool, "get_num_free_blocks"):
        free_blocks: int | None = int(pool.get_num_free_blocks())
        total_blocks = int(getattr(pool, "num_gpu_blocks", 0) or 0)
    else:
        free_blocks = None
        total_blocks = 0

    watermark_blocks = (
        max(2, min(16, (total_blocks * cfg["watermark_pct"]) // 100))
        if (total_blocks > 0 and cfg["watermark_pct"] > 0)
        else 0
    )
    has_running = bool(getattr(scheduler, "running", None))

    short_tok = cfg["short_turn_tok"]
    aging_tau = cfg["aging_tau_s"]
    hard_age = cfg["hard_age_s"]

    meta: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for idx, req in enumerate(requests):
        blocked = _is_waiting_blocked(scheduler, req)
        cached, pkey = peek_waiting_request(kcm, req)
        num_tokens = int(getattr(req, "num_tokens", 0) or 0)
        uncached = max(1, num_tokens - cached)
        arrival = float(getattr(req, "arrival_time", now) or now)
        wait_s = max(0.0, now - arrival)
        est_blocks = estimate_req_blocks(
            kcm,
            req,
            cached,
            full_sequence_must_fit=full_seq_must_fit,
            lookahead_tokens=lookahead,
            fallback_block_size=block_size,
        )
        fits_kv = True if free_blocks is None else (est_blocks <= free_blocks)
        above_wm = (
            True
            if (free_blocks is None or watermark_blocks <= 0 or not has_running)
            else ((free_blocks - est_blocks) >= watermark_blocks)
        )
        eff_cost = uncached / (1.0 + wait_s / aging_tau)
        rec = {
            "req": req,
            "idx": idx,
            "blocked": blocked,
            "cached": cached,
            "uncached": uncached,
            "prefix_key": pkey,
            "arrival": arrival,
            "wait_s": wait_s,
            "est_blocks": est_blocks,
            "fits_kv": fits_kv,
            "above_wm": above_wm,
            "eff_cost": eff_cost,
        }
        meta[req.request_id] = rec
        records.append(rec)

    # Split into tiers:
    #   Tier 0: Short / cached turns (uncached <= short_turn_tok, fitting + unblocked) -> SRPT.
    #           Always precedes long prompts (even aged ones): batching 1..5 cached turns costs
    #           ~120 ms total (single prefill step) while saving seconds of multi-turn TTFT.
    #   Tier 1: Aged long prompts (wait_s >= hard_age_s, fitting + unblocked) -> strict FCFS
    #           anti-starvation rescue ahead of younger long prompts (protects TTFT p95).
    #   Tier 2: Longer fitting unblocked prompts -> watermark + coarse Aging-SRPT bucket + LPM group
    #   Tier 3: Non-fitting KV or blocked -> tail (eliminates HOL break blocking ready turns!)
    tier0_short: list[dict[str, Any]] = []
    tier1_aged: list[dict[str, Any]] = []
    tier2: list[dict[str, Any]] = []
    tier3: list[dict[str, Any]] = []

    for rec in records:
        if rec["blocked"] or not rec["fits_kv"]:
            tier3.append(rec)
        elif rec["uncached"] <= short_tok:
            tier0_short.append(rec)
        elif rec["wait_s"] >= hard_age:
            tier1_aged.append(rec)
        else:
            tier2.append(rec)

    tier0_short.sort(key=lambda r: (r["uncached"], r["arrival"], r["idx"]))
    tier1_aged.sort(key=lambda r: (r["arrival"], r["idx"]))

    # Keep SJF reordering ONLY for genuine short turns (tier0_short, uncached <= short_tok).
    # For Tier-2 long prompts (> short_tok), preserve FCFS arrival order across distinct
    # prefixes (avoiding Panel C shortest-first reversal) while still grouping sibling
    # requests sharing a prefix hash consecutively around their group's earliest arrival.
    tier2_ordered: list[dict[str, Any]] = []
    if tier2:
        groups: dict[Any, list[dict[str, Any]]] = {}
        for rec in tier2:
            pk = rec["prefix_key"]
            gkey = ("p", pk) if pk is not None else ("s", rec["idx"])
            groups.setdefault(gkey, []).append(rec)
        ordered_groups: list[tuple[tuple[float, int], list[dict[str, Any]]]] = []
        for grecs in groups.values():
            grecs.sort(key=lambda r: (r["arrival"], r["idx"]))
            ordered_groups.append(((grecs[0]["arrival"], grecs[0]["idx"]), grecs))
        ordered_groups.sort(key=lambda item: item[0])
        for _, grecs in ordered_groups:
            tier2_ordered.extend(grecs)

    tier3.sort(key=lambda r: (1 if r["blocked"] else 0, r["est_blocks"], r["arrival"], r["idx"]))

    ordered_recs = tier0_short + tier1_aged + tier2_ordered + tier3
    ordered = [r["req"] for r in ordered_recs]
    non_hol_demotes = sum(1 for r in tier3 if not r["blocked"] and not r["fits_kv"])
    return ordered, meta, non_hol_demotes


def _is_split_mtp_prefill_step(scheduler: Any) -> tuple[bool, bool, list[Any], int]:
    """Inspect whether `_split_mtp_phase_pure` is about to take a concurrent `Phase.PREFILL` step.

    Returns `(is_concurrent_prefill, has_decode, running_prefills, max_prefill_computed)`.
    """
    if not getattr(scheduler, "_split_mtp_phase_pure", False):
        return False, False, [], 0
    if getattr(scheduler, "phase_separation", None) is not None:
        return False, False, [], 0
    if getattr(scheduler, "_split_mtp_force_decode_once", False):
        return False, False, [], 0
    if int(getattr(scheduler, "_split_mtp_decode_steps_due", 0) or 0) > 0:
        return False, False, [], 0

    running = list(getattr(scheduler, "running", ()) or ())
    has_decode = False
    running_prefills: list[Any] = []
    max_prefill_comp = 0
    for r in running:
        rem = _prefill_remaining(r)
        if rem == 0:
            has_decode = True
        else:
            running_prefills.append(r)
            comp = int(getattr(r, "num_computed_tokens", 0) or 0)
            if comp > max_prefill_comp:
                max_prefill_comp = comp

    has_waiting = bool(
        (scheduler.waiting or getattr(scheduler, "skipped_waiting", None))
        and len(running) < scheduler.max_num_running_reqs
    )
    is_conc_pf = has_decode and (bool(running_prefills) or has_waiting)
    return is_conc_pf, has_decode, running_prefills, max_prefill_comp


def _select_ready_short_waiting(
    scheduler: Any,
    ordered_waiting: list[Any],
    meta: dict[str, dict[str, Any]],
    *,
    cfg: dict[str, Any],
) -> tuple[list[Any], int]:
    """Select leading ready short/cached waiting requests eligible for co-admission/yield."""
    slots_avail = scheduler.max_num_running_reqs - len(scheduler.running)
    if slots_avail <= 0 or not ordered_waiting:
        return [], 0

    kcm = getattr(scheduler, "kv_cache_manager", None)
    pool = getattr(kcm, "block_pool", None) if kcm is not None else None
    free_blocks = (
        int(pool.get_num_free_blocks())
        if (pool is not None and hasattr(pool, "get_num_free_blocks"))
        else None
    )

    short_tok = cfg["short_turn_tok"]
    reserve_cap = cfg["short_reserve_cap"]
    selected: list[Any] = []
    tot_tok = 0
    tot_blk = 0

    for req in ordered_waiting:
        if len(selected) >= slots_avail:
            break
        rec = meta.get(req.request_id)
        if rec is None:
            continue
        if rec["blocked"] or not rec["fits_kv"]:
            continue
        if rec["uncached"] > short_tok:
            # Stop at the first non-short request (including Tier 0 aged long prompts) so the
            # waiting loop never hits a non-short head before reaching `selected`.
            break
        if tot_tok + rec["uncached"] > reserve_cap and selected:
            break
        # Require +2 block safety cushion so short-turn yield never fails allocate_slots mid-step.
        if free_blocks is not None and (tot_blk + rec["est_blocks"] + 2) > free_blocks:
            break
        selected.append(req)
        tot_tok += rec["uncached"]
        tot_blk += rec["est_blocks"]
        if tot_tok >= reserve_cap:
            break
    return selected, tot_tok


def _get_stats(scheduler: Any) -> dict[str, int]:
    stats = getattr(scheduler, "_q4s_sched_stats", None)
    if stats is None:
        stats = {
            "reorders": 0,
            "non_hol_demotes": 0,
            "short_coadmits": 0,
            "short_yields": 0,
            "burst_ramps": 0,
            "ppc_evicts": 0,
            "short_seen": 0,
            "med_seen": 0,
        }
        scheduler._q4s_sched_stats = stats
    return stats


def _prepare_pp_interleave_step(
    sched: Any, running: Any, cfg: dict[str, Any]
) -> tuple[bool, int, str | None, int | None, set[str]]:
    """Prepare PP>1 phase-interleave state for this tick (under VLLM_V41_DECODE_PROTECT=1)."""
    pp_interleave = bool(
        cfg["pp_phase_interleave"]
        and getattr(sched, "use_pp", False)
        and getattr(sched, "v41_decode_protect", False)
        and getattr(sched, "phase_separation", None) is None
        and not getattr(sched, "_q4s_in_pp_recurse", False)
    )
    pp_size = max(
        1,
        int(getattr(getattr(sched, "parallel_config", None), "pipeline_parallel_size", 1) or 1),
    )
    if not pp_interleave:
        return False, pp_size, None, None, set()

    pp_pre_decode_rids = {r.request_id for r in running if _prefill_remaining(r) == 0}
    has_pf_run = any(_prefill_remaining(r) > 0 for r in running)
    has_pf_wait = bool(sched.waiting or getattr(sched, "skipped_waiting", None)) and len(running) < sched.max_num_running_reqs
    if not (len(pp_pre_decode_rids) > 0 and (has_pf_run or has_pf_wait)):
        sched._q4s_pp_dec_due = 0
        sched._q4s_pp_pf_steps = 0
        return True, pp_size, None, None, pp_pre_decode_rids

    already_forced = bool(getattr(sched, "_v41_force_decode_once", False))
    pp_dec_due = int(getattr(sched, "_q4s_pp_dec_due", 0) or 0)
    cur_step = int(getattr(sched, "current_step", 0) or 0)
    has_elig_dec = any(
        _prefill_remaining(r) == 0
        and cur_step >= int(getattr(r, "next_decode_eligible_step", 0) or 0)
        and int(getattr(r, "num_output_placeholders", 0) or 0) == 0
        for r in running
    )
    if already_forced or (pp_dec_due > 0 and has_elig_dec):
        sched._v41_force_decode_once = True
        return True, pp_size, "decode", None, pp_pre_decode_rids

    cache_cfg = getattr(sched, "cache_config", None)
    blk_floor = max(
        int(getattr(cache_cfg, "block_size", 0) or 0),
        int(getattr(sched, "mamba_state_block_size", 0) or 0),
    )
    max_pf_comp = max(
        (int(getattr(r, "num_computed_tokens", 0) or 0) for r in running if _prefill_remaining(r) > 0),
        default=0,
    )
    base_pf_cap = cfg["pp_long_prefill_cap"] if max_pf_comp >= 32768 else cfg["pp_prefill_cap"]
    pf_cap = max(base_pf_cap, blk_floor)
    cur_max = int(getattr(sched, "max_num_scheduled_tokens", 8192) or 8192)
    pp_saved_max_sched: int | None = None
    if pf_cap < cur_max:
        pp_saved_max_sched = cur_max
        sched.max_num_scheduled_tokens = pf_cap
    return True, pp_size, "prefill", pp_saved_max_sched, pp_pre_decode_rids


def _reorder_waiting_for_step(
    sched: Any,
    running: Any,
    cfg: dict[str, Any],
    stats: dict[str, int],
    will_skip_waiting: bool,
    split_active: bool,
    has_decode: bool,
) -> tuple[list[Any], dict[str, dict[str, Any]]]:
    meta: dict[str, dict[str, Any]] = {}
    ordered_waiting: list[Any] = []
    if not will_skip_waiting and sched.waiting and len(sched.waiting) < 2 and len(running) < sched.max_num_running_reqs:
        if cfg["short_coadmit"] and split_active and has_decode:
            ordered_waiting, meta, _ = order_waiting_requests(sched, list(sched.waiting), now=time.time(), cfg=cfg)
    elif not will_skip_waiting and len(sched.waiting) >= 2:
        cur_list = list(sched.waiting)
        ordered_waiting, meta, demotes = order_waiting_requests(sched, cur_list, now=time.time(), cfg=cfg)
        if ordered_waiting != cur_list:
            sched.waiting.clear()
            sched.waiting.extend(ordered_waiting)
            stats["reorders"] += 1
        if demotes:
            stats["non_hol_demotes"] += demotes
    for rec in meta.values():
        u = rec["uncached"]
        if u <= cfg["short_turn_tok"]:
            stats["short_seen"] += 1
        elif u <= 2048:
            stats["med_seen"] += 1
    return ordered_waiting, meta


def _setup_short_turn_coadmit(
    sched: Any,
    running: Any,
    running_prefills: list[Any],
    max_pf_comp: int,
    ordered_waiting: list[Any],
    meta: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    stats: dict[str, int],
) -> tuple[int | None, list[tuple[Any, int]], bool]:
    short_tok = cfg["short_turn_tok"]
    long_running = [r for r in running_prefills if _prefill_remaining(r) > short_tok]
    short_tail_running = [r for r in running_prefills if 0 < _prefill_remaining(r) <= short_tok]
    if not long_running:
        return None, [], False
    if short_tail_running or getattr(sched, "skipped_waiting", None):
        cd = int(getattr(sched, "_q4s_yield_cooldown", 0) or 0)
        if cd > 0:
            sched._q4s_yield_cooldown = cd - 1
        return None, [], False

    ready_short, short_reserve = _select_ready_short_waiting(sched, ordered_waiting, meta, cfg=cfg)
    if not (ready_short and short_reserve > 0):
        return None, [], False

    base_cap = int(getattr(sched, "_split_mtp_concurrent_prefill_cap", 2048) or 2048)
    max_sched = int(getattr(sched, "max_num_scheduled_tokens", 8192) or 8192)
    if max_pf_comp < 16384 and len(long_running) == 1 and (base_cap + short_reserve) <= min(4096, max_sched):
        r_long = long_running[0]
        orig_rcap = int(getattr(r_long, "prefill_chunk_cap", 0) or 0)
        sched._split_mtp_concurrent_prefill_cap = base_cap + short_reserve
        r_long.prefill_chunk_cap = base_cap if orig_rcap <= 0 else min(orig_rcap, base_cap)
        stats["short_coadmits"] += 1
        return base_cap, [(r_long, orig_rcap)], False

    cd = int(getattr(sched, "_q4s_yield_cooldown", 0) or 0)
    if cd <= 0:
        sched._q4s_yield_req_ids = {r.request_id for r in long_running}
        sched._q4s_running_ids_snapshot = {r.request_id for r in running}
        sched._q4s_short_only_waiting_ids = {r.request_id for r in ready_short}
        sched._q4s_yield_cooldown = 1
        stats["short_yields"] += 1
        return None, [], True
    sched._q4s_yield_cooldown = cd - 1
    return None, [], False


def _pp_decode_burst_len(sched: Any, pp_size: int, cfg: dict[str, Any]) -> int:
    dec_now = sum(1 for r in sched.running if _prefill_remaining(r) == 0)
    pf_backlog = (
        sum(1 for r in sched.running if _prefill_remaining(r) > 0)
        + len(sched.waiting)
        + len(getattr(sched, "skipped_waiting", ()) or ())
    )
    if dec_now <= 1:
        return 2 if pf_backlog <= 4 else 1
    if dec_now <= 2 and pf_backlog >= 2:
        return pp_size
    rounds = min(cfg["pp_decode_rounds"], 2) if pf_backlog > 4 else cfg["pp_decode_rounds"]
    return pp_size * rounds


def _advance_pp_interleave_step(
    sched: Any,
    out: Any,
    pp_size: int,
    pp_step_kind: str,
    pp_pre_decode_rids: set[str],
    cfg: dict[str, Any],
) -> None:
    sched_toks = int(getattr(out, "total_num_scheduled_tokens", 0) or 0)
    if pp_step_kind == "decode":
        if sched_toks > 0:
            sched._q4s_pp_dec_due = max(0, int(getattr(sched, "_q4s_pp_dec_due", 0) or 0) - 1)
        return
    if pp_step_kind != "prefill":
        return
    sched_rids = getattr(out, "num_scheduled_tokens", None) or {}
    scheduled_was_decode = bool(sched_rids) and all(rid in pp_pre_decode_rids for rid in sched_rids)
    if scheduled_was_decode:
        sched._q4s_pp_pf_steps = 0
        sched._q4s_pp_dec_due = max(0, _pp_decode_burst_len(sched, pp_size, cfg) - 1)
    elif sched_toks > 0:
        pf_steps = int(getattr(sched, "_q4s_pp_pf_steps", 0) or 0) + 1
        if pf_steps >= pp_size:
            sched._q4s_pp_pf_steps = 0
            sched._q4s_pp_dec_due = _pp_decode_burst_len(sched, pp_size, cfg)
        else:
            sched._q4s_pp_pf_steps = pf_steps


def _apply_burst_ramp_and_telemetry(
    sched: Any, cfg: dict[str, Any], is_conc_pf: bool, stats: dict[str, int]
) -> None:
    if (
        cfg["burst_ramp"]
        and is_conc_pf
        and int(getattr(sched, "_split_mtp_decode_steps_due", 0) or 0) > 1
    ):
        active_decoders = sum(1 for r in sched.running if _prefill_remaining(r) == 0)
        active_prefills = len(sched.running) - active_decoders
        queued = len(sched.waiting) + len(getattr(sched, "skipped_waiting", ()) or ())
        if active_decoders == 1 and (active_prefills + queued) >= 1:
            sched._split_mtp_decode_steps_due = 1
            stats["burst_ramps"] += 1
        elif (
            active_decoders == 2
            and (active_prefills >= 1 or queued >= 2)
            and int(getattr(sched, "_split_mtp_decode_steps_due", 0) or 0) > 2
        ):
            sched._split_mtp_decode_steps_due = 2
            stats["burst_ramps"] += 1

    tot_ev = sum(stats.values())
    if tot_ev > int(getattr(sched, "_q4s_sched_last_logged_total", 0) or 0):
        now_mono = time.monotonic()
        if (now_mono - float(getattr(sched, "_q4s_sched_last_log_t", 0.0) or 0.0)) >= 15.0:
            sched._q4s_sched_last_log_t = now_mono
            sched._q4s_sched_last_logged_total = tot_ev
            log.info(
                "q4sfuse.sched_queue stats: reorders=%d coadmits=%d yields=%d "
                "non_hol=%d burst_ramps=%d ppc_evicts=%d short_seen=%d med_seen=%d",
                stats["reorders"], stats["short_coadmits"], stats["short_yields"],
                stats["non_hol_demotes"], stats["burst_ramps"], stats["ppc_evicts"],
                stats["short_seen"], stats["med_seen"],
            )


def _schedule_step_impl(
    sched: Any, orig_schedule: Any, fcfs_policy: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
):
    if not enabled() or getattr(sched, "policy", None) != fcfs_policy:
        return orig_schedule(sched, *args, **kwargs)

    cfg = load_config()
    stats = _get_stats(sched)

    evicted = maybe_release_partial_cache_pressure(sched, pressure_pct=cfg["ppc_pressure_pct"])
    if evicted:
        stats["ppc_evicts"] += evicted

    split_active = bool(
        getattr(sched, "_split_mtp_phase_pure", False) and getattr(sched, "phase_separation", None) is None
    )
    decode_due = int(getattr(sched, "_split_mtp_decode_steps_due", 0) or 0)
    force_dec = bool(getattr(sched, "_split_mtp_force_decode_once", False))
    running = getattr(sched, "running", ()) or ()
    has_decode = any(_prefill_remaining(r) == 0 for r in running)

    pp_interleave, pp_size, pp_step_kind, pp_saved_max_sched, pp_pre_decode_rids = _prepare_pp_interleave_step(
        sched, running, cfg
    )
    will_skip_waiting = (split_active and has_decode and (force_dec or decode_due > 0)) or pp_step_kind == "decode"
    ordered_waiting, meta = _reorder_waiting_for_step(
        sched, running, cfg, stats, will_skip_waiting, split_active, has_decode
    )

    is_conc_pf, _, running_prefills, max_pf_comp = _is_split_mtp_prefill_step(sched)
    saved_cap: int | None = None
    saved_req_caps: list[tuple[Any, int]] = []
    used_yield = False
    if cfg["short_coadmit"] and is_conc_pf and running_prefills and ordered_waiting:
        saved_cap, saved_req_caps, used_yield = _setup_short_turn_coadmit(
            sched, running, running_prefills, max_pf_comp, ordered_waiting, meta, cfg, stats
        )

    if pp_interleave:
        sched._q4s_in_pp_recurse = True
    try:
        out = orig_schedule(sched, *args, **kwargs)
    finally:
        if pp_interleave:
            sched._q4s_in_pp_recurse = False
        if pp_saved_max_sched is not None:
            sched.max_num_scheduled_tokens = pp_saved_max_sched
        if saved_cap is not None:
            sched._split_mtp_concurrent_prefill_cap = saved_cap
        for req, orig_rcap in saved_req_caps:
            req.prefill_chunk_cap = orig_rcap
        if used_yield:
            sched._q4s_yield_req_ids = None
            sched._q4s_running_ids_snapshot = None
            sched._q4s_short_only_waiting_ids = None

    if pp_interleave and pp_step_kind is not None:
        _advance_pp_interleave_step(sched, out, pp_size, pp_step_kind, pp_pre_decode_rids, cfg)

    if used_yield and int(getattr(out, "total_num_scheduled_tokens", 0) or 0) == 0:
        sched._split_mtp_decode_steps_due = 0
        sched._q4s_yield_cooldown = 2

    _apply_burst_ramp_and_telemetry(sched, cfg, is_conc_pf, stats)
    return out


def install() -> None:
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    _INSTALLED = True

    try:
        from vllm.v1.core.sched.request_queue import SchedulingPolicy
        from vllm.v1.core.sched.scheduler import Scheduler
    except Exception as exc:
        log.debug("q4sfuse.sched_queue: v1 Scheduler unavailable (%s)", exc)
        return

    if getattr(Scheduler, "_q4s_sched_queue_patched", False):
        return

    orig_schedule = Scheduler.schedule
    orig_balanced = getattr(Scheduler, "_balanced_prefill_chunk", None)

    def _wrapped_balanced_prefill_chunk(
        self: Any, request: Any, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        yield_ids = getattr(self, "_q4s_yield_req_ids", None)
        if yield_ids and request.request_id in yield_ids:
            return 0
        short_only = getattr(self, "_q4s_short_only_waiting_ids", None)
        if short_only:
            running_ids = getattr(self, "_q4s_running_ids_snapshot", None) or ()
            if request.request_id not in running_ids and request.request_id not in short_only:
                return 0
        assert orig_balanced is not None
        return orig_balanced(self, request, num_computed_tokens, num_new_tokens)

    def _wrapped_schedule(self: Any, *args: Any, **kwargs: Any):
        return _schedule_step_impl(self, orig_schedule, SchedulingPolicy.FCFS, args, kwargs)

    if orig_balanced is not None:
        Scheduler._balanced_prefill_chunk = _wrapped_balanced_prefill_chunk  # type: ignore[method-assign]
    Scheduler.schedule = _wrapped_schedule  # type: ignore[method-assign]
    Scheduler._q4s_sched_queue_patched = True  # type: ignore[attr-defined]
    cfg = load_config()
    log.info(
        "q4sfuse.sched_queue: installed LPM+Aging-SRPT non-HOL scheduler "
        "(short_tok=%d, aging_tau=%.1fs, hard_age=%.1fs, lpm_bucket=%d, "
        "wm=%d%%, coadmit=%s, burst_ramp=%s, ppc_pressure=%d%%)",
        cfg["short_turn_tok"],
        cfg["aging_tau_s"],
        cfg["hard_age_s"],
        cfg["lpm_bucket"],
        cfg["watermark_pct"],
        cfg["short_coadmit"],
        cfg["burst_ramp"],
        cfg["ppc_pressure_pct"],
    )
