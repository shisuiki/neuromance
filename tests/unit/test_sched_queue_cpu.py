"""CPU-only unit tests for q4sfuse.sched_queue (LPM + Aging-SRPT + non-HOL + co-admission)."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from q4sfuse import sched_queue


@dataclass
class FakeReq:
    request_id: str
    num_prompt_tokens: int
    arrival_time: float = 0.0
    num_computed_tokens: int = 0
    num_output_tokens: int = 0
    block_hashes: list[str] = field(default_factory=list)
    all_token_ids: list[int] = field(default_factory=list)
    skip_reading_prefix_cache: bool = False
    lora_request: Any = None
    cache_salt: str | None = None
    mm_features: Any = None
    status: Any = field(default_factory=lambda: SimpleNamespace(name="WAITING"))
    num_in_flight_steps: int = 0
    prefill_chunk_cap: int = 0

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_output_tokens


@dataclass
class FakePartialEntry:
    key: tuple[Any, ...]
    length: int
    ready_step: int
    hit_count: int = 0
    _q4s_created_step: int | None = None


class FakePartialCache:
    def __init__(self, pool: FakeBlockPool) -> None:
        self.pool = pool
        self.entries: OrderedDict[tuple[Any, ...], FakePartialEntry] = OrderedDict()
        self.by_parent: dict[Any, set[tuple[Any, ...]]] = {}
        self.removed_keys: list[tuple[Any, ...]] = []

    def add(self, entry: FakePartialEntry) -> None:
        self.entries[entry.key] = entry
        self.by_parent.setdefault(entry.key[0], set()).add(entry.key)

    def remove(self, key: tuple[Any, ...]) -> bool:
        if key not in self.entries:
            return False
        self.entries.pop(key)
        sibs = self.by_parent.get(key[0])
        if sibs:
            sibs.discard(key)
        self.removed_keys.append(key)
        self.pool.free_blocks += 2
        return True


class FakeBlockPool:
    def __init__(self, num_gpu_blocks: int, free_blocks: int) -> None:
        self.num_gpu_blocks = num_gpu_blocks
        self.free_blocks = free_blocks

    def get_num_free_blocks(self) -> int:
        return self.free_blocks


class FakeFullAttentionManager:
    def __init__(self, block_size: int = 2048) -> None:
        self.block_size = block_size


class FakeMambaManager:
    def __init__(self, block_size: int = 2048) -> None:
        self.block_size = block_size


class FakeCoordinator:
    def __init__(self, hits: dict[tuple[str, ...], int], block_size: int = 2048) -> None:
        self.hits = hits
        self.shared_prefix_boundary = 12345  # Sentinel to verify restoration
        self.single_type_managers = [
            FakeFullAttentionManager(block_size),
            FakeMambaManager(block_size),
        ]

    def find_longest_cache_hit(
        self, block_hashes: list[str], max_cache_hit_length: int
    ) -> tuple[tuple[list[Any], ...], int]:
        # Simulate vLLM side effect on coordinator.shared_prefix_boundary
        self.shared_prefix_boundary = 99999
        hit = min(self.hits.get(tuple(block_hashes), 0), max_cache_hit_length)
        return (([], []), hit)


def _make_kcm(
    hits: dict[tuple[str, ...], int] | None = None,
    *,
    num_gpu_blocks: int = 100,
    free_blocks: int = 80,
    step: int = 100,
    block_size: int = 2048,
) -> SimpleNamespace:
    pool = FakeBlockPool(num_gpu_blocks=num_gpu_blocks, free_blocks=free_blocks)
    partial_cache = FakePartialCache(pool)
    return SimpleNamespace(
        enable_caching=True,
        coordinator=FakeCoordinator(hits or {}, block_size=block_size),
        block_pool=pool,
        partial_cache=partial_cache,
        hash_block_size=block_size,
        partial_block_size=block_size,
        _step=step,
    )


def _make_scheduler(
    kcm: Any,
    *,
    waiting: list[FakeReq] | None = None,
    running: list[FakeReq] | None = None,
    max_num_running_reqs: int = 16,
    reserve_full_isl: bool = True,
    block_size: int = 2048,
) -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_manager=kcm,
        cache_config=SimpleNamespace(block_size=block_size),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        waiting=deque(waiting or []),
        skipped_waiting=deque(),
        running=list(running or []),
        max_num_running_reqs=max_num_running_reqs,
        max_num_scheduled_tokens=8192,
        scheduler_reserve_full_isl=reserve_full_isl,
        num_lookahead_tokens=7,
        _split_mtp_phase_pure=True,
        phase_separation=None,
        _split_mtp_decode_steps_due=0,
        _split_mtp_force_decode_once=False,
        _split_mtp_concurrent_prefill_cap=2048,
        _is_blocked_waiting_status=lambda s: getattr(s, "name", "") != "WAITING",
    )


def test_peek_waiting_request_is_pure_read_only() -> None:
    """Peeking full + partial prefix cache must not mutate coordinator, LRU order, or hit_count."""
    kcm = _make_kcm(hits={("h0", "h1"): 2048}, step=50, block_size=2048)
    # Add two partial entries under parent "h0" (block_start=2048); entry_b matches req tail.
    e_a = FakePartialEntry(
        key=("h0", (1, 2, 3), None, 0, ()), length=2051, ready_step=10, hit_count=0
    )
    e_b = FakePartialEntry(
        key=("h0", (9, 8, 7, 6), None, 0, ()), length=2052, ready_step=10, hit_count=2
    )
    kcm.partial_cache.add(e_a)
    kcm.partial_cache.add(e_b)
    # Move e_a to end so order is [e_b, e_a]
    kcm.partial_cache.entries.move_to_end(e_a.key)
    order_before = list(kcm.partial_cache.entries.keys())

    tokens = [0] * 2048 + [9, 8, 7, 6, 5, 4]
    req = FakeReq(
        request_id="r_partial",
        num_prompt_tokens=len(tokens),
        block_hashes=["h0", "h1"],
        all_token_ids=tokens,
    )
    cached, pkey = sched_queue.peek_waiting_request(kcm, req)
    assert cached == 2052
    assert pkey == "h0"
    # Coordinator sentinel restored, LRU order unchanged, hit_count untouched
    assert kcm.coordinator.shared_prefix_boundary == 12345
    assert list(kcm.partial_cache.entries.keys()) == order_before
    assert e_b.hit_count == 2
    assert e_a.hit_count == 0


def test_short_cached_turns_and_aging_anti_starvation() -> None:
    """Tier 0 (short/cached <= 1024) > Tier 1 (aged long >= hard_age_s) > Tier 2 (long SRPT)."""
    hits = {
        ("p_turn2",): 20000,
    }
    kcm = _make_kcm(hits=hits, num_gpu_blocks=200, free_blocks=150)
    now = 100.0
    r_cold_long = FakeReq("cold_24k", 24000, arrival_time=99.0, block_hashes=["p_cold1"])
    r_cold_med = FakeReq("cold_8k", 8000, arrival_time=99.5, block_hashes=["p_cold2"])
    r_turn2 = FakeReq("turn2_cached", 20400, arrival_time=99.8, block_hashes=["p_turn2"])
    r_starved = FakeReq("aged_28k", 28000, arrival_time=90.0, block_hashes=["p_old"])  # wait=10s

    sched = _make_scheduler(kcm, waiting=[r_cold_long, r_cold_med, r_turn2, r_starved])
    cfg = sched_queue.load_config()
    ordered, _, demotes = sched_queue.order_waiting_requests(
        sched, list(sched.waiting), now=now, cfg=cfg
    )
    assert demotes == 0
    assert [r.request_id for r in ordered] == [
        "turn2_cached",  # Tier 0: 400 uncached <= 1024 (always fast-admitted)
        "aged_28k",      # Tier 1: aged >= 8s anti-starvation ahead of younger cold prompts
        "cold_24k",      # Tier 2: FCFS arrival order preserved for long prompts (99.0)
        "cold_8k",       # Tier 2: arrived later (99.5), does not jump ahead of cold_24k
    ]


def test_non_hol_blocking_demotes_unfittable_prompt() -> None:
    """A 30K prompt exceeding free KV blocks must be demoted behind fitting requests."""
    # Free blocks = 8. block_size = 2048.
    # 30K cold needs ceil(30007/2048) + 1 = 16 blocks (> 8, does not fit!).
    # 6K cold needs ceil(6007/2048) + 1 = 4 blocks (fits!).
    # 20K turn2 cached 19.6K needs ~2 blocks (fits!).
    kcm = _make_kcm(
        hits={("p_t2",): 19600},
        num_gpu_blocks=100,
        free_blocks=8,
    )
    r_huge = FakeReq("huge_30k", 30000, arrival_time=10.0, block_hashes=["p_huge"])
    r_fit_med = FakeReq("med_6k", 6000, arrival_time=11.0, block_hashes=["p_med"])
    r_fit_short = FakeReq("turn2_400", 20000, arrival_time=12.0, block_hashes=["p_t2"])
    sched = _make_scheduler(kcm, waiting=[r_huge, r_fit_med, r_fit_short])
    ordered, _, demotes = sched_queue.order_waiting_requests(
        sched, list(sched.waiting), now=12.5, cfg=sched_queue.load_config()
    )
    assert demotes == 1
    assert [r.request_id for r in ordered] == ["turn2_400", "med_6k", "huge_30k"]


def test_lpm_prefix_grouping_within_tier2_bucket() -> None:
    """Sibling requests sharing a prefix hash inside the same cost bucket group consecutively."""
    kcm = _make_kcm(hits={}, num_gpu_blocks=200, free_blocks=180)
    now = 50.0
    # All ~7K uncached -> same 2048-tok bucket (bucket 3). a1 & a2 share prefix "sys_A".
    r_a1 = FakeReq("a1", 7200, arrival_time=49.0, block_hashes=["sys_A", "x1"])
    r_b1 = FakeReq("b1", 7100, arrival_time=49.1, block_hashes=["sys_B", "y1"])
    r_a2 = FakeReq("a2", 7300, arrival_time=49.2, block_hashes=["sys_A", "x2"])
    sched = _make_scheduler(kcm, waiting=[r_a1, r_b1, r_a2])
    ordered, _, _ = sched_queue.order_waiting_requests(
        sched, list(sched.waiting), now=now, cfg=sched_queue.load_config()
    )
    ids = [r.request_id for r in ordered]
    # Group "sys_A" (size 2) runs consecutively ahead of singleton "sys_B"
    assert ids == ["a1", "a2", "b1"]


def test_partial_cache_pressure_release_respects_grace_and_hits() -> None:
    """Only mature cold unhit entries are evicted when free blocks < 20% and waiting > 0."""
    kcm = _make_kcm(num_gpu_blocks=100, free_blocks=10, step=100)  # 10% < 20%
    e_hit = FakePartialEntry(
        key=("p1", (1,), None, 0, ()), length=2049, ready_step=10, hit_count=1, _q4s_created_step=10
    )
    e_young = FakePartialEntry(
        key=("p2", (2,), None, 0, ()), length=2049, ready_step=95, hit_count=0, _q4s_created_step=95
    )
    e_old_cold = FakePartialEntry(
        key=("p3", (3,), None, 0, ()), length=2049, ready_step=20, hit_count=0, _q4s_created_step=20
    )
    kcm.partial_cache.add(e_hit)
    kcm.partial_cache.add(e_young)
    kcm.partial_cache.add(e_old_cold)

    sched = _make_scheduler(kcm, waiting=[FakeReq("w1", 4000)], running=[])
    evicted = sched_queue.maybe_release_partial_cache_pressure(sched, pressure_pct=20)
    assert evicted == 1
    assert kcm.partial_cache.removed_keys == [e_old_cold.key]
    assert e_hit.key in kcm.partial_cache.entries
    assert e_young.key in kcm.partial_cache.entries


def test_short_turn_coadmit_and_yield_selection() -> None:
    """_select_ready_short_waiting respects slots, reserve cap, +2 block cushion, and Tier-0 barrier."""
    kcm = _make_kcm(hits={("s1",): 10000, ("s2",): 10000}, num_gpu_blocks=100, free_blocks=20)
    r_s1 = FakeReq("s1", 10400, arrival_time=99.0, block_hashes=["s1"])  # 400 uncached
    r_s2 = FakeReq("s2", 10500, arrival_time=99.1, block_hashes=["s2"])  # 500 uncached
    r_long = FakeReq("long", 24000, arrival_time=99.2, block_hashes=["lg"])
    sched = _make_scheduler(kcm, waiting=[r_s1, r_s2, r_long], max_num_running_reqs=4)
    sched.running = [FakeReq("dec1", 2000, num_computed_tokens=2000, num_output_tokens=10)]
    cfg = sched_queue.load_config()
    ordered, meta, _ = sched_queue.order_waiting_requests(sched, list(sched.waiting), now=100.0, cfg=cfg)
    selected, tot_tok = sched_queue._select_ready_short_waiting(sched, ordered, meta, cfg=cfg)
    assert [r.request_id for r in selected] == ["s1", "s2"]
    assert tot_tok == 900

    # Short turns stay ahead of aged long prompts, so short-turn selection still picks s1.
    r_aged = FakeReq("aged", 24000, arrival_time=80.0, block_hashes=["ag"])
    sched.waiting = deque([r_aged, r_s1])
    ordered2, meta2, _ = sched_queue.order_waiting_requests(sched, list(sched.waiting), now=100.0, cfg=cfg)
    assert [r.request_id for r in ordered2] == ["s1", "aged"]
    sel2, tot2 = sched_queue._select_ready_short_waiting(sched, ordered2, meta2, cfg=cfg)
    assert [r.request_id for r in sel2] == ["s1"] and tot2 == 400


def test_opt_out_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("Q4S_SCHED_QUEUE", "0")
    assert not sched_queue.enabled()
    monkeypatch.setenv("Q4S_SCHED_QUEUE", "1")
    assert sched_queue.enabled()


def test_pp_phase_interleave_state_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under PP=2 + v41_decode_protect, alternate 2 bounded prefills with 2*rounds decode steps."""
    import sys
    import types

    monkeypatch.setenv("Q4S_SCHED_QUEUE", "1")
    monkeypatch.setenv("Q4S_PP_PHASE_INTERLEAVE", "1")
    monkeypatch.setenv("Q4S_PP_PREFILL_CAP", "2048")
    monkeypatch.setenv("Q4S_PP_DECODE_ROUNDS", "2")

    # Install minimal stub vllm.v1.core.sched.{request_queue,scheduler} to exercise install().
    class _Policy:
        FCFS = "fcfs"

    class _FakeOut:
        def __init__(self, rids: dict[str, int]):
            self.num_scheduled_tokens = rids
            self.total_num_scheduled_tokens = sum(rids.values())

    seen_steps: list[tuple[str, int]] = []

    class _StubScheduler:
        def schedule(self):
            forced = bool(getattr(self, "_v41_force_decode_once", False))
            self._v41_force_decode_once = False
            if forced:
                seen_steps.append(("decode", self.max_num_scheduled_tokens))
                return _FakeOut({"d1": 4, "d2": 4})
            seen_steps.append(("prefill", self.max_num_scheduled_tokens))
            # Simulate KV-pressure recursion when self._trigger_kv_full is True.
            if getattr(self, "_trigger_kv_full", False):
                self._trigger_kv_full = False
                self._v41_force_decode_once = True
                return self.schedule()
            # Simulate final chunk completing on step 1 (p1 finishes prefill during orig_schedule).
            if getattr(self, "_finish_p1", False):
                self._finish_p1 = False
                for r in self.running:
                    if r.request_id == "p1":
                        r.num_computed_tokens = r.num_prompt_tokens
                return _FakeOut({"p1": min(self.max_num_scheduled_tokens, 2048)})
            pf_rid = next(
                (r.request_id for r in self.running if sched_queue._prefill_remaining(r) > 0),
                "w1",
            )
            return _FakeOut({pf_rid: min(self.max_num_scheduled_tokens, 2048)})

    rq_mod = types.ModuleType("vllm.v1.core.sched.request_queue")
    rq_mod.SchedulingPolicy = _Policy  # type: ignore[attr-defined]
    sc_mod = types.ModuleType("vllm.v1.core.sched.scheduler")
    sc_mod.Scheduler = _StubScheduler  # type: ignore[attr-defined]
    for name in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.request_queue", rq_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", sc_mod)
    monkeypatch.setattr(sched_queue, "_INSTALLED", False)

    sched_queue.install()

    kcm = _make_kcm(num_gpu_blocks=200, free_blocks=100)
    s = _StubScheduler()
    s.policy = _Policy.FCFS
    s.kv_cache_manager = kcm
    s.use_pp = True
    s.v41_decode_protect = True
    s.phase_separation = None
    s._split_mtp_phase_pure = False
    s.parallel_config = types.SimpleNamespace(pipeline_parallel_size=2)
    s.cache_config = types.SimpleNamespace(block_size=2048)
    s.mamba_state_block_size = 2048
    s.max_num_running_reqs = 32
    s.max_num_scheduled_tokens = 8192
    s.current_step = 10
    s._v41_force_decode_once = False
    s.skipped_waiting = []

    # 1. Pure prefill (no decoders): max_num_scheduled_tokens stays uncapped at 8192.
    p1 = FakeReq("p1", 8192, num_computed_tokens=0)
    s.running = [p1]
    s.waiting = deque()
    s.schedule()
    assert seen_steps[-1] == ("prefill", 8192)
    assert s.max_num_scheduled_tokens == 8192

    # 2. Both decoders (4) + running prefill: 2 capped prefills (2048) -> 4 decode steps (2*2).
    seen_steps.clear()
    decs = [
        FakeReq(f"d{i}", 2048, num_computed_tokens=2057, num_output_tokens=10)
        for i in range(1, 5)
    ]
    for d in decs:
        d.next_decode_eligible_step = 0
        d.num_output_placeholders = 0
    s.running = decs + [p1]
    s.waiting = deque([FakeReq("w1", 8192)])

    # First prefill step finishes p1 (still must count as prefill, not KV-full decode fallback!)
    s._finish_p1 = True
    s.schedule()
    assert seen_steps[-1] == ("prefill", 2048)
    assert s.max_num_scheduled_tokens == 8192
    assert getattr(s, "_q4s_pp_pf_steps", 0) == 1
    assert getattr(s, "_q4s_pp_dec_due", 0) == 0

    # Second prefill step triggers 4 decode steps (pp_size=2 * pp_decode_rounds=2).
    s.schedule()
    assert seen_steps[-1] == ("prefill", 2048)
    assert getattr(s, "_q4s_pp_dec_due", 0) == 4

    for _ in range(4):
        s.schedule()
        assert seen_steps[-1] == ("decode", 8192)
    assert getattr(s, "_q4s_pp_dec_due", 0) == 0

    # Next step returns to bounded prefill, and KV-pressure recursion awards a decode burst.
    s._trigger_kv_full = True
    s.schedule()
    assert seen_steps[-2:] == [("prefill", 2048), ("decode", 2048)]
    assert s.max_num_scheduled_tokens == 8192
    assert getattr(s, "_q4s_pp_dec_due", 0) == 3
