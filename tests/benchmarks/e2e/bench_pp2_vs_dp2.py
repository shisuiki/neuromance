#!/usr/bin/env python3
"""Apples-to-apples benchmark harness: Live DP2xEP4 vs Contiguous PP2xTP4 on 8x V100-16GB.

Measures:
  1. Single-user latency & cold TTFT:
     - b1_short_T00 (L~64, max_tokens=256, T=0.0)
     - b1_long_T07 (L~28K primed, max_tokens=256, T=0.7, top_p=0.95, top_k=20)
     - ttft_cold_8k / ttft_cold_16k / ttft_cold_32k (100% uncached cold prompts)
  2. Dual-board swarm steady-state decode (L~30K, ~85% shared prefix + ~4K unique suffix):
     - swarm_T07_B4, B8, B16, B24, B32 (+ optional B48/B64 on PP2)
     - greedy_T00_B16
  3. Mixed prefill + decode interference:
     - mixed_14dec_2x8Kpf (14 active L~28K decoders + 2 injected cold 8K prefills)
  4. High-concurrency unique-context KV capacity stress (0% shared prefix):
     - unique_B16_40k (~640K active KV tokens)
     - unique_B32_72k (~2.30M active KV tokens — crosses DP2's 2.11M GPU KV cliff!)
     - optional unique_B48_64k (~3.07M active KV tokens — PP2-only high-C showcase)

Scrapes Prometheus /metrics across all backend URLs (e.g. :8011,:8012 for DP2 or :8021 for PP2)
for exact draft acceptance (tau), preemptions, peak KV usage %, and peak waiting queue.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from typing import Any

import aiohttp


def make_text_block(seed_idx: int, approx_tokens: int) -> str:
    """Generate realistic, high-entropy code+prose text (~3.7 chars/tok, unique per seed)."""
    chunks: list[str] = []
    templates = [
        (
            "def compute_shard_schedule_{k}(blocks, capacity, stride={s}):\n"
            '    """Balance KV cache pages across worker shard {k} with hysteresis."""\n'
            "    acc = 0.0\n"
            "    out = []\n"
            "    for idx, blk in enumerate(blocks):\n"
            "        weight = (blk.tokens * 0.875 + blk.ref_count * 12.5) / max(1, capacity)\n"
            "        if (idx + {k}) % stride == 0 and weight > 0.35:\n"
            "            out.append((blk.page_id, round(weight, 4), blk.layer_group))\n"
            "            acc += weight\n"
            "    return out, acc\n\n"
        ),
        (
            "// Module {k}: Async SSE tool router & incremental AST diff tracker\n"
            "export class AgentWorkspace_{k} {{\n"
            "  private pendingEdits = new Map<string, number>();\n"
            "  constructor(private readonly zoneId: string, private readonly budget = {b}) {{}}\n"
            "  applyPatch(file: string, deltaLines: number, hash: string): boolean {{\n"
            "    const prev = this.pendingEdits.get(file) ?? 0;\n"
            "    if (prev + deltaLines > this.budget) return false;\n"
            "    this.pendingEdits.set(file, prev + deltaLines);\n"
            "    return hash.startsWith('{h}');\n"
            "  }}\n"
            "}}\n\n"
        ),
        (
            "### Architecture Note {k} (Rev {r})\n"
            "In high-concurrency agentic coding bursts (B=8..32), speculative verifier steps "
            "balance NVLink collective latency, sparse key sieving, deduplicated Host-UVA "
            "refinement gathers, and KV cache headroom across concurrent sessions. Component {k} "
            "tracks shard latency percentiles (p50={p50}ms, p95={p95}ms) and triggers adaptive "
            "chunking whenever prompt size exceeds {kb}KB.\n\n"
        ),
        (
            "__device__ __forceinline__ float warp_reduce_score_{k}(float val, int lane) {{\n"
            "    #pragma unroll\n"
            "    for (int off = 16; off > 0; off >>= 1)\n"
            "        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));\n"
            "    return val + float((lane + {k}) & 7) * 1e-4f;\n"
            "}}\n\n"
        ),
    ]
    target_chars = int(approx_tokens * 3.7)
    cur = 0
    step = 0
    while cur < target_chars:
        k = seed_idx * 100003 + step
        t = templates[step % len(templates)]
        piece = t.format(
            k=k,
            s=(step % 7) + 2,
            b=128 + (k % 512),
            h=f"{(k * 2654435761) & 0xFFFF:04x}",
            r=(step % 19) + 1,
            p50=24 + (k % 37),
            p95=48 + (k % 91),
            kb=16 + (k % 64),
        )
        chunks.append(piece)
        cur += len(piece)
        step += 1
    return "".join(chunks)


def check_coherence(text: str, min_chars: int = 30) -> tuple[bool, str]:
    """Detect token repetition collapse or empty/garbage generations."""
    s = text.strip()
    if len(s) < min_chars:
        return False, f"too_short({len(s)})"
    words = s.split()
    if len(words) >= 20:
        trigrams = list(zip(words, words[1:], words[2:]))
        if trigrams:
            top_tri, top_cnt = Counter(trigrams).most_common(1)[0]
            ratio = top_cnt / len(trigrams)
            if ratio > 0.35 and top_cnt >= 8:
                return False, f"trigram_loop({top_tri}:{top_cnt}/{len(trigrams)})"
    if re.search(r"(.)\1{25,}", s):
        return False, "char_run_loop"
    if re.search(r"\b(\w{1,4})\b(?:\s+\1\b){10,}", s):
        return False, "token_loop"
    return True, "ok"


async def scrape_metrics_one(
    session: aiohttp.ClientSession, base_url: str
) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        async with session.get(
            f"{base_url}/metrics", timeout=aiohttp.ClientTimeout(total=5)
        ) as r:
            if r.status != 200:
                return out
            txt = await r.text()
    except Exception:
        return out
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(
            r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+0-9.eE]+)$",
            line.strip(),
        )
        if m:
            try:
                out[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return out


async def scrape_metrics_all(
    session: aiohttp.ClientSession, metrics_urls: list[str]
) -> list[dict[str, float]]:
    return await asyncio.gather(
        *(scrape_metrics_one(session, u) for u in metrics_urls)
    )


def _matches_metric(key: str, name: str) -> bool:
    return key == name or key.startswith(name + "{")


def sum_metric_prefix(snapshots: list[dict[str, float]], prefix: str) -> float:
    total = 0.0
    for snap in snapshots:
        for k, v in snap.items():
            if _matches_metric(k, prefix):
                total += v
    return total


def max_metric_prefix(snapshots: list[dict[str, float]], prefix: str) -> float:
    best = 0.0
    for snap in snapshots:
        for k, v in snap.items():
            if _matches_metric(k, prefix) and v > best:
                best = v
    return best


def metric_delta(
    m0: list[dict[str, float]], m1: list[dict[str, float]], prefix: str
) -> float:
    return sum_metric_prefix(m1, prefix) - sum_metric_prefix(m0, prefix)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = min(len(sv) - 1, max(0, int(math.ceil(p / 100.0 * len(sv))) - 1))
    return sv[idx]


async def run_one_stream(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    req_id: str,
    delay_s: float = 0.0,
    min_coh_chars: int = 30,
) -> dict[str, Any]:
    if delay_s > 0:
        await asyncio.sleep(delay_s)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if temperature > 0:
        payload["top_p"] = top_p
        payload["top_k"] = top_k

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    chunk_itls: list[float] = []
    text_parts: list[str] = []
    reason_parts: list[str] = []
    usage: dict[str, Any] = {}
    err: str | None = None

    try:
        async with session.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=600),
        ) as resp:
            if resp.status != 200:
                err = f"HTTP {resp.status}: {(await resp.text())[:240]}"
            else:
                buf = b""
                async for raw in resp.content.iter_any():
                    buf += raw
                    while b"\n" in buf:
                        line_b, buf = buf.split(b"\n", 1)
                        line = line_b.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("usage"):
                            usage = obj["usage"]
                        choices = obj.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            c = delta.get("content") or ""
                            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            if c or rc:
                                now = time.perf_counter()
                                if first_tok_t is None:
                                    first_tok_t = now
                                else:
                                    chunk_itls.append((now - last_tok_t) * 1000.0)
                                last_tok_t = now
                                if c:
                                    text_parts.append(c)
                                if rc:
                                    reason_parts.append(rc)
    except Exception as e:
        err = repr(e)

    t1 = time.perf_counter()
    full_text = "".join(reason_parts) + "\n" + "".join(text_parts)
    if err:
        ok_coh, coh_reason = False, err
    elif max_tokens <= 24:
        ok_coh = len(full_text.strip()) >= 4
        coh_reason = "ok" if ok_coh else f"too_short({len(full_text.strip())})"
    else:
        ok_coh, coh_reason = check_coherence(full_text, min_chars=min_coh_chars)

    comp_toks = int(usage.get("completion_tokens", 0) or 0)
    prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
    cached_toks = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    )
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else (t1 - t0) * 1000.0
    decode_s = (t1 - first_tok_t) if first_tok_t else max(1e-6, t1 - t0)
    return {
        "req_id": req_id,
        "err": err,
        "ok": ok_coh,
        "coh_reason": coh_reason,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": ttft_ms,
        "total_s": t1 - t0,
        "decode_s": decode_s,
        "first_tok_t": first_tok_t,
        "last_tok_t": last_tok_t,
        "per_user_tps": (comp_toks - 1) / max(1e-6, decode_s) if comp_toks > 1 else 0.0,
        "chunk_itls": chunk_itls,
        "sample": full_text.strip().replace("\n", " ")[:140],
    }


async def monitor_metrics(
    session: aiohttp.ClientSession,
    metrics_urls: list[str],
    stop_event: asyncio.Event,
    state: dict[str, float],
) -> None:
    while not stop_event.is_set():
        snaps = await scrape_metrics_all(session, metrics_urls)
        kv_max = max_metric_prefix(snaps, "vllm:kv_cache_usage_perc")
        kv_avg = (
            sum_metric_prefix(snaps, "vllm:kv_cache_usage_perc") / max(1, len(snaps))
        )
        wait_sum = sum_metric_prefix(snaps, "vllm:num_requests_waiting")
        run_sum = sum_metric_prefix(snaps, "vllm:num_requests_running")
        if kv_max > state["peak_kv_max"]:
            state["peak_kv_max"] = kv_max
        if kv_avg > state["peak_kv_avg"]:
            state["peak_kv_avg"] = kv_avg
        if wait_sum > state["peak_waiting"]:
            state["peak_waiting"] = wait_sum
        if run_sum > state["peak_running"]:
            state["peak_running"] = run_sum
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=0.5)
        except asyncio.TimeoutError:
            pass


async def run_batch_case(
    session: aiohttp.ClientSession,
    base_url: str,
    metrics_urls: list[str],
    model: str,
    name: str,
    requests_spec: list[dict[str, Any]],
    *,
    prime_msgs: list[dict[str, Any]] | None = None,
    prime_count: int = 1,
) -> dict[str, Any]:
    if prime_msgs is not None:
        # On DP2, priming twice (or concurrently) warms both DP replicas' prefix caches.
        for pi in range(prime_count):
            await run_one_stream(
                session,
                base_url,
                model,
                prime_msgs,
                4,
                0.0,
                1.0,
                -1,
                f"prime_{pi}",
                min_coh_chars=1,
            )

    m0 = await scrape_metrics_all(session, metrics_urls)
    mon_state = {
        "peak_kv_max": 0.0,
        "peak_kv_avg": 0.0,
        "peak_waiting": 0.0,
        "peak_running": 0.0,
    }
    stop_ev = asyncio.Event()
    mon_task = asyncio.create_task(
        monitor_metrics(session, metrics_urls, stop_ev, mon_state)
    )

    t_start = time.perf_counter()
    tasks = [
        run_one_stream(
            session,
            base_url,
            model,
            spec["messages"],
            spec["max_tokens"],
            spec["temperature"],
            spec.get("top_p", 0.95),
            spec.get("top_k", 20),
            spec["req_id"],
            delay_s=spec.get("delay_s", 0.0),
        )
        for spec in requests_spec
    ]
    results = await asyncio.gather(*tasks)
    t_wall = time.perf_counter() - t_start

    stop_ev.set()
    await mon_task
    m1 = await scrape_metrics_all(session, metrics_urls)

    dec_results = [r for r in results if not r["req_id"].startswith("inj_")]
    inj_results = [r for r in results if r["req_id"].startswith("inj_")]

    tot_comp = sum(r["completion_tokens"] for r in dec_results)
    tot_prompt = sum(r["prompt_tokens"] for r in dec_results)
    tot_cached = sum(r["cached_tokens"] for r in dec_results)
    all_itls = [x for r in dec_results for x in r["chunk_itls"]]
    ttfts = [r["ttft_ms"] for r in dec_results]
    per_user = [r["per_user_tps"] for r in dec_results if r["ok"]]
    bad = [r for r in results if not r["ok"]]

    # Exact steady-state decode window: from earliest first-token to latest last-token
    first_ts = [r["first_tok_t"] for r in dec_results if r["first_tok_t"] is not None]
    last_ts = [r["last_tok_t"] for r in dec_results if r["last_tok_t"] is not None]
    if first_ts and last_ts:
        dec_window_s = max(1e-6, max(last_ts) - min(first_ts))
    else:
        dec_window_s = max(1e-6, t_wall)
    # Also compute exact sum of per-user steady-state rates (removes staggered prefill tail)
    sum_user_tps = sum(per_user)
    agg_wall_tps = tot_comp / max(1e-6, t_wall)
    agg_dec_win_tps = max(0, tot_comp - len(dec_results)) / dec_window_s

    d_drafts = metric_delta(m0, m1, "vllm:spec_decode_num_drafts_total") or metric_delta(
        m0, m1, "vllm:spec_decode_num_drafts"
    )
    d_draft_toks = metric_delta(
        m0, m1, "vllm:spec_decode_num_draft_tokens_total"
    ) or metric_delta(m0, m1, "vllm:spec_decode_num_draft_tokens")
    d_acc_toks = metric_delta(
        m0, m1, "vllm:spec_decode_num_accepted_tokens_total"
    ) or metric_delta(m0, m1, "vllm:spec_decode_num_accepted_tokens")
    d_preempts = metric_delta(m0, m1, "vllm:num_preemptions_total")
    tau = (1.0 + d_acc_toks / d_drafts) if d_drafts > 0 else 1.0
    acc_pct = (100.0 * d_acc_toks / d_draft_toks) if d_draft_toks > 0 else 0.0

    rec: dict[str, Any] = {
        "name": name,
        "batch_size": len(dec_results),
        "wall_s": round(t_wall, 2),
        "prompt_toks_avg": round(tot_prompt / max(1, len(dec_results)), 1),
        "prompt_toks_total": tot_prompt,
        "cache_hit_pct": round(100.0 * tot_cached / max(1, tot_prompt), 1),
        "comp_toks_total": tot_comp,
        "agg_wall_tps": round(agg_wall_tps, 1),
        "agg_dec_win_tps": round(agg_dec_win_tps, 1),
        "sum_user_tps": round(sum_user_tps, 1),
        "user_tps_med": round(statistics.median(per_user) if per_user else 0.0, 1),
        "user_tps_p10": round(pct(per_user, 10), 1),
        "ttft_p50_ms": round(pct(ttfts, 50), 1),
        "ttft_p95_ms": round(pct(ttfts, 95), 1),
        "ttft_max_ms": round(max(ttfts) if ttfts else 0.0, 1),
        "itl_p50_ms": round(pct(all_itls, 50), 1),
        "itl_p95_ms": round(pct(all_itls, 95), 1),
        "itl_max_ms": round(max(all_itls) if all_itls else 0.0, 1),
        "tau": round(tau, 2),
        "acc_pct": round(acc_pct, 1),
        "preemptions": int(round(d_preempts)),
        "peak_kv_max_pct": round(mon_state["peak_kv_max"] * 100.0, 1),
        "peak_kv_avg_pct": round(mon_state["peak_kv_avg"] * 100.0, 1),
        "peak_waiting": int(round(mon_state["peak_waiting"])),
        "peak_running": int(round(mon_state["peak_running"])),
        "bad": len(bad),
        "total_reqs": len(results),
    }
    if inj_results:
        rec["inj_ttft_ms"] = [round(r["ttft_ms"], 1) for r in inj_results]
        rec["inj_ttft_p50_ms"] = round(pct([r["ttft_ms"] for r in inj_results], 50), 1)

    inj_str = (
        f" | inj_TTFT={rec['inj_ttft_ms']}ms" if "inj_ttft_ms" in rec else ""
    )
    print(
        f"[{name:20s}] B={rec['batch_size']:2d} ctx~{rec['prompt_toks_avg']:7.0f} "
        f"hit={rec['cache_hit_pct']:4.1f}% | sum_u={rec['sum_user_tps']:6.1f} "
        f"dec_win={rec['agg_dec_win_tps']:6.1f} wall={rec['agg_wall_tps']:6.1f} tok/s "
        f"(user={rec['user_tps_med']:5.1f}) | TTFT p50={rec['ttft_p50_ms']:6.0f} "
        f"p95={rec['ttft_p95_ms']:6.0f}ms | ITL p50={rec['itl_p50_ms']:4.1f} "
        f"p95={rec['itl_p95_ms']:5.1f} max={rec['itl_max_ms']:6.1f}ms | "
        f"tau={rec['tau']:.2f} | KV={rec['peak_kv_max_pct']:4.1f}% "
        f"preempt={rec['preemptions']} wait={rec['peak_waiting']} | "
        f"bad={rec['bad']}/{rec['total_reqs']}{inj_str}",
        flush=True,
    )
    if bad:
        for b in bad[:4]:
            print(f"   BAD {b['req_id']}: {b['coh_reason']} | {b['sample']}", flush=True)
    return rec


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument(
        "--metrics-urls",
        default="",
        help="Comma-separated Prometheus backend URLs (default: same as --url)",
    )
    ap.add_argument("--tag", default="run")
    ap.add_argument("--model", default="")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--swarm-batches", default="4,8,16,24,32")
    ap.add_argument("--run-b48-unique", action="store_true")
    ap.add_argument("--skip-unique", action="store_true")
    ap.add_argument("--skip-cold-ttft", action="store_true")
    ap.add_argument("--skip-mixed", action="store_true")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    metrics_urls = (
        [u.strip() for u in args.metrics_urls.split(",") if u.strip()]
        if args.metrics_urls
        else [args.url]
    )
    prime_count = max(1, len(metrics_urls))

    conn = aiohttp.TCPConnector(limit=128)
    async with aiohttp.ClientSession(connector=conn) as session:
        model = args.model
        if not model:
            async with session.get(f"{args.url}/v1/models") as r:
                data = await r.json()
                model = data["data"][0]["id"]
        print(
            f"=== Benchmark [{args.tag}] target={args.url} metrics={metrics_urls} model={model} ===",
            flush=True,
        )

        # Warmups (greedy + sampling)
        for wid, temp, tk in (("warm_g", 0.0, -1), ("warm_s", 0.7, 20)):
            await run_one_stream(
                session,
                args.url,
                model,
                [{"role": "user", "content": "Say hello in 5 words."}],
                16,
                temp,
                0.95,
                tk,
                wid,
                min_coh_chars=1,
            )

        summary: list[dict[str, Any]] = []
        s_off = args.seed_offset

        # ------------------------------------------------------------------
        # 1. Single-user short decode (B=1, L~64, T=0.0)
        # ------------------------------------------------------------------
        summary.append(
            await run_batch_case(
                session,
                args.url,
                metrics_urls,
                model,
                "b1_short_T00",
                [
                    {
                        "req_id": "b1s_0",
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "Write a concise, detailed explanation of how pipeline "
                                    "parallelism microbatching reduces bubble overhead in "
                                    "large language model serving, with formulas and a concrete example."
                                ),
                            }
                        ],
                        "max_tokens": args.max_tokens,
                        "temperature": 0.0,
                    }
                ],
            )
        )

        # ------------------------------------------------------------------
        # 2. Cold uncached long-context TTFT (B=1, L=8K, 16K, 32K)
        # ------------------------------------------------------------------
        if not args.skip_cold_ttft:
            for idx, l_tok in enumerate((8000, 16000, 32000)):
                txt = make_text_block(7000 + s_off + idx * 17, l_tok)
                summary.append(
                    await run_batch_case(
                        session,
                        args.url,
                        metrics_urls,
                        model,
                        f"ttft_cold_{l_tok // 1000}k",
                        [
                            {
                                "req_id": f"cold_{l_tok}",
                                "messages": [
                                    {"role": "system", "content": txt},
                                    {
                                        "role": "user",
                                        "content": "Summarize the top 2 latency risks in 2 short sentences.",
                                    },
                                ],
                                "max_tokens": 16,
                                "temperature": 0.0,
                            }
                        ],
                    )
                )

        # ------------------------------------------------------------------
        # 3. Single-user long-context decode (B=1, L~28K primed, T=0.7)
        # ------------------------------------------------------------------
        shared_prefix = make_text_block(42 + s_off, 24000)
        prime_msgs = [
            {"role": "system", "content": shared_prefix},
            {"role": "user", "content": "Acknowledge readiness in one word."},
        ]
        u_b1 = make_text_block(100 + s_off, 4000)
        summary.append(
            await run_batch_case(
                session,
                args.url,
                metrics_urls,
                model,
                "b1_long_T07",
                [
                    {
                        "req_id": "b1l_0",
                        "messages": [
                            {"role": "system", "content": shared_prefix},
                            {
                                "role": "user",
                                "content": (
                                    f"Agent task 0 context:\n{u_b1}\n\n"
                                    "Write a concise architectural review and concrete Python "
                                    "code snippet improving shard scheduler throughput."
                                ),
                            },
                        ],
                        "max_tokens": args.max_tokens,
                        "temperature": 0.7,
                        "top_p": 0.95,
                        "top_k": 20,
                    }
                ],
                prime_msgs=prime_msgs,
                prime_count=prime_count,
            )
        )

        # ------------------------------------------------------------------
        # 4. Dual-board swarm steady-state decode (L~28K, 85% shared prefix)
        # ------------------------------------------------------------------
        swarm_batches = [
            int(x) for x in args.swarm_batches.split(",") if x.strip()
        ]
        seed = 200 + s_off
        for b in swarm_batches:
            specs = []
            for i in range(b):
                uniq = make_text_block(seed + i, 4000)
                specs.append(
                    {
                        "req_id": f"sw_b{b}_{i}",
                        "messages": [
                            {"role": "system", "content": shared_prefix},
                            {
                                "role": "user",
                                "content": (
                                    f"Agent task {i} (batch B={b}):\n{uniq}\n\n"
                                    "Write a concise architectural review and concrete code "
                                    "patch fixing the top bottleneck in these modules."
                                ),
                            },
                        ],
                        "max_tokens": args.max_tokens,
                        "temperature": 0.7,
                        "top_p": 0.95,
                        "top_k": 20,
                    }
                )
            summary.append(
                await run_batch_case(
                    session,
                    args.url,
                    metrics_urls,
                    model,
                    f"swarm_T07_B{b}",
                    specs,
                )
            )
            seed += b + 10

        # Greedy B=16 steady-state comparison (no sampling variance)
        specs_g16 = []
        for i in range(16):
            uniq = make_text_block(seed + i, 4000)
            specs_g16.append(
                {
                    "req_id": f"g16_{i}",
                    "messages": [
                        {"role": "system", "content": shared_prefix},
                        {
                            "role": "user",
                            "content": (
                                f"Agent greedy task {i}:\n{uniq}\n\n"
                                "Write a concise code patch optimizing KV block eviction."
                            ),
                        },
                    ],
                    "max_tokens": args.max_tokens,
                    "temperature": 0.0,
                }
            )
        summary.append(
            await run_batch_case(
                session, args.url, metrics_urls, model, "greedy_T00_B16", specs_g16
            )
        )
        seed += 30

        # ------------------------------------------------------------------
        # 5. Mixed prefill + decode interference (14 decoders + 2 cold 8K prefills)
        # ------------------------------------------------------------------
        if not args.skip_mixed:
            specs_mix = []
            for i in range(14):
                uniq = make_text_block(seed + i, 4000)
                specs_mix.append(
                    {
                        "req_id": f"mix_dec_{i}",
                        "messages": [
                            {"role": "system", "content": shared_prefix},
                            {
                                "role": "user",
                                "content": (
                                    f"Agent mixed task {i}:\n{uniq}\n\n"
                                    "Provide a thorough analysis and implementation patch."
                                ),
                            },
                        ],
                        "max_tokens": args.max_tokens,
                        "temperature": 0.7,
                        "top_p": 0.95,
                        "top_k": 20,
                    }
                )
            for j in range(2):
                cold_8k = make_text_block(9000 + s_off + j * 31, 8000)
                specs_mix.append(
                    {
                        "req_id": f"inj_pf8k_{j}",
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    f"Fresh cold document {j}:\n{cold_8k}\n\n"
                                    "Summarize the 3 main points concisely."
                                ),
                            }
                        ],
                        "max_tokens": 64,
                        "temperature": 0.7,
                        "top_p": 0.95,
                        "top_k": 20,
                        "delay_s": 1.0 + 0.6 * j,
                    }
                )
            summary.append(
                await run_batch_case(
                    session, args.url, metrics_urls, model, "mixed_14dec_2x8Kpf", specs_mix
                )
            )
            seed += 30

        # ------------------------------------------------------------------
        # 6. High-concurrency UNIQUE-context KV stress (0% shared prefix!)
        # ------------------------------------------------------------------
        if not args.skip_unique:
            unique_cases: list[tuple[str, int, int, int]] = [
                ("unique_B16_40k", 16, 40000, 192),
                ("unique_B32_72k", 32, 72000, 192),
            ]
            if args.run_b48_unique:
                unique_cases.append(("unique_B48_64k", 48, 64000, 192))

            for cname, b_cnt, u_toks, mt in unique_cases:
                specs_u = []
                for i in range(b_cnt):
                    u_doc = make_text_block(20000 + s_off + seed + i * 7, u_toks)
                    specs_u.append(
                        {
                            "req_id": f"{cname}_{i}",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": (
                                        f"Unique session {i} codebase snapshot:\n{u_doc}\n\n"
                                        "Identify the 3 highest-impact bugs or bottlenecks "
                                        "in this codebase snapshot and propose fixes."
                                    ),
                                }
                            ],
                            "max_tokens": mt,
                            "temperature": 0.7,
                            "top_p": 0.95,
                            "top_k": 20,
                        }
                    )
                summary.append(
                    await run_batch_case(
                        session, args.url, metrics_urls, model, cname, specs_u
                    )
                )
                seed += b_cnt * 10 + 100

        if args.out_json:
            payload_out = {
                "tag": args.tag,
                "url": args.url,
                "metrics_urls": metrics_urls,
                "model": model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "results": summary,
            }
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(payload_out, f, indent=2)
            print(f"Saved JSON summary to {args.out_json}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
