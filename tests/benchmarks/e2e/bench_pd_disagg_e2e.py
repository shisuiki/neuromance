#!/usr/bin/env python3
"""Comprehensive End-to-End Integration & Benchmark Suite for Disagg P (4090) + PP2-D (8x V100).

Tests and benchmarks the live `neuromance-router` PD endpoint (`http://127.0.0.1:8020` by default):
  1. Exact greedy parity (math, code, reasoning, needle-in-haystack @ 8K/16K/32K/64K)
  2. Exact block-size (2048) & compress_ratio (4) boundary lengths (100, 2047..2049, 4095..4097)
  3. Tool calls (`qwen3_coder`) + Thinking (`qwen3`), both streaming SSE & non-streaming
  4. Multimodal Vision (`P` encodes image -> `PP2-D` decodes text with `DECODE_ONLY_NO_VIT=1`)
  5. `/v1/completions` + `max_tokens=1` Stage-1-only fastpath
  6. Multi-turn prefix reuse (8K Turn 1 -> +512 Turn 2 -> +512 Turn 3) & /dev/shm leak check
  7. Cold prefill TTFT + handoff breakdown (2K, 8K, 16K, 32K, 64K)
  8. High-concurrency decode sweep (B = 1, 4, 8, 16, 24, 32, 48)
  9. Mixed workload (`mixed_14dec_2x8Kpf`): 14 active decoders + bursty 8K prefills (zero-bubble ITL!)
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[dict[str, Any], dict[str, str], float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        body = json.loads(resp.read().decode("utf-8"))
    return body, hdrs, (time.perf_counter() - t0) * 1000.0


def post_sse(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    t_first: float | None = None
    chunk_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    hdrs: dict[str, str] = {}

    p = dict(payload)
    p["stream"] = True
    p.setdefault("stream_options", {"include_usage": True})
    req = urllib.request.Request(
        url,
        data=json.dumps(p).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            if not data_str:
                continue
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta")
            if isinstance(delta, dict):
                ct = delta.get("content") or ""
                rt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tcs = delta.get("tool_calls") or []
                if ct or rt or tcs:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunk_times.append(now)
                if ct:
                    content_parts.append(ct)
                if rt:
                    reasoning_parts.append(rt)
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    entry = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]
            elif "text" in c0:
                txt = c0.get("text") or ""
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunk_times.append(now)
                    content_parts.append(txt)

    t_end = time.perf_counter()
    itls = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    return {
        "ttft_ms": ((t_first - t0) * 1000.0) if t_first is not None else (t_end - t0) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
        "itls_ms": itls,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
        "usage": usage or {},
        "finish_reason": finish_reason,
        "headers": hdrs,
    }


def make_filler_tokens(target_tokens: int, seed_tag: str = "alpha") -> str:
    # ~10 tokens per sentence ("Sentence 00001 alpha: the quick brown fox jumps over the lazy dog.\n")
    lines = []
    n_lines = max(1, target_tokens // 14)
    for i in range(n_lines):
        lines.append(f"Record {i:05d} ({seed_tag}): systems measure throughput latency bandwidth cache.\n")
    return "".join(lines)


def make_test_image_b64() -> str:
    from PIL import Image

    img = Image.new("RGB", (128, 128), (0, 0, 255))
    for y in range(32, 96):
        for x in range(32, 96):
            img.putpixel((x, y), (255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_functional_tests(base: str, model: str, shm_dir: str) -> None:
    chat_url = f"{base}/v1/chat/completions"
    comp_url = f"{base}/v1/completions"

    print("\n=== TEST 1: Basic Greedy Correctness (Non-Stream + Stream) ===")
    prompts = [
        ("math", "Compute 17 * 23. Answer with only the integer.", "391"),
        ("code", "Write a one-line Python function `def sq(x):` returning x*x. No explanation.", "sq"),
        ("reason", "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost? Give the final answer in cents.", "5"),
    ]
    for name, q, expect in prompts:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": q}],
            "temperature": 0.0,
            "max_tokens": 192,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r_ns, h_ns, ms_ns = post_json(chat_url, payload)
        r_st = post_sse(chat_url, payload)
        txt_ns = r_ns["choices"][0]["message"]["content"]
        txt_st = r_st["content"]
        prefix_match = txt_ns[:64] == txt_st[:64]
        ok = (expect in txt_ns) and (expect in txt_st) and prefix_match and h_ns.get("x-pd-mode") == "disagg"
        print(
            f"  [{name:6s}] ok={ok} mode={h_ns.get('x-pd-mode')} p_ms={h_ns.get('x-pd-prefill-ms')} "
            f"ns={ms_ns:.1f}ms st_ttft={r_st['ttft_ms']:.1f}ms | match_prefix={prefix_match} | out={txt_ns[:80]!r}"
        )
        assert ok, f"Test 1 failed for {name}: ns={txt_ns!r} st={txt_st!r} hdrs={h_ns}"

    print("\n=== TEST 2: Exact Block (2048) & Compress-Ratio (4) Boundary Lengths ===")
    # Probe prompt lengths near 100, 2047, 2048, 2049, 4095, 4096, 4097 by adjusting single-token padding.
    # Tokenize via router /tokenize to hit EXACT lengths!
    for target_len in (100, 2047, 2048, 2049, 4095, 4096, 4097):
        code = f"K{target_len}Z"
        base_msg = f"Secret passkey is {code}. Remember it.\n"
        tail_msg = "\nRepeat the exact secret passkey only."
        # Binary-search number of " a" repetitions so tokenized chat prompt hits target_len exact!
        lo, hi = 0, target_len + 100
        best_pad = 0
        best_len = 0
        for _ in range(16):
            mid = (lo + hi) // 2
            content = base_msg + (" ok" * mid) + tail_msg
            tok_r, _, _ = post_json(
                f"{base}/tokenize",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                    "add_generation_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            cnt = int(tok_r["count"])
            best_pad, best_len = mid, cnt
            if cnt == target_len:
                break
            elif cnt < target_len:
                lo = mid + 1
            else:
                hi = mid - 1
        content = base_msg + (" ok" * best_pad) + tail_msg
        r, h, ms = post_json(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0,
                "max_tokens": 24,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        ans = r["choices"][0]["message"]["content"]
        ptok = r["usage"]["prompt_tokens"]
        ok = code in ans
        print(
            f"  [L={ptok:4d} (mod2048={ptok%2048:4d}, mod4={ptok%4})] ok={ok} mode={h.get('x-pd-mode')} "
            f"p_ms={h.get('x-pd-prefill-ms')} tot={ms:.1f}ms | out={ans[:50]!r}"
        )
        assert ok, f"Boundary test L={ptok} failed: expected {code}, got {ans!r}"

    print("\n=== TEST 3: Long-Context Needle-in-Haystack (8K, 16K, 32K, 64K) ===")
    for target_k in (8, 16, 32, 64):
        needle = f"BLUE-FALCON-{target_k * 113}"
        half = make_filler_tokens(target_k * 500, f"n{target_k}a")
        half2 = make_filler_tokens(target_k * 500, f"n{target_k}b")
        prompt = f"{half}\nCRITICAL FACT: The vault authorization token is {needle}.\n{half2}\nWhat is the vault authorization token? Reply with ONLY the token."
        res = post_sse(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        ptok = res["usage"].get("prompt_tokens", 0)
        ok = needle in res["content"]
        p_ms = float(res["headers"].get("x-pd-prefill-ms", "0") or 0)
        handoff_ms = max(0.0, res["ttft_ms"] - p_ms)
        print(
            f"  [NIAH {target_k:2d}K | ptok={ptok:5d}] ok={ok} ttft={res['ttft_ms']:6.1f}ms "
            f"(P={p_ms:6.1f}ms, handoff+1st={handoff_ms:5.1f}ms) eff_tps={ptok/(res['ttft_ms']/1000.0):8.1f} | out={res['content'][:40]!r}"
        )
        assert ok, f"NIAH {target_k}K failed: expected {needle}, got {res['content']!r}"

    print("\n=== TEST 4: Thinking (`qwen3`) + Tool Call (`qwen3_coder`) Stream & Non-Stream ===")
    tool_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the current weather in Tokyo?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    r_tns, h_tns, ms_tns = post_json(chat_url, tool_payload)
    m_tns = r_tns["choices"][0]["message"]
    r_tst = post_sse(chat_url, tool_payload)
    ok_ns = bool(m_tns.get("tool_calls")) and "Tokyo" in json.dumps(m_tns["tool_calls"])
    ok_st = bool(r_tst["tool_calls"]) and "Tokyo" in json.dumps(r_tst["tool_calls"])
    print(
        f"  [non-stream] ok={ok_ns} ({ms_tns:.1f}ms) tool_calls={m_tns.get('tool_calls')} "
        f"reasoning={(m_tns.get('reasoning_content') or m_tns.get('reasoning') or '')[:60]!r}"
    )
    print(
        f"  [streaming ] ok={ok_st} (ttft={r_tst['ttft_ms']:.1f}ms) tool_calls={r_tst['tool_calls']} "
        f"reasoning={r_tst['reasoning'][:60]!r}"
    )
    assert ok_ns and ok_st, f"Tool/thinking test failed: ns={m_tns} st={r_tst}"

    print("\n=== TEST 5: Multimodal Vision (P encodes ViT -> PP2-D decodes WITHOUT ViT!) ===")
    b64 = make_test_image_b64()
    vis_payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {
                        "type": "text",
                        "text": "What color is the square in the center and what color is the background? Answer in one short sentence.",
                    },
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 48,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    rv_ns, hv_ns, msv_ns = post_json(chat_url, vis_payload)
    rv_st = post_sse(chat_url, vis_payload)
    v_ns = rv_ns["choices"][0]["message"]["content"]
    v_st = rv_st["content"]
    ok_v = ("red" in v_ns.lower() and "blue" in v_ns.lower()) and (v_ns == v_st)
    print(
        f"  [vision] ok={ok_v} mode={hv_ns.get('x-pd-mode')} ptok={rv_ns['usage']['prompt_tokens']} "
        f"ns={msv_ns:.1f}ms st_ttft={rv_st['ttft_ms']:.1f}ms | out={v_ns!r}"
    )
    assert ok_v, f"Vision PD test failed: ns={v_ns!r} st={v_st!r}"

    print("\n=== TEST 6: /v1/completions + Stage-1-Only max_tokens=1 ===")
    rc1, hc1, _ = post_json(
        comp_url,
        {"model": model, "prompt": "The capital of France is", "temperature": 0.0, "max_tokens": 1},
    )
    rc2, hc2, _ = post_json(
        comp_url,
        {"model": model, "prompt": "The capital of France is", "temperature": 0.0, "max_tokens": 12},
    )
    rc2_st = post_sse(
        comp_url,
        {"model": model, "prompt": "The capital of France is", "temperature": 0.0, "max_tokens": 12},
    )
    t1 = rc1["choices"][0]["text"]
    t2 = rc2["choices"][0]["text"]
    print(
        f"  [max_tokens=1 ] mode={hc1.get('x-pd-mode')} text={t1!r}\n"
        f"  [max_tokens=12] mode={hc2.get('x-pd-mode')} text={t2!r} stream_match={t2 == rc2_st['content']}"
    )
    assert hc1.get("x-pd-mode") == "stage1-only"
    assert "Paris" in t2 and t2 == rc2_st["content"]

    print("\n=== TEST 7: Multi-Turn Prefix Reuse (8K -> +512 -> +512) & /dev/shm Leak Check ===")
    sys_ctx = make_filler_tokens(8200, "mt_shared") + "\nPROJECT CODENAME: HYPERION-7741.\n"
    msgs = [{"role": "user", "content": sys_ctx + "Confirm you read the document with 'READY'."}]
    t1_r = post_sse(chat_url, {"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}})
    msgs.append({"role": "assistant", "content": t1_r["content"]})
    msgs.append({"role": "user", "content": make_filler_tokens(500, "mt_t2") + "What is the PROJECT CODENAME? Reply with ONLY the codename."})
    t2_r = post_sse(chat_url, {"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": 24, "chat_template_kwargs": {"enable_thinking": False}})
    msgs.append({"role": "assistant", "content": t2_r["content"]})
    msgs.append({"role": "user", "content": make_filler_tokens(500, "mt_t3") + "Repeat the PROJECT CODENAME once more."})
    t3_r = post_sse(chat_url, {"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": 24, "chat_template_kwargs": {"enable_thinking": False}})
    print(
        f"  Turn 1 (cold 8K): ttft={t1_r['ttft_ms']:6.1f}ms p_ms={t1_r['headers'].get('x-pd-prefill-ms')} out={t1_r['content'][:40]!r}\n"
        f"  Turn 2 (+512   ): ttft={t2_r['ttft_ms']:6.1f}ms p_ms={t2_r['headers'].get('x-pd-prefill-ms')} out={t2_r['content'][:40]!r}\n"
        f"  Turn 3 (+512   ): ttft={t3_r['ttft_ms']:6.1f}ms p_ms={t3_r['headers'].get('x-pd-prefill-ms')} out={t3_r['content'][:40]!r}"
    )
    assert "HYPERION-7741" in t2_r["content"] and "HYPERION-7741" in t3_r["content"]

    time.sleep(0.2)
    leftover = [p.name for p in Path(shm_dir).glob("pd_*")] if Path(shm_dir).is_dir() else []
    print(f"  /dev/shm leftover pd_* slots: {len(leftover)} ({leftover[:5]})")
    assert len(leftover) == 0, f"Leaked /dev/shm slots: {leftover}"
    print("\nALL 7 FUNCTIONAL INTEGRATION TESTS PASSED!")


def run_perf_benchmarks(base: str, model: str) -> None:
    chat_url = f"{base}/v1/chat/completions"

    print("\n=== BENCH 1: Cold Prefill TTFT + Handoff Breakdown (2K..64K) ===")
    for k in (2, 8, 16, 32, 64):
        prompt = make_filler_tokens(k * 1000, f"cold_{k}k_{int(time.time())}") + "\nWrite a short summary."
        res = post_sse(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 16,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        ptok = res["usage"].get("prompt_tokens", k * 1000)
        p_ms = float(res["headers"].get("x-pd-prefill-ms", "0") or 0)
        ho_ms = max(0.0, res["ttft_ms"] - p_ms)
        print(
            f"  L={ptok:5d}: TTFT={res['ttft_ms']:6.1f}ms (P={p_ms:6.1f}ms, handoff+1st={ho_ms:5.1f}ms) "
            f"-> {ptok/(res['ttft_ms']/1000.0):8.1f} tok/s"
        )

    print("\n=== BENCH 2: High-Concurrency Pure Decode Sweep (B = 1, 4, 8, 16, 24, 32, 48) ===")
    for B in (1, 4, 8, 16, 24, 32, 48):
        def _one(i: int) -> dict[str, Any]:
            return post_sse(
                chat_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"Worker {i}: write a detailed technical essay on distributed hash tables and consensus protocols."}],
                    "temperature": 0.7,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
            results = list(ex.map(_one, range(B)))
        wall = time.perf_counter() - t0
        tot_out = sum(int(r["usage"].get("completion_tokens", 0)) for r in results)
        ttfts = [r["ttft_ms"] for r in results]
        all_itls = [x for r in results for x in r["itls_ms"]]
        p50_itl = statistics.median(all_itls) if all_itls else 0.0
        agg_tps = tot_out / wall
        per_user = agg_tps / B
        print(
            f"  B={B:2d}: agg={agg_tps:7.1f} tok/s ({per_user:5.1f} tok/s/user) | "
            f"TTFT p50={statistics.median(ttfts):5.1f}ms p95={sorted(ttfts)[int(0.95*(B-1))]:5.1f}ms | "
            f"chunk_ITL p50={p50_itl:4.1f}ms | wall={wall:.2f}s"
        )

    print("\n=== BENCH 3: Mixed Workload (`mixed_14dec_2x8Kpf`: 14 Decoders + Bursty 8K Prefills) ===")
    # 14 continuous decoders generating 512 tokens while 2 workers repeatedly fire cold 8K prefills!
    stop_pf = False
    pf_ttfts: list[float] = []

    def _dec_worker(i: int) -> dict[str, Any]:
        return post_sse(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": f"Decoder {i}: write a long thorough implementation of a B+ tree with concurrency control in Rust."}],
                "temperature": 0.7,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def _pf_worker(wid: int) -> None:
        k = 0
        while not stop_pf:
            k += 1
            prompt = make_filler_tokens(8100, f"mixpf_{wid}_{k}_{int(time.time()*1000)}") + "\nGive a 1-sentence summary."
            try:
                r = post_sse(
                    chat_url,
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 16,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                pf_ttfts.append(r["ttft_ms"])
            except Exception as e:
                print(f"  [pf_worker {wid} err]: {e}")

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        dec_futs = [ex.submit(_dec_worker, i) for i in range(14)]
        time.sleep(0.5)
        pf_futs = [ex.submit(_pf_worker, w) for w in range(2)]
        dec_res = [f.result() for f in dec_futs]
        stop_pf = True
        for f in pf_futs:
            f.result()
    wall = time.perf_counter() - t0
    dec_toks = sum(int(r["usage"].get("completion_tokens", 0)) for r in dec_res)
    dec_itls = sorted(x for r in dec_res for x in r["itls_ms"])
    p50 = dec_itls[len(dec_itls) // 2] if dec_itls else 0.0
    p95 = dec_itls[int(0.95 * len(dec_itls))] if dec_itls else 0.0
    p99 = dec_itls[int(0.99 * len(dec_itls))] if dec_itls else 0.0
    max_itl = dec_itls[-1] if dec_itls else 0.0
    print(
        f"  mixed_14dec_2x8Kpf: dec_agg={dec_toks/wall:7.1f} tok/s ({dec_toks/wall/14:5.1f}/user) | "
        f"dec_ITL p50={p50:4.1f}ms p95={p95:4.1f}ms p99={p99:5.1f}ms max={max_itl:5.1f}ms | "
        f"8K_prefills_done={len(pf_ttfts)} pf_TTFT_p50={(statistics.median(pf_ttfts) if pf_ttfts else 0):.1f}ms"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8020")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--shm-dir", default="/dev/shm/honeycomb_pd")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--only-perf", action="store_true")
    args = ap.parse_args()

    if not args.only_perf:
        run_functional_tests(args.base, args.model, args.shm_dir)
    if not args.skip_perf:
        run_perf_benchmarks(args.base, args.model)


if __name__ == "__main__":
    main()
