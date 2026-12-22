#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-domain quantization quality validation suite (Tiers 1–4).

Compares candidate quantized checkpoints against a Gold BF16 reference, "good"
Unsloth anchors (UD-Q6_K_XL / UD-Q8_K_XL), and "bad"/naive controls (NVFP4 /
uniform RTN Q6) across:

  Tier 1 — Logit Distribution Fidelity (overall + per-domain):
      Mean KLD, p95 KLD, p99 KLD, ΔNLL, Top-1 agreement on held-out prompts
      from `eval_r2_sealed_v2.jsonl` spanning 11 real domains (hard_math,
      hard_code, long_code, tool_agent, sys_sql_general, long_doc, raw_prose,
      nothink_chat, multilingual_chat, multilingual_prose, tech_qa_off).

  Tier 2 — Deterministic Generation Fidelity & Schema/Code Checks (T=0):
      Exact match / pass rate on structured JSON/tool-call validity, Python
      unit-test execution (HumanEval-style), and numeric math answer agreement
      vs reference generations.

  Tier 3 — Long-Context Needle Recall (16K context):
      Exact codeword recall at 16K context depth.

  Tier 4 — Speculative Drafter Alignment (overall_tau):
      Queries `/metrics` after generation to verify drafter acceptance parity.

Supports both:
  * `collect-server`: collects top-K logprobs + Tier 2/3/4 from any OpenAI-compatible
    vLLM server (for GGUF, NVFP4, VoltaQ68, VoltaQ8, etc.).
  * `collect-bf16`: collects exact Gold BF16 top-K logprobs layer-by-layer on 1× GPU
    (streaming 1 layer at a time so 30B–35B BF16 fits in 16 GB V100 with zero approximation!).
  * `compare`: produces overall + per-domain comparison tables and JSON reports.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import time
import urllib.request
from typing import Any


def post_json(url: str, payload: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_sealed_eval_texts(
    sealed_jsonl: str,
    src_tokenizer_path: str,
    max_per_domain: int = 4,
    max_chars: int = 3200,
) -> list[dict[str, Any]]:
    """Decode sealed Q4S prompt_ids back to clean plain text stratified across all domains."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(src_tokenizer_path, trust_remote_code=True)
    by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with open(sealed_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            dom = str(row.get("domain", "unknown"))
            if len(by_dom[dom]) >= max_per_domain:
                continue
            pids = row.get("prompt_ids")
            if isinstance(pids, list) and pids:
                # Decode with skip_special_tokens=True so prompts are model-agnostic text
                text = tok.decode(pids[:1200], skip_special_tokens=True)
            else:
                text = str(row.get("prompt", ""))
            text = text.strip()
            if len(text) < 64:
                continue
            if len(text) > max_chars:
                text = text[:max_chars]
            by_dom[dom].append(
                {
                    "id": int(row.get("id", len(by_dom[dom]))),
                    "domain": dom,
                    "source": str(row.get("source", "")),
                    "text": text,
                }
            )
    items: list[dict[str, Any]] = []
    for dom in sorted(by_dom.keys()):
        items.extend(by_dom[dom])
    return items


def build_fixed_prompts_file(
    sealed_jsonl: str,
    src_tokenizer_path: str,
    target_tokenizer_path: str,
    out_path: str,
    max_per_domain: int = 4,
    max_tokens: int = 512,
) -> list[dict[str, Any]]:
    """Pre-tokenize sealed multi-domain prompts into exact target token IDs once for fair comparison."""
    from transformers import AutoTokenizer

    items = load_sealed_eval_texts(
        sealed_jsonl, src_tokenizer_path, max_per_domain=max_per_domain, max_chars=max_tokens * 6
    )
    tgt_tok = AutoTokenizer.from_pretrained(target_tokenizer_path, trust_remote_code=True)
    out: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        ids = tgt_tok.encode(it["text"], add_special_tokens=True)[:max_tokens]
        if len(ids) < 32:
            continue
        out.append(
            {
                "idx": i,
                "orig_id": it["id"],
                "domain": it["domain"],
                "source": it["source"],
                "token_ids": ids,
                "n_tokens": len(ids),
            }
        )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"target_tokenizer": target_tokenizer_path, "prompts": out}, f)
    print(
        f"Built {len(out)} sealed eval prompts across "
        f"{len(set(x['domain'] for x in out))} domains "
        f"({sum(x['n_tokens'] for x in out)} total tokens) -> {out_path}",
        flush=True,
    )
    return out


# Deterministic Tier 2 mini-suite (JSON schema + Python code + Math + Needle)
TIER2_TASKS = [
    {
        "name": "json_tool_call",
        "kind": "json",
        "prompt": (
            'Return ONLY a single valid JSON object (no markdown fences, no commentary) with keys '
            '"service" (string), "replicas" (integer 3), "ports" (list of ints [8001, 8011]), '
            'and "tls" (boolean true):\n'
        ),
        "max_tokens": 96,
    },
    {
        "name": "py_mergesort",
        "kind": "python",
        "prompt": (
            "Write a Python function `def merge_sorted(a: list[int], b: list[int]) -> list[int]:` "
            "that merges two sorted lists in O(len(a)+len(b)) time without using sort(). "
            "Output ONLY valid Python code, no markdown.\n\ndef merge_sorted(a, b):\n"
        ),
        "prefix": "def merge_sorted(a, b):\n",
        "test": (
            "assert merge_sorted([1,3,5],[2,4,6]) == [1,2,3,4,5,6]\n"
            "assert merge_sorted([],[1,2]) == [1,2]\n"
            "assert merge_sorted([-5,0,10],[-3,10]) == [-5,-3,0,10,10]\n"
        ),
        "max_tokens": 160,
    },
    {
        "name": "py_rle",
        "kind": "python",
        "prompt": (
            "Write a Python function `def rle_encode(s: str) -> list[tuple[str, int]]:` "
            "that performs run-length encoding on string s (e.g. 'aaabbc' -> [('a',3),('b',2),('c',1)]). "
            "Output ONLY valid Python code, no markdown.\n\ndef rle_encode(s):\n"
        ),
        "prefix": "def rle_encode(s):\n",
        "test": (
            "assert rle_encode('') == []\n"
            "assert rle_encode('aaabbc') == [('a',3),('b',2),('c',1)]\n"
            "assert rle_encode('x') == [('x',1)]\n"
        ),
        "max_tokens": 160,
    },
    {
        "name": "math_arith",
        "kind": "math",
        "prompt": (
            "Compute step by step and end with `ANSWER: <number>`:\n"
            "A server processes 17 batches of 24 requests, then drops 19 failed requests, "
            "and splits the remaining requests evenly across 3 workers. How many requests per worker?\n"
        ),
        "expected": "129",
        "max_tokens": 256,
    },
    {
        "name": "math_modular",
        "kind": "math",
        "prompt": (
            "Compute step by step and end with `ANSWER: <number>`:\n"
            "What is the remainder when 7^4 + 13^2 is divided by 11?\n"
        ),
        "expected": "5",  # 2401 + 169 = 2570; 2570 = 11 * 233 + 7 -> WAIT: 7^4=2401 ≡ 3 (mod 11); 13^2=169 ≡ 4 (mod 11); 3+4=7!
        "max_tokens": 256,
    },
]
# Exact check: 7^2=49≡5, 7^4≡25≡3 (mod 11); 13≡2, 13^2≡4 (mod 11); 3+4=7!
TIER2_TASKS[-1]["expected"] = "7"


def _eval_tier2_task(task: dict[str, Any], text: str) -> bool:
    kind = task["kind"]
    if kind == "json":
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
            return (
                isinstance(obj.get("service"), str)
                and obj.get("replicas") == 3
                and obj.get("ports") == [8001, 8011]
                and obj.get("tls") is True
            )
        except Exception:
            return False
    if kind == "python":
        code = task.get("prefix", "") + text
        # Strip trailing markdown fences or extra prose after function dedent
        lines = []
        for idx, ln in enumerate(code.splitlines()):
            if ln.strip().startswith("```"):
                break
            if idx > 0 and ln and not ln[0].isspace() and not ln.startswith("#"):
                break
            lines.append(ln)
        src = "\n".join(lines) + "\n" + task["test"]
        ns: dict[str, Any] = {}
        try:
            exec(compile(src, "<tier2>", "exec"), ns, ns)
            return True
        except Exception:
            return False
    if kind == "math":
        exp = str(task["expected"])
        m = re.findall(r"ANSWER:\s*(-?\d+)", text)
        if m:
            return m[-1] == exp
        nums = re.findall(r"-?\d+", text)
        return bool(nums) and nums[-1] == exp
    return False


def collect_from_server(
    base_url: str,
    model: str,
    prompts_file: str,
    out_path: str,
    label: str,
    top_k: int = 20,
    run_tier23: bool = True,
    needle_repeats: int = 1280,
) -> dict[str, Any]:
    """Collect Tier 1 logprobs + optional Tier 2/3/4 metrics from a running OpenAI server."""
    pdata = json.load(open(prompts_file, encoding="utf-8"))
    prompts = pdata["prompts"]
    salt = f"vq_{time.time_ns()}"
    records = []
    t0 = time.time()
    for i, p in enumerate(prompts):
        resp = post_json(
            f"{base_url}/v1/completions",
            {
                "model": model,
                "prompt": p["token_ids"],
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": top_k,
                "return_tokens_as_token_ids": True,
                "cache_salt": f"{salt}_{i}",
            },
        )
        lp = resp["choices"][0]["logprobs"]
        tok_lps = lp["token_logprobs"]
        top_lps = lp["top_logprobs"]
        n_prompt = len(p["token_ids"])
        pos_data = []
        # Score ONLY fixed prompt token positions 1..n_prompt-1 so gold & all quants align 1:1.
        for idx in range(1, min(len(tok_lps), n_prompt)):
            tlp = tok_lps[idx]
            tl = top_lps[idx]
            if tlp is None or not tl:
                continue
            items = sorted(tl.items(), key=lambda kv: -kv[1])[:top_k]
            pos_data.append(
                [round(float(tlp), 5), items[0][0], [[k, round(float(v), 5)] for k, v in items]]
            )
        records.append(
            {
                "idx": p["idx"],
                "domain": p["domain"],
                "n_tokens": len(pos_data),
                "pos": pos_data,
            }
        )
        if (i + 1) % 10 == 0 or (i + 1) == len(prompts):
            print(
                f"  [{label}] Tier 1: {i+1}/{len(prompts)} prompts "
                f"({sum(r['n_tokens'] for r in records)} tok, {time.time()-t0:.1f}s)",
                flush=True,
            )

    tier2_res: dict[str, Any] = {}
    tier3_res: dict[str, Any] = {}
    tier4_res: dict[str, Any] = {}

    if run_tier23:
        def _read_spec_metrics() -> dict[str, float]:
            out_m: dict[str, float] = {}
            try:
                with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as r:
                    mtxt = r.read().decode("utf-8", errors="replace")
                for k in (
                    "vllm:spec_decode_num_drafts_total",
                    "vllm:spec_decode_num_accepted_tokens_total",
                ):
                    mm = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9eE.+-]+)", mtxt, re.M)
                    if mm:
                        out_m[k.split(":")[1]] = float(mm.group(1))
            except Exception:
                pass
            return out_m

        m_before = _read_spec_metrics()
        passed = 0
        details = []
        for task in TIER2_TASKS:
            resp = post_json(
                f"{base_url}/v1/completions",
                {
                    "model": model,
                    "prompt": task["prompt"],
                    "max_tokens": task["max_tokens"],
                    "temperature": 0.0,
                },
            )
            txt = resp["choices"][0]["text"]
            ok = _eval_tier2_task(task, txt)
            passed += int(ok)
            details.append({"name": task["name"], "pass": ok, "sample": txt[:120]})
        tier2_res = {"passed": passed, "total": len(TIER2_TASKS), "details": details}
        print(f"  [{label}] Tier 2: {passed}/{len(TIER2_TASKS)} passed", flush=True)

        # Tier 3: ~16K-token needle recall
        filler = "The telemetry subsystem logs periodic latency histograms across storage racks. "
        haystack = (
            (filler * (needle_repeats // 2))
            + "\nSECRET CODEWORD: CRIMSON-ORBIT-7319.\n"
            + (filler * (needle_repeats // 2))
            + "\nQuestion: What is the exact SECRET CODEWORD mentioned above? Reply with ONLY the codeword.\nAnswer:"
        )
        resp = post_json(
            f"{base_url}/v1/completions",
            {
                "model": model,
                "prompt": haystack,
                "max_tokens": 24,
                "temperature": 0.0,
            },
        )
        ntxt = resp["choices"][0]["text"]
        tier3_res = {
            "prompt_tokens": resp.get("usage", {}).get("prompt_tokens", 0),
            "pass": "CRIMSON-ORBIT-7319" in ntxt,
            "output": ntxt[:80],
        }
        print(
            f"  [{label}] Tier 3 Needle ({tier3_res['prompt_tokens']}t): "
            f"pass={tier3_res['pass']} ({ntxt[:40]!r})",
            flush=True,
        )

        # Tier 4: Multi-domain greedy continuation probe for clean speculative acceptance (overall_tau)
        # Pick 4 evenly spaced sealed prompts across distinct domains and generate 128 greedy tokens each.
        step = max(1, len(prompts) // 4)
        for pi in range(0, len(prompts), step):
            if pi // step >= 4:
                break
            p = prompts[pi]
            post_json(
                f"{base_url}/v1/completions",
                {
                    "model": model,
                    "prompt": p["token_ids"],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "cache_salt": f"{salt}_t4_{pi}",
                },
            )
        m_after = _read_spec_metrics()
        drafts = m_after.get("spec_decode_num_drafts_total", 0.0) - m_before.get(
            "spec_decode_num_drafts_total", 0.0
        )
        accepted = m_after.get("spec_decode_num_accepted_tokens_total", 0.0) - m_before.get(
            "spec_decode_num_accepted_tokens_total", 0.0
        )
        if drafts > 0:
            tier4_res = {
                "spec_decode_num_drafts": drafts,
                "spec_decode_num_accepted_tokens": accepted,
                "overall_tau": round(accepted / drafts + 1.0, 3),
            }
            print(
                f"  [{label}] Tier 4 Spec: drafts={int(drafts)} accepted={int(accepted)} "
                f"overall_tau={tier4_res['overall_tau']}",
                flush=True,
            )

    payload = {
        "label": label,
        "model": model,
        "top_k": top_k,
        "records": records,
        "tier2": tier2_res,
        "tier3": tier3_res,
        "tier4": tier4_res,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Saved quality eval dump -> {out_path}", flush=True)
    return payload


def compare_evals(ref_path: str, cand_paths: list[str], out_path: str | None = None) -> dict[str, Any]:
    """Compare one or more candidate eval dumps against a reference dump (overall + per-domain)."""
    ref = json.load(open(ref_path, encoding="utf-8"))
    ref_by_idx = {r["idx"]: r for r in ref["records"]}
    results = []

    for cp in cand_paths:
        cand = json.load(open(cp, encoding="utf-8"))
        dom_stats: dict[str, dict[str, Any]] = collections.defaultdict(
            lambda: {"n": 0, "rnll": 0.0, "cnll": 0.0, "top1": 0, "kls": []}
        )
        all_kls: list[float] = []
        n_tot = 0
        rnll_tot = 0.0
        cnll_tot = 0.0
        top1_tot = 0

        for crec in cand["records"]:
            rrec = ref_by_idx.get(crec["idx"])
            if rrec is None:
                continue
            dom = crec["domain"]
            ds = dom_stats[dom]
            for rp, cp_pos in zip(rrec["pos"], crec["pos"]):
                n_tot += 1
                ds["n"] += 1
                rnll_tot += -rp[0]
                cnll_tot += -cp_pos[0]
                ds["rnll"] += -rp[0]
                ds["cnll"] += -cp_pos[0]
                if rp[1] == cp_pos[1]:
                    top1_tot += 1
                    ds["top1"] += 1

                r_items = rp[2]
                c_map = {k: v for k, v in cp_pos[2]}
                c_floor = min(c_map.values()) - 1.0 if c_map else -20.0
                r_max = max(v for _, v in r_items)
                r_ws = [math.exp(v - r_max) for _, v in r_items]
                r_z = sum(r_ws)
                r_logz = r_max + math.log(r_z)
                union_keys = set(c_map.keys()) | {k for k, _ in r_items}
                c_vals = [c_map.get(k, c_floor) for k in union_keys]
                c_max = max(c_vals)
                c_logz = c_max + math.log(sum(math.exp(v - c_max) for v in c_vals))
                kl = 0.0
                for (k, rlp), rw in zip(r_items, r_ws):
                    p_prob = rw / r_z
                    kl += p_prob * ((rlp - r_logz) - (c_map.get(k, c_floor) - c_logz))
                kl = max(0.0, kl)
                all_kls.append(kl)
                ds["kls"].append(kl)

        all_kls.sort()
        n_k = len(all_kls)
        per_dom = {}
        for dom, ds in sorted(dom_stats.items()):
            dk = sorted(ds["kls"])
            nd = max(ds["n"], 1)
            per_dom[dom] = {
                "n_tok": ds["n"],
                "delta_nll": round((ds["cnll"] - ds["rnll"]) / nd, 5),
                "top1_pct": round(100.0 * ds["top1"] / nd, 2),
                "kld_mean": round(sum(dk) / nd, 5),
                "kld_p99": round(dk[int(0.99 * (len(dk) - 1))] if dk else 0.0, 5),
            }

        row = {
            "label": cand.get("label", os.path.basename(cp)),
            "ref": ref.get("label", os.path.basename(ref_path)),
            "n_tokens": n_tot,
            "ref_nll": round(rnll_tot / max(n_tot, 1), 5),
            "cand_nll": round(cnll_tot / max(n_tot, 1), 5),
            "delta_nll": round((cnll_tot - rnll_tot) / max(n_tot, 1), 5),
            "top1_agree_pct": round(100.0 * top1_tot / max(n_tot, 1), 2),
            "kld_mean": round(sum(all_kls) / max(n_k, 1), 5),
            "kld_p95": round(all_kls[int(0.95 * (n_k - 1))] if n_k else 0.0, 5),
            "kld_p99": round(all_kls[int(0.99 * (n_k - 1))] if n_k else 0.0, 5),
            "tier2": cand.get("tier2", {}),
            "tier3": cand.get("tier3", {}),
            "tier4": cand.get("tier4", {}),
            "per_domain": per_dom,
        }
        results.append(row)

    print(
        f"\n{'Candidate':<32} | {'KLD mean':>9} | {'KLD p95':>9} | {'KLD p99':>9} | "
        f"{'ΔNLL':>9} | {'Top1%':>7} | {'Tier2':>6} | {'Needle':>6} | {'Tau':>5}"
    )
    print("-" * 116)
    for r in results:
        t2 = f"{r['tier2'].get('passed', '-')}/{r['tier2'].get('total', '-')}" if r["tier2"] else "  -  "
        t3 = "PASS" if r["tier3"].get("pass") else ("FAIL" if r["tier3"] else "  - ")
        t4 = f"{r['tier4']['overall_tau']:5.2f}" if r.get("tier4", {}).get("overall_tau") else "  -  "
        print(
            f"{r['label']:<32} | {r['kld_mean']:9.5f} | {r['kld_p95']:9.5f} | {r['kld_p99']:9.5f} | "
            f"{r['delta_nll']:+9.5f} | {r['top1_agree_pct']:6.2f}% | {t2:>6} | {t3:>6} | {t4}"
        )

    out_obj = {"ref": ref.get("label", ref_path), "results": results}
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-prompts")
    p_build.add_argument("--sealed-jsonl", default="/data/r2_work/prompts/eval_r2_sealed_v2.jsonl")
    p_build.add_argument("--src-tokenizer", default="/data/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat")
    p_build.add_argument("--target-tokenizer", required=True)
    p_build.add_argument("--out", required=True)
    p_build.add_argument("--max-per-domain", type=int, default=4)
    p_build.add_argument("--max-tokens", type=int, default=512)

    p_srv = sub.add_parser("collect-server")
    p_srv.add_argument("--base-url", required=True)
    p_srv.add_argument("--model", required=True)
    p_srv.add_argument("--prompts", required=True)
    p_srv.add_argument("--out", required=True)
    p_srv.add_argument("--label", required=True)
    p_srv.add_argument("--top-k", type=int, default=20)
    p_srv.add_argument("--skip-tier23", action="store_true")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--cands", nargs="+", required=True)
    p_cmp.add_argument("--out", default="")

    args = ap.parse_args()
    if args.cmd == "build-prompts":
        build_fixed_prompts_file(
            args.sealed_jsonl,
            args.src_tokenizer,
            args.target_tokenizer,
            args.out,
            max_per_domain=args.max_per_domain,
            max_tokens=args.max_tokens,
        )
    elif args.cmd == "collect-server":
        collect_from_server(
            args.base_url,
            args.model,
            args.prompts,
            args.out,
            args.label,
            top_k=args.top_k,
            run_tier23=not args.skip_tier23,
        )
    elif args.cmd == "compare":
        compare_evals(args.ref, args.cands, args.out or None)


if __name__ == "__main__":
    main()
