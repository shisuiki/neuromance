# NEUROMANCE Upstream Watch & Backport Architecture

**NEUROMANCE** is an independent project, not a downstream fork locked to any single serving engine's release train. Instead, we maintain a **continuous reference hook** across four upstream repositories so that every release or major optimization PR triggers a targeted audit for ideas, kernels, or runtime components we can cherry-pick into our own stack.

## Tracked Upstreams ([`upstream_watch.json`](upstream_watch.json))

| Upstream Key | Repository | Watched Subsystems | Why We Track It |
|---|---|---|---|
| `vllm-core` | [`vllm-project/vllm`](https://github.com/vllm-project/vllm) | `compilation/breakable_cudagraph.py`, `v1/core/sched`, `v1/kv_offload`, `v1/worker/gpu/{async_utils,cudagraph_utils,model_runner,kv_connector,spec_decode,model_states}`, `distributed` | Model Runner V2 deltas, zero-`torch.compile` Breakable CUDA Graphs, async KV offload/P2P tiering, adaptive speculative decoding |
| `vllm-frontend-rs` | [`vllm-project/vllm/rust/`](https://github.com/vllm-project/vllm/tree/main/rust) | `rust/src/{engine-core-client,server,parser,chat,text,mm-cache,shm-object-storage}` | Native Rust HTTP/gRPC frontend, `qwen3` / `qwen3_coder` parsers, frontend `sha256` block hashing, `vllm.KvEvents` gRPC stream |
| `1catrt` | [`1CatAI/1CatRT`](https://github.com/1CatAI/1CatRT) | `csrc/sm70/{kernels,comm}`, `crates/onecat-models/src/qwen4_moe`, `onecat-kv`, `onecat-engine` | Zero-spill AOT Volta (`sm_70`) kernels (`gdn_chunk_prefill.cu`, NVLink P2P-LL, SM partitioning), PLE background prefetching |
| `volta-forever` | [`nbald/volta-forever`](https://github.com/nbald/volta-forever) | `crates/`, `docs/guides/vllm.md`, `LIMITS.md`, `scripts/` | CUDA 13 compatibility shim (`vf`) for running modern CUDA 13 PyTorch/vLLM on Tesla V100 (`sm_70`) alongside newer GPUs (`sm_89+`) |

### Usage

```bash
# Show last-audited SHAs, watched paths, and current notes
python3 tools/upstream_watch.py status

# Check all upstreams (or a subset) for new commits touching watched subsystems
python3 tools/upstream_watch.py check --only vllm-core vllm-frontend-rs 1catrt volta-forever

# Advance a pinned SHA after auditing / backporting
python3 tools/upstream_watch.py pin vllm-core <new-sha> --note "Audited BreakableCG updates"
```

---

## CUDA 13 + `volta-forever` Coexistence Blueprint

CUDA 13 dropped native `sm_70` (Volta) compiler/runtime support. Rather than staying frozen on CUDA 12.8 forever, **NEUROMANCE** targets **CUDA 13 + R580 driver** using [`nbald/volta-forever`](https://github.com/nbald/volta-forever) (`vf >= 0.1.7`) with a clean split:

1. **Host Framework & Newer GPUs (Native CUDA 13):** Stock PyTorch `cu130`, modern upstream vLLM / Rust serving frontends, and newer heterogeneous accelerators (e.g., `RTX 4090-48GB` prefill nodes) run natively on CUDA 13.
2. **Tesla V100 Nodes (`vf` Shim + Native `sm_70` Coexistence):**
   - `vf` transparently retargets CUDA 13 PTX / translates `sm_75` cubins for stock PyTorch/vLLM kernels and routes cuBLAS/NCCL to CUDA 12.9 (`vf fetch --only libnccl` avoids 15-minute CUDA 13 multicast NCCL compiles; `VF_TRITON_TC=1` restores Volta Tensor Cores for Triton `tl.dot`).
   - **Native `sm_70` cubins load verbatim with zero translation overhead:** `volta-forever` passes any cubin carrying native `sm_70` code straight to the R580 driver untouched. Our hand-tuned Volta `mma.sync.aligned.m8n8k4` (`HMMA.884`) multi-kernels compile AOT via a side-by-side CUDA 12.9.2 `nvcc` targeting `sm_70` and expose clean C/PyTorch-stable entrypoints so they run at 100% native Volta speed inside a CUDA 13 process.
   - **Heterogeneous V100 + Ada/Blackwell in one host:** As of `vf 0.1.7`, each device gets its own architecture code — enabling single-host or single-switch disaggregated `4090 + 8× V100` pods on one unified CUDA 13 stack.

---

## Active Backport Queue (Initial Audit: `2026-12-19`)

| Priority | Status | Source | Item | Target Win / Notes |
|---|---|---|---|---|
| **P0** | **Shipped** | `vllm-core` | `BreakableCUDAGraphWrapper` + `@eager_break_during_capture` (`breakable_cudagraph.py`) | Vendored in `engine/` + ported to `q4sfuse/breakable_cg.py`; eliminates the `~110 ms` Python eager dispatch floor on `b300–b2k` 4× V100 prefills (`-51.3%` cold TTFT, `+30.2%` `C=8`). |
| **P0** | **Gated** | `vllm-core` | `torch.Event(blocking=True)` on `AsyncOutput.copy_event` (`async_utils.py`) | **Rejected as unconditional default** (`-19%` decode futex regression on CPU-pinned Volta workers); vendored behind opt-in `NEUROMANCE_BLOCKING_COPY_EVENT` / `Q4S_BLOCKING_COPY_EVENT=0`. |
| **P1** | **Vendored** | `vllm-core` | Online acceptance estimator & dynamic $K$ selection (`spec_decode/{acceptance_estimator,adaptive_verification}.py`) | Vendored in `engine/`; `q4sfuse` uses concurrency schedule `Q4S_SPEC_K` (skipping `sm_80+`-only CUDA-graph `WHILE` nodes). |
| **P1** | **Vendored** | `vllm-core` | `ThrottledDropPolicy` EMA backpressure + `AsyncLookupManager` (`v1/kv_offload/`) | Vendored in `engine/`; burst-safe secondary-tier offloading foundation for `AU10P` / NVMe / P2P KV pools. |
| **P2** | **Vendored** | `vllm-frontend-rs` | Selective Rust frontend adoption (`vllm-server`, `qwen3`/`qwen3_coder` parsers, `prompt_block_hasher`, `vllm.KvEvents` gRPC) | Vendored under `engine/rust/`; northbound elastic & 2-stage PD routing shipped in `router/`. |
| **P2** | **Queued** | `1catrt` | `gdn_chunk_prefill.cu` (AOT WY `HMMA.884` $C=64$, `lmem=0`) + `ple_prefetch.rs` foreground-yield guard | ~`3–5%` faster long `b8k+` GDN prefill on V100 and stall-free cold PLE page-cache warmup. |
| **P3** | **Vendored** | `vllm-core` | `P2PSecondaryTierManager` (`v1/kv_offload/tiering/p2p/`) + `vramshare` `dma-buf` / `AU10P` BAR0 transport | Vendored in `engine/`; single-host `4090 + 8× V100` PD uses `HoneycombPDConnector` (`/dev/shm/honeycomb_pd`), with `P2PSecondaryTierManager` staged for multi-node/BAR0 pooling. |

## Upstream Fold-In Log (`2026-12-28`, `1catrt → 008994d2`, `vllm → cfafcf14`)

*(Note: `1CatRT` adopted `MITNC-1.0` on `2026-12-20`; all `1CatRT`-inspired items below are clean, independent implementations tailored to NEUROMANCE kernels. `vllm-project/vllm` backports are Apache-2.0.)*

- **`1CatRT #2160` — Shipped (Finer Graph `B_pad` Buckets + `128 MiB` Free-VRAM Guard)**: Expanded `spec_k.capture_counts` / `dfly2` capture buckets to include `{5, 7, 14, 20}` across `q4sfuse`, `q27fuse`, and `inkling-v100`, with two-tier capture ordering (primary coarse buckets first, optional fine buckets gated by TP-wide `MIN` free VRAM `>= 128 MiB` via `*_GRAPH_MIN_FREE_MB`). Live `PP2-D` captured `19/19` FULL CUDA graphs (up from `16`), trimming ITL at `B=7` (`-2.4%`), `B=14` (`-4.2%`), `B=20` (`-4.9%`), and `mixed_14dec_2x8Kpf` (`p50 -10.2%`, `p95 -51.8%`, `p99 -86.4%`).
- **`1CatRT #2180` — Scoped to Large-M GGUF Prefill (`k_prepare_prefill_tiles_multi<true>`)**: Isolated V100 `sm_70` A/B benchmarking showed a sharp split: two-pass longest-expert-first tile emission gained **`+6.16%` (`-2.38 ms/40L`)** at `M=512` and **`+3.41%` (`-2.20 ms/40L`)** at `M=1024` on `q4s_ep4_gguf_prefill.cu`, whereas splitting an expert's tiles across passes in `k_prepare_small_tiles_2b` (`M=64..256`, speculative decode verifier) or NVFP4 regressed **`-2%` to `-11%`** by evicting intra-expert L2 weights. Scoped `LEF=true` strictly to `q4s_ep4_gguf_prefill.cu`'s `k_prepare_prefill_tiles_multi<true>`.
- **`1CatRT #2176` — Rejected on V100 `sm_70` (Evict-First `ld.global.cs` / `LDG.E.EF`)**: Isolated V100 `sm_70` A/B benchmarking (`CUDA 12.9`, `1312/1053 MHz`) proved `ld.global.cs` (`LDG.E.EF`) is net negative on NEUROMANCE's kernels:
  - `q4s_q8_0_dense.cu`: **`-43.5%` to `-66.8%` regression** on `lm_head` HMMA (`M=32..128`) and **`-9.5%`** on `gdn_qkv_proj` (`M=1`) because existing `ld.global.nc.L1::no_allocate` already bypassed L1 while preserving cross-CTA L2 weight reuse across M-tiles, and `__ldg` kept warp-shared 2-byte scales broadcast-cached.
  - `q4s_qsa_nvfp4.cu`: **`-0.5%` to `-2.5%` regression** across `B=1..16` because speculative `Q=4..8` + `H_kv=1` GQA + shared-prefix batches heavily reuse paged KV rows in L2.
  - `q4s_ep4_gguf_fused.cu`: neutral (`-0.3%` to `+0.2%` across `M=1..8` over 4 rotating layer banks).
  - Reverted all `ld.global.cs` edits across `q4sfuse`, `q27fuse`, and `inkling-v100` back to `ld.global.nc.L1::no_allocate` + `__ldg`.
- **`vLLM` Apache-2.0 Backports into `engine/` & `neuromance-kv` — Shipped**:
  - `#65880` (`block_table.py`): skip no-op `BlockTables.num_blocks.copy_to_uva()` when no blocks were appended.
  - `#74588` (`rejection_sampler_utils.py`): propagate & reject NaN draft logits instead of accepting or collapsing to token 0.
  - `#70439` (`multi_module_mtp/speculator.py`): add `tl.debug_barrier()` to in-place MTP shift kernels.
  - `#65820` (`input_quant_fp8.py`, `model_runner.py`): exclude CUDA-graph padding rows from dynamic per-tensor FP8 activation scales.
  - `#77150` & `#77508` (`kv_offload/cpu/`, `kv_offload/tiering/`): batch `mark_evictable` & sort LRU prefix refreshes + short-circuit `commit_hits` when request exceeds primary CPU cache capacity (directly benefiting RTX 4090 `P` node's 48 GiB Host-DRAM prefix cache: `23.4 GB/s` store, `22 µs` lookup sync, `-7.3%..-8.3%` cold `75K–151K` TTFT).
  - `neuromance-kv/flash_ring.py`: sync stale cross-DP `_local_epoch` before `touch()` clock-bit refreshes.
