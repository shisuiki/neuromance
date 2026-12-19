# NEUROMANCE

*(Formerly **Honeycomb** — named in tribute to William Gibson and RIM / Rimu of Kamitsubaki Studio.)*

[![CI](https://github.com/shisuiki/neuromance/actions/workflows/ci.yml/badge.svg)](https://github.com/shisuiki/neuromance/actions/workflows/ci.yml)
[![Volta sm_70 CUDA Compile](https://github.com/shisuiki/neuromance/actions/workflows/sm70-cuda-build.yml/badge.svg)](https://github.com/shisuiki/neuromance/actions/workflows/sm70-cuda-build.yml)

![NEUROMANCE — Rack-scale disaggregated compute on accessible silicon](docs/assets/honeycomb_splash.png)

**NEUROMANCE** began life as a thin, zero-fork Volta (`sm_70`) plugin layer on top of stock [`1Cat-vLLM v1.6.1`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.1). **This project has now split off on its own independent trajectory.**

Our overarching goal is to bring cutting-edge datacenter systems integration and disaggregated compute architectures — **rack-scale high-EP MoE (scaling toward EP64)**, **heterogeneous elastic Prefill/Decode disaggregation** (pairing FLOPS-dense accelerators like modded 48 GB RTX 4090s with bandwidth-dense Tesla V100 fabrics), **CXL-style GPU-direct DRAM memory pooling** ([`AU10P-Memory-Card`](https://github.com/shisuiki/AU10P-Memory-Card), [`vramshare`](https://github.com/Cinderella-Man/vramshare) `dma-buf`), and **platform-specific zero-spill multi-kernels** — down to accessible prosumer and homelab hardware. Not to match hyperscaler peak FLOPS, but so independent systems engineers can actually build, instrument, and experience how disaggregated rack-scale compute behaves across real inference and distributed workloads.

- **Upstream Reference Hook**: [`UPSTREAM_WATCH.md`](UPSTREAM_WATCH.md) · [`upstream_watch.json`](upstream_watch.json) · [`tools/upstream_watch.py`](tools/upstream_watch.py)
- **Changelog**: [`CHANGELOG.md`](CHANGELOG.md)
- **Checkpoints & Drafters**: [`shisuiki/Qwen3.8-27B-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-DFly2) · [`shisuiki/Inkling-2-Mini-DFly2`](https://huggingface.co/shisuiki/Inkling-2-Mini-DFly2) · [`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2)
- **Rollout Datasets**: [`shisuiki/Qwen3.8-27B-OnPolicy-Targeted-250M`](https://huggingface.co/datasets/shisuiki/Qwen3.8-27B-OnPolicy-Targeted-250M) · [`shisuiki/Inkling-2-Mini-OnPolicy-500M`](https://huggingface.co/datasets/shisuiki/Inkling-2-Mini-OnPolicy-500M)

---

## Architectural Principles

1. **Prosumer Rack-Scale Disaggregation (Beyond Single-Node Plugins)**
   - **High-EP & Switched Fabric**: Scaling Tesla V100 clusters beyond single-board EP4/TP4 toward switched EP8 and rack-scale multi-node **EP16–EP64** fabrics, reducing per-GPU weight footprint to unlock massive KV capacity.
   - **Elastic Heterogeneous PD**: Pairing FLOPS-dense prefill accelerators (`4090-48GB`) with bandwidth-dense decode pools (`V100`s) behind a shared KV tier and a cost-model router ([`router/`](router/)) that dynamically spills prefill or decode in either direction to eliminate idle stalls.
   - **Tiered & CXL-Style Memory Hierarchy**: Moving beyond host-DRAM bottlenecks via shared `/dev/shm` cross-replica KV rings (`neuromance_shm_ring` / `honeycomb_shm_ring`, live at `3.53×` cross-board TTFT speedup), PCIe switch peer-to-peer VRAM sharing (`vramshare` `dma-buf`), GPU-direct FPGA/DDR4 memory extension (`AU10P-Memory-Card`), and `O_DIRECT` Flash Rings.

2. **CUDA 13 Migration via [`volta-forever`](https://github.com/nbald/volta-forever)**
   - Moving off frozen CUDA 12.8 onto **CUDA 13 + R580 driver**, using [`volta-forever`](https://github.com/nbald/volta-forever) (`vf >= 0.1.7`) wherever Volta needs compatibility with modern CUDA 13 PyTorch / upstream libraries, while keeping our hand-tuned AOT `sm_70` `HMMA.884` multi-kernels loaded verbatim at zero translation cost — and running newer GPUs (`sm_89+`) natively beside V100s on the same CUDA 13 stack. See [`UPSTREAM_WATCH.md`](UPSTREAM_WATCH.md#cuda-13--volta-forever-coexistence-blueprint).

3. **Pragmatic Rust + Python/CUDA (No Ideological Full-Engine Rewrite)**
   - Replace HTTP serving, elastic routing, prefix-hash tracking, and CUDA kernel dispatch hot paths with **Rust** wherever profiling exposes a real host bottleneck (already shipped: [`router/`](router/) cutting mixed-HOL wall time `-31.7%` and Swarm `S=16` Turn-2 p95 `-49.0%`).
   - Keep orchestration and model/scheduler iteration in Python/CUDA where control-plane latency is already hidden behind async GPU execution, CUDA graphs, and Breakable CUDA Graphs (`vllm/compilation/breakable_cudagraph.py`).

4. **Continuous Upstream Reference Hook**
   - Rather than tracking a single fork blindly, NEUROMANCE continuously watches four upstream projects — **[`vllm-project/vllm`](https://github.com/vllm-project/vllm)**, **[`vllm-frontend-rs`](https://github.com/vllm-project/vllm/tree/main/rust)**, **[`1CatAI/1CatRT`](https://github.com/1CatAI/1CatRT)**, and **[`nbald/volta-forever`](https://github.com/nbald/volta-forever)** — via [`tools/upstream_watch.py`](tools/upstream_watch.py) so upstream commits and releases act as structured hooks for cherry-picking high-ROI optimizations.

---

## Recommended V100 Hardware Profile

LLM and disaggregated-compute workloads benefit strongly from boosted V100 HBM2 memory clocks paired with automated health monitoring and memory scrubbing. NEUROMANCE recommends running Tesla V100-SXM2-16GB boards at **`1053 MHz` HBM2 (`NDIV=78`, `+20%` → `4.08 TB/s` per 4-GPU board)** with ECC disabled, TP-matched power limits (`v100_power_balance.py`), the warm-VRAM idle SM-clock governor (`v100-idle-governor`), and two-tier idle-gated canary + periodic full-VRAM scrub (`v100_health_guard.py` / `v100_mem_scrub.py`). See [docs/v100-ops.md](docs/v100-ops.md).

---

## Core Components & Packages

*(Model kernel package names `q4sfuse`, `q27fuse`, and `inkling-v100` are kept concise; `packages/neuromance-kv` provides both `neuromance_kv` and backward-compatible `honeycomb_kv` imports/aliases.)*

| Component | Scope | Hardware / Runtime | Verified Highlights (`4× / 8× Tesla V100-SXM2`, `1053 MHz` HBM2) | Docs |
|---|---|---|---|---|
| [`engine/`](engine/) | Vendored Serving Engine (`vLLM 0.35.0` + `vllm-frontend-rs`) | CUDA 13 + `volta-forever` (`PyTorch 2.14+cu130`) & `sm_70` AOT | Vendored MRV2 Python core, Breakable CUDA Graphs, `vllm-frontend-rs` Rust frontend (`2,994` offline unit tests), first-class `NeuromanceTieredOffloadingSpec` & pin-aware async copy events | [`engine/README.md`](engine/README.md) |
| [`router/`](router/) | Rust Elastic DP/PD Router (`neuromance-router`) | Axum + Tokio, zero-GIL SSE streaming | Prefill-token-aware RAII load accounting (released at TTFT), multi-turn + chunked LPM prefix affinity, read-only `ring_g0.idx` SHM-pool awareness, live `/metrics` KV pressure scraping, and `BackendRole` cost model ready for `4090 + V100` elastic PD: **`-31.7%`** mixed-HOL wall time, **`-49.0%`** Swarm `S=16` Turn-2 p95 TTFT | [`router/`](router/) |
| [`packages/neuromance-kv`](packages/neuromance-kv/) | Multi-Tier & Shared-Pool KV Offload (`NeuromanceTieredOffloadingSpec`) | VRAM → Pinned DRAM → Shared `/dev/shm` Ring (`neuromance_shm_ring`) / `O_DIRECT` Flash Ring | Cross-DP0↔DP1 `MAP_SHARED` tmpfs KV ring (`libc.memcpy`, deterministic `sha256` prefix hashing, atomic Host-UVA refine slab preservation): **`3.53×`** faster cross-board `20.4K`-token TTFT (`1,935 → 548 ms`, `80.15%` external hit rate, `~4.9 GB/s` per group), `>4×` returning-session Flash Ring TTFT speedup | [Tests & Traces](tests/traces/README.md) |
| [`packages/q4sfuse`](packages/q4sfuse/) | `Qwen4-35B-A3B` — **NVFP4 & GGUF (`Q6_K_XL` / `Q8_0` / `Q8_K_XL`)** | `sm_70` zero-spill kernels (`sm70_build` CUDA 12/13) + Breakable CG (`breakable_cg.py`) + non-HOL `LPM+Aging-SRPT` (`sched_queue.py`) | Full-width **EP4 NVFP4 & GGUF MoE**, Breakable CG prefill (`-51.3%` cold TTFT, `+30.2%` `C=8`, `-39.2%` Swarm `S=8` wall), native GPU **`NVFP4` QSA KV** (`1.11M` NVFP4 = **`2.89×`** `MTP4`; `935K` `Q6_K_XL`), **`4×` masked FP8/Q8_0 PLE**, zero-KV **`DFly2-KV` v2**, `0.0%` overhead on CUDA 13 + `vf 0.1.7` | [Qwen4-35B-A3B](docs/qwen4-35b-a3b.md) |
| [`packages/inkling-v100`](packages/inkling-v100/) | `thinkingmachines/Inkling-2-Mini` (looped 128-expert MoE + `DFly2-KV`) | 18 zero-spill `sm_70` CUDA extensions | `DFly2-KV` V2 `W4-g32` + TP4 DirectPush + rotated 1-bit screen, online `auto` FP8 QPN8 fused `qkv3`, NaN-sentinel `all_reduce_conv_mix`, `RingAPC`, `TurboQuant K6V4` & Host-Slab `TS-QJL2`: **`431.4 tok/s`** `S=16` (`2.44×` stock), **`10,054 tok/s`** `1×8K` prefill, **`2,341.1 tok/s`** `C=32` decode | [Inkling-2-Mini](docs/inkling2-mini.md) |
| [`packages/q27fuse`](packages/q27fuse/) | `Qwen3.8-27B-NVFP4` (hybrid GDN + Full Attn) | `sm_70` zero-spill kernels | Zero-KV `DFly2-KV` V2 (`W4-g32` + TP4 DirectPush + `draftscreen`), `TurboQuant K6V4` (`1.08M` @ `131K`, `36/36` RULER @ `80K`), Host-Slab `TS-QJL2` (`2.28M` @ `131K`): **`258.2 tok/s`** `S=16` (`2.60×` stock), **`1,197.5 tok/s`** `C=16` decode | [Qwen3.8-27B](docs/qwen3-27b.md) |

---

## Repository Layout

```text
neuromance/
├── .github/workflows/       # CI/CD (CPU unit/trace tests, lint, wheel builds, sm_70 NVCC spill audit, V100 dispatch)
├── UPSTREAM_WATCH.md        # Continuous reference architecture, CUDA 13 + volta-forever blueprint & backport queue
├── upstream_watch.json      # Pinned upstream audit SHAs (vllm-core, vllm-frontend-rs, 1catrt, volta-forever)
├── CHANGELOG.md             # Release history
├── pyproject.toml           # Root pytest & ruff configuration
├── engine/                  # Vendored vLLM 0.35.0 runtime + vllm-frontend-rs Rust frontend (CUDA 13 + vf)
├── router/                  # Rust Axum/Tokio elastic DP/PD router (neuromance-router)
├── packages/                # Installable model/kernel/KV-tier runtime packages
│   ├── neuromance-kv/       # Multi-tier KV offload (VRAM -> DRAM -> Shared /dev/shm Ring & O_DIRECT Flash Ring; + honeycomb_kv alias)
│   ├── q4sfuse/             # Qwen4-35B-A3B sm_70 kernels, Breakable CG, sm70_build (CUDA 12/13), DFly2-KV v2, LPM+Aging-SRPT
│   ├── inkling-v100/        # Inkling-2-Mini sm_70 kernels, RingAPC, DFly2-KV, build.sh
│   └── q27fuse/             # Qwen3.8-27B sm_70 kernels, TurboQuant/TS-QJL2, DFly2-KV, build.sh
├── docs/                    # Architecture notes, benchmarks, and V100 ops guides
├── tests/                   # CPU unit tests, Volta sm_70 CUDA parity suites, microbenchmarks, traces & CI runners
├── tools/                   # Serving, upstream-tracking & hardware ops utilities
│   ├── upstream_watch.py    # CLI hook to audit new upstream commits in vLLM / vllm-frontend-rs / 1CatRT / vf
│   ├── dp2_prefix_router.py # Legacy Python DP=2 router reference (superseded in prod by router/)
│   ├── vllm_aot_warmup.py   # Startup health-check + AOT warmup probe
│   └── v100-ops/            # Power balancer, idle SM governor, canary & VRAM scrub
└── weights/                 # Quantized auxiliary safetensors (Git LFS)
```

---

## Quick Start

### Current Production Baseline (`1Cat-vLLM v1.6.1` + Rust Router)
*(CUDA 13 + `volta-forever` migration is tracked in [`UPSTREAM_WATCH.md`](UPSTREAM_WATCH.md).)*

1. *(Recommended)* Configure `1053 MHz` HBM2 clocks, TP-matched power limits, idle governor, and ECC-off health canary/scrub per [docs/v100-ops.md](docs/v100-ops.md).

2. Install the current baseline engine (`1Cat-vLLM v1.6.1`, Python 3.12):
   ```bash
   pip install https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.6.1/1cat_vllm-1.6.1%2Bcu128-cp312-cp312-linux_x86_64.whl
   ```

3. Install packages (editable, no build isolation) and build the Rust elastic router:
   ```bash
   pip install --no-build-isolation --no-deps -e packages/neuromance-kv
   pip install --no-build-isolation --no-deps -e packages/q4sfuse
   pip install --no-build-isolation --no-deps -e packages/inkling-v100
   pip install --no-build-isolation --no-deps -e packages/q27fuse

   cargo build --manifest-path router/Cargo.toml --release
   ```

4. *(Optional)* Pre-compile Volta `sm_70` CUDA extensions ahead of first launch:
   ```bash
   packages/q4sfuse/build.sh
   packages/inkling-v100/build.sh
   packages/q27fuse/build.sh
   ```

5. Serve multi-replica DP2 with shared `/dev/shm` KV ring + Rust elastic router:
   ```bash
   # Example: route DP0 (:8011) and DP1 (:8012) sharing /dev/shm/honeycomb_kv_q4s
   DP_LAN_MAX_MODEL_LEN=98304 DP_VISION_BACKENDS=0,1 \
     ./router/target/release/neuromance-router \
       --host 0.0.0.0 --port 8001 \
       --backends http://127.0.0.1:8011 http://127.0.0.1:8012 \
       --shm-ring-dir /dev/shm/honeycomb_kv_q4s
   ```
   See [docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md), [docs/inkling2-mini.md](docs/inkling2-mini.md), and [docs/qwen3-27b.md](docs/qwen3-27b.md) for per-model launch flags and benchmark tables.

---

## Testing, Upstream Watch & CI

```bash
# Fast CPU unit & trace regression suite
pytest

# Rust router unit tests
cargo test --manifest-path router/Cargo.toml

# Check tracked upstreams (vLLM, vllm-frontend-rs, 1CatRT, volta-forever) for new commits
python3 tools/upstream_watch.py status
python3 tools/upstream_watch.py check

# Headless Volta sm_70 NVCC compilation + ptxas zero-spill check (no GPU needed)
python3 tests/ci/check_sm70_compile.py --scope all --strict-zero-spills

# On a Tesla V100 host: run quick parity or full CUDA suites
CUDA_VISIBLE_DEVICES=0 bash tests/ci/run_v100_suite.sh quick-parity
```

## License

[GNU General Public License v3.0](LICENSE)
