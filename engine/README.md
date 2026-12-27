# NEUROMANCE Vendored Serving Engine (`engine/`)

This directory contains the vendored serving engine forked from upstream
[vLLM](https://github.com/vllm-project/vllm) (`0.35.0`, commit `8ed3d748fb90`)
including:

- `vllm/`: Python v1 ModelRunnerV2 (MRV2) core, Breakable CUDA Graphs, `qwen4_exp/nvidia/`
  model family, multi-tier + P2P KV cache offloading (`vllm/v1/kv_offload/`), and
  first-class NEUROMANCE customizations:
  - First-class KV offload registrations (`NeuromanceTieredOffloadingSpec`,
    `neuromance_flash_ring`, `neuromance_shm_ring`, plus backward-compatible
    `HoneycombTieredOffloadingSpec` / `honeycomb_*` aliases).
  - Pin-aware `AsyncOutput` copy events (`NEUROMANCE_BLOCKING_COPY_EVENT` in
    `vllm/v1/worker/gpu/async_utils.py`, avoiding `-19%` decode futex regressions
    on CPU-pinned Volta workers).
  - Automatic `volta-forever` guard in `vllm/utils/import_utils.py::has_humming()`
    (`NEUROMANCE_DISABLE_HUMMING` override) to avoid Humming's CUDA 13.5 NVRTC
    `getCudaTileHeader` failure under CUDA 12.9 forwarding.
- `csrc/` & `cmake/`: NVIDIA CUDA/C++ extension sources and CMake build definitions (non-NVIDIA CPU/ROCm/RDNA4 trees pruned to reduce repository bloat).
- `flash_attn_v100/` & `flash_qla/`: Volta `sm_70` FlashAttention and QLA/Gated-Delta-Rule kernels shipped alongside the vendored engine.
- `rust/`: Upstream `vllm-frontend-rs` Rust northbound HTTP/gRPC server, ZMQ/Msgpack
  engine client, and native `qwen3` / `qwen3_coder` parsers.
- `VENDOR_MANIFEST.json`: Pinned upstream commit metadata tracked by `tools/upstream_watch.py`.

## CUDA 13 + Volta (`nbald/volta-forever`) Bring-Up & Verified Takeaways

On Tesla V100-SXM2 (`sm_70`) under NVIDIA R580 drivers:

1. **Side-by-side toolkits**: Keep `/usr/local/cuda-12.9` intact alongside
   `/usr/local/cuda-13.5` so `q4sfuse.sm70_build` compiles our native zero-spill
   `sm_70` `HMMA.884` cubins with `/usr/local/cuda-12.9/bin/nvcc -std=c++20`
   directly against `PyTorch 2.14.0+cu130` headers (loaded verbatim by `vf` at
   **0 emulated instructions / 0.0% overhead**).
2. **Fast multi-GPU NCCL**: Install `nvidia-nccl-cu12 >= 2.29` (verified with
   `nvidia-nccl-cu12==2.32.7`, which ships BOTH native `sm_70` cubins AND
   `ncclCommSuspend`) and point `VLLM_NCCL_SO_PATH` + `$HOME/.local/share/volta-forever/cuda-12.9.2/lib/libnccl.so.2`
   at it to avoid CUDA 13 NCCL's 15-minute PTX JIT.
3. **Avoid upstream `sm_75` Marlin on Volta**: Prebuilt `vllm` `sm_75` Marlin
   kernels incur ~11.7K emulated instructions per FP8 prefill tile and exceed
   Volta's 255-register limit on `M=128` NVFP4 (`cudaErrorInvalidPtx`). Use
   native AOT `sm_70` `HMMA.884` extensions (`packages/q4sfuse/q4sfuse/sm70_build.py`)
   for Volta serving, and pass `--dtype float16 --kv-cache-dtype float16`.
4. **Virtualenv setup**:
   ```bash
   vf venv /data/venvs/neuromance_cu13
   uv pip install --python /data/venvs/neuromance_cu13/bin/python torch --index-url https://download.pytorch.org/whl/cu130
   uv pip install --python /data/venvs/neuromance_cu13/bin/python vllm meteorjson gguf pytest aiohttp
   # Overlay vendored engine/ Python on top of prebuilt cu130 _C*.abi3.so extensions
   ```
