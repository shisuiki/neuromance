#!/usr/bin/env bash
# Verified Disaggregated Decode-Ready Contiguous PP2 x TP4 launcher for Qwen4-35B-A3B on 8x V100-SXM2-16GB.
#
# Key verified PP2-D optimizations (all transferable to Disagg P + PP2-D):
#   1. PCIe Gen3 x16 board placement for PP0 (20.3 GiB Host-UVA PLE + 5 QSA refine):
#      CUDA_VISIBLE_DEVICES=4,5,6,7,0,1,2,3 (GPUs 4..7 are Gen3 x16; GPUs 0..3 are Gen3 x8).
#   2. Compute + VRAM balanced 23,17 split (5 QSA + 18 GDN on PP0 x16; 5 QSA + 12 GDN + lm_head + DFly2-KV on PP1 x8).
#      Equalizes PP0/PP1 GPU decode step time (~11.0 vs ~11.1 ms at B=16) while preserving 5 QSA/stage.
#   3. VLLM_V41_PP_RANK0=1 + q4sfuse.pp_fastpath (V2 padded intermediate-tensor bridge + fused single-broadcast PPHandler).
#      Keep RECV_EARLY=0, RECV_SIDE=0, SEND_DEFER=0 on 1Cat-vLLM 1.6.1 V2 runner.
#   4. DECODE_ONLY_NO_VIT=1 + MAX_BATCHED=2048 + GPU_UTIL=0.92:
#      Offloads Vision tower to Prefill node and reclaims 1.29 GiB/GPU of PP0 M=8192 prefill scratch,
#      yielding 3,432,838 unified GPU KV tokens (20.95x 160K ctx) and 2,312.7 tok/s pure decode at B=32.
set -euo pipefail

VENV="${VENV:-/data/venvs/1cat_161}"
MODEL="${MODEL:-/data/models/Qwen4-35B-A3B-Uncensored-GGUF/AD-Q6_K-Repair/Qwen4-35B-A3B-Uncensored-AD-Q6_K-Repair-00001-of-00002.gguf}"
HF_CFG="${HF_CFG:-/data/models/Qwen4-35B-A3B-GGUF/hf-vision-config}"
VISION_ST="${VISION_ST:-/data/models/Qwen4-35B-A3B-GGUF/qwen4_vision_tower.safetensors}"
PORT="${PORT:-8021}"
HOST="${HOST:-127.0.0.1}"
MAX_LEN="${MAX_LEN:-163840}"
MAX_SEQS="${MAX_SEQS:-64}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-2048}"
GPU_UTIL="${GPU_UTIL:-0.92}"
DECODE_ONLY_NO_VIT="${DECODE_ONLY_NO_VIT:-1}"
MM_MAX_PIXELS="${MM_MAX_PIXELS:-1003520}"

export PATH="/usr/local/cuda-12.9/bin:${VENV}/bin:${PATH}"
export CUDA_HOME=/usr/local/cuda-12.9
export HF_HUB_OFFLINE=1
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# PP0 (Host-UVA PLE + 18 GDN + 5 QSA) on PCIe Gen3 x16 board (GPUs 4..7);
# PP1 (12 GDN + 5 QSA + lm_head + DFly2-KV v2) on Gen3 x8 board (GPUs 0..3).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7,0,1,2,3}"
export CUDA_DISABLE_PERF_BOOST=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_SPINLOOP_EXT=1
export VLLM_V41_PIN_CORES="${VLLM_V41_PIN_CORES:-12,13,14,15,6,7,8,9}"
export VLLM_V41_PIN_ENGINE="${VLLM_V41_PIN_ENGINE:-10}"
export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-23,17}"
export VLLM_V41_PP_MICRO="${VLLM_V41_PP_MICRO:-1}"
export VLLM_V41_DECODE_PROTECT="${VLLM_V41_DECODE_PROTECT:-1}"
export VLLM_V41_PP_RANK0="${VLLM_V41_PP_RANK0:-1}"
export VLLM_V41_PP_RECV_EARLY="${VLLM_V41_PP_RECV_EARLY:-0}"
export VLLM_V41_PP_RECV_SIDE="${VLLM_V41_PP_RECV_SIDE:-0}"
export VLLM_V41_PP_SEND_DEFER="${VLLM_V41_PP_SEND_DEFER:-0}"
export VLLM_V41_STEP_TIMING="${VLLM_V41_STEP_TIMING:-0}"

export Q27_FUSE=0
export INKLING_V100=0
export Q4S_FUSE="${Q4S_FUSE-1}"
export Q4S_GGUF_ADAPTER="${Q4S_GGUF_ADAPTER-1}"
export Q4S_EP4_GGUF="${Q4S_EP4_GGUF-1}"
export Q4S_GGUF_DENSE="${Q4S_GGUF_DENSE-1}"
export Q4S_NVFP4_KV="${Q4S_NVFP4_KV-1}"
export Q4S_PLE_PREC="${Q4S_PLE_PREC-auto}"
export Q4S_PROFILE="${Q4S_PROFILE-1}"
export Q4S_DFLY2_CKPT="${Q4S_DFLY2_CKPT-/data/dfly2-checkpoints/q4_r2_lean_445m/export_final}"
export Q4S_DFLY2_W4="${Q4S_DFLY2_W4-1}"
export Q4S_SPEC_K="${Q4S_SPEC_K-7@1,5@2,3@6}"
export Q4S_PP_FASTPATH="${Q4S_PP_FASTPATH-1}"
export Q4S_PP_FUSE_BCAST="${Q4S_PP_FUSE_BCAST-1}"
export Q4S_PP_PHASE_INTERLEAVE="${Q4S_PP_PHASE_INTERLEAVE-0}"
export Q4S_SPARSE_TARGET="${Q4S_SPARSE_TARGET-1}"
export Q4S_REFINE="${Q4S_REFINE:-kv}"
export Q4S_HOST_KV="${Q4S_HOST_KV:-int8}"
export Q4S_NVFP4_PREFILL_DEQUANT_MAX_TOKENS="${Q4S_NVFP4_PREFILL_DEQUANT_MAX_TOKENS:-163840}"

MM_ARGS=()
if [[ "${DECODE_ONLY_NO_VIT}" == "1" ]]; then
  MM_ARGS=(
    --limit-mm-per-prompt "{\"image\":0,\"video\":0}"
  )
else
  MM_ARGS=(
    --model-loader-extra-config "{\"multimodal_safetensors\":\"${VISION_ST}\"}"
    --limit-mm-per-prompt "{\"video\":0}"
    --mm-processor-kwargs "{\"max_pixels\":${MM_MAX_PIXELS}}"
    --mm-encoder-attn-backend TORCH_SDPA
  )
fi

exec "${VENV}/bin/vllm" serve "$MODEL" \
  --served-model-name Qwen4-35B-A3B-Uncensored-AD-Q6_K Qwen4-35B-A3B-UD-Q6_K_XL qwen4-35b-a3b \
  --hf-config-path "$HF_CFG" \
  --tokenizer "$HF_CFG" \
  "${MM_ARGS[@]}" \
  -tp 4 -pp 2 \
  --dtype half \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens "$MAX_BATCHED" \
  --long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD" \
  --long-prefill-token-threshold-adaptive \
  --block-size 2048 \
  --mamba-block-size 2048 \
  --attention-backend FLASH_ATTN_V100 \
  --enable-prefix-caching \
  --prefix-caching-hash-algo sha256 \
  --partial-prefix-cache \
  --enable-prompt-tokens-details \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --trust-remote-code \
  --host "$HOST" --port "$PORT"
