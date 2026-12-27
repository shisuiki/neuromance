#!/usr/bin/env bash
# Disaggregated Decode Pool (`PP2-D`) launcher for Qwen4-35B-A3B on 8x V100-SXM2-16GB.
#
# Homogenized for symmetric PCIe 3.0 x8 backplane topology (both 4-GPU boards treated as 4x PCIe 3.0 x8;
# zero asymmetric x16 board placement or x16-skewed layer splits):
#   1. Natural symmetric board order: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 (PP0=0..3, PP1=4..7).
#   2. Symmetric 20,20 split (5 QSA + 15 GDN per stage) — balances compute & KV under symmetric x8/x8.
#   3. VLLM_V41_PP_RANK0=1 + q4sfuse.pp_fastpath (V2 padded intermediate-tensor bridge + fused
#      single-broadcast PPHandler + PP>=2 SM70 GDN spec-replay + pd_api_hook). Keep RECV_EARLY=0,
#      RECV_SIDE=0, SEND_DEFER=0.
#   4. DECODE_ONLY_NO_VIT=1 + PD_DISAGG=1 (HoneycombPDConnector kv_consumer):
#      Offloads Vision tower & all prefill compute to SM89 Prefill GPU (`serve_q4s_p_sm89.sh`),
#      dedicating all 8x V100s exclusively to DFly2-KV speculative decode (~4.68M GPU KV tokens
#      with SM70 GDN spec-replay: 9 fixed state blocks/req vs 37 without replay).
set -euo pipefail

VENV="${VENV:-/data/venvs/1cat_161}"
MODEL="${MODEL:-/data/models/Qwen4-35B-A3B-Uncensored-GGUF/AD-Q6_K-Repair/Qwen4-35B-A3B-Uncensored-AD-Q6_K-Repair-00001-of-00002.gguf}"
HF_CFG="${HF_CFG:-/data/models/Qwen4-35B-A3B-GGUF/hf-vision-config}"
VISION_ST="${VISION_ST:-/data/models/Qwen4-35B-A3B-GGUF/qwen4_vision_tower.safetensors}"
PORT="${PORT:-8021}"
HOST="${HOST:-127.0.0.1}"
MAX_LEN="${MAX_LEN:-163840}"
MAX_SEQS="${MAX_SEQS:-64}"
MAX_BATCHED="${MAX_BATCHED:-512}"
GPU_UTIL="${GPU_UTIL:-0.88}"
DECODE_ONLY_NO_VIT="${DECODE_ONLY_NO_VIT:-1}"
PD_DISAGG="${PD_DISAGG:-1}"
MM_MAX_PIXELS="${MM_MAX_PIXELS:-1003520}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -d "${REPO_ROOT}/packages/q4sfuse" && -d "${REPO_ROOT}/packages/neuromance-kv" ]]; then
  export PYTHONPATH="${REPO_ROOT}/packages/q4sfuse:${REPO_ROOT}/packages/neuromance-kv${PYTHONPATH:+:${PYTHONPATH}}"
fi
export PATH="/usr/local/cuda-12.9/bin:${VENV}/bin:${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export HF_HUB_OFFLINE=1
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Homogenized symmetric 4x PCIe 3.0 x8 per board (PP0=GPUs 0..3, PP1=GPUs 4..7).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export CUDA_DISABLE_PERF_BOOST=1
if [[ "${PD_DISAGG}" == "1" ]]; then
  # Non-offloading KVTransferConfig forbids expandable_segments:True.
  unset PYTORCH_CUDA_ALLOC_CONF || true
else
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi
export HONEYCOMB_PD_SHM_DIR="${HONEYCOMB_PD_SHM_DIR:-/dev/shm/honeycomb_pd}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_SPINLOOP_EXT=1
export VLLM_V41_PIN_CORES="${VLLM_V41_PIN_CORES:-6,7,8,9,12,13,14,15}"
export VLLM_V41_PIN_ENGINE="${VLLM_V41_PIN_ENGINE:-10}"
export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-20,20}"
export VLLM_V41_PP_MICRO="${VLLM_V41_PP_MICRO:-1}"
export VLLM_V41_DECODE_PROTECT="${VLLM_V41_DECODE_PROTECT:-1}"
export VLLM_V41_PP_RANK0="${VLLM_V41_PP_RANK0:-1}"
export VLLM_V41_PP_RECV_EARLY="${VLLM_V41_PP_RECV_EARLY:-0}"
export VLLM_V41_PP_RECV_SIDE="${VLLM_V41_PP_RECV_SIDE:-0}"
export VLLM_V41_PP_SEND_DEFER="${VLLM_V41_PP_SEND_DEFER:-0}"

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
export Q4S_SPEC_K="${Q4S_SPEC_K-7@1,5@2,3@6,2@17,1@33}"
export Q4S_PP_FASTPATH="${Q4S_PP_FASTPATH-1}"
export Q4S_PP_FUSE_BCAST="${Q4S_PP_FUSE_BCAST-1}"
export Q4S_PP_GDN_SPEC_REPLAY="${Q4S_PP_GDN_SPEC_REPLAY-1}"
if [[ "${PD_DISAGG}" == "1" ]]; then
  # Pure decode pool receives prefilled KV from P; skip prefill breakable-CG capture to save VRAM.
  export Q4S_BREAKABLE_CG="${Q4S_BREAKABLE_CG:-0}"
fi
export Q4S_SPARSE_TARGET="${Q4S_SPARSE_TARGET-1}"
export Q4S_REFINE="${Q4S_REFINE:-kv}"
export Q4S_HOST_KV="${Q4S_HOST_KV:-int8}"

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

PD_ARGS=()
if [[ "${PD_DISAGG}" == "1" ]]; then
  mkdir -p "$HONEYCOMB_PD_SHM_DIR"
  PD_ARGS=(
    --kv-transfer-config "{\"kv_connector\":\"HoneycombPDConnector\",\"kv_connector_module_path\":\"neuromance_kv.pd_shm_connector\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":{\"pd_shm_dir\":\"${HONEYCOMB_PD_SHM_DIR}\",\"sub_block_size\":64,\"include_refine\":true,\"include_mamba_snapshots\":true,\"decode_tp_size\":4}}"
  )
fi

exec "${VENV}/bin/vllm" serve "$MODEL" \
  --served-model-name Qwen4-35B-A3B-Uncensored-AD-Q6_K Qwen4-35B-A3B-UD-Q6_K_XL qwen4-35b-a3b \
  --hf-config-path "$HF_CFG" \
  --tokenizer "$HF_CFG" \
  "${MM_ARGS[@]}" \
  "${PD_ARGS[@]}" \
  -tp 4 -pp 2 \
  --dtype half \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens "$MAX_BATCHED" \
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
