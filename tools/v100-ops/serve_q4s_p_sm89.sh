#!/usr/bin/env bash
# Disaggregated SM89 Prefill Node (`P`) launcher for Qwen4-35B-A3B on RTX 4090-48G.
#
# Runs TP=1, PP=1, --enforce-eager with:
#   - q4sfuse.sm89_prefill: W8A8 INT8 Tensor-Core dense GEMMs, grouped-row QSA (G=8),
#     FlashInfer GDN, CUBLAS_COMPUTE_16F unquantized GEMMs, and direct SM89 FP16 -> V100
#     NVFP4 (sub_block_size=64, hs=148) + Host-UVA int8/int8 (576 B/tok) KV packing.
#   - Vision tower (ViT) exclusively on `P` (offloaded off all 8 V100 decode GPUs).
#   - Tier-1 Host-DRAM prefix cache (`OffloadingConnector`, default 48 GiB pinned CPU RAM via
#     `P_CPU_OFFLOAD_GB`) paired with `HoneycombPDConnector` inside `MultiConnector`, so 48+
#     long-context agents keep multi-turn prefixes warm in host RAM instead of evicting out of
#     the 4090's 297K-token FP16 VRAM pool.
#   - HoneycombPDConnector (kv_producer) exporting chunk-pipelined KV + TP=4 pre-sliced GDN/PLE
#     states over /dev/shm/honeycomb_pd to PP2-D.
set -euo pipefail

VENV="${VENV:-/data/venvs/neuromance_cu13}"
MODEL="${MODEL:-/data/models/Qwen4-35B-A3B-Uncensored-GGUF/AD-Q6_K-Repair/Qwen4-35B-A3B-Uncensored-AD-Q6_K-Repair-00001-of-00002.gguf}"
HF_CFG="${HF_CFG:-/data/models/Qwen4-35B-A3B-GGUF/hf-vision-config}"
VISION_ST="${VISION_ST:-/data/models/Qwen4-35B-A3B-GGUF/qwen4_vision_tower.safetensors}"
PORT="${PORT:-8031}"
HOST="${HOST:-127.0.0.1}"
MAX_LEN="${MAX_LEN:-163840}"
MAX_SEQS="${MAX_SEQS:-8}"
MAX_BATCHED="${MAX_BATCHED:-4096}"
GPU_UTIL="${GPU_UTIL:-0.92}"
P_CPU_OFFLOAD_GB="${P_CPU_OFFLOAD_GB:-48}"
MM_MAX_PIXELS="${MM_MAX_PIXELS:-1003520}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -d "${REPO_ROOT}/packages/q4sfuse" && -d "${REPO_ROOT}/packages/neuromance-kv" ]]; then
  export PYTHONPATH="${REPO_ROOT}/packages/q4sfuse:${REPO_ROOT}/packages/neuromance-kv${PYTHONPATH:+:${PYTHONPATH}}"
fi

if [[ -z "${CUDA_HOME:-}" || ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
  for _cand in /usr/local/cuda-13.5 /usr/local/cuda-13.2 /usr/local/cuda-13.0 /usr/local/cuda-13 /usr/local/cuda-12.9 /usr/local/cuda; do
    if [[ -x "${_cand}/bin/nvcc" ]]; then
      CUDA_HOME="${_cand}"
      break
    fi
  done
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${VENV}/bin:${PATH}"
export HF_HUB_OFFLINE=1
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-8}"
# Non-offloading KVTransferConfig forbids expandable_segments:True.
unset PYTORCH_CUDA_ALLOC_CONF || true
export HONEYCOMB_PD_SHM_DIR="${HONEYCOMB_PD_SHM_DIR:-/dev/shm/honeycomb_pd}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FLASHINFER_GDN="${VLLM_USE_FLASHINFER_GDN:-1}"

export Q27_FUSE=0
export INKLING_V100=0
export Q4S_FUSE=1
export Q4S_SM89_PREFILL=1
export Q4S_SM89_MODE="${Q4S_SM89_MODE:-int8}"
export Q4S_SM89_MOE_MODE="${Q4S_SM89_MOE_MODE:-same}"
export Q4S_SM89_QSA_GROUPED="${Q4S_SM89_QSA_GROUPED:-1}"
export Q4S_SM89_ACC16_UNQUANT="${Q4S_SM89_ACC16_UNQUANT:-1}"
export Q4S_PLE_PREC="${Q4S_PLE_PREC:-auto}"

mkdir -p "$HONEYCOMB_PD_SHM_DIR"
PD_CONN_JSON="{\"kv_connector\":\"HoneycombPDConnector\",\"kv_connector_module_path\":\"neuromance_kv.pd_shm_connector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"pd_shm_dir\":\"${HONEYCOMB_PD_SHM_DIR}\",\"sub_block_size\":64,\"include_refine\":true,\"include_mamba_snapshots\":true,\"decode_tp_size\":4}}"
if [[ "${P_CPU_OFFLOAD_GB}" != "0" ]]; then
  P_CPU_OFFLOAD_BYTES=$(( P_CPU_OFFLOAD_GB * 1024 * 1024 * 1024 ))
  KV_TRANSFER_JSON="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":${P_CPU_OFFLOAD_BYTES}}},${PD_CONN_JSON}]}}"
else
  KV_TRANSFER_JSON="${PD_CONN_JSON}"
fi

exec "${VENV}/bin/vllm" serve "$MODEL" \
  --served-model-name Qwen4-35B-A3B-Uncensored-AD-Q6_K Qwen4-35B-A3B-UD-Q6_K_XL qwen4-35b-a3b \
  --hf-config-path "$HF_CFG" \
  --tokenizer "$HF_CFG" \
  --model-loader-extra-config "{\"multimodal_safetensors\":\"${VISION_ST}\"}" \
  --limit-mm-per-prompt '{"video":0}' \
  --mm-processor-kwargs "{\"max_pixels\":${MM_MAX_PIXELS}}" \
  --mm-encoder-attn-backend TORCH_SDPA \
  -tp 1 -pp 1 \
  --dtype half \
  --enforce-eager \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens "$MAX_BATCHED" \
  --block-size 2048 \
  --mamba-block-size 2048 \
  --enable-prefix-caching \
  --prefix-caching-hash-algo sha256 \
  --enable-prompt-tokens-details \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --kv-transfer-config "$KV_TRANSFER_JSON" \
  --trust-remote-code \
  --host "$HOST" --port "$PORT"
