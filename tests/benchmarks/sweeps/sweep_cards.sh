#!/usr/bin/env bash
# Data-driven 4-Card Sweep Driver (Board 1: GPUs 4,5,6,7, :8099).
# Usage: bash tests/benchmarks/sweeps/sweep_cards.sh [q4s_nvfp4|q4s_gguf|q27|ink|all]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_vllm_server.sh
source "${SCRIPT_DIR}/lib_vllm_server.sh"

PHASE="${1:-all}"
export VENV="${VENV:-/data/venvs/1cat_161}"
export WORK_DIR="${WORK_DIR:-/data/1cat/work/v161}"
export RESDIR="${RESDIR:-${WORK_DIR}/card_results_v031}"
export PORT="${PORT:-8099}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
FORCE="${FORCE:-0}"
mkdir -p "${RESDIR}"

M_Q6KXL="/data/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
M_Q8_0="/data/models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
M_Q8KXL="/data/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"

is_done() {
  [[ "${FORCE}" = "1" ]] && return 1
  local f="${RESDIR}/$1.json"
  [[ -s "$f" ]] || return 1
  "${VENV}/bin/python" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d.get("kv_cache_tokens",0)>0 and (d.get("panels") or "fp16kv" in d.get("label",""))' "$f" >/dev/null 2>&1
}

run_case() {
  local label="$1"; shift
  is_done "$label" && return 0
  wait_gpus_clean "${CUDA_VISIBLE_DEVICES}"
  rm -f "${RESDIR}/${label}.json"
  "${SCRIPT_DIR}/run_bench.sh" --suite cards --label "$label" "$@"
  wait_gpus_clean "${CUDA_VISIBLE_DEVICES}"
}

run_q4s_nvfp4() {
  GPU_UTIL=0.86 MAX_SEQS=8 Q4S_FUSE=0 \
    run_case q4s_v161_stock_mtp4 --profile q4s_nvfp4 --agent-levels 1,4,8 --decode-levels 1,4,8 \
      --spec-json '{"method":"mtp","num_speculative_tokens":4}'

  GPU_UTIL=0.86 MAX_SEQS=16 Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=0 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
  Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 Q4S_SPEC_K="7@1,5@4,4@7" Q4S_SPARSE_TARGET=1 \
    run_case q4s_v161_ep4_dfly2_fp16kv --profile q4s_nvfp4 --panels ""

  for entry in "q4s_v161_s874_refine_off:off:" "q4s_v161_s874_refine_int8kv:kv:int8" \
               "q4s_v161_s874_refine_fp16v:v:fp16" "q4s_v161_s874_refine_fp16kv:kv:fp16"; do
    IFS=":" read -r label refine host_kv <<< "$entry"
    GPU_UTIL=0.86 MAX_SEQS=16 Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
    Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 Q4S_SPEC_K="7@1,5@4,4@7" Q4S_SPARSE_TARGET=1 \
    Q4S_REFINE="$refine" Q4S_HOST_KV="$host_kv" \
      run_case "$label" --profile q4s_nvfp4
  done
}

run_q4s_gguf() {
  for entry in "q4s_v161_gguf_q6kxl_stock_nospec:${M_Q6KXL}:0.86" \
               "q4s_v161_gguf_q8_0_stock_nospec:${M_Q8_0}:0.86" \
               "q4s_v161_gguf_q8kxl_stock_nospec:${M_Q8KXL}:0.89"; do
    IFS=":" read -r label model util <<< "$entry"
    GPU_UTIL="$util" MAX_SEQS=16 FN_HC_ASYNC_PULL=0 \
    Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=0 Q4S_GGUF_DENSE=0 Q4S_NVFP4_KV=0 Q4S_PLE_PREC=off Q4S_PROFILE=0 \
    VLLM_SM70_QWEN38_HYBRID_PLE=0 VLLM_PLE_CPU_OFFLOAD=0 VLLM_PLE_DISK_OFFLOAD=0 VLLM_QWEN4EXP_PLE_HOST_GIB=5.6 \
      run_case "$label" --profile q4s_gguf --model "$model" -- --kernel-config '{"ple_disk_cascade":false}'
  done

  for entry in "q4s_v161_gguf_q6kxl_refine_off:${M_Q6KXL}:off:" \
               "q4s_v161_gguf_q6kxl_refine_int8kv:${M_Q6KXL}:kv:int8" \
               "q4s_v161_gguf_q6kxl_refine_fp16kv:${M_Q6KXL}:kv:fp16" \
               "q4s_v161_gguf_q8_0_refine_off:${M_Q8_0}:off:" \
               "q4s_v161_gguf_q8kxl_refine_off:${M_Q8KXL}:off:" \
               "q4s_v161_gguf_q8kxl_refine_int8kv:${M_Q8KXL}:kv:int8" \
               "q4s_v161_gguf_q8kxl_refine_fp16kv:${M_Q8KXL}:kv:fp16"; do
    IFS=":" read -r label model refine host_kv <<< "$entry"
    GPU_UTIL=0.86 MAX_SEQS=16 Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1 \
    Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 \
    Q4S_SPEC_K="7@1,5@4,4@7" Q4S_SPARSE_TARGET=1 Q4S_REFINE="$refine" Q4S_HOST_KV="$host_kv" \
      run_case "$label" --profile q4s_gguf --model "$model"
  done
}

run_q27() {
  for entry in "q27_v161_stock_mtp4_int8:int8" "q27_v161_stock_mtp4_fp8:fp8_e4m3"; do
    IFS=":" read -r label kvd <<< "$entry"
    GPU_UTIL=0.88 MAX_SEQS=32 Q27_FUSE=0 \
      run_case "$label" --profile q27_nvfp4 --kv-dtype "$kvd" --decode-levels 1,4,8,16,32 \
        --spec-json '{"method":"mtp","num_speculative_tokens":4}'
  done
  local spec='{"method":"mtp","num_speculative_tokens":5}'
  for entry in "q27_v161_fp8_dfly2:0:0::off" "q27_v161_k6v4_dfly2:1:0::off" \
               "q27_v161_ts_qjl2_k6v4_dfly2:0:1:k6v4:off" \
               "q27_v161_ts_qjl2_int8kv_dfly2:0:1:int8:kv" \
               "q27_v161_ts_qjl2_fp16kv_dfly2:0:1:fp16:kv"; do
    IFS=":" read -r label k6v4 ts host_kv refine <<< "$entry"
    GPU_UTIL=0.88 MAX_SEQS=32 Q27_FUSE=1 Q27_DP=1 Q27_DFLY2_W4=1 Q27_SPF=1 Q27_APC_FIX=1 \
    Q27_DFLY2_CKPT=/data/models/Qwen3.8-27B-DFly2-Pilot-OnPolicy-NVFP4-FP8 Q27_SPEC_K="5@1,3@4,2@17" \
    Q27_K6V4="$k6v4" Q27_K6V4_SINKS=64 Q27_K6V4_RECENT=256 \
    Q27_TS_QJL2="$ts" Q27_TS_HOST_KV="$host_kv" Q27_TS_REFINE="$refine" Q27_TS_TOP_FRAC=0.125 Q27_TS_HOT_MB=512 \
      run_case "$label" --profile q27_nvfp4 --kv-dtype fp8_e4m3 --decode-levels 1,4,8,16,32 --spec-json "$spec"
  done
}

run_ink() {
  local spec='{"method":"dflash","model":"/data/models/Inkling-2-Mini-DFly2-Pilot","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
  for entry in "ink_v161_fp8_dfly2:0:0::off" "ink_v161_k6v4_dfly2:1:0::off" \
               "ink_v161_ts_qjl2_k6v4_dfly2:0:1:k6v4:off" \
               "ink_v161_ts_qjl2_int8kv_dfly2:0:1:int8:kv" \
               "ink_v161_ts_qjl2_fp16kv_dfly2:0:1:fp16:kv"; do
    IFS=":" read -r label k6v4 ts host_kv refine <<< "$entry"
    GPU_UTIL=0.88 MAX_SEQS=32 INKLING_V100=1 INKLING_FP8_DENSE_PATH=auto INKLING_FP8_TIERS=attn \
    INKLING_DFLY2_W4=1 INKLING_DFLY2_SCREEN=1 INKLING_SPEC_K="7@1,5@2,3@4" \
    INKLING_K6V4="$k6v4" INKLING_K6V4_SINKS=64 INKLING_K6V4_RECENT=256 \
    INKLING_TS_QJL2="$ts" INKLING_TS_HOST_KV="$host_kv" INKLING_TS_REFINE="$refine" \
    INKLING_TS_TOP_FRAC=0.125 INKLING_TS_HOT_MB=384 \
      run_case "$label" --profile ink_nvfp4 --kv-dtype fp8 --decode-levels 1,4,8,16,32 --spec-json "$spec"
  done
}

case "${PHASE}" in
  q4s_nvfp4) run_q4s_nvfp4 ;;
  q4s_gguf)  run_q4s_gguf ;;
  q4s)       run_q4s_nvfp4; run_q4s_gguf ;;
  q27)       run_q27 ;;
  ink)       run_ink ;;
  q27_ink)   run_q27; run_ink ;;
  all)       run_q4s_nvfp4; run_q4s_gguf; run_q27; run_ink ;;
  *)         echo "Unknown phase: ${PHASE}" >&2; exit 2 ;;
esac
echo "=== SWEEP PHASE '${PHASE}' COMPLETE ==="
