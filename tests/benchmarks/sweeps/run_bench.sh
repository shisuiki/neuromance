#!/usr/bin/env bash
# Unified parameterized 4xV100 benchmark runner for NEUROMANCE.
# Consolidates card sweeps, convex-hull swarm runs, and tiered KV offload benchmarks.
#
# Usage:
#   run_bench.sh --profile <q4s_nvfp4|q4s_gguf|q4s_q6kxl|q4s_q8kxl|q27_nvfp4|ink_nvfp4> \
#                --suite <cards|swarm|kv_offload> --label <name> [options] [-- <extra vllm args>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITES_DIR="$(cd "${SCRIPT_DIR}/../suites" && pwd)"
# shellcheck source=lib_vllm_server.sh
source "${SCRIPT_DIR}/lib_vllm_server.sh"

PROFILE=""
SUITE="cards"
LABEL=""
VENV="${VENV:-/data/venvs/1cat_161}"
WORK_DIR="${WORK_DIR:-${TMPDIR:-/tmp}/neuromance_bench}"
RESDIR="${RESDIR:-}"
PORT="${PORT:-8099}"
MODEL_OVERRIDE=""
SPEC_JSON=""
KV_DTYPE=""
PANELS="prefill,decode,agentic"
AGENT_LEVELS="1,4,8,16"
DECODE_LEVELS="1,2,4,8,16"
OFFLOAD_MODE="" # baseline | tier1 | tier2 | tier2_warm
RING_DIR="${RING_DIR:-/data/kv_flash_ring_bench}"
EXTRA_ENV=""
EXTRA_VLLM_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)       PROFILE="$2"; shift 2 ;;
    --suite)         SUITE="$2"; shift 2 ;;
    --label)         LABEL="$2"; shift 2 ;;
    --venv)          VENV="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --model)         MODEL_OVERRIDE="$2"; shift 2 ;;
    --spec-json)     SPEC_JSON="$2"; shift 2 ;;
    --kv-dtype)      KV_DTYPE="$2"; shift 2 ;;
    --panels)        PANELS="$2"; shift 2 ;;
    --agent-levels)  AGENT_LEVELS="$2"; shift 2 ;;
    --decode-levels) DECODE_LEVELS="$2"; shift 2 ;;
    --offload-mode)  OFFLOAD_MODE="$2"; shift 2 ;;
    --extra-env)     EXTRA_ENV="$2"; shift 2 ;;
    --)              shift; EXTRA_VLLM_ARGS=("$@"); break ;;
    *)               echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$PROFILE" ]] || { echo "Missing --profile" >&2; exit 2; }
[[ -n "$LABEL" ]] || LABEL="${PROFILE}_${SUITE}${OFFLOAD_MODE:+_${OFFLOAD_MODE}}"
RESDIR="${RESDIR:-${WORK_DIR}/${SUITE}_results}"
mkdir -p "${WORK_DIR}" "${RESDIR}"

LOG="${RESDIR}/${LABEL}.server.log"
OUT="${RESDIR}/${LABEL}.json"

setup_vllm_env "$VENV"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${WORK_DIR}/vllm_cache_${PROFILE}_$(basename "$VENV")}"
export Q4S_FUSE="${Q4S_FUSE:-0}" Q27_FUSE="${Q27_FUSE:-0}" INKLING_V100="${INKLING_V100:-0}"

SERVED_NAME=""
VLLM_ARGS=()
SWARM_ARGS=(--batches 1,4,8,12 --ctx-shared 26000 --ctx-unique 4000 --max-tokens 256)
KV_BENCH_ARGS=()

case "$PROFILE" in
  q4s_nvfp4)
    SERVED_NAME="qwen4-35b-a3b"
    MODEL="${MODEL_OVERRIDE:-/data/models/Qwen4-35B-A3B-NVFP4}"
    VLLM_ARGS=(
      "$MODEL" --served-model-name "$SERVED_NAME"
      --tokenizer "${TOKENIZER_PATH:-/data/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat}"
      -tp 4 --dtype half --gpu-memory-utilization "${GPU_UTIL:-0.88}"
      --max-model-len "${MAX_LEN:-163840}" --max-num-seqs "${MAX_SEQS:-16}"
      --max-num-batched-tokens "${MAX_BATCHED:-8192}"
      --block-size 2048 --mamba-block-size 2048
      --attention-backend FLASH_ATTN_V100
      --enable-prefix-caching --partial-prefix-cache --enable-prompt-tokens-details
      --trust-remote-code --seed 0
    )
    [[ "$SUITE" == "cards" ]] && VLLM_ARGS+=(--language-model-only)
    ;;

  q4s_gguf|q4s_q6kxl|q4s_q8kxl)
    SERVED_NAME="qwen4-35b-a3b"
    if [[ -n "$MODEL_OVERRIDE" ]]; then
      MODEL="$MODEL_OVERRIDE"
    elif [[ "$PROFILE" == "q4s_q8kxl" ]]; then
      MODEL="/data/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
    else
      MODEL="/data/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    fi
    VLLM_ARGS=(
      "$MODEL" --served-model-name "$SERVED_NAME"
      --hf-config-path /data/models/Qwen4-35B-A3B-GGUF/hf-vision-config
      --tokenizer /data/models/Qwen4-35B-A3B-GGUF/hf-vision-config
      --model-loader-extra-config '{"multimodal_safetensors":"/data/models/Qwen4-35B-A3B-GGUF/qwen4_vision_tower.safetensors"}'
      --limit-mm-per-prompt '{"image":4,"video":0}'
      --mm-processor-kwargs '{"max_pixels":1003520}'
      --mm-encoder-attn-backend TORCH_SDPA
      -tp 4 --dtype half --gpu-memory-utilization "${GPU_UTIL:-0.88}"
      --max-model-len "${MAX_LEN:-163840}" --max-num-seqs "${MAX_SEQS:-16}"
      --max-num-batched-tokens "${MAX_BATCHED:-8192}"
      --block-size 2048 --mamba-block-size 2048
      --attention-backend FLASH_ATTN_V100
      --enable-prefix-caching --partial-prefix-cache --prefix-caching-hash-algo sha256
      --enable-prompt-tokens-details
      --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
      --trust-remote-code --seed 0
    )
    KV_BENCH_ARGS=(--sessions 20 --concurrency 4 --ctx-tokens 21500 --r1-max-tokens 64 --r2-max-tokens 192 --no-think --settle-s 4.0)
    ;;

  q27_nvfp4)
    SERVED_NAME="qwen3.8-27b"
    MODEL="${MODEL_OVERRIDE:-/data/models/Qwen3.8-27B-NVFP4}"
    VLLM_ARGS=(
      "$MODEL" --served-model-name "$SERVED_NAME"
      -tp 4 --dtype half --kv-cache-dtype "${KV_DTYPE:-fp8_e4m3}"
      --attention-backend FLASH_ATTN_V100 --gpu-memory-utilization "${GPU_UTIL:-0.88}"
      --max-model-len "${MAX_LEN:-32768}" --max-num-batched-tokens "${MAX_BATCHED:-4096}"
      --max-num-seqs "${MAX_SEQS:-32}" --block-size 2048 --mamba-block-size 2048
      --trust-remote-code --seed 0 --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'
      --enable-prefix-caching --partial-prefix-cache --prefix-caching-hash-algo sha256
      --enable-prompt-tokens-details --no-split-mtp-phase-pure
    )
    [[ "$IS_NEUROMANCE" -eq 0 ]] && VLLM_ARGS+=(--prefix-cache-retention-interval 8192 --mamba-cache-mode align)
    SWARM_ARGS=(--batches 1,4,8 --ctx-shared 20000 --ctx-unique 3000 --max-tokens 256 --skip-mixed)
    KV_BENCH_ARGS=(--sessions 14 --concurrency 4 --ctx-tokens 17500 --r1-max-tokens 64 --r2-max-tokens 192 --no-think --settle-s 4.0)
    ;;

  ink_nvfp4)
    SERVED_NAME="inkling-2-mini"
    MODEL="${MODEL_OVERRIDE:-/data/models/Inkling-2-Mini}"
    VLLM_ARGS=(
      "$MODEL" --served-model-name "$SERVED_NAME"
      -tp 4 --dtype half --kv-cache-dtype "${KV_DTYPE:-fp8}"
      --gpu-memory-utilization "${GPU_UTIL:-0.88}"
      --max-model-len "${MAX_LEN:-32768}" --max-num-batched-tokens "${MAX_BATCHED:-4096}"
      --max-num-seqs "${MAX_SEQS:-32}" --enable-prefix-caching
      --trust-remote-code --seed 0 --no-split-mtp-phase-pure
      -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
    )
    SWARM_ARGS=(--batches 1,4,8 --ctx-shared 20000 --ctx-unique 3000 --max-tokens 256 --skip-mixed)
    ;;

  *)
    echo "Unknown profile: $PROFILE" >&2; exit 2 ;;
esac

[[ -n "$SPEC_JSON" ]] && VLLM_ARGS+=(--speculative-config "$SPEC_JSON")

if [[ "$SUITE" == "kv_offload" ]]; then
  if [[ "$PROFILE" == q4s_* ]]; then
    VLLM_ARGS+=(--num-gpu-blocks-override "${NUM_GPU_BLOCKS_OVERRIDE:-160}")
    case "$OFFLOAD_MODE" in
      tier1)
        VLLM_ARGS+=(--kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"NeuromanceTieredOffloadingSpec","cpu_bytes_to_use":30064771072,"eviction_policy":"lru","secondary_tiers":[]}}') ;;
      tier2|tier2_warm)
        [[ "$OFFLOAD_MODE" == "tier2" ]] && rm -rf "${RING_DIR}/q4s"
        VLLM_ARGS+=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"NeuromanceTieredOffloadingSpec\",\"cpu_bytes_to_use\":7516192768,\"eviction_policy\":\"lru\",\"secondary_tiers\":[{\"type\":\"neuromance_flash_ring\",\"ring_dir\":\"${RING_DIR}/q4s\",\"max_bytes\":34359738368,\"n_read_threads\":16,\"n_write_threads\":8,\"direct_io\":true,\"shared_index\":true,\"log_interval_s\":10.0}]}}")
        [[ "$OFFLOAD_MODE" == "tier2_warm" ]] && KV_BENCH_ARGS+=(--round2-only) ;;
    esac
  elif [[ "$PROFILE" == "q27_nvfp4" ]]; then
    VLLM_ARGS+=(--num-gpu-blocks-override "${NUM_GPU_BLOCKS_OVERRIDE:-110}")
    if [[ "$OFFLOAD_MODE" == "tier2" ]]; then
      rm -rf "${RING_DIR}/q27"
      VLLM_ARGS+=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"NeuromanceTieredOffloadingSpec\",\"cpu_bytes_to_use\":6442450944,\"eviction_policy\":\"lru\",\"secondary_tiers\":[{\"type\":\"neuromance_flash_ring\",\"ring_dir\":\"${RING_DIR}/q27\",\"max_bytes\":25769803776,\"n_read_threads\":16,\"n_write_threads\":8,\"direct_io\":true,\"shared_index\":true,\"log_interval_s\":10.0}]}}")
    fi
  fi
fi

[[ -n "$EXTRA_ENV" ]] && eval "$EXTRA_ENV"
trap stop_vllm_server EXIT

echo "=== [${LABEL}] Launching ${PROFILE} (suite=${SUITE}, venv=${VENV}, neuromance=${IS_NEUROMANCE}) on :${PORT} ==="
start_and_wait_vllm "$PORT" "$LOG" 600 "${VLLM_ARGS[@]}" "${EXTRA_VLLM_ARGS[@]}"

case "$SUITE" in
  cards)
    run_smoke_probe "$VENV" "$PORT" "$SERVED_NAME"
    KV_CAP=$("${VENV}/bin/python" - "$LOG" <<'PY'
import re, sys
m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", open(sys.argv[1], errors="replace").read())
print(int(m.group(1).replace(",", "")) if m else 0)
PY
    )
    if [[ -n "$PANELS" ]]; then
      "${VENV}/bin/python" "${SUITES_DIR}/bench_cards.py" \
        --base-url "http://127.0.0.1:${PORT}" --model "$SERVED_NAME" \
        --label "$LABEL" --out "$OUT" --panels "$PANELS" --context-mode long \
        --agent-levels "$AGENT_LEVELS" --decode-levels "$DECODE_LEVELS" \
        --kv-capacity "$KV_CAP" --merge
    fi
    [[ -n "${EXTRA_PROBE_PY:-}" ]] && "${VENV}/bin/python" "$EXTRA_PROBE_PY" "$PORT"
    merge_server_metrics "$VENV" "$PORT" "$OUT" "$LOG" "$LABEL" "$T_BOOT"
    ;;
  swarm)
    "${VENV}/bin/python" "${SUITES_DIR}/bench_swarm.py" \
      --url "http://127.0.0.1:${PORT}" --model "$SERVED_NAME" \
      "${SWARM_ARGS[@]}" --out-json "$OUT"
    ;;
  kv_offload)
    "${VENV}/bin/python" "${SUITES_DIR}/bench_s_gg_c.py" \
      --base-url "http://127.0.0.1:${PORT}" --model "$SERVED_NAME" \
      "${KV_BENCH_ARGS[@]}" --out-json "$OUT"
    ;;
  *)
    echo "Unknown suite: $SUITE" >&2; exit 2 ;;
esac
