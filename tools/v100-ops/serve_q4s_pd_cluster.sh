#!/usr/bin/env bash
# Launch the full NEUROMANCE Disaggregated Prefill (SM89 RTX 4090-48G) + PP2 Decode (8x V100) cluster:
#   - Prefill Node P  (GPU 8, :8031): serve_q4s_p_sm89.sh
#   - Decode Pool PP2-D (GPUs 0..7, :8021): serve_q4s_pp2d.sh
#   - Rust 2-Stage PD Router (:8020): neuromance-router --pd-disagg
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOG_DIR="${LOG_DIR:-/tmp/honeycomb_pd_cluster}"
ROUTER_BIN="${ROUTER_BIN:-${REPO_ROOT}/router/target/release/neuromance-router}"
ROUTER_HOST="${ROUTER_HOST:-127.0.0.1}"
ROUTER_PORT="${ROUTER_PORT:-8020}"
P_PORT="${P_PORT:-8031}"
D_PORT="${D_PORT:-8021}"
SHM_DIR="${HONEYCOMB_PD_SHM_DIR:-/dev/shm/honeycomb_pd}"
export DP_LAN_MAX_MODEL_LEN="${DP_LAN_MAX_MODEL_LEN:-163840}"

mkdir -p "$LOG_DIR" "$SHM_DIR"
find "$SHM_DIR" -maxdepth 1 -name 'pd_*' -exec rm -rf {} +

echo "[cluster] Starting SM89 Prefill Node P on :${P_PORT} (log: ${LOG_DIR}/p_sm89.log)..."
PORT="$P_PORT" HONEYCOMB_PD_SHM_DIR="$SHM_DIR" \
  setsid bash "${SCRIPT_DIR}/serve_q4s_p_sm89.sh" > "${LOG_DIR}/p_sm89.log" 2>&1 < /dev/null &
P_PID=$!

echo "[cluster] Starting 8x V100 PP2-D Decode Pool on :${D_PORT} (log: ${LOG_DIR}/pp2d.log)..."
PORT="$D_PORT" HONEYCOMB_PD_SHM_DIR="$SHM_DIR" PD_DISAGG=1 DECODE_ONLY_NO_VIT=1 \
  setsid bash "${SCRIPT_DIR}/serve_q4s_pp2d.sh" > "${LOG_DIR}/pp2d.log" 2>&1 < /dev/null &
D_PID=$!

echo "[cluster] Starting Rust PD Router on ${ROUTER_HOST}:${ROUTER_PORT} (log: ${LOG_DIR}/router.log)..."
DP_PREFILL_BACKENDS=0 DP_DECODE_BACKENDS=1 DP_VISION_BACKENDS=0 \
  HONEYCOMB_PD_SHM_DIR="$SHM_DIR" \
  setsid "$ROUTER_BIN" \
    --host "$ROUTER_HOST" --port "$ROUTER_PORT" \
    --backends "http://127.0.0.1:${P_PORT}" "http://127.0.0.1:${D_PORT}" \
    --pd-disagg \
    > "${LOG_DIR}/router.log" 2>&1 < /dev/null &
R_PID=$!

echo "[cluster] PIDs: P=${P_PID} D=${D_PID} Router=${R_PID}"
echo "${P_PID} ${D_PID} ${R_PID}" > "${LOG_DIR}/pids"
