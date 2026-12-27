#!/usr/bin/env bash
# Shared server lifecycle, CUDA/vf environment setup, health polling, smoke probe, and metrics
# merger for NEUROMANCE benchmark sweep scripts.

setup_vllm_env() {
  local venv="$1"
  export PATH="/usr/local/cuda-12.9/bin:${venv}/bin:${PATH}"
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
  export HF_HUB_OFFLINE=1
  export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
  export CUDA_DISABLE_PERF_BOOST=1
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export VLLM_USE_V2_MODEL_RUNNER=1
  export VLLM_USE_SPINLOOP_EXT="${VLLM_USE_SPINLOOP_EXT:-1}"
  export VLLM_V41_PIN_CORES="${VLLM_V41_PIN_CORES:-12,13,14,15}"
  export VLLM_V41_PIN_ENGINE="${VLLM_V41_PIN_ENGINE:-16}"

  IS_NEUROMANCE=0
  LAUNCH=("${venv}/bin/vllm")
  if [[ "$(basename "$venv")" == *neuromance* ]] || [[ "${NEUROMANCE_VF:-0}" == "1" ]]; then
    IS_NEUROMANCE=1
    export PATH="/data/neuromance/bin:/usr/local/cuda-12.9/bin:${venv}/bin:${PATH}"
    export Q4S_SM70_CUDA_HOME=/usr/local/cuda-12.9
    export Q27_SM70_CUDA_HOME=/usr/local/cuda-12.9
    export INKLING_SM70_CUDA_HOME=/usr/local/cuda-12.9
    export LD_LIBRARY_PATH="/data/neuromance/nccl-cu12:${LD_LIBRARY_PATH:-}"
    if [[ -x /data/neuromance/bin/vf ]]; then
      LAUNCH=(/data/neuromance/bin/vf "${venv}/bin/vllm")
    fi
  fi
}

wait_gpus_clean() {
  local gpus="${1:-${CUDA_VISIBLE_DEVICES:-4,5,6,7}}"
  local i n pid
  for i in $(seq 1 25); do
    n=$(nvidia-smi -i "${gpus}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c "[0-9]" || true)
    [[ "${n:-0}" -eq 0 ]] && return 0
    sleep 1
  done
  for pid in $(nvidia-smi -i "${gpus}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do
    kill -9 "$pid" 2>/dev/null || true
  done
  sleep 2
}

stop_vllm_server() {
  local pid="${SRV_PID:-}"
  if [[ -n "$pid" ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 25); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
  wait_gpus_clean "${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
}

start_and_wait_vllm() {
  local port="$1" log="$2" timeout_s="$3"
  shift 3
  T_BOOT_START=$(date +%s)
  setsid "${LAUNCH[@]}" serve "$@" --host 127.0.0.1 --port "$port" > "$log" 2>&1 < /dev/null &
  SRV_PID=$!
  local i
  for i in $(seq 1 "$timeout_s"); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "Server exited early! Last 60 lines of ${log}:" >&2
      tail -n 60 "$log" >&2
      return 1
    fi
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      T_BOOT=$(( $(date +%s) - T_BOOT_START ))
      echo "Server READY on :${port} in ${T_BOOT}s"
      return 0
    fi
    sleep 1
  done
  echo "Timed out waiting for :${port}/health! Last 60 lines of ${log}:" >&2
  tail -n 60 "$log" >&2
  return 1
}

run_smoke_probe() {
  local venv="$1" port="$2" model="$3"
  "${venv}/bin/python" - "$port" "$model" <<'PY'
import json, sys, urllib.request
port, model = sys.argv[1], sys.argv[2]
url = f"http://127.0.0.1:{port}/v1/completions"
for name, body in [
    ("T=0", {"model": model, "prompt": "The capital of France is", "max_tokens": 24, "temperature": 0.0}),
    ("T=0.6", {"model": model, "prompt": "def fib(n):\n", "max_tokens": 32, "temperature": 0.6}),
]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
    txt = d["choices"][0]["text"]
    print(f"  [SMOKE {name}] {txt!r}", flush=True)
    assert len(txt.strip()) > 0
PY
}

merge_server_metrics() {
  local venv="$1" port="$2" out_json="$3" log="$4" label="$5" t_boot="$6"
  local metrics
  metrics=$(curl -fsS "http://127.0.0.1:${port}/metrics" || true)
  METRICS_TEXT="$metrics" "${venv}/bin/python" - "$out_json" "$log" "$label" "$t_boot" <<'PY'
import json, os, re, sys
out_p, log_p, label, t_boot = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
d = json.load(open(out_p)) if os.path.exists(out_p) else {"label": label, "panels": {}}
txt = open(log_p, errors="replace").read()
d["boot_s"] = t_boot
m_kv = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
m_cc = re.search(r"Maximum concurrency.*?:\s*([\d.]+)x", txt)
if m_kv:
    d["kv_cache_tokens"] = int(m_kv.group(1).replace(",", ""))
if m_cc:
    d["max_conc_x"] = float(m_cc.group(1))
mtxt = os.environ.get("METRICS_TEXT", "")
for k in (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
):
    mm = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9eE.+-]+)", mtxt, re.M)
    if mm:
        d[k.split(":")[1]] = float(mm.group(1))
if d.get("spec_decode_num_drafts_total"):
    d["overall_tau"] = round(d["spec_decode_num_accepted_tokens_total"] / d["spec_decode_num_drafts_total"] + 1.0, 3)
json.dump(d, open(out_p, "w"), indent=2)
dec = d.get("panels", {}).get("decode", {})
ag = d.get("panels", {}).get("agentic", {})
print(
    f"[{d.get('label')}] DONE: kv={d.get('kv_cache_tokens')} ({d.get('max_conc_x')}x) "
    f"tau={d.get('overall_tau')} C1={dec.get('1',{}).get('agg_decode_tok_s')} "
    f"C4={dec.get('4',{}).get('agg_decode_tok_s')} C8={dec.get('8',{}).get('agg_decode_tok_s')} "
    f"S1={ag.get('1',{}).get('agg_out_tok_s')} S8={ag.get('8',{}).get('agg_out_tok_s')}",
    flush=True,
)
PY
}
