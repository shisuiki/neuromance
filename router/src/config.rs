use clap::Parser;
use std::collections::HashSet;
use std::env;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendRole {
    /// Symmetric prefill+decode replica (e.g. 4x V100 TP4/EP4 board).
    Unified,
    /// FLOPS-dense prefill-preferred accelerator (e.g. RTX 4090-48GB TP1 elastic PD node).
    PrefillPreferred,
    /// Bandwidth-dense decode-preferred replica (e.g. V100 decode pool in PD mode).
    DecodePreferred,
}

#[derive(Debug, Clone)]
pub struct BackendSpec {
    pub id: usize,
    pub url: String,
    pub role: BackendRole,
    pub supports_vision: bool,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub shared_pool_id: Option<String>,
}

#[derive(Parser, Debug, Clone)]
#[command(name = "neuromance-router", about = "NEUROMANCE prefix- and prefill-load-aware elastic DP/PD router")]
pub struct CliArgs {
    #[arg(long, default_value = "0.0.0.0")]
    pub host: String,

    #[arg(long, default_value_t = 8001)]
    pub port: u16,

    #[arg(long, num_args = 1.., default_values_t = vec!["http://127.0.0.1:8011".to_string(), "http://127.0.0.1:8012".to_string()])]
    pub backends: Vec<String>,

    /// Optional shared neuromance_shm_ring / honeycomb_shm_ring directory (e.g. /dev/shm/honeycomb_kv_q4s).
    #[arg(long)]
    pub shm_ring_dir: Option<String>,

    /// Background health + /metrics scrape interval in milliseconds.
    #[arg(long, default_value_t = 500)]
    pub poll_ms: u64,

    /// Enable 2-stage disaggregated Prefill (P) -> Decode (D) orchestration via /dev/shm.
    /// Also auto-enabled whenever both DP_PREFILL_BACKENDS and DP_DECODE_BACKENDS are set.
    #[arg(long, default_value_t = false)]
    pub pd_disagg: bool,

    /// Shared /dev/shm directory used by HoneycombPDConnector (default /dev/shm/honeycomb_pd).
    #[arg(long)]
    pub pd_shm_dir: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub host: String,
    pub port: u16,
    pub backends: Vec<BackendSpec>,
    pub shm_ring_dir: Option<String>,
    pub pd_disagg: bool,
    pub pd_shm_dir: String,
    pub poll_ms: u64,
    pub lan_max_model_len: usize,
    pub max_visual_tokens_per_img: usize,
    pub long_text_bytes: usize,
    pub spill_delta: usize,
    pub spill_single_delta: usize,
    pub spill_long_delta: usize,
    pub spill_shm_long_delta: usize,
    pub max_cache_entries: usize,
    pub prefix_ttl_s: f64,
}

fn env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(default)
}

fn env_index_set(name: &str) -> HashSet<usize> {
    env::var(name)
        .unwrap_or_default()
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect()
}

impl RouterConfig {
    pub fn from_cli_and_env(args: CliArgs) -> Self {
        let vision_set = env_index_set("DP_VISION_BACKENDS");
        let prefill_pref_set = env_index_set("DP_PREFILL_BACKENDS");
        let decode_pref_set = env_index_set("DP_DECODE_BACKENDS");

        let shm_ring_dir = args.shm_ring_dir.or_else(|| {
            env::var("DP_SHM_RING_DIR")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });
        let shared_pool_id = shm_ring_dir.as_ref().map(|_| "shm0".to_string());
        let default_prefill_tps = env_f64("DP_BACKEND_PREFILL_TPS", 13500.0);
        let default_decode_tps = env_f64("DP_BACKEND_DECODE_TPS", 420.0);

        let backends: Vec<BackendSpec> = args
            .backends
            .iter()
            .enumerate()
            .map(|(id, raw_url)| {
                let role = if prefill_pref_set.contains(&id) {
                    BackendRole::PrefillPreferred
                } else if decode_pref_set.contains(&id) {
                    BackendRole::DecodePreferred
                } else {
                    BackendRole::Unified
                };
                let prefill_tps = if role == BackendRole::PrefillPreferred {
                    env_f64("DP_PREFILL_NODE_TPS", 35000.0)
                } else {
                    default_prefill_tps
                };
                BackendSpec {
                    id,
                    url: raw_url.trim_end_matches('/').to_string(),
                    role,
                    supports_vision: vision_set.is_empty() || vision_set.contains(&id),
                    prefill_tps,
                    decode_tps: default_decode_tps,
                    shared_pool_id: shared_pool_id.clone(),
                }
            })
            .collect();

        let has_p = backends.iter().any(|b| b.role == BackendRole::PrefillPreferred);
        let has_d = backends.iter().any(|b| b.role == BackendRole::DecodePreferred);
        let env_pd = env::var("DP_PD_DISAGG")
            .ok()
            .map(|v| {
                let s = v.trim().to_ascii_lowercase();
                !s.is_empty() && !matches!(s.as_str(), "0" | "false" | "no" | "off")
            });
        let pd_disagg = env_pd.unwrap_or(args.pd_disagg || (has_p && has_d));
        let pd_shm_dir = args
            .pd_shm_dir
            .or_else(|| {
                env::var("NEUROMANCE_PD_SHM_DIR")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                env::var("HONEYCOMB_PD_SHM_DIR")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "/dev/shm/honeycomb_pd".to_string());

        Self {
            host: args.host,
            port: args.port,
            backends,
            shm_ring_dir,
            pd_disagg,
            pd_shm_dir,
            poll_ms: args.poll_ms.max(100),
            lan_max_model_len: env_usize("DP_LAN_MAX_MODEL_LEN", 98304),
            max_visual_tokens_per_img: env_usize("DP_MAX_VISUAL_TOKENS_PER_IMG", 2048),
            long_text_bytes: env_usize("DP_LONG_TEXT_BYTES", 32768),
            spill_delta: env_usize("DP_SPILL_DELTA", 4),
            spill_single_delta: env_usize("DP_SPILL_SINGLE_DELTA", 2),
            spill_long_delta: env_usize("DP_SPILL_LONG_DELTA", 8),
            spill_shm_long_delta: env_usize("DP_SPILL_SHM_LONG_DELTA", 4),
            max_cache_entries: env_usize("DP_MAX_PREFIX_ENTRIES", 16384),
            prefix_ttl_s: env_f64("DP_PREFIX_TTL_S", 1800.0),
        }
    }
}
