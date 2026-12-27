//! Prometheus exposition parser, backend telemetry extractor, and multi-replica aggregator.
//!
//! 100% backward-compatible with `dp2_prefix_router.py`'s `/metrics` output while adding
//! prefill-queue and `neuromance_shm_ring` router gauges.

use crate::scheduler::{BackendTelemetry, ElasticScheduler};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::OnceLock;

const AVG_METRIC_SUBSTRS: &[&str] = &[
    "kv_cache_usage_perc",
    "gpu_cache_usage_perc",
    "cpu_cache_usage_perc",
    "prefix_cache_hit_rate",
];

fn prom_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)$").unwrap()
    })
}

fn engine_label_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"engine="[^"]*""#).unwrap())
}

/// Extract live KV-cache usage and running/waiting counts from a single vLLM `/metrics` scrape.
pub fn parse_backend_telemetry(text: &str) -> BackendTelemetry {
    let mut tel = BackendTelemetry::default();
    let re = prom_line_re();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(caps) = re.captures(line) else {
            continue;
        };
        let name = &caps[1];
        let Ok(v) = caps[3].parse::<f64>() else {
            continue;
        };
        if !v.is_finite() {
            continue;
        }
        if name.ends_with("kv_cache_usage_perc") || name.ends_with("gpu_cache_usage_perc") {
            tel.kv_usage = Some(v);
        } else if name.ends_with("num_requests_running") {
            tel.num_running = Some(v.max(0.0).round() as usize);
        } else if name.ends_with("num_requests_waiting") {
            tel.num_waiting = Some(v.max(0.0).round() as usize);
        }
    }
    tel
}

/// Format float matching Python `{v:g}` cleanly.
fn fmt_prom_float(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() { "+Inf" } else { "-Inf" }.to_string();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    if v.fract() == 0.0 && v.abs() < 1e15 {
        return format!("{:.0}", v);
    }
    format!("{}", v)
}

/// Merge Prometheus `/metrics` payloads from all healthy replicas and append router gauges.
pub fn aggregate_metrics(valid_texts: &[String], sched: &ElasticScheduler) -> String {
    let re = prom_line_re();
    let eng_re = engine_label_re();

    let mut headers: HashMap<String, Vec<String>> = HashMap::new();
    let mut order: Vec<(String, String)> = Vec::new();
    let mut vals: HashMap<(String, String), Vec<f64>> = HashMap::new();

    for txt in valid_texts {
        for line in txt.lines() {
            if line.is_empty() {
                continue;
            }
            if line.starts_with("# HELP ") || line.starts_with("# TYPE ") {
                let parts: Vec<&str> = line.splitn(4, char::is_whitespace).collect();
                if parts.len() >= 3 {
                    let mname = parts[2].to_string();
                    let list = headers.entry(mname).or_default();
                    let owned = line.to_string();
                    if !list.contains(&owned) {
                        list.push(owned);
                    }
                }
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let Some(caps) = re.captures(line) else {
                continue;
            };
            let name = caps[1].to_string();
            let raw_labels = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            let Ok(v) = caps[3].parse::<f64>() else {
                continue;
            };
            let labels_norm = eng_re.replace_all(raw_labels, r#"engine="0""#).into_owned();
            let key = (name, labels_norm);
            if !vals.contains_key(&key) {
                order.push(key.clone());
            }
            vals.entry(key).or_default().push(v);
        }
    }

    let mut out = String::with_capacity(64 * 1024);
    let mut emitted_header: HashSet<String> = HashSet::new();

    for (name, labels) in &order {
        if emitted_header.insert(name.clone()) {
            if let Some(hlist) = headers.get(name) {
                for h in hlist {
                    let _ = writeln!(out, "{}", h);
                }
            }
        }
        let vs = &vals[&(name.clone(), labels.clone())];
        let agg = if AVG_METRIC_SUBSTRS.iter().any(|sub| name.contains(sub)) {
            vs.iter().sum::<f64>() / (vs.len() as f64)
        } else {
            vs.iter().sum::<f64>()
        };
        let _ = writeln!(out, "{}{} {}", name, labels, fmt_prom_float(agg));
    }

    let healthy_cnt = sched.backends.iter().filter(|b| b.healthy).count();
    let _ = writeln!(
        out,
        "# HELP vllm_dp_router_healthy_replicas Healthy DP/PD replicas"
    );
    let _ = writeln!(out, "# TYPE vllm_dp_router_healthy_replicas gauge");
    let _ = writeln!(out, "vllm_dp_router_healthy_replicas {}", healthy_cnt);

    for b in &sched.backends {
        let _ = writeln!(
            out,
            r#"vllm_dp_router_in_flight{{replica="{}"}} {}"#,
            b.spec.id, b.in_flight_reqs
        );
        let _ = writeln!(
            out,
            r#"vllm_dp_router_in_flight_prefill_tokens{{replica="{}"}} {}"#,
            b.spec.id, b.in_flight_prefill_tokens
        );
        let _ = writeln!(
            out,
            r#"vllm_dp_router_requests_total{{replica="{}"}} {}"#,
            b.spec.id, b.requests_total
        );
    }

    let _ = writeln!(
        out,
        "vllm_dp_router_prefix_affinity_hits_total {}",
        sched.stats.prefix_hits
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_prefix_affinity_misses_total {}",
        sched.stats.prefix_misses
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_prefill_spills_total {}",
        sched.stats.prefill_spills
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_shm_assisted_spills_total {}",
        sched.stats.shm_assisted_spills
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_tokenize_bypasses_total {}",
        sched.stats.tokenize_bypasses
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_tokenize_calls_total {}",
        sched.stats.tokenize_calls
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_shm_ring_active {}",
        if sched.shm_snap.active { 1 } else { 0 }
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_shm_ring_ready_slots {}",
        sched.shm_snap.ready_slots
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_shm_ring_num_slots {}",
        sched.shm_snap.num_slots
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_shm_ring_fill_ratio {}",
        fmt_prom_float(sched.shm_snap.fill_ratio)
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_pd_active {}",
        if sched.is_pd_active() { 1 } else { 0 }
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_pd_requests_total {}",
        sched.stats.pd_requests_total
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_pd_stage1_only_total {}",
        sched.stats.pd_stage1_only_total
    );
    let _ = writeln!(
        out,
        "vllm_dp_router_pd_prefill_ms_sum {}",
        fmt_prom_float(sched.stats.pd_prefill_ms_sum)
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CliArgs, RouterConfig};

    #[test]
    fn parses_telemetry_and_aggregates_gauges_vs_counters() {
        let m0 = r#"# HELP vllm:kv_cache_usage_perc KV cache usage
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="q4"} 0.25
vllm:num_requests_running{engine="0",model_name="q4"} 3
vllm:generation_tokens_total{engine="0",model_name="q4"} 100
"#;
        let m1 = r#"# HELP vllm:kv_cache_usage_perc KV cache usage
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="1",model_name="q4"} 0.75
vllm:num_requests_running{engine="1",model_name="q4"} 5
vllm:generation_tokens_total{engine="1",model_name="q4"} 250
"#;
        let tel0 = parse_backend_telemetry(m0);
        assert_eq!(tel0.kv_usage, Some(0.25));
        assert_eq!(tel0.num_running, Some(3));

        let cfg = RouterConfig::from_cli_and_env(CliArgs {
            host: "127.0.0.1".into(),
            port: 8001,
            backends: vec![
                "http://127.0.0.1:8011".into(),
                "http://127.0.0.1:8012".into(),
            ],
            shm_ring_dir: None,
            poll_ms: 500,
            pd_disagg: false,
            pd_shm_dir: None,
        });
        let sched = ElasticScheduler::new(cfg);
        let out = aggregate_metrics(&[m0.to_string(), m1.to_string()], &sched);

        assert!(out.contains(r#"vllm:kv_cache_usage_perc{engine="0",model_name="q4"} 0.5"#));
        assert!(out.contains(r#"vllm:num_requests_running{engine="0",model_name="q4"} 8"#));
        assert!(out.contains(r#"vllm:generation_tokens_total{engine="0",model_name="q4"} 350"#));
        assert!(out.contains("vllm_dp_router_healthy_replicas 2"));
    }
}
