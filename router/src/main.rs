//! NEUROMANCE Rust Elastic DP/PD Router (`neuromance-router`).
//!
//! Drop-in high-throughput replacement for `tools/dp2_prefix_router.py` with:
//! - Prefill-load-aware routing (tracks in-flight prefill tokens released at TTFT)
//! - Multi-turn + chunked prompt prefix affinity (zero GIL, sub-millisecond overhead)
//! - Read-only `neuromance_shm_ring` / `honeycomb_shm_ring` (`ring_g0.idx`) awareness for low-penalty cross-DP spill
//! - Live `/metrics` KV-cache pressure scraping and 2-stage disaggregated PD orchestration

mod config;
mod metrics;
mod proxy;
mod radix;
mod scheduler;
mod shm_index;

use axum::routing::{get, post};
use axum::Router;
use clap::Parser;
use config::{CliArgs, RouterConfig};
use metrics::parse_backend_telemetry;
use proxy::{
    handle_dp_status, handle_health, handle_metrics, handle_proxy, handle_reset_prefix_cache,
    AppState,
};
use scheduler::ElasticScheduler;
use shm_index::ShmRingWatcher;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;

async fn probe_all(state: &Arc<AppState>, shm_watcher: Option<&ShmRingWatcher>) {
    let targets: Vec<(usize, String)> = {
        let s = state.sched.lock().unwrap_or_else(|e| e.into_inner());
        s.backends
            .iter()
            .map(|b| (b.spec.id, b.spec.url.clone()))
            .collect()
    };

    let mut futs = Vec::with_capacity(targets.len());
    for (id, url) in targets {
        let client = state.short_client.clone();
        futs.push(async move {
            let ok = match client
                .get(format!("{}/health", url))
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                Ok(r) => r.status().as_u16() == 200,
                Err(_) => false,
            };
            let tel = if ok {
                match client
                    .get(format!("{}/metrics", url))
                    .timeout(Duration::from_secs(2))
                    .send()
                    .await
                {
                    Ok(r) if r.status().is_success() => r
                        .text()
                        .await
                        .ok()
                        .map(|t| parse_backend_telemetry(&t)),
                    _ => None,
                }
            } else {
                None
            };
            (id, url, ok, tel)
        });
    }

    let results = futures_util::future::join_all(futs).await;
    let shm_snap = shm_watcher.map(|w| w.probe());

    let mut s = state.sched.lock().unwrap_or_else(|e| e.into_inner());
    for (id, url, ok, tel) in results {
        if s.set_backend_health(id, ok) {
            eprintln!(
                "[neuromance-router] Backend {} ({}) health -> {}",
                id,
                url,
                if ok { "UP" } else { "DOWN" }
            );
        }
        if let Some(t) = tel {
            s.update_backend_telemetry(id, &t);
        }
    }
    if let Some(snap) = shm_snap {
        s.update_shm_snapshot(snap);
    }
}

#[tokio::main]
async fn main() {
    let args = CliArgs::parse();
    let cfg = RouterConfig::from_cli_and_env(args);
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let poll_ms = cfg.poll_ms;
    let shm_watcher = cfg.shm_ring_dir.as_deref().map(ShmRingWatcher::new);

    let pd_disagg = cfg.pd_disagg;
    let pd_shm_dir = cfg.pd_shm_dir.clone();
    let backend_urls: Vec<String> = cfg.backends.iter().map(|b| b.url.clone()).collect();
    let shm_desc = cfg
        .shm_ring_dir
        .clone()
        .unwrap_or_else(|| "disabled".to_string());

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .pool_idle_timeout(Duration::from_secs(60))
        .pool_max_idle_per_host(256)
        .tcp_nodelay(true)
        .build()
        .expect("failed to build streaming reqwest client");

    let short_client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(10))
        .pool_idle_timeout(Duration::from_secs(30))
        .tcp_nodelay(true)
        .build()
        .expect("failed to build probe reqwest client");

    let state = Arc::new(AppState {
        sched: Arc::new(Mutex::new(ElasticScheduler::new(cfg))),
        client,
        short_client,
    });

    // Initial synchronous probe before accepting traffic
    probe_all(&state, shm_watcher.as_ref()).await;

    // Background health + /metrics + SHM ring watcher
    let bg_state = Arc::clone(&state);
    let bg_watcher = shm_watcher.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(poll_ms));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        interval.tick().await;
        loop {
            interval.tick().await;
            probe_all(&bg_state, bg_watcher.as_ref()).await;
        }
    });

    let app = Router::new()
        .route("/health", get(handle_health))
        .route("/dp_status", get(handle_dp_status))
        .route("/dp-status", get(handle_dp_status))
        .route("/metrics", get(handle_metrics))
        .route("/reset_prefix_cache", post(handle_reset_prefix_cache))
        .fallback(handle_proxy)
        .with_state(state);

    eprintln!(
        "[neuromance-router] Listening on {} -> {:?} (pd_disagg={}, pd_shm={}, shm_ring={}, poll_ms={})",
        bind_addr, backend_urls, pd_disagg, pd_shm_dir, shm_desc, poll_ms
    );

    let listener = TcpListener::bind(&bind_addr)
        .await
        .unwrap_or_else(|e| panic!("failed to bind {}: {}", bind_addr, e));
    axum::serve(listener, app)
        .await
        .expect("axum server exited with error");
}
