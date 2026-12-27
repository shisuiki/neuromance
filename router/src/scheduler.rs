//! Prefill-load-aware, prefix-affinity, and shared-SHM-ring-aware elastic scheduler.
//!
//! Tracks exact in-flight requests and estimated in-flight prefill tokens per backend,
//! combined with periodic `/metrics` KV-cache telemetry and read-only `ring_g0.idx`
//! shared-pool fill snapshots.

use crate::config::{BackendRole, BackendSpec, RouterConfig};
use crate::radix::{PrefixAffinityTable, PrefixProbe};
use crate::shm_index::ShmRingSnapshot;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BackendRuntime {
    pub spec: BackendSpec,
    pub healthy: bool,
    pub in_flight_reqs: usize,
    pub in_flight_prefill_tokens: usize,
    pub requests_total: u64,
    pub kv_usage: f64,
    pub num_running: usize,
    pub num_waiting: usize,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RouterStats {
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub prefill_spills: u64,
    pub shm_assisted_spills: u64,
    pub tokenize_bypasses: u64,
    pub tokenize_calls: u64,
    pub pd_requests_total: u64,
    pub pd_stage1_only_total: u64,
    pub pd_prefill_ms_sum: f64,
}

#[derive(Debug, Clone)]
pub struct RouteDecision {
    pub backend_id: usize,
    pub backend_url: String,
    pub prefix_hit: bool,
    pub est_prefill_tokens: usize,
}

#[derive(Debug, Clone, Default)]
pub struct BackendTelemetry {
    pub kv_usage: Option<f64>,
    pub num_running: Option<usize>,
    pub num_waiting: Option<usize>,
}

pub struct ElasticScheduler {
    pub config: RouterConfig,
    pub backends: Vec<BackendRuntime>,
    prefix_table: PrefixAffinityTable,
    rr_cursor: usize,
    pub stats: RouterStats,
    pub shm_snap: ShmRingSnapshot,
}

impl ElasticScheduler {
    pub fn new(config: RouterConfig) -> Self {
        let prefix_table = PrefixAffinityTable::new(config.max_cache_entries, config.prefix_ttl_s);
        let backends = config
            .backends
            .iter()
            .cloned()
            .map(|spec| BackendRuntime {
                spec,
                healthy: true,
                in_flight_reqs: 0,
                in_flight_prefill_tokens: 0,
                requests_total: 0,
                kv_usage: 0.0,
                num_running: 0,
                num_waiting: 0,
            })
            .collect();
        Self {
            config,
            backends,
            prefix_table,
            rr_cursor: 0,
            stats: RouterStats::default(),
            shm_snap: ShmRingSnapshot::default(),
        }
    }

    pub fn set_backend_health(&mut self, id: usize, healthy: bool) -> bool {
        if let Some(b) = self.backends.get_mut(id) {
            let changed = b.healthy != healthy;
            b.healthy = healthy;
            return changed;
        }
        false
    }

    pub fn update_backend_telemetry(&mut self, id: usize, tel: &BackendTelemetry) {
        if let Some(b) = self.backends.get_mut(id) {
            if let Some(kv) = tel.kv_usage {
                b.kv_usage = kv.clamp(0.0, 1.0);
            }
            if let Some(r) = tel.num_running {
                b.num_running = r;
            }
            if let Some(w) = tel.num_waiting {
                b.num_waiting = w;
            }
        }
    }

    pub fn update_shm_snapshot(&mut self, snap: ShmRingSnapshot) {
        self.shm_snap = snap;
    }

    pub fn clear_prefix_cache(&mut self) {
        self.prefix_table.clear();
    }

    pub fn prefix_entries(&self) -> usize {
        self.prefix_table.len()
    }

    pub fn any_healthy(&self) -> bool {
        self.backends.iter().any(|b| b.healthy)
    }

    /// True when 2-stage disaggregated Prefill (`P`) -> Decode (`D`) orchestration is enabled
    /// and at least one healthy `PrefillPreferred` and one healthy `DecodePreferred` exist.
    pub fn is_pd_active(&self) -> bool {
        if !self.config.pd_disagg {
            return false;
        }
        let has_p = self
            .backends
            .iter()
            .any(|b| b.healthy && b.spec.role == BackendRole::PrefillPreferred);
        let has_d = self
            .backends
            .iter()
            .any(|b| b.healthy && b.spec.role == BackendRole::DecodePreferred);
        has_p && has_d
    }

    /// Choose a `(Prefill, Decode)` backend pair for 2-stage disaggregated serving.
    /// Vision is routed exclusively to `P`; `D` is chosen purely by decode load & prefix affinity.
    pub fn choose_pd_pair(
        &mut self,
        probe: &PrefixProbe,
        needs_vision: bool,
        now: Instant,
    ) -> Option<(RouteDecision, RouteDecision)> {
        if !self.is_pd_active() {
            return None;
        }

        let mut p_cands: Vec<usize> = self
            .backends
            .iter()
            .filter(|b| b.healthy && b.spec.role == BackendRole::PrefillPreferred)
            .map(|b| b.spec.id)
            .collect();
        if needs_vision {
            let vis: Vec<usize> = p_cands
                .iter()
                .copied()
                .filter(|&i| self.backends[i].spec.supports_vision)
                .collect();
            if !vis.is_empty() {
                p_cands = vis;
            }
        }
        let d_cands: Vec<usize> = self
            .backends
            .iter()
            .filter(|b| b.healthy && b.spec.role == BackendRole::DecodePreferred)
            .map(|b| b.spec.id)
            .collect();
        if p_cands.is_empty() || d_cands.is_empty() {
            return None;
        }

        let est_tokens = Self::estimate_prefill_tokens(probe);

        // Pick P node with smallest queued prefill time.
        let p_id = *p_cands
            .iter()
            .min_by(|&&a, &&b| {
                let ca = (self.backends[a].in_flight_prefill_tokens as f64)
                    / self.backends[a].spec.prefill_tps.max(1.0);
                let cb = (self.backends[b].in_flight_prefill_tokens as f64)
                    / self.backends[b].spec.prefill_tps.max(1.0);
                ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();

        // Pick D pool replica using prefix affinity (for local V100 KV hits) + decode load.
        let d_set: HashSet<usize> = d_cands.iter().copied().collect();
        let pref_d = self.prefix_table.lookup(&probe.lookup_keys, &d_set, now);
        let best_d = *d_cands
            .iter()
            .min_by(|&&a, &&b| {
                let ca = self.backend_cost(a, 1);
                let cb = self.backend_cost(b, 1);
                ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();

        let (d_id, d_hit) = if let Some((pref_idx, _)) = pref_d {
            if pref_idx == best_d
                || self.backend_cost(pref_idx, 1)
                    < self.backend_cost(best_d, 1) + (self.config.spill_delta as f64)
            {
                self.stats.prefix_hits += 1;
                (pref_idx, true)
            } else {
                self.stats.prefix_misses += 1;
                (best_d, false)
            }
        } else {
            self.stats.prefix_misses += 1;
            (best_d, false)
        };
        self.prefix_table.record(&probe.record_keys, d_id, now);

        Some((
            RouteDecision {
                backend_id: p_id,
                backend_url: self.backends[p_id].spec.url.clone(),
                prefix_hit: false,
                est_prefill_tokens: est_tokens,
            },
            RouteDecision {
                backend_id: d_id,
                backend_url: self.backends[d_id].spec.url.clone(),
                prefix_hit: d_hit,
                est_prefill_tokens: 1,
            },
        ))
    }

    pub fn first_healthy(&self) -> Option<(usize, String)> {
        self.backends
            .iter()
            .find(|b| b.healthy)
            .map(|b| (b.spec.id, b.spec.url.clone()))
    }

    /// Estimate request prompt token count for prefill queue accounting (not LAN cap).
    /// English/code averages ~0.28 tokens per UTF-8 byte; vision tiles average ~1024 tokens/image.
    pub fn estimate_prefill_tokens(probe: &PrefixProbe) -> usize {
        let txt_toks = ((probe.text_bytes as f64) * 0.28).round() as usize;
        let vis_toks = probe.img_count.saturating_mul(1024);
        (txt_toks + vis_toks).max(16)
    }

    fn backend_cost(&self, idx: usize, est_prompt_tokens: usize) -> f64 {
        let b = &self.backends[idx];
        let prefill_ms =
            (b.in_flight_prefill_tokens as f64 / b.spec.prefill_tps.max(1.0)) * 1000.0;
        // 300ms of queued prefill ~= 1 additional in-flight request equivalent.
        let prefill_equiv = prefill_ms / 300.0;
        // Softly steer away from replicas nearing KV preemption threshold (>85% full).
        let kv_pen = if b.kv_usage > 0.85 {
            (b.kv_usage - 0.85) * 20.0
        } else {
            0.0
        };
        // Role bias (no-op when all backends are Unified; ready for future 4090 elastic PD).
        let role_bias = match b.spec.role {
            BackendRole::Unified => 0.0,
            BackendRole::PrefillPreferred => {
                if est_prompt_tokens >= 4096 {
                    -1.5
                } else {
                    0.5
                }
            }
            BackendRole::DecodePreferred => {
                if est_prompt_tokens < 1024 {
                    -0.5
                } else {
                    0.5
                }
            }
        };
        let decode_scale = 420.0 / b.spec.decode_tps.max(1.0);
        (b.in_flight_reqs as f64) * decode_scale + prefill_equiv + kv_pen + role_bias
    }

    fn shares_warm_shm_pool(&self, a: usize, b: usize) -> bool {
        if a == b || !self.shm_snap.active || self.shm_snap.ready_slots == 0 {
            return false;
        }
        match (
            &self.backends[a].spec.shared_pool_id,
            &self.backends[b].spec.shared_pool_id,
        ) {
            (Some(pa), Some(pb)) => pa == pb,
            _ => false,
        }
    }

    pub fn choose_backend(
        &mut self,
        probe: &PrefixProbe,
        needs_vision: bool,
        now: Instant,
    ) -> Option<RouteDecision> {
        let mut live: Vec<usize> = self
            .backends
            .iter()
            .filter(|b| b.healthy)
            .map(|b| b.spec.id)
            .collect();
        if live.is_empty() {
            return None;
        }

        if needs_vision {
            let vis_live: Vec<usize> = live
                .iter()
                .copied()
                .filter(|&i| self.backends[i].spec.supports_vision)
                .collect();
            if !vis_live.is_empty() {
                live = vis_live;
            }
        }

        let est_tokens = Self::estimate_prefill_tokens(probe);

        if live.len() == 1 {
            let id = live[0];
            self.prefix_table.record(&probe.record_keys, id, now);
            return Some(RouteDecision {
                backend_id: id,
                backend_url: self.backends[id].spec.url.clone(),
                prefix_hit: false,
                est_prefill_tokens: est_tokens,
            });
        }

        let live_set: HashSet<usize> = live.iter().copied().collect();
        let pref = self
            .prefix_table
            .lookup(&probe.lookup_keys, &live_set, now);

        // Pick lowest-cost healthy backend with round-robin tie breaking.
        let n = self.backends.len();
        let mut best_idx = live[0];
        let mut best_score = f64::INFINITY;
        for off in 0..n {
            let i = (self.rr_cursor + off) % n;
            if !live_set.contains(&i) {
                continue;
            }
            let sc = self.backend_cost(i, est_tokens);
            if sc + 1e-6 < best_score {
                best_score = sc;
                best_idx = i;
            }
        }

        if let Some((pref_idx, matched_bytes)) = pref {
            if pref_idx == best_idx {
                self.stats.prefix_hits += 1;
                self.prefix_table.record(&probe.record_keys, pref_idx, now);
                // Matched prefix tokens won't be recomputed from scratch; only delta needs prefill.
                let delta_bytes = probe.text_bytes.saturating_sub(matched_bytes);
                let delta_toks = (((delta_bytes as f64) * 0.28).round() as usize).max(32);
                return Some(RouteDecision {
                    backend_id: pref_idx,
                    backend_url: self.backends[pref_idx].spec.url.clone(),
                    prefix_hit: true,
                    est_prefill_tokens: delta_toks,
                });
            }

            let shared_shm = self.shares_warm_shm_pool(pref_idx, best_idx);
            let is_long =
                (!probe.is_single_turn_minimal) && probe.text_bytes >= self.config.long_text_bytes;
            let (delta_lim, hard_cap) = if probe.is_single_turn_minimal {
                (self.config.spill_single_delta, 14usize)
            } else if is_long {
                let d = if shared_shm {
                    self.config.spill_shm_long_delta
                } else {
                    self.config.spill_long_delta
                };
                (d, 15usize)
            } else {
                (self.config.spill_delta, 14usize)
            };

            let pref_score = self.backend_cost(pref_idx, est_tokens);
            let pref_reqs = self.backends[pref_idx].in_flight_reqs;
            if pref_reqs < hard_cap && pref_score < best_score + (delta_lim as f64) {
                self.stats.prefix_hits += 1;
                self.prefix_table.record(&probe.record_keys, pref_idx, now);
                let delta_bytes = probe.text_bytes.saturating_sub(matched_bytes);
                let delta_toks = (((delta_bytes as f64) * 0.28).round() as usize).max(32);
                return Some(RouteDecision {
                    backend_id: pref_idx,
                    backend_url: self.backends[pref_idx].spec.url.clone(),
                    prefix_hit: true,
                    est_prefill_tokens: delta_toks,
                });
            }

            // Spill occurred because preferred replica is overloaded relative to best_idx.
            self.stats.prefill_spills += 1;
            if shared_shm {
                self.stats.shm_assisted_spills += 1;
            }
        }

        self.stats.prefix_misses += 1;
        self.rr_cursor = (best_idx + 1) % n;
        self.prefix_table.record(&probe.record_keys, best_idx, now);
        // When spilling across a warm shared SHM ring, only a small fraction of compute is needed.
        let eff_prefill = if pref
            .map(|(p, _)| self.shares_warm_shm_pool(p, best_idx))
            .unwrap_or(false)
        {
            (est_tokens / 4).max(64)
        } else {
            est_tokens
        };
        Some(RouteDecision {
            backend_id: best_idx,
            backend_url: self.backends[best_idx].spec.url.clone(),
            prefix_hit: false,
            est_prefill_tokens: eff_prefill,
        })
    }

    pub fn begin_request(&mut self, id: usize, prefill_tokens: usize) {
        if let Some(b) = self.backends.get_mut(id) {
            b.in_flight_reqs += 1;
            b.requests_total += 1;
            b.in_flight_prefill_tokens = b.in_flight_prefill_tokens.saturating_add(prefill_tokens);
        }
    }

    pub fn complete_prefill(&mut self, id: usize, prefill_tokens: usize) {
        if let Some(b) = self.backends.get_mut(id) {
            b.in_flight_prefill_tokens = b.in_flight_prefill_tokens.saturating_sub(prefill_tokens);
        }
    }

    pub fn finish_request(&mut self, id: usize, unreleased_prefill_tokens: usize) {
        if let Some(b) = self.backends.get_mut(id) {
            b.in_flight_reqs = b.in_flight_reqs.saturating_sub(1);
            if unreleased_prefill_tokens > 0 {
                b.in_flight_prefill_tokens = b
                    .in_flight_prefill_tokens
                    .saturating_sub(unreleased_prefill_tokens);
            }
        }
    }
}

/// RAII guard guaranteeing zero leaks of `in_flight_reqs` or `in_flight_prefill_tokens`
/// even on client disconnects, upstream errors, or task cancellation.
pub struct InFlightGuard {
    sched: Arc<Mutex<ElasticScheduler>>,
    backend_id: usize,
    prefill_tokens: usize,
    prefill_done: bool,
}

impl InFlightGuard {
    pub fn acquire(
        sched: Arc<Mutex<ElasticScheduler>>,
        backend_id: usize,
        prefill_tokens: usize,
    ) -> Self {
        {
            let mut s = sched.lock().unwrap();
            s.begin_request(backend_id, prefill_tokens);
        }
        Self {
            sched,
            backend_id,
            prefill_tokens,
            prefill_done: false,
        }
    }

    pub fn mark_prefill_done(&mut self) {
        if !self.prefill_done {
            self.prefill_done = true;
            if let Ok(mut s) = self.sched.lock() {
                s.complete_prefill(self.backend_id, self.prefill_tokens);
            }
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let unreleased = if self.prefill_done {
            0
        } else {
            self.prefill_tokens
        };
        if let Ok(mut s) = self.sched.lock() {
            s.finish_request(self.backend_id, unreleased);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CliArgs;
    use crate::radix::extract_prefix_probe;
    use serde_json::json;

    fn test_config(with_shm: bool) -> RouterConfig {
        let args = CliArgs {
            host: "127.0.0.1".into(),
            port: 8001,
            backends: vec![
                "http://127.0.0.1:8011".into(),
                "http://127.0.0.1:8012".into(),
            ],
            shm_ring_dir: if with_shm {
                Some("/dev/shm/test".into())
            } else {
                None
            },
            poll_ms: 500,
            pd_disagg: false,
            pd_shm_dir: None,
        };
        RouterConfig::from_cli_and_env(args)
    }

    #[test]
    fn choose_pd_pair_routes_vision_to_p_and_decode_to_d() {
        let mut cfg = test_config(false);
        cfg.pd_disagg = true;
        cfg.backends[0].role = BackendRole::PrefillPreferred;
        cfg.backends[0].supports_vision = true;
        cfg.backends[1].role = BackendRole::DecodePreferred;
        cfg.backends[1].supports_vision = false;

        let mut sched = ElasticScheduler::new(cfg);
        assert!(sched.is_pd_active());
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "describe"}
        ]}]});
        let probe = extract_prefix_probe(Some(&body));
        let (p_dec, d_dec) = sched.choose_pd_pair(&probe, true, Instant::now()).unwrap();
        assert_eq!(p_dec.backend_id, 0);
        assert_eq!(d_dec.backend_id, 1);
        assert_eq!(d_dec.est_prefill_tokens, 1);
    }

    #[test]
    fn avoids_head_of_line_blocking_behind_heavy_prefill() {
        let mut sched = ElasticScheduler::new(test_config(false));
        let now = Instant::now();
        // DP0 has 1 massive 24K-token prefill in progress; DP1 has 2 decoding requests (0 prefill).
        sched.begin_request(0, 24_000);
        sched.begin_request(1, 0);
        sched.begin_request(1, 0);

        let cold = json!({"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "new short question"}
        ]});
        let probe = extract_prefix_probe(Some(&cold));
        let dec = sched.choose_backend(&probe, false, now).unwrap();
        assert_eq!(
            dec.backend_id, 1,
            "cold request should route to decoding DP1 instead of blocking behind 24K prefill on DP0"
        );
    }

    #[test]
    fn warm_shm_ring_relaxes_long_context_spill_threshold() {
        let mut sched = ElasticScheduler::new(test_config(true));
        sched.update_shm_snapshot(ShmRingSnapshot {
            active: true,
            num_slots: 500,
            ready_slots: 120,
            ..Default::default()
        });
        let now = Instant::now();

        let big_body = "x".repeat(40_000);
        let turn1 = json!({"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": big_body}
        ]});
        let p1 = extract_prefix_probe(Some(&turn1));
        let d1 = sched.choose_backend(&p1, false, now).unwrap();
        assert_eq!(d1.backend_id, 0);

        // Load DP0 with 5 decoding requests (exceeds shm_long_delta=4, below non-shm long_delta=8).
        for _ in 0..5 {
            sched.begin_request(0, 0);
        }
        let turn2 = json!({"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": big_body},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next step"}
        ]});
        let p2 = extract_prefix_probe(Some(&turn2));
        let d2 = sched.choose_backend(&p2, false, now).unwrap();
        assert_eq!(
            d2.backend_id, 1,
            "warm shared SHM ring should permit spilling long prompt at delta=5"
        );
        assert_eq!(sched.stats.shm_assisted_spills, 1);
    }

    #[test]
    fn raii_guard_releases_prefill_then_inflight_cleanly() {
        let sched = Arc::new(Mutex::new(ElasticScheduler::new(test_config(false))));
        {
            let mut g = InFlightGuard::acquire(Arc::clone(&sched), 0, 8000);
            assert_eq!(sched.lock().unwrap().backends[0].in_flight_reqs, 1);
            assert_eq!(
                sched.lock().unwrap().backends[0].in_flight_prefill_tokens,
                8000
            );
            g.mark_prefill_done();
            assert_eq!(sched.lock().unwrap().backends[0].in_flight_reqs, 1);
            assert_eq!(
                sched.lock().unwrap().backends[0].in_flight_prefill_tokens,
                0
            );
        }
        assert_eq!(sched.lock().unwrap().backends[0].in_flight_reqs, 0);
        assert_eq!(
            sched.lock().unwrap().backends[0].in_flight_prefill_tokens,
            0
        );
    }
}
