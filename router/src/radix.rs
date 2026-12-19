//! Prefix-affinity lookup & chunked prefix tree for multi-turn chat and raw prompts.
//!
//! Combines:
//! 1. Multi-turn conversation prefix keys (`msgs[:-1]`, `msgs[:-2]`, `msgs[:-3]`, `msgs[:4]`,
//!    `msgs[:2]`, plus `msgs[2:4]` fallback anchor if `msgs[1]` image is pruned) while never
//!    keying solely on `msgs[:1]` (shared system prompt) so distinct agents split evenly across
//!    replicas on Round 1 and stick on Rounds 2..N.
//! 2. Fixed-stride (2048-byte) raw-prompt prefix chunking so long single-turn completions and
//!    shared-prefix rag/code prompts get exact longest-prefix matching (LPM) across replicas.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct PrefixProbe {
    pub lookup_keys: Vec<(u64, usize)>, // (key_hash, approx_matched_bytes) longest-first
    pub record_keys: Vec<u64>,
    pub is_single_turn_minimal: bool,
    pub text_bytes: usize,
    pub img_count: usize,
}

#[derive(Debug, Clone)]
struct PrefixEntry {
    backend_id: usize,
    last_used: Instant,
    seq: u64,
}

pub struct PrefixAffinityTable {
    entries: HashMap<u64, PrefixEntry>,
    max_entries: usize,
    ttl: Duration,
    seq: u64,
}

impl PrefixAffinityTable {
    pub fn new(max_entries: usize, ttl_s: f64) -> Self {
        Self {
            entries: HashMap::with_capacity(max_entries.min(16384)),
            max_entries: max_entries.max(256),
            ttl: Duration::from_secs_f64(ttl_s.max(10.0)),
            seq: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Return `(backend_id, approx_matched_bytes)` for the longest valid live prefix match.
    pub fn lookup(
        &mut self,
        lookup_keys: &[(u64, usize)],
        live_backends: &HashSet<usize>,
        now: Instant,
    ) -> Option<(usize, usize)> {
        for &(k, matched_bytes) in lookup_keys {
            if let Some(ent) = self.entries.get_mut(&k) {
                if now.saturating_duration_since(ent.last_used) <= self.ttl
                    && live_backends.contains(&ent.backend_id)
                {
                    self.seq += 1;
                    ent.last_used = now;
                    ent.seq = self.seq;
                    return Some((ent.backend_id, matched_bytes));
                }
            }
        }
        None
    }

    pub fn record(&mut self, keys: &[u64], backend_id: usize, now: Instant) {
        for &k in keys {
            self.seq += 1;
            self.entries.insert(
                k,
                PrefixEntry {
                    backend_id,
                    last_used: now,
                    seq: self.seq,
                },
            );
        }
        if self.entries.len() > self.max_entries {
            self.evict_oldest(now);
        }
    }

    fn evict_oldest(&mut self, now: Instant) {
        // First drop expired entries
        let ttl = self.ttl;
        self.entries
            .retain(|_, v| now.saturating_duration_since(v.last_used) <= ttl);
        if self.entries.len() <= self.max_entries {
            return;
        }
        // Evict bottom ~15% by LRU sequence
        let target_drop = (self.entries.len() - self.max_entries) + (self.max_entries / 10).max(1);
        let mut seqs: Vec<u64> = self.entries.values().map(|e| e.seq).collect();
        if target_drop < seqs.len() {
            seqs.select_nth_unstable(target_drop);
            let cutoff = seqs[target_drop];
            self.entries.retain(|_, v| v.seq >= cutoff);
        }
    }
}

/// Scan JSON payload for non-base64 UTF-8 text bytes and image attachment count.
/// Mirrors `dp2_prefix_router.py::_scan_text_and_images`.
pub fn scan_text_and_images(val: &Value) -> (usize, usize) {
    let mut text_bytes = 0usize;
    let mut img_count = 0usize;
    let mut stack: Vec<&Value> = vec![val];
    while let Some(cur) = stack.pop() {
        match cur {
            Value::String(s) => {
                if s.starts_with("data:image/") && s.len() > 256 {
                    continue;
                }
                text_bytes += s.len();
            }
            Value::Array(arr) => {
                for item in arr {
                    stack.push(item);
                }
            }
            Value::Object(map) => {
                let obj_type = map.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(obj_type, "image_url" | "input_image" | "image")
                    || map.contains_key("image_url")
                {
                    img_count += 1;
                }
                for (k, v) in map {
                    if k == "url" {
                        if let Some(s) = v.as_str() {
                            if s.starts_with("data:image/") {
                                continue;
                            }
                        }
                    }
                    if k == "data" && obj_type == "base64" {
                        if let Some(s) = v.as_str() {
                            if s.len() > 256 {
                                continue;
                            }
                        }
                    }
                    stack.push(v);
                }
            }
            _ => {}
        }
    }
    (text_bytes, img_count)
}

fn hash_bytes(tag: &[u8], parts: &[&[u8]]) -> u64 {
    let mut h = Sha256::new();
    h.update(tag);
    h.update([0xff]);
    for p in parts {
        h.update((*p).len().to_le_bytes());
        h.update(p);
    }
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn canonical_json_bytes(v: &Value) -> Vec<u8> {
    // serde_json::Map uses BTreeMap by default (preserve_order feature is disabled),
    // so to_vec produces deterministic key-sorted compact JSON.
    serde_json::to_vec(v).unwrap_or_default()
}

pub fn extract_prefix_probe(data: Option<&Value>) -> PrefixProbe {
    let Some(val @ Value::Object(map)) = data else {
        return PrefixProbe {
            lookup_keys: Vec::new(),
            record_keys: Vec::new(),
            is_single_turn_minimal: true,
            text_bytes: 0,
            img_count: 0,
        };
    };

    let (text_bytes, img_count) = scan_text_and_images(val);

    if let Some(Value::Array(msgs)) = map.get("messages") {
        if !msgs.is_empty() {
            let mut tools_sig = map
                .get("tools")
                .map(canonical_json_bytes)
                .unwrap_or_default();
            if let Some(sys) = map.get("system") {
                let mut combined = canonical_json_bytes(sys);
                combined.push(b':');
                combined.extend_from_slice(&tools_sig);
                tools_sig = combined;
            }

            // Pre-serialize each message once for fast prefix slicing
            let msg_bytes: Vec<Vec<u8>> = msgs.iter().map(canonical_json_bytes).collect();
            let prefix_len_bytes = |count: usize| -> usize {
                msg_bytes.iter().take(count).map(|b| b.len()).sum()
            };
            let mk_slice = |tag: &[u8], slice: &[Vec<u8>]| -> u64 {
                let mut h = Sha256::new();
                h.update(tag);
                h.update([0xff]);
                h.update(tools_sig.len().to_le_bytes());
                h.update(&tools_sig);
                for b in slice {
                    h.update(b.len().to_le_bytes());
                    h.update(b);
                }
                let out = h.finalize();
                u64::from_le_bytes(out[0..8].try_into().unwrap())
            };

            let n = msg_bytes.len();
            let mut lookup = Vec::new();
            let mut record = Vec::new();
            let mut seen = HashSet::new();

            if n >= 3 {
                for cut in [n - 1, n - 2, n - 3] {
                    if cut >= 2 && seen.insert(cut) {
                        lookup.push((mk_slice(b"m", &msg_bytes[..cut]), prefix_len_bytes(cut)));
                    }
                }
                if n >= 5 && seen.insert(4) {
                    lookup.push((mk_slice(b"m", &msg_bytes[..4]), prefix_len_bytes(4)));
                }
                if seen.insert(2) {
                    lookup.push((mk_slice(b"m", &msg_bytes[..2]), prefix_len_bytes(2)));
                }
                if n >= 4 {
                    // Fallback anchor on turns 2..3 (robust to msg[1] image pruning)
                    let k24 = mk_slice(b"m24", &msg_bytes[2..4]);
                    lookup.push((k24, prefix_len_bytes(4)));
                }
                // Record full history + lookup keys so next turn hits directly
                record.push(mk_slice(b"m", &msg_bytes));
                for &(k, _) in &lookup {
                    record.push(k);
                }
                return PrefixProbe {
                    lookup_keys: lookup,
                    record_keys: record,
                    is_single_turn_minimal: false,
                    text_bytes,
                    img_count,
                };
            }

            if n == 2 {
                // Never key solely on msgs[:1] (shared system prompt) so distinct agents split
                // evenly across replicas on Round 1 while sticking on Rounds 2..N.
                let k2 = mk_slice(b"m", &msg_bytes[..2]);
                return PrefixProbe {
                    lookup_keys: vec![(k2, prefix_len_bytes(2))],
                    record_keys: vec![k2],
                    is_single_turn_minimal: false,
                    text_bytes,
                    img_count,
                };
            }

            // Single message: chunked 2048-byte prefix LPM if long, else single-turn key
            let content = msgs[0]
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let role = msgs[0].get("role").and_then(|v| v.as_str()).unwrap_or("");
            let prefix_slice = &content.as_bytes()[..content.len().min(2048)];
            let ks = hash_bytes(b"s", &[&tools_sig, role.as_bytes(), prefix_slice]);
            return PrefixProbe {
                lookup_keys: vec![(ks, prefix_slice.len())],
                record_keys: vec![ks],
                is_single_turn_minimal: true,
                text_bytes,
                img_count,
            };
        }
    }

    // Raw /v1/completions prompt: chunked prefix LPM at 8KB, 4KB, 2KB strides
    if let Some(p_val) = map.get("prompt") {
        let p_str = match p_val {
            Value::String(s) => s.as_str(),
            Value::Array(arr) => arr.first().and_then(|v| v.as_str()).unwrap_or(""),
            _ => "",
        };
        let pb = p_str.as_bytes();
        let mut lookup = Vec::new();
        let mut record = Vec::new();
        // Record & lookup coarse block-aligned prefix chunks (longest-first: 32K, 16K, 8K, 2K)
        let mut cuts: Vec<usize> = [32768usize, 16384, 8192, 2048]
            .into_iter()
            .filter(|&c| pb.len() >= c)
            .collect();
        if cuts.is_empty() {
            cuts.push(pb.len());
        }
        for c in cuts {
            let k = hash_bytes(b"p", &[&pb[..c]]);
            lookup.push((k, c));
            record.push(k);
        }
        return PrefixProbe {
            lookup_keys: lookup,
            record_keys: record,
            is_single_turn_minimal: pb.len() < 8192,
            text_bytes,
            img_count,
        };
    }

    PrefixProbe {
        lookup_keys: Vec::new(),
        record_keys: Vec::new(),
        is_single_turn_minimal: true,
        text_bytes,
        img_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ignores_base64_image_blobs_in_text_scan() {
        let blob = format!("data:image/png;base64,{}", "A".repeat(40000));
        let payload = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello world"},
                    {"type": "image_url", "image_url": {"url": blob}}
                ]
            }]
        });
        let (tb, imgs) = scan_text_and_images(&payload);
        assert_eq!(imgs, 1);
        assert!(tb < 100, "base64 blob leaked into text_bytes: {}", tb);
    }

    #[test]
    fn distinct_agents_with_shared_system_prompt_have_distinct_turn1_keys() {
        let a = json!({"messages": [
            {"role": "system", "content": "Shared long system prompt"},
            {"role": "user", "content": "Agent A task"}
        ]});
        let b = json!({"messages": [
            {"role": "system", "content": "Shared long system prompt"},
            {"role": "user", "content": "Agent B task"}
        ]});
        let pa = extract_prefix_probe(Some(&a));
        let pb = extract_prefix_probe(Some(&b));
        assert_ne!(pa.lookup_keys[0].0, pb.lookup_keys[0].0);

        // Turn 2 of Agent A must match Turn 1 of Agent A
        let a2 = json!({"messages": [
            {"role": "system", "content": "Shared long system prompt"},
            {"role": "user", "content": "Agent A task"},
            {"role": "assistant", "content": "Done step 1"},
            {"role": "user", "content": "Now do step 2"}
        ]});
        let pa2 = extract_prefix_probe(Some(&a2));
        assert!(pa2.lookup_keys.iter().any(|&(k, _)| k == pa.record_keys[0]));
    }
}
