//! Axum HTTP handlers and zero-GIL SSE streaming proxy with prefill-guard tracking.

use crate::metrics::aggregate_metrics;
use crate::radix::extract_prefix_probe;
use crate::scheduler::{ElasticScheduler, InFlightGuard};
use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures_util::Stream;
use serde_json::{json, Value};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

pub struct AppState {
    pub sched: Arc<Mutex<ElasticScheduler>>,
    pub client: reqwest::Client,
    pub short_client: reqwest::Client,
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
            | "content-length"
            | "host"
            | "x-dp-context-profile"
    )
}

fn has_multimodal_bytes(body: &[u8]) -> bool {
    if body.is_empty() {
        return false;
    }
    let needles: &[&[u8]] = &[
        b"\"image_url\"",
        b"\"input_image\"",
        b"\"type\":\"image\"",
        b"\"type\": \"image\"",
    ];
    needles
        .iter()
        .any(|n| body.windows(n.len()).any(|w| w == *n))
}

fn is_infer_path(method: &Method, path: &str) -> bool {
    *method == Method::POST
        && matches!(
            path,
            "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/messages"
        )
}

/// Stream wrapper holding `InFlightGuard` for the full lifetime of an upstream response
/// and releasing its prefill-token weight on the first non-empty chunk (TTFT).
struct PrefillTrackingStream<S> {
    inner: Pin<Box<S>>,
    guard: Option<InFlightGuard>,
}

impl<S> Stream for PrefillTrackingStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>>,
{
    type Item = Result<Bytes, reqwest::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = self.inner.as_mut().poll_next(cx);
        if let Poll::Ready(Some(Ok(ref bytes))) = poll {
            if !bytes.is_empty() {
                if let Some(ref mut g) = self.guard {
                    g.mark_prefill_done();
                }
            }
        }
        poll
    }
}

pub async fn handle_health(State(state): State<Arc<AppState>>) -> Response {
    let ok = state.sched.lock().unwrap().any_healthy();
    if ok {
        (StatusCode::OK, "").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "no healthy backends\n").into_response()
    }
}

pub async fn handle_dp_status(State(state): State<Arc<AppState>>) -> Response {
    let sched = state.sched.lock().unwrap();
    let backends: Vec<Value> = sched
        .backends
        .iter()
        .map(|b| {
            json!({
                "id": b.spec.id,
                "url": b.spec.url,
                "role": b.spec.role,
                "healthy": b.healthy,
                "vision": b.spec.supports_vision,
                "in_flight": b.in_flight_reqs,
                "in_flight_prefill_tokens": b.in_flight_prefill_tokens,
                "kv_usage": b.kv_usage,
                "requests_total": b.requests_total,
            })
        })
        .collect();
    let payload = json!({
        "router": "neuromance-router-rs",
        "backends": backends,
        "prefix_affinity_hits": sched.stats.prefix_hits,
        "prefix_affinity_misses": sched.stats.prefix_misses,
        "prefill_spills": sched.stats.prefill_spills,
        "shm_assisted_spills": sched.stats.shm_assisted_spills,
        "prefix_entries": sched.prefix_entries(),
        "tokenize_fastpath_bypasses": sched.stats.tokenize_bypasses,
        "tokenize_calls": sched.stats.tokenize_calls,
        "shm_ring": sched.shm_snap,
    });
    Json(payload).into_response()
}

pub async fn handle_metrics(State(state): State<Arc<AppState>>) -> Response {
    let targets: Vec<(usize, String, bool)> = {
        let s = state.sched.lock().unwrap();
        s.backends
            .iter()
            .map(|b| (b.spec.id, b.spec.url.clone(), b.healthy))
            .collect()
    };

    let mut futs = Vec::with_capacity(targets.len());
    for (_, url, healthy) in targets {
        let client = state.short_client.clone();
        futs.push(async move {
            if !healthy {
                return None;
            }
            let resp = client
                .get(format!("{}/metrics", url))
                .timeout(Duration::from_secs(3))
                .send()
                .await
                .ok()?;
            if !resp.status().is_success() {
                return None;
            }
            resp.text().await.ok()
        });
    }

    let results = futures_util::future::join_all(futs).await;
    let valid_texts: Vec<String> = results.into_iter().flatten().collect();
    if valid_texts.is_empty() {
        return (StatusCode::SERVICE_UNAVAILABLE, "# no healthy backends\n").into_response();
    }

    let body = {
        let s = state.sched.lock().unwrap();
        aggregate_metrics(&valid_texts, &s)
    };
    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    (StatusCode::OK, headers, body).into_response()
}

pub async fn handle_reset_prefix_cache(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Response {
    let path = req.uri().path().to_string();
    let qs = req
        .uri()
        .query()
        .map(|q| format!("?{}", q))
        .unwrap_or_default();

    let targets: Vec<(String, bool)> = {
        let mut s = state.sched.lock().unwrap();
        s.clear_prefix_cache();
        s.backends
            .iter()
            .map(|b| (b.spec.url.clone(), b.healthy))
            .collect()
    };

    let mut futs = Vec::with_capacity(targets.len());
    for (url, healthy) in targets {
        let client = state.short_client.clone();
        let full = format!("{}{}{}", url, path, qs);
        futs.push(async move {
            if !healthy {
                return 503u16;
            }
            match client.post(&full).timeout(Duration::from_secs(10)).send().await {
                Ok(r) => r.status().as_u16(),
                Err(_) => 502u16,
            }
        });
    }
    let codes = futures_util::future::join_all(futs).await;
    let ok = codes.iter().all(|&c| c == 200);
    let status = if ok {
        StatusCode::OK
    } else {
        StatusCode::BAD_GATEWAY
    };
    (status, Json(json!({"statuses": codes}))).into_response()
}

async fn enforce_lan_context_cap(
    state: &Arc<AppState>,
    backend_url: &str,
    path: &str,
    body: Bytes,
    data: Option<&mut Value>,
    text_bytes: usize,
    img_count: usize,
) -> Result<Bytes, Response> {
    let (lan_max, max_vis_per_img) = {
        let s = state.sched.lock().unwrap();
        (
            s.config.lan_max_model_len,
            s.config.max_visual_tokens_per_img,
        )
    };
    if lan_max == 0 {
        return Ok(body);
    }
    let Some(val) = data else {
        return Ok(body);
    };
    let Some(map) = val.as_object_mut() else {
        return Ok(body);
    };

    let (max_field, req_max_opt) = if let Some(v) = map.get("max_completion_tokens") {
        ("max_completion_tokens", v.as_i64())
    } else if let Some(v) = map.get("max_tokens") {
        ("max_tokens", v.as_i64())
    } else if let Some(v) = map.get("max_output_tokens") {
        ("max_output_tokens", v.as_i64())
    } else {
        ("max_output_tokens", None)
    };

    if let Some(rm) = req_max_opt {
        if rm > lan_max as i64 {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "object": "error",
                    "message": format!(
                        "{}={} cannot be greater than max_model_len=max_total_tokens={}. Please request fewer output tokens.",
                        max_field, rm, lan_max
                    ),
                    "type": "BadRequestError",
                    "param": max_field,
                    "code": 400
                })),
            )
                .into_response());
        }
    }

    let eff_req_max = req_max_opt.filter(|&v| v > 0).unwrap_or(0) as usize;
    let est_prompt_tokens = (text_bytes * 6) / 10 + img_count * max_vis_per_img + 512;
    if est_prompt_tokens + eff_req_max <= lan_max {
        state.sched.lock().unwrap().stats.tokenize_bypasses += 1;
        return Ok(body);
    }

    let mut tok_payload = serde_json::Map::new();
    tok_payload.insert(
        "model".into(),
        map.get("model")
            .cloned()
            .unwrap_or_else(|| Value::String(String::new())),
    );

    if matches!(path, "/v1/chat/completions" | "/v1/messages") {
        if let Some(Value::Array(msgs)) = map.get("messages") {
            let mut msgs_for_tok = msgs.clone();
            if path == "/v1/messages" {
                if let Some(sys_val) = map.get("system") {
                    let sys_txt = match sys_val {
                        Value::String(s) => s.clone(),
                        other => serde_json::to_string(other).unwrap_or_default(),
                    };
                    msgs_for_tok.insert(0, json!({"role": "system", "content": sys_txt}));
                }
            }
            tok_payload.insert("messages".into(), Value::Array(msgs_for_tok));
            if let Some(tools) = map.get("tools") {
                tok_payload.insert("tools".into(), tools.clone());
            }
        } else {
            return Ok(body);
        }
    } else if path == "/v1/completions" {
        let Some(p_val) = map.get("prompt") else {
            return Ok(body);
        };
        let p_str = match p_val {
            Value::String(s) => s.clone(),
            Value::Array(arr) => arr
                .first()
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            other => other.to_string(),
        };
        tok_payload.insert("prompt".into(), Value::String(p_str));
    } else if path == "/v1/responses" {
        let Some(inp) = map.get("input") else {
            return Ok(body);
        };
        let mut inp_txt = match inp {
            Value::String(s) => s.clone(),
            other => serde_json::to_string(other).unwrap_or_default(),
        };
        if let Some(inst) = map.get("instructions") {
            let inst_s = match inst {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            inp_txt = format!("{}\n{}", inst_s, inp_txt);
        }
        tok_payload.insert("prompt".into(), Value::String(inp_txt));
    } else {
        return Ok(body);
    }

    state.sched.lock().unwrap().stats.tokenize_calls += 1;
    let prompt_tokens = match state
        .short_client
        .post(format!("{}/tokenize", backend_url))
        .json(&Value::Object(tok_payload))
        .timeout(Duration::from_secs(10))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r
            .json::<Value>()
            .await
            .ok()
            .and_then(|j| j.get("count").and_then(|c| c.as_u64()))
            .map(|c| c as usize),
        _ => None,
    };

    let Some(pt) = prompt_tokens else {
        return Ok(body);
    };

    let needed = pt + eff_req_max.max(1);
    if needed > lan_max {
        let param = if pt >= lan_max {
            "input_tokens"
        } else {
            max_field
        };
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "object": "error",
                "message": format!(
                    "This model's maximum context length is {} tokens. However, you requested {} output tokens and your prompt contains {} input tokens, for a total of {} tokens. Please reduce the length of the input prompt or the number of requested output tokens.",
                    lan_max, eff_req_max.max(1), pt, needed
                ),
                "type": "BadRequestError",
                "param": param,
                "code": 400
            })),
        )
            .into_response());
    }

    if eff_req_max == 0 && matches!(path, "/v1/chat/completions" | "/v1/completions") {
        let rem = lan_max.saturating_sub(pt);
        if rem > 0 {
            map.insert("max_tokens".into(), Value::from(rem));
            if let Ok(rewritten) = serde_json::to_vec(val) {
                return Ok(Bytes::from(rewritten));
            }
        }
    }
    Ok(body)
}

pub async fn handle_proxy(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let qs = req
        .uri()
        .query()
        .map(|q| format!("?{}", q))
        .unwrap_or_default();
    let req_headers = req.headers().clone();

    let is_extended = req_headers
        .get("x-dp-context-profile")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().eq_ignore_ascii_case("extended"))
        .unwrap_or(false);

    let body = match to_bytes(req.into_body(), MAX_BODY_BYTES).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({"error": format!("Request body read error: {}", e)})),
            )
                .into_response();
        }
    };

    let is_infer = is_infer_path(&method, &path);
    let mut parsed_json: Option<Value> = None;
    let (backend_id, backend_url, prefix_hit, est_prefill_tokens, text_bytes, img_count) = if is_infer {
        if !body.is_empty() {
            parsed_json = serde_json::from_slice::<Value>(&body).ok();
        }
        let probe = extract_prefix_probe(parsed_json.as_ref());
        let needs_vision = probe.img_count > 0 || has_multimodal_bytes(&body);
        let tb = probe.text_bytes;
        let ic = probe.img_count;
        let decision = {
            let mut s = state.sched.lock().unwrap();
            s.choose_backend(&probe, needs_vision, Instant::now())
        };
        let Some(dec) = decision else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "No healthy DP backends available"})),
            )
                .into_response();
        };
        (
            dec.backend_id,
            dec.backend_url,
            dec.prefix_hit,
            dec.est_prefill_tokens,
            tb,
            ic,
        )
    } else {
        let first = state.sched.lock().unwrap().first_healthy();
        let Some((id, url)) = first else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": "No healthy DP backends available"})),
            )
                .into_response();
        };
        (id, url, false, 0usize, 0usize, 0usize)
    };

    // Clamp max_model_len on GET /v1/models for non-extended LAN callers
    let lan_max = state.sched.lock().unwrap().config.lan_max_model_len;
    if method == Method::GET
        && (path == "/v1/models" || path.starts_with("/v1/models/"))
        && !is_extended
        && lan_max > 0
    {
        let full_url = format!("{}{}{}", backend_url, path, qs);
        match state
            .short_client
            .get(&full_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
        {
            Ok(up_m) => {
                let st = StatusCode::from_u16(up_m.status().as_u16()).unwrap_or(StatusCode::OK);
                let ct = up_m
                    .headers()
                    .get(http::header::CONTENT_TYPE)
                    .cloned();
                let raw = up_m.bytes().await.unwrap_or_default();
                if st == StatusCode::OK {
                    if let Ok(mut mj) = serde_json::from_slice::<Value>(&raw) {
                        if let Some(obj) = mj.as_object_mut() {
                            if let Some(ml) = obj.get("max_model_len").and_then(|v| v.as_u64()) {
                                if ml as usize > lan_max {
                                    obj.insert("max_model_len".into(), Value::from(lan_max));
                                }
                            }
                            if let Some(Value::Array(items)) = obj.get_mut("data") {
                                for item in items {
                                    if let Some(iobj) = item.as_object_mut() {
                                        if let Some(ml) =
                                            iobj.get("max_model_len").and_then(|v| v.as_u64())
                                        {
                                            if ml as usize > lan_max {
                                                iobj.insert(
                                                    "max_model_len".into(),
                                                    Value::from(lan_max),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        return (StatusCode::OK, Json(mj)).into_response();
                    }
                }
                let mut hdrs = HeaderMap::new();
                if let Some(v) = ct {
                    hdrs.insert(http::header::CONTENT_TYPE, v);
                }
                return (st, hdrs, raw).into_response();
            }
            Err(e) => {
                eprintln!("[neuromance-router] Models proxy error to backend {}: {}", backend_id, e);
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": format!("Upstream backend {} error: {}", backend_id, e)})),
                )
                    .into_response();
            }
        }
    }

    let body = if is_infer && !is_extended {
        match enforce_lan_context_cap(
            &state,
            &backend_url,
            &path,
            body,
            parsed_json.as_mut(),
            text_bytes,
            img_count,
        )
        .await
        {
            Ok(b) => b,
            Err(err_resp) => return err_resp,
        }
    } else {
        body
    };

    let guard = if is_infer {
        Some(InFlightGuard::acquire(
            Arc::clone(&state.sched),
            backend_id,
            est_prefill_tokens,
        ))
    } else {
        None
    };

    let url = format!("{}{}{}", backend_url, path, qs);
    let mut rb = state.client.request(method, &url);
    for (k, v) in &req_headers {
        if !is_hop_by_hop(k.as_str()) {
            rb = rb.header(k.as_str(), v.as_bytes());
        }
    }
    if !body.is_empty() {
        rb = rb.body(body);
    }

    match rb.send().await {
        Ok(up) => {
            let status =
                StatusCode::from_u16(up.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let mut resp_headers = HeaderMap::new();
            for (k, v) in up.headers() {
                if !is_hop_by_hop(k.as_str()) {
                    if let (Ok(hn), Ok(hv)) = (
                        HeaderName::from_bytes(k.as_str().as_bytes()),
                        HeaderValue::from_bytes(v.as_bytes()),
                    ) {
                        resp_headers.append(hn, hv);
                    }
                }
            }
            if let Ok(hv) = HeaderValue::from_str(&backend_id.to_string()) {
                resp_headers.insert(HeaderName::from_static("x-dp-replica"), hv);
            }
            if is_infer {
                resp_headers.insert(
                    HeaderName::from_static("x-dp-prefix-hit"),
                    HeaderValue::from_static(if prefix_hit { "1" } else { "0" }),
                );
            }

            let stream = PrefillTrackingStream {
                inner: Box::pin(up.bytes_stream()),
                guard,
            };
            let body = Body::from_stream(stream);
            (status, resp_headers, body).into_response()
        }
        Err(e) => {
            // `guard` drops here automatically, releasing in_flight_reqs + prefill tokens!
            drop(guard);
            eprintln!(
                "[neuromance-router] Proxy error to backend {} ({}): {}",
                backend_id, url, e
            );
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": format!("Upstream backend {} error: {}", backend_id, e)})),
            )
                .into_response()
        }
    }
}
