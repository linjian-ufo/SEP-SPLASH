use crate::{
    cuda::Flag,
    protocol::{Responses, failure, normalize, text_frame},
    scheduler::{Fleet, Job},
};
use axum::{
    Json, Router,
    body::{Body, Bytes, to_bytes},
    extract::{ConnectInfo, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    response::{Html, IntoResponse, Response},
};
use futures_util::{StreamExt, stream};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{convert::Infallible, net::SocketAddr, sync::Arc, time::Instant};
use subtle::ConstantTimeEq;
use tokio::sync::mpsc;
use uuid::Uuid;

pub struct App {
    fleet: Arc<Fleet>,
    secret: [u8; 32],
    session: String,
    responses: Responses,
}
impl App {
    pub fn router(fleet: Arc<Fleet>, key: &str) -> Router {
        let app = Self {
            fleet,
            secret: Sha256::digest(key.as_bytes()).into(),
            session: format!(
                "ada89_{}={}",
                Uuid::new_v4().simple(),
                Uuid::new_v4().simple()
            ),
            responses: Responses::default(),
        };
        Router::new().fallback(route).with_state(Arc::new(app))
    }
    fn authorized(&self, h: &HeaderMap, local: bool) -> bool {
        if let Some(v) = h.get(header::AUTHORIZATION).or_else(|| h.get("x-api-key")) {
            let Ok(text) = v.to_str() else { return false };
            let key = text.strip_prefix("Bearer ").unwrap_or(text);
            return bool::from(self.secret.ct_eq(&Sha256::digest(key.as_bytes())));
        }
        local
            && h.get(header::COOKIE)
                .and_then(|x| x.to_str().ok())
                .is_some_and(|x| x.split(';').any(|c| c.trim() == self.session))
    }
}
fn error(code: u16, msg: &str, anthropic: bool) -> Response {
    (
        StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        Json(failure(code, msg, anthropic)),
    )
        .into_response()
}
fn trusted_host(addr: SocketAddr, host: &str, port: u16) -> bool {
    addr.ip().is_loopback()
        && [format!("127.0.0.1:{port}"), format!("localhost:{port}")]
            .iter()
            .any(|x| x.eq_ignore_ascii_case(host))
}
fn asset(path: &str) -> Option<Response> {
    let (mime, data) = match path {
        "/chat-assets/windows.css" => (
            "text/css; charset=utf-8",
            include_str!("../assets/chat-assets/windows.css"),
        ),
        "/chat-assets/windows.js" => (
            "text/javascript; charset=utf-8",
            include_str!("../assets/chat-assets/windows.js"),
        ),
        "/favicon.ico" => ("image/svg+xml", include_str!("../assets/favicon.svg")),
        "/chat-assets/github-11.12.0.min.css" => (
            "text/css",
            include_str!("../assets/chat-assets/github-11.12.0.min.css"),
        ),
        "/chat-assets/github-dark-11.12.0.min.css" => (
            "text/css",
            include_str!("../assets/chat-assets/github-dark-11.12.0.min.css"),
        ),
        "/chat-assets/markdown-it-15.0.2.min.js" => (
            "text/javascript",
            include_str!("../assets/chat-assets/markdown-it-15.0.2.min.js"),
        ),
        "/chat-assets/highlight-11.12.0.min.js" => (
            "text/javascript",
            include_str!("../assets/chat-assets/highlight-11.12.0.min.js"),
        ),
        "/chat-assets/markdown-links.js" => (
            "text/javascript",
            include_str!("../assets/chat-assets/markdown-links.js"),
        ),
        _ => return None,
    };
    Some(([(header::CONTENT_TYPE, mime)], data).into_response())
}
fn metrics(v: Value) -> String {
    let mut s = String::new();
    for (tag, k) in [
        ("requests_total", "requests"),
        ("tokens_generated_total", "generated"),
        ("tokens_reused_total", "cached"),
        ("errors_total", "failed"),
        ("engine_loads_total", "loads"),
    ] {
        s.push_str(&format!(
            "# TYPE splash_{tag} counter\nsplash_{tag} {}\n",
            v["totals"][k]
        ));
    }
    for (tag, f, k) in [
        ("queue_depth", "queue", "waiting"),
        ("decode_tokens_per_second", "last_request", "decode_tok_s"),
        ("vram_bytes", "gpu", "vram_used_bytes"),
        ("context_used", "kv", "used_tokens"),
    ] {
        s.push_str(&format!(
            "# TYPE splash_{tag} gauge\nsplash_{tag} {}\n",
            v[f][k].as_f64().unwrap_or(0.)
        ));
    }
    s
}
async fn route(
    State(app): State<Arc<App>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    req: Request,
) -> Response {
    let h = req.headers();
    let host = h
        .get(header::HOST)
        .and_then(|x| x.to_str().ok())
        .unwrap_or("");
    let fleet = &app.fleet;
    let local = trusted_host(addr, host, fleet.settings.port);
    let path = req.uri().path().to_owned();
    let path = path.trim_end_matches('/');
    let anthropic = path.starts_with("/v1/messages");
    let method = req.method();
    if let Some(origin) = h.get(header::ORIGIN)
        && origin.as_bytes() != format!("http://{host}").as_bytes()
    {
        return error(403, "Cross-site request rejected", anthropic);
    }
    if method == Method::GET {
        if path == "/health" {
            return Json(json!({"status":"ok","service":"splash-4090d"})).into_response();
        }
        if path == "/ready" {
            let s = fleet.state.lock().unwrap();
            let ok = matches!(s.phase, "ready" | "released") && !s.stopping;
            return (
                if ok {
                    StatusCode::OK
                } else {
                    StatusCode::SERVICE_UNAVAILABLE
                },
                Json(json!({"status":s.phase})),
            )
                .into_response();
        }
        if path.is_empty() && !fleet.settings.no_webui {
            let mut resp = Html(include_str!("../assets/index.html")).into_response();
            let headers = resp.headers_mut();
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            headers.insert("content-security-policy",HeaderValue::from_static("default-src 'self'; img-src 'self' data: blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'"));
            headers.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
            if local {
                headers.insert(
                    header::SET_COOKIE,
                    HeaderValue::from_str(&format!(
                        "{}; Path=/; HttpOnly; SameSite=Strict",
                        app.session
                    ))
                    .unwrap(),
                );
            }
            return resp;
        }
        if !fleet.settings.no_webui
            && let Some(resp) = asset(path)
        {
            return resp;
        }
    }
    if !app.authorized(h, local) {
        return error(401, "A valid API key is required", anthropic);
    }
    if path.starts_with("/admin/") && !local {
        return error(403, "Administrative requests are restricted to localhost", false);
    }
    if let Some(id) = path.strip_prefix("/v1/responses/")
        && (method == Method::GET || method == Method::DELETE)
    {
        return app
            .responses
            .lookup(id, method == Method::DELETE)
            .map(|v| Json(v).into_response())
            .unwrap_or_else(|| error(404, "response_not_found", false));
    }
    if method == Method::GET {
        let idx = fleet.state.lock().unwrap().index;
        let model = &fleet.models[idx];
        return match path{
            "/v1/models"=>Json(json!({"object":"list","data":[model.card(fleet.settings.max_context)]})).into_response(),
            "/status"|"/v1/stats"=>Json(fleet.status()).into_response(),
            "/metrics"=>metrics(fleet.status()).into_response(),
            "/admin/models"=>Json(json!({"selected":model.key,"models":fleet.models.iter().map(|m|json!({"key":m.key,"id":m.id,"label":m.label,"vision":m.vision.is_some()})).collect::<Vec<_>>()})).into_response(),
            p if p.strip_prefix("/v1/models/").is_some_and(|id|model.matches(id))=>Json(model.card(fleet.settings.max_context)).into_response(),
            _=>error(404,"not_found",anthropic)
        };
    }
    if method != Method::POST {
        return error(405, "method_not_allowed", anthropic);
    }
    let mode = match path {
        "/v1/chat/completions" => "chat",
        "/v1/messages" => "messages",
        "/v1/responses" => "responses",
        "/v1/completions" => "text",
        "/v1/messages/count_tokens" => "messages_count",
        "/v1/chat/completions/count_tokens" => "count",
        "/tokenize" => "tokenize",
        "/apply-template" => "template",
        "/admin/load" => "load",
        "/v1/memory/release" => "release",
        "/admin/stop" => "stop",
        _ => return error(404, "not_found", anthropic),
    };
    let priority = match h.get("x-splash-priority").and_then(|v| v.to_str().ok()) {
        Some("foreground") => 0,
        Some("background") => 2,
        _ => 1,
    };
    let is_json = h
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|x| {
            x.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/json")
        });
    let buf = match to_bytes(req.into_body(), 32 << 20).await {
        Ok(b) => b,
        Err(_) => return error(413, "Request body exceeds 32 MiB", anthropic),
    };
    if !buf.is_empty() && !is_json {
        return error(415, "Set the content type to application/json", anthropic);
    }
    let mut body: Value = if buf.is_empty() && matches!(mode, "release" | "stop") {
        json!({})
    } else {
        match serde_json::from_slice(&buf) {
            Ok(b) => b,
            Err(_) => return error(400, "Invalid JSON", anthropic),
        }
    };
    if matches!(mode, "release" | "stop") && body != json!({}) {
        return error(400, "This operation takes no arguments", false);
    }
    if mode == "stop" {
        return if fleet.shutdown(false) {
            Json(json!({"stopping":true})).into_response()
        } else {
            error(409, "Requests are running or queued", false)
        };
    }
    if let Err(e) = normalize(mode, &mut body) {
        return error(400, e, anthropic);
    }
    let requested = body["model"].as_str().unwrap_or("");
    let current = fleet.state.lock().unwrap().index;
    let index = if mode == "load" {
        let Some(i) = fleet.models.iter().position(|m| m.matches(requested)) else {
            return error(404, "model_not_found", false);
        };
        if let Err(e) = fleet.models[i].verify() {
            return error(422, &format!("{e:#}"), false);
        }
        i
    } else if !requested.is_empty() && !fleet.models[current].matches(requested) {
        return error(404, "model_not_found", anthropic);
    } else {
        current
    };
    let model_id = fleet.models[index].id.clone();
    body["model"] = json!(model_id);
    let mut history = None;
    if mode == "responses" {
        let previous = match app.responses.previous(&mut body, &model_id) {
            Ok(p) => p,
            Err(e) => return error(400, e, false),
        };
        if body["store"] != false {
            history = Some(previous);
        }
    }
    let (tx, mut rx) = mpsc::channel(128);
    let flag = match fleet.lib.flag() {
        Ok(f) => f,
        Err(_) => return error(503, "Cancellation is unavailable", anthropic),
    };
    let guard = Cancel(flag.clone());
    let bytes = serde_json::to_vec(&body).unwrap();
    drop(body);
    if bytes.len() > 34 << 20 {
        return error(413, "Combined input is too large", anthropic);
    }
    if let Err((code, msg)) = fleet.admit(Job {
        mode,
        tx,
        bytes,
        index,
        priority,
        flag,
        since: Instant::now(),
        starved: std::time::Duration::ZERO,
    }) {
        return error(code, msg, anthropic);
    }
    let Some((status, frame)) = rx.recv().await else {
        return error(503, "Inference interrupted", anthropic);
    };
    if status == 100 {
        let all = stream::once(async move { frame })
            .chain(tokio_stream::wrappers::ReceiverStream::new(rx).map(|(_, b)| b));
        let data = all.map(move |b| {
            let _keep = &guard;
            if history.is_some()
                && let Some(v) = Responses::from_event(&b)
            {
                app.responses
                    .save(model_id.clone(), history.take().unwrap(), v);
            }
            Ok::<Bytes, Infallible>(if mode == "text" {
                text_frame(b, true)
            } else {
                b
            })
        });
        return (
            [
                (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
                (header::CACHE_CONTROL, "no-cache, no-transform"),
                (header::HeaderName::from_static("x-accel-buffering"), "no"),
            ],
            Body::from_stream(data),
        )
            .into_response();
    }
    if status == 200
        && let Some(h) = history
        && let Ok(response) = serde_json::from_slice(&frame)
    {
        app.responses.save(model_id, h, response)
    }
    let frame = if mode == "text" && status == 200 {
        text_frame(frame, false)
    } else {
        frame
    };
    (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        [
            (header::CONTENT_TYPE, "application/json; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        frame,
    )
        .into_response()
}
struct Cancel(Arc<Flag>);
impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.abort()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_only() {
        let a = "127.0.0.1:4000".parse().unwrap();
        assert!(trusted_host(a, "127.0.0.1:8080", 8080));
        assert!(!trusted_host(a, "malicious.local:8080", 8080));
        assert!(!trusted_host(
            "192.168.1.5:4000".parse().unwrap(),
            "localhost:8080",
            8080
        ));
    }
}
