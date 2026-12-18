//! Ephemeral live commentary. One stream per engine, one reader/encoder,
//! one current analysis plus at most the latest waiting window. No durable
//! sessions, user-supplied paths, credentials in URLs or open network relays.
mod feed;
mod model;
mod mux;

use super::{Options, Store};
use crate::{scheduler::Fleet, server::error};
use axum::{
    Json,
    body::{Body, Bytes, to_bytes},
    extract::Request,
    http::{Method, header},
    response::{IntoResponse, Response},
};
use futures_util::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio::time::{sleep, timeout};
use url::Url;
use uuid::Uuid;

const IDLE: Duration = Duration::from_secs(120);
const PREVIEWS: usize = 16;
const RESULTS: usize = 48;
const BODY_LIMIT: usize = 4 << 20;
const OPEN_TIMEOUT: Duration = Duration::from_secs(20);
type Rx = mpsc::Receiver<Bytes>;
type Tx = mpsc::Sender<Bytes>;

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Debug)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Pull,
    Push,
    Capture,
    Obs,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    source: Mode,
    #[serde(default)]
    url: Option<String>,
    #[serde(default = "two")]
    seconds: u8,
    #[serde(default = "realtime")]
    preset: String,
    #[serde(default)]
    #[serde(alias = "transcribe")]
    direct_audio: bool,
    #[serde(default)]
    denoise: crate::audio::Noise,
    #[serde(default = "default_language")]
    language: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    software: bool,
}
fn two() -> u8 {
    2
}
fn realtime() -> String {
    "realtime".into()
}
fn default_language() -> String {
    "auto".into()
}
impl Config {
    fn validate(&mut self, local: bool) -> Result<Option<Url>, &'static str> {
        if !matches!(self.seconds, 1 | 2 | 4) {
            return Err("Choose a 1, 2 or 4 second interval");
        }
        if self.prompt.chars().count() > 512
            || self.prompt.contains("<|")
            || self.prompt.contains('\0')
        {
            return Err("The prompt is too long or contains invalid control characters");
        }
        if Options::default()
            .apply(&json!({"preset":self.preset,"language":self.language}))
            .is_err()
        {
            return Err("Invalid quality preset or language code");
        }
        if self.direct_audio && !crate::audio::installed() {
            return Err("Install the direct audio adapter or disable audio");
        }
        if self.source == Mode::Pull {
            if !local {
                return Err("Only the computer hosting the engine can open a stream URL");
            }
            return Ok(Some(
                feed::parse(&self.url.take().ok_or("A direct media URL is required")?)
                    .map_err(feed::FeedError::message)?,
            ));
        }
        if self.url.is_some() {
            return Err("This input mode does not take a URL");
        }
        if self.source == Mode::Obs && !local {
            return Err("Only the local computer can enable the OBS receiver");
        }
        Ok(None)
    }
}
struct Window {
    seq: u64,
    generation: u64,
    start: u64,
    finish: u64,
    arrived: Instant,
    data: Bytes,
}

struct State {
    seen: Instant,
    phase: &'static str,
    notice: String,
    generation: u64,
    last_part: u64,
    seq: u64,
    dropped: u64,
    answered: u64,
    init: Bytes,
    codec: String,
    encoder: &'static str,
    parts: VecDeque<(u64, Bytes)>,
    partial: Option<Value>,
    results: VecDeque<Value>,
    processing: Option<u64>,
    warning: String,
}
impl State {
    fn new() -> Self {
        Self {
            seen: Instant::now(),
            phase: "waiting",
            notice: String::new(),
            generation: 0,
            last_part: 0,
            seq: 0,
            dropped: 0,
            answered: 0,
            init: Bytes::new(),
            codec: String::new(),
            encoder: "",
            parts: VecDeque::new(),
            partial: None,
            results: VecDeque::new(),
            processing: None,
            warning: String::new(),
        }
    }
}
struct Session {
    id: String,
    index: usize,
    config: Config,
    state: Mutex<State>,
    revision: watch::Sender<u64>,
    closing: watch::Sender<bool>,
    ended: watch::Sender<bool>,
    ports: mpsc::Sender<Rx>,
    writer: Semaphore,
    capture: tokio::sync::Mutex<Option<(u64, Tx)>>,
}
impl Session {
    fn new(config: Config, index: usize) -> (Arc<Self>, mpsc::Receiver<Rx>) {
        let (ports, rx) = mpsc::channel(1);
        (
            Arc::new(Self {
                id: Uuid::new_v4().simple().to_string(),
                config,
                index,
                state: Mutex::new(State::new()),
                revision: watch::channel(1).0,
                closing: watch::channel(false).0,
                ended: watch::channel(false).0,
                ports,
                writer: Semaphore::new(1),
                capture: tokio::sync::Mutex::new(None),
            }),
            rx,
        )
    }
    fn ping(&self) {
        self.revision.send_modify(|r| *r = r.wrapping_add(1))
    }
    fn active(&self) -> bool {
        !*self.ended.borrow()
    }
    fn stop(&self) {
        self.closing.send_replace(true);
    }
    fn status(&self, phase: &'static str, msg: &str) {
        let mut v = self.state.lock().unwrap();
        v.phase = phase;
        v.notice = msg.to_owned();
        drop(v);
        self.ping()
    }
    fn begin(&self, init: Bytes, codec: String, software: bool) -> u64 {
        let mut v = self.state.lock().unwrap();
        v.generation += 1;
        v.init = init;
        v.codec = codec;
        v.parts.clear();
        v.partial = None;
        v.processing = None;
        v.notice.clear();
        v.warning.clear();
        v.phase = "live";
        v.encoder = if software { "libx264" } else { "h264_nvenc" };
        v.generation
    }
    fn part(&self, bytes: Bytes) {
        let mut v = self.state.lock().unwrap();
        v.last_part += 1;
        let last = v.last_part;
        if v.parts.len() >= PREVIEWS {
            v.parts.pop_front();
        }
        v.parts.push_back((last, bytes));
        drop(v);
        self.ping()
    }
    fn window(&self) -> u64 {
        let mut v = self.state.lock().unwrap();
        v.seq += 1;
        v.seq
    }
    // If two newer windows have arrived, this answer is no longer live.
    // Permit one window of overlap to keep naturally slow ASR usable.
    fn current(&self, w: &Window) -> bool {
        let v = self.state.lock().unwrap();
        v.generation == w.generation && v.seq <= w.seq.saturating_add(1)
    }
    fn processing(&self, w: &Window, missed: u64) {
        let mut v = self.state.lock().unwrap();
        v.dropped += missed;
        if v.generation != w.generation {
            return;
        }
        v.processing = Some(w.seq);
        v.partial = None;
        drop(v);
        self.ping()
    }
    fn partial(&self, w: &Window, text: &str) {
        let mut v = self.state.lock().unwrap();
        if v.generation != w.generation || v.seq > w.seq.saturating_add(1) {
            return;
        }
        v.partial = Some(
            json!({"generation":w.generation,"sequence":w.seq,"text":text,"start_ms":w.start,"end_ms":w.finish}),
        );
        drop(v);
        self.ping()
    }
    fn skipped(&self, w: &Window, issue: &str) {
        let mut v = self.state.lock().unwrap();
        v.dropped += 1;
        if v.generation == w.generation {
            v.processing = None;
            v.partial = None;
            v.warning = issue.chars().take(150).collect();
        }
        drop(v);
        self.ping()
    }
    fn publish(&self, w: &Window, result: Value) -> bool {
        let mut v = self.state.lock().unwrap();
        if v.generation != w.generation || v.seq > w.seq.saturating_add(1) {
            v.dropped += 1;
            v.processing = None;
            v.partial = None;
            drop(v);
            self.ping();
            return false;
        }
        v.processing = None;
        v.partial = None;
        v.warning.clear();
        v.answered += 1;
        if v.results.len() >= RESULTS {
            v.results.pop_front();
        }
        v.results.push_back(result);
        drop(v);
        self.ping();
        true
    }
    fn snapshot(&self, after: u64) -> Value {
        let mut v = self.state.lock().unwrap();
        v.seen = Instant::now();
        let results = v
            .results
            .iter()
            .filter(|r| r["sequence"].as_u64().unwrap_or(0) > after)
            .collect::<Vec<_>>();
        json!({"id":self.id,"source":self.config.source,"state":v.phase,"notice":v.notice,
            "seconds":self.config.seconds,"direct_audio":self.config.direct_audio,"denoise":self.config.denoise,"transcribe":false,
            "generation":v.generation,"received":v.seq,"skipped":v.dropped,"completed":v.answered,
            "processing":v.processing,"partial":v.partial,"warning":v.warning,"results":results,
            "earliest_result":v.results.front().map(|v|&v["sequence"]),
            "preview":{"first":v.parts.front().map(|x|x.0),"last":v.parts.back().map(|x|x.0),"codecs":v.codec,
                "encoder":v.encoder,"part_ms":1000/mux::PARTS_PER_SECOND}})
    }
    fn preview(&self, serial: &str) -> Response {
        let mut v = self.state.lock().unwrap();
        v.seen = Instant::now();
        let part = if serial == "init" && !v.init.is_empty() {
            Some(v.init.clone())
        } else {
            serial
                .parse::<u64>()
                .ok()
                .and_then(|n| v.parts.iter().find(|p| p.0 == n).map(|p| p.1.clone()))
        };
        match part {
            Some(b) => (
                [
                    (header::CONTENT_TYPE, "video/mp4"),
                    (header::CACHE_CONTROL, "no-store"),
                    (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                ],
                b,
            )
                .into_response(),
            None => error(404, "This preview fragment has expired", false),
        }
    }
    fn events(self: &Arc<Self>, after: u64) -> Response {
        let rx = self.revision.subscribe();
        let init = (self.clone(), rx, after, true, false);
        let stream = stream::unfold(init, |(s, mut rx, mut cursor, first, closed)| async move {
            if closed {
                return None;
            }
            if !first {
                let _ = timeout(Duration::from_secs(10), rx.changed()).await;
            }
            let rev = *rx.borrow_and_update();
            let state = s.snapshot(cursor);
            if let Some(n) = state["results"]
                .as_array()
                .and_then(|r| r.last())
                .and_then(|v| v["sequence"].as_u64())
            {
                cursor = n;
            }
            let done = state["state"] == "ended";
            let data = format!("id: {rev}\nevent: state\ndata: {state}\n\n");
            Some((
                Ok::<_, Infallible>(Bytes::from(data)),
                (s, rx, cursor, false, done),
            ))
        });
        (
            [
                (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
                (header::CACHE_CONTROL, "no-store, no-transform"),
                (header::HeaderName::from_static("x-accel-buffering"), "no"),
            ],
            Body::from_stream(stream),
        )
            .into_response()
    }
}

impl Session {
    // One long HTTP POST with backpressure. A new POST can resume after an
    // interrupted connection; decoder, player and model epochs all restart.
    async fn ingest(&self, body: Body) -> Response {
        if self.config.source != Mode::Push {
            return error(409, "This session does not accept HTTP push", false);
        }
        let Ok(_permit) = self.writer.try_acquire() else {
            return error(409, "A publisher is already connected", false);
        };
        let (tx, rx) = mpsc::channel(12);
        if self.ports.try_send(rx).is_err() {
            return error(409, "The source is not ready", false);
        }
        let mut blocks = body.into_data_stream();
        let mut count = 0u64;
        loop {
            let part = tokio::select! {
                _=tx.closed()=>return error(409,"The receiver stopped. Check the input format or reconnect.",false),
                b=timeout(OPEN_TIMEOUT,blocks.next())=>b
            };
            let mut data = match part {
                Err(_) => return error(408, "Stream upload timed out", false),
                Ok(Some(Err(_))) => return error(400, "The publisher disconnected", false),
                Ok(Some(Ok(b))) => b,
                Ok(None) => break,
            };
            count += data.len() as u64;
            while !data.is_empty() {
                let size = data.len().min(64 << 10);
                if tx.send(data.split_to(size)).await.is_err() {
                    return error(409, "Stream reception interrupted", false);
                }
            }
        }
        if count == 0 {
            return error(400, "No stream data received", false);
        }
        json_response(json!({"received_bytes":count}))
    }
    // Chromium cannot stream fetch request bodies over HTTP/1.1. Individual
    // MediaRecorder chunks share one FFmpeg stdin and must arrive in order.
    async fn chunk(&self, part: &str, body: Body) -> Response {
        if self.config.source != Mode::Capture {
            return error(409, "This session does not accept tab capture", false);
        }
        let Ok(_permit) = self.writer.try_acquire() else {
            return error(409, "Send capture chunks one at a time", false);
        };
        let Ok(n) = part.parse::<u64>() else {
            return error(400, "Invalid chunk number", false);
        };
        let Ok(Ok(bytes)) = timeout(Duration::from_secs(8), to_bytes(body, BODY_LIMIT)).await
        else {
            return error(413, "Chunk too large or upload timed out", false);
        };
        if bytes.is_empty() {
            return error(400, "Empty chunk", false);
        }
        let mut guard = self.capture.lock().await;
        if guard.is_none() && n == 0 {
            let (tx, rx) = mpsc::channel(4);
            if self.ports.try_send(rx).is_err() {
                return error(409, "Receiver closed", false);
            }
            *guard = Some((0, tx))
        }
        let Some((next, tx)) = guard.as_mut() else {
            return error(409, "Start with chunk 0", false);
        };
        if *next != n {
            return error(
                409,
                "Chunks arrived out of order. Share the tab again.",
                false,
            );
        }
        if !matches!(
            timeout(Duration::from_secs(6), tx.send(bytes)).await,
            Ok(Ok(()))
        ) {
            return error(409, "The receiver stopped. Share the tab again.", false);
        }
        *next += 1;
        json_response(json!({"next":*next}))
    }
    async fn producer(
        &self,
        mut ports: mpsc::Receiver<Rx>,
        url: Option<Url>,
        out: watch::Sender<Option<Arc<Window>>>,
    ) {
        let kind = self.config.source;
        let mut failures = 0u32;
        let mut reason = "";
        let mut software = self.config.software;
        loop {
            let old = self.state.lock().unwrap().generation;
            let mut finished = false;
            let mut issue = None;
            let outcome = if let Some(url) = url.clone() {
                self.status(
                    if old == 0 {
                        "connecting"
                    } else {
                        "reconnecting"
                    },
                    reason,
                );
                let (tx, rx) = mpsc::channel(12);
                let worker = mux::ingest(self, Some(rx), &out, software);
                let fetch = feed::pull(url, tx);
                tokio::pin!(worker, fetch);
                tokio::select! {
                    r=&mut worker=>r,
                    r=&mut fetch=>{
                        match r{
                            Ok(())=>finished=true,
                            Err(msg)=>issue=Some(msg),
                        }
                        worker.await
                    }
                }
            } else if kind == Mode::Obs {
                self.status("listening", reason);
                mux::ingest(self, None, &out, software).await
            } else {
                self.status("waiting", reason);
                let Some(input) = ports.recv().await else {
                    return;
                };
                self.status("connecting", "");
                mux::ingest(self, Some(input), &out, software).await
            };
            let got_video = self.state.lock().unwrap().generation > old;
            if finished && got_video {
                self.status("complete", "The playlist has ended");
                return;
            }
            if got_video {
                failures = 0
            } else {
                failures += 1
            }
            if kind == Mode::Capture {
                self.status(
                    "error",
                    "Screen sharing was interrupted. Stop and share again.",
                );
                return;
            }
            reason = issue.map(feed::FeedError::message).unwrap_or_else(|| {
                if got_video && outcome.is_ok() {
                    "Signal lost. Waiting for a new connection."
                } else if kind == Mode::Obs {
                    "Waiting for OBS. Check that local port 1935 is available."
                } else {
                    "Unable to decode the stream. Check the format and signal."
                }
            });
            if !got_video && issue.is_none() && !software && kind != Mode::Obs {
                software = true
            }
            if kind == Mode::Push {
                continue;
            }
            if failures >= 6 || issue.is_some_and(feed::FeedError::permanent) {
                self.status("error", reason);
                return;
            }
            self.status("reconnecting", reason);
            sleep(Duration::from_millis(
                [400, 800, 1600, 3200, 5000][failures.min(4) as usize],
            ))
            .await;
        }
    }
    async fn serve(
        self: Arc<Self>,
        ports: mpsc::Receiver<Rx>,
        url: Option<Url>,
        fleet: Arc<Fleet>,
        store: Arc<Store>,
    ) {
        let mut shutdown = fleet.stop.subscribe();
        let mut close = self.closing.subscribe();
        let expire = async {
            loop {
                sleep(Duration::from_secs(4)).await;
                if self.state.lock().unwrap().seen.elapsed() >= IDLE {
                    break;
                }
            }
        };
        let playback = async {
            let (tx, rx) = watch::channel(None);
            tokio::join!(
                self.producer(ports, url, tx),
                model::run(&self, &fleet, &store, rx)
            );
            // Keep the last results available until the viewer closes.
            std::future::pending::<()>().await;
        };
        tokio::select! {
            _=shutdown.wait_for(|v|*v)=>{},
            _=close.wait_for(|v|*v)=>{},
            _=expire=>{},
            _=playback=>{}
        }
        self.capture.lock().await.take();
        {
            let mut v = self.state.lock().unwrap();
            v.phase = "ended";
            v.init = Bytes::new();
            v.parts.clear();
            v.results.clear();
            v.partial = None;
            v.processing = None;
            v.notice.clear();
            v.warning.clear();
        }
        self.ended.send_replace(true);
        self.ping();
    }
}
#[derive(Default)]
pub struct Hub(Mutex<std::sync::Weak<Session>>);
fn json_response(v: Value) -> Response {
    ([(header::CACHE_CONTROL, "no-store")], Json(v)).into_response()
}
impl Hub {
    pub fn active(&self) -> bool {
        self.0.lock().unwrap().upgrade().is_some_and(|s| s.active())
    }
    pub async fn route(
        &self,
        path: &str,
        req: Request,
        local: bool,
        fleet: &Arc<Fleet>,
        store: &Arc<Store>,
    ) -> Response {
        if path == "/v1/live" {
            if req.method() == Method::GET {
                let hub = self.0.lock().unwrap();
                return json_response(
                    json!({"active":hub.upgrade().filter(|s|s.active() && (local || s.config.source==Mode::Push)).map(|s|json!({"id":s.id,"source":s.config.source,"seconds":s.config.seconds,"direct_audio":s.config.direct_audio,"denoise":s.config.denoise,"transcribe":false})),
                    "capture_local":local,"pull_local":local,"obs_local":local,"seconds":[1,2,4],"max_streams":1}),
                );
            }
            if req.method() != Method::POST {
                return error(405, "method_not_allowed", false);
            }
            if !has_type(&req, "application/json") {
                return error(415, "Send the live settings as JSON", false);
            }
            let Ok(Ok(raw)) =
                timeout(Duration::from_secs(8), to_bytes(req.into_body(), 16 << 10)).await
            else {
                return error(413, "Live settings too large or request timed out", false);
            };
            let Ok(mut config) = serde_json::from_slice::<Config>(&raw) else {
                return error(
                    400,
                    "Invalid live settings. Check the source and options.",
                    false,
                );
            };
            if !local && config.source != Mode::Push {
                return error(403, "Remote clients must use HTTP push", false);
            }
            let url = match config.validate(local) {
                Ok(url) => url,
                Err(msg) => return error(400, msg, false),
            };
            if !super::ready() {
                return error(503, "FFmpeg and FFprobe are required", false);
            }
            let mut hub = self.0.lock().unwrap();
            if hub.upgrade().is_some_and(|s| s.active()) {
                return error(
                    409,
                    "A live stream is active. Join or stop it first.",
                    false,
                );
            }
            let current = fleet.state.lock().unwrap();
            if current.stopping
                || current.phase == "switching"
                || current
                    .queue
                    .iter()
                    .any(|j| matches!(j.mode, "load" | "release"))
            {
                return error(
                    409,
                    "The model is switching or the service is shutting down",
                    false,
                );
            }
            let index = current.index;
            let m = &fleet.models[index];
            if config.model.as_ref().is_some_and(|id| !m.matches(id)) {
                return error(404, "model_not_found", false);
            }
            if m.vision.is_none() {
                return error(400, "Select a vision model first", false);
            }
            let (s, rx) = Session::new(config, index);
            let reply = json_response(
                json!({"id":s.id,"source":s.config.source,"seconds":s.config.seconds,"model":m.key,"direct_audio":s.config.direct_audio,"denoise":s.config.denoise,"transcribe":false,
                "ingest":(s.config.source==Mode::Push).then(||format!("/v1/live/{}/ingest",s.id)),
                "events":format!("/v1/live/{}/events",s.id),
                "obs":(s.config.source==Mode::Obs).then_some(mux::OBS_URL),"idle_seconds":IDLE.as_secs()}),
            );
            *hub = Arc::downgrade(&s);
            tokio::spawn(s.serve(rx, url, fleet.clone(), store.clone()));
            return reply;
        }
        let suffix = path.strip_prefix("/v1/live/").unwrap_or("");
        let (id, action) = suffix.split_once('/').unwrap_or((suffix, ""));
        let found = self
            .0
            .lock()
            .unwrap()
            .upgrade()
            .filter(|s| s.id == id && (local || s.config.source == Mode::Push));
        let Some(session) = found else {
            return error(404, "live_not_found", false);
        };
        if req.method() == Method::DELETE && action.is_empty() {
            let mut done = session.ended.subscribe();
            session.stop();
            let _ = timeout(Duration::from_secs(3), done.wait_for(|v| *v)).await;
            return json_response(json!({"ended":!session.active()}));
        }
        if !session.active() || *session.closing.borrow() {
            return error(410, "live_ended", false);
        }
        if req.method() == Method::GET {
            let cursor = req
                .uri()
                .query()
                .unwrap_or("")
                .split('&')
                .find_map(|v| v.strip_prefix("after="))
                .unwrap_or("0");
            let Ok(n) = cursor.parse::<u64>() else {
                return error(400, "after must be a nonnegative integer", false);
            };
            return match action {
                "" => json_response(session.snapshot(n)),
                "events" => session.events(n),
                _ if action.starts_with("preview/") => session.preview(&action["preview/".len()..]),
                _ => error(404, "not_found", false),
            };
        }
        if req.method() == Method::POST {
            if ![
                "video/mp2t",
                "video/x-flv",
                "video/webm",
                "video/mp4",
                "video/x-matroska",
                "application/octet-stream",
            ]
            .iter()
            .any(|kind| has_type(&req, kind))
            {
                return error(415, "Send the raw video stream as binary data", false);
            }
            if action == "ingest" {
                return session.ingest(req.into_body()).await;
            }
            if let Some(n) = action.strip_prefix("chunks/") {
                return session.chunk(n, req.into_body()).await;
            }
        }
        error(405, "method_not_allowed", false)
    }
}
fn has_type(req: &Request, kind: &str) -> bool {
    req.headers()
        .get(header::CONTENT_TYPE)
        .and_then(|s| s.to_str().ok())
        .is_some_and(|s| {
            s.split(';')
                .next()
                .is_some_and(|v| v.trim().eq_ignore_ascii_case(kind))
        })
}

#[cfg(test)]
mod checks {
    use super::*;
    fn make() -> Arc<Session> {
        let cfg = serde_json::from_value(json!({"source":"push"})).unwrap();
        Session::new(cfg, 0).0
    }
    fn w(seq: u64, generation: u64) -> Window {
        Window {
            seq,
            generation,
            start: 0,
            finish: 1000,
            arrived: Instant::now(),
            data: Bytes::new(),
        }
    }
    #[test]
    fn session_defaults_and_bounds() {
        let mut c: Config = serde_json::from_value(
            json!({"source":"pull","url":"https://media.example.com/watch?sig=demo"}),
        )
        .unwrap();
        assert_eq!(c.seconds, 2);
        assert!(c.validate(false).is_err());
        assert!(c.validate(true).unwrap().is_some());
        assert!(c.url.is_none());
        assert!(serde_json::from_value::<Config>(json!({"source":"push","path":"file"})).is_err());
        for bad in [
            json!({"source":"capture","url":"https://x"}),
            json!({"source":"push","seconds":12}),
            json!({"source":"push","preset":"copy"}),
            json!({"source":"push","language":"/tmp"}),
        ] {
            let mut c: Config = serde_json::from_value(bad).unwrap();
            assert!(c.validate(true).is_err())
        }
    }
    #[test]
    fn retain_bounded_recent_frames_and_results() {
        let s = make();
        let g = s.begin(Bytes::from_static(b"first"), "test".to_owned(), false);
        for seq in 1..=100 {
            s.part(Bytes::from_static(b"video"));
            assert_eq!(s.window(), seq);
            let w = w(seq, g);
            s.processing(&w, 0);
            assert!(s.publish(&w, json!({"sequence":seq})));
        }
        assert_eq!(s.snapshot(0)["results"].as_array().unwrap().len(), RESULTS);
        assert_eq!(s.snapshot(98)["results"].as_array().unwrap().len(), 2);
        assert_eq!(s.snapshot(0)["preview"]["first"], 101 - PREVIEWS);
        assert!(!s.publish(&w(98, g), json!({})));
        assert!(!s.current(&w(98, g)));
        let next = s.begin(Bytes::from_static(b"second"), "test".to_owned(), true);
        assert!(next > g);
        assert!(!s.current(&w(100, g)));
        assert!(s.snapshot(0)["preview"]["last"].is_null());
        assert_eq!(s.snapshot(0)["skipped"], 1);
    }
}
