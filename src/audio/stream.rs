use super::speaker::{Filter, Mode};
use super::{DEFAULT_QUESTION, DEFAULT_SOUND, INSTRUCTION, Noise, RATE, encoder, ms, pcm16};
use crate::{
    scheduler::{Fleet, Job},
    server::{Cancel, error},
    video::Prepared,
};
use anyhow::{Context, Result, anyhow, ensure};
use axum::{
    Json,
    body::to_bytes,
    extract::Request,
    http::{HeaderValue, Method, header},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::sync::{Notify, mpsc, watch};
use uuid::Uuid;

const IDLE: Duration = Duration::from_secs(45);
const RETAIN: Duration = Duration::from_secs(120);
const EVENT_LIMIT: usize = 100;
const MIN_INTERVAL: u32 = 300;
const MAX_INTERVAL: u32 = 5000;

#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Options {
    model: String,
    prompt: String,
    interval_ms: u32,
    window_ms: u32,
    max_tokens: u16,
    denoise: Noise,
    anticipate: bool,
    speaker: Mode,
    #[serde(skip_serializing)]
    reference_pcm16: Option<String>,
    sample_rate: u32,
    channels: u8,
    format: String,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            model: String::new(),
            prompt: String::new(),
            interval_ms: 800,
            window_ms: 8000,
            max_tokens: 80,
            denoise: Noise::Off,
            anticipate: false,
            speaker: Mode::Off,
            reference_pcm16: None,
            sample_rate: RATE as u32,
            channels: 1,
            format: "s16le".into(),
        }
    }
}
impl Options {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.sample_rate == RATE as u32 && self.channels == 1 && self.format == "s16le",
            "Use mono s16le at 16000 Hz"
        );
        ensure!(
            (MIN_INTERVAL..=MAX_INTERVAL).contains(&self.interval_ms),
            "interval_ms must be 300..5000"
        );
        ensure!(
            (self.interval_ms.max(1000)..=30000).contains(&self.window_ms),
            "window_ms must be 1000..30000 and cover the update interval"
        );
        ensure!(
            self.speaker == Mode::Off || self.denoise == Noise::Off,
            "Use speaker focus without denoising"
        );
        ensure!(
            self.reference_pcm16.is_some() == (self.speaker == Mode::Reference),
            "Only reference mode accepts a three-second reference_pcm16 sample"
        );
        ensure!(
            self.prompt.len() <= 4096 && !self.prompt.contains('\0'),
            "Invalid prompt"
        );
        ensure!(
            (8..=256).contains(&self.max_tokens),
            "max_tokens must be 8..256"
        );
        Ok(())
    }
    fn step(&self) -> u64 {
        u64::from(self.interval_ms) * 16
    }
    fn window(&self) -> usize {
        self.window_ms as usize * 16
    }
}

#[derive(Default)]
pub(crate) struct Hub(Mutex<VecDeque<Arc<Session>>>);
#[derive(Default)]
struct Buffer {
    pcm: VecDeque<i16>,
    expected: u64,
    end: u64,
    sent: u64,
    sound_until: u64,
    quiet_reported: bool,
    finishing: bool,
    done: bool,
    missed: u64,
    revision: u64,
    events: VecDeque<Value>,
    received: Option<Instant>,
}
struct Session {
    id: String,
    index: usize,
    options: Options,
    filter: Mutex<Option<Filter>>,
    started: Instant,
    state: Mutex<Buffer>,
    wake: Notify,
    revision: watch::Sender<u64>,
    cancel: watch::Sender<bool>,
}
struct Window {
    pcm: Vec<i16>,
    begin_ms: u64,
    end_ms: u64,
    arrived: Instant,
    last: bool,
    missed: u64,
}
impl Buffer {
    fn append(&mut self, seq: u64, samples: &[i16], cfg: &Options) -> Result<()> {
        ensure!(!self.done && !self.finishing, "Audio stream already closed");
        ensure!(seq == self.expected, "Expected sequence {}", self.expected);
        self.expected += 1;
        self.accept(samples, cfg);
        Ok(())
    }
    fn accept(&mut self, samples: &[i16], cfg: &Options) {
        let (lo, hi) = samples
            .iter()
            .fold((i16::MAX, i16::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        self.end += samples.len() as u64;
        if i32::from(hi) - i32::from(lo) >= 32 {
            self.sound_until = self.end;
            self.quiet_reported = false;
        }
        self.pcm.extend(samples);
        // One additional packet and a short tail allow a stationary time
        // boundary during pauses, even when the rolling window is already full.
        self.pcm.drain(
            ..self
                .pcm
                .len()
                .saturating_sub(cfg.window() + RATE + RATE / 4),
        );
        self.received = Some(Instant::now());
    }
    fn can_prepare(&self, cfg: &Options, tried: u64) -> bool {
        cfg.anticipate
            && !self.finishing
            && self.sound_until > self.sent
            && self.sound_until > tried
            && self.sound_until >= 4800
            && self.end - self.sound_until >= 1600
            && self.end - self.sound_until < 4000
            && self.end - self.sent < cfg.step()
    }
    fn current(&self, cfg: &Options) -> Window {
        // Keep the first 100 ms of a quiet tail in both modes. Pauses do not
        // cause a second, shifted version of the same spoken window.
        let end = self.end.min(self.sound_until + 1600);
        let start = end
            .saturating_sub(cfg.window() as u64)
            .max(self.end - self.pcm.len() as u64);
        let skip = (start + self.pcm.len() as u64 - self.end) as usize;
        Window {
            pcm: self
                .pcm
                .iter()
                .skip(skip)
                .take(end.saturating_sub(start) as usize)
                .copied()
                .collect(),
            begin_ms: start / 16,
            end_ms: self.end / 16,
            arrived: self.received.unwrap_or_else(Instant::now),
            last: self.finishing,
            missed: self.missed,
        }
    }
    fn take(&mut self, cfg: &Options) -> Option<Window> {
        let gap = self.end - self.sent;
        let paused = self.sound_until > self.sent && self.end - self.sound_until >= 4000;
        if !self.finishing && !paused && gap < cfg.step() {
            return None;
        }
        if gap == 0 {
            return None;
        }
        let prev = self.sent;
        self.sent = self.end;
        self.missed += (gap / cfg.step()).saturating_sub(1);
        if self.sound_until <= prev {
            if self.quiet_reported {
                return None;
            }
            self.quiet_reported = true;
            return Some(Window {
                pcm: Vec::new(),
                begin_ms: prev / 16,
                end_ms: self.end / 16,
                arrived: self.received.unwrap_or_else(Instant::now),
                last: self.finishing,
                missed: self.missed,
            });
        }
        Some(self.current(cfg))
    }
    fn status(&self) -> &'static str {
        if self.done {
            "closed"
        } else if self.finishing {
            "finishing"
        } else {
            "listening"
        }
    }
}
impl Session {
    fn new(index: usize, options: Options, filter: Option<Filter>) -> Arc<Self> {
        Arc::new(Self {
            id: Uuid::new_v4().simple().to_string(),
            index,
            options,
            filter: Mutex::new(filter),
            started: Instant::now(),
            state: Mutex::new(Buffer::default()),
            wake: Notify::new(),
            revision: watch::channel(0).0,
            cancel: watch::channel(false).0,
        })
    }
    fn active(&self) -> bool {
        !self.state.lock().unwrap().done
    }
    fn event(&self, mut event: Value) {
        let mut state = self.state.lock().unwrap();
        if state.done {
            return;
        }
        if event["type"] == "done" {
            state.done = true;
            state.pcm = VecDeque::new();
            state.received = Some(Instant::now());
        }
        state.revision += 1;
        event["id"] = json!(state.revision);
        if state.events.len() >= EVENT_LIMIT {
            state.events.pop_front();
        }
        state.events.push_back(event);
        self.revision.send_replace(state.revision);
    }
    fn snapshot(&self, after: u64) -> Value {
        let s = self.state.lock().unwrap();
        json!({"state":s.status(),"next_seq":s.expected,"end_ms":s.end/16,"coalesced":s.missed,
            "cursor":s.revision,"events":s.events.iter().filter(|v|v["id"].as_u64().unwrap_or(0)>after).collect::<Vec<_>>()})
    }
    fn filtered(&self, seq: Option<u64>, samples: &[i16]) -> Result<Value> {
        let arrived = Instant::now();
        // Only the optional CPU filter holds this lock. Never wait on a
        // long model call under the event or network mutex.
        let mut lock = self
            .filter
            .try_lock()
            .map_err(|_| anyhow!("Send chunks in sequence"))?;
        {
            let state = self.state.lock().unwrap();
            ensure!(!state.done && !state.finishing, "Session has ended");
            if let Some(seq) = seq {
                ensure!(
                    seq == state.expected,
                    "Expected sequence {}",
                    state.expected
                );
            }
        }
        let filter = lock.as_mut().context("Speaker session is closed")?;
        let result = filter.apply(samples, seq.is_none());
        let sound = match result {
            Ok(v) => v,
            Err(e) => {
                self.abort();
                self.event(json!({"type":"error","message":e.to_string()}));
                return Err(e);
            }
        };
        let calibrating = filter.calibrating();
        let mut state = self.state.lock().unwrap();
        ensure!(!state.done, "Session has ended");
        if let Some(seq) = seq {
            state.append(seq, &sound, &self.options)?
        } else {
            if !sound.is_empty() {
                state.accept(&sound, &self.options);
            }
            state.finishing = true;
        }
        if seq.is_some() || !sound.is_empty() {
            state.received = Some(arrived);
        }
        self.wake.notify_one();
        Ok(
            json!({"next_seq":state.expected,"end_ms":state.end/16,"coalesced":state.missed,
            "calibrating":calibrating,"filter_ms":ms(arrived),"finishing":state.finishing}),
        )
    }
    async fn accept(self: &Arc<Self>, seq: Option<u64>, samples: Vec<i16>) -> Result<Value> {
        if self.options.speaker != Mode::Off {
            let s = self.clone();
            return tokio::task::spawn_blocking(move || s.filtered(seq, &samples)).await?;
        }
        let mut s = self.state.lock().unwrap();
        if let Some(seq) = seq {
            s.append(seq, &samples, &self.options)?
        } else {
            s.finishing = true;
        }
        self.wake.notify_one();
        Ok(
            json!({"next_seq":s.expected,"end_ms":s.end/16,"coalesced":s.missed,"finishing":s.finishing}),
        )
    }
    fn abort(&self) {
        self.cancel.send_replace(true);
        self.wake.notify_one();
    }
    fn next_event(&self, after: u64) -> (bool, Option<Value>) {
        let s = self.state.lock().unwrap();
        (
            s.done,
            s.events
                .iter()
                .find(|v| v["id"].as_u64().unwrap_or(0) > after)
                .cloned(),
        )
    }
    fn events(self: &Arc<Self>, after: u64) -> Response {
        let seed = (self.clone(), self.revision.subscribe(), after);
        let stream = futures_util::stream::unfold(seed, |(s, mut rx, cursor)| async move {
            loop {
                let (done, event) = s.next_event(cursor);
                if let Some(value) = event {
                    let id = value["id"].as_u64()?;
                    let event = Event::default().id(id.to_string()).data(value.to_string());
                    return Some((Ok::<_, Infallible>(event), (s, rx, id)));
                }
                if done || rx.changed().await.is_err() {
                    return None;
                }
            }
        });
        // Flush the SSE connection before any audio arrives. An SSE comment
        // does not consume a cursor or enter the retained event history.
        use futures_util::StreamExt;
        let opening = futures_util::stream::once(async {
            Ok::<_, Infallible>(Event::default().comment("listening"))
        });
        let mut response = Sse::new(opening.chain(stream))
            .keep_alive(KeepAlive::default())
            .into_response();
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        response
    }
}

async fn respond(session: &Session, fleet: &Fleet, w: Window, draft: bool) -> Result<Value> {
    let mut event = json!({"prepared":false,"start_ms":w.begin_ms,"end_ms":w.end_ms,"last":w.last,"coalesced":w.missed});
    if w.pcm.is_empty() {
        event["type"] = json!("quiet");
        return Ok(event);
    }
    let Some(features) = super::encode(w.pcm, session.options.denoise).await? else {
        event["type"] = json!("unclear");
        return Ok(event);
    };
    event["audio"] = features.report();
    let question = match session.options.prompt.trim() {
        "" if features.kind == "sound" => DEFAULT_SOUND,
        "" => DEFAULT_QUESTION,
        v => v,
    };
    let mut body = json!({"model":fleet.models[session.index].id,"temperature":0.0,"enable_thinking":false,
        "stream":true,"max_tokens":session.options.max_tokens,
        "messages":[{"role":"system","content":INSTRUCTION},{"role":"user","content":question}]});
    crate::protocol::normalize("chat", &mut body).map_err(|e| anyhow!("{e}"))?;
    let (tx, mut rx) = mpsc::channel(128);
    let flag = fleet.lib.flag()?;
    let _cancel = Cancel(flag.clone());
    let mut media = Prepared::default();
    media.audio = Some(features);
    fleet
        .admit(Job {
            mode: "chat",
            bytes: serde_json::to_vec(&body)?,
            video: media,
            tx,
            flag,
            index: session.index,
            priority: if draft { 3 } else { 1 },
            since: Instant::now(),
            starved: Duration::ZERO,
        })
        .map_err(|(_, e)| anyhow!("{e}"))?;
    let mut answer = String::new();
    let mut first = None;
    let mut printed = None::<Instant>;
    let mut done = false;
    let mut speed = None;
    while let Some((code, frame)) = rx.recv().await {
        ensure!(code == 100, "Model rejected direct audio (HTTP {code})");
        let before = answer.len();
        for line in std::str::from_utf8(&frame)?.lines() {
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data == "[DONE]" {
                done = true;
                break;
            }
            let v: Value = serde_json::from_str(data)?;
            ensure!(
                v.get("error").is_none(),
                "Model stopped before it could answer"
            );
            if let Some(content) = v["choices"][0]["delta"]["content"].as_str() {
                answer.push_str(content)
            }
            if let Some(rate) = v["timings"]["predicted_per_second"].as_f64() {
                speed = Some(rate)
            }
        }
        ensure!(answer.len() <= 16384, "Audio answer too long");
        if answer.len() > before {
            let first_ms = *first.get_or_insert_with(|| ms(w.arrived));
            if !draft && printed.is_none_or(|t| t.elapsed() >= Duration::from_millis(40)) {
                event["type"] = json!("partial");
                event["text"] = json!(&answer);
                event["first_ms"] = json!(first_ms);
                session.event(event.clone());
                printed = Some(Instant::now());
            }
        }
        if done {
            break;
        }
    }
    ensure!(
        done && !answer.trim().is_empty(),
        "No direct audio answer was generated"
    );
    event["type"] = json!("result");
    event["text"] = json!(answer);
    event["first_ms"] = json!(first);
    event["completion_ms"] = json!(ms(w.arrived));
    event["tokens_per_second"] = json!(speed);
    Ok(event)
}

// Start a low-priority answer on the sound actually received at a short pause.
// No hypothetical speech or tentative answer enters the next model prompt.
// Only a byte-identical, deterministic input in this session may reuse it.
struct Preview {
    sound_until: u64,
    pcm: Vec<i16>,
    event: Value,
}
impl Preview {
    fn confirm(self, w: &Window) -> Option<Value> {
        if w.pcm.is_empty() || self.pcm != w.pcm {
            return None;
        }
        let mut e = self.event;
        e["start_ms"] = json!(w.begin_ms);
        e["end_ms"] = json!(w.end_ms);
        e["last"] = json!(w.last);
        e["coalesced"] = json!(w.missed);
        e["prepared"] = json!(true);
        e["prepare_ms"] = e["completion_ms"].take();
        e["first_ms"] = json!(ms(w.arrived));
        e["completion_ms"] = e["first_ms"].clone();
        Some(e)
    }
}

async fn prepare(session: &Session, fleet: &Fleet, w: Window, until: u64) -> Option<Preview> {
    {
        let state = fleet.state.lock().unwrap();
        if state.busy || state.stopping || !state.queue.is_empty() {
            return None;
        }
    }
    let pcm = w.pcm.clone();
    let attempt = tokio::time::timeout(Duration::from_secs(2), respond(session, fleet, w, true));
    tokio::pin!(attempt);
    loop {
        if session.state.lock().unwrap().sound_until != until {
            return None;
        }
        tokio::select! {
            biased;
            _=session.wake.notified()=>continue,
            result=&mut attempt=>{
                let event=result.ok()?.ok()?;
                if event["type"]!="result"{return None}
                return Some(Preview{sound_until:until,pcm,event})
            }
        }
    }
}

async fn consume(session: &Session, fleet: &Fleet) -> Result<&'static str> {
    let mut ready = None::<Preview>;
    let mut tried = 0u64;
    loop {
        let (window, trial) = {
            let mut s = session.state.lock().unwrap();
            let next = s.take(&session.options);
            if next.is_none() && s.finishing {
                return Ok("finished");
            }
            if s.received.unwrap_or(session.started).elapsed() >= IDLE {
                return Ok("idle");
            }
            if ready
                .as_ref()
                .is_some_and(|p| p.sound_until != s.sound_until)
            {
                ready = None;
            }
            let early = if next.is_none() && s.can_prepare(&session.options, tried) {
                tried = s.sound_until;
                Some(s.current(&session.options))
            } else {
                None
            };
            (next, early)
        };
        if let Some(w) = window {
            if let Some(e) = ready.take().and_then(|p| p.confirm(&w)) {
                session.event(e);
                continue;
            }
            let answer =
                tokio::time::timeout(Duration::from_secs(120), respond(session, fleet, w, false))
                    .await
                    .context("Audio inference timeout")??;
            session.event(answer);
        } else if let Some(w) = trial {
            ready = prepare(session, fleet, w, tried).await;
        } else {
            let _ = tokio::time::timeout(Duration::from_secs(2), session.wake.notified()).await;
        }
    }
}
async fn run(session: Arc<Session>, fleet: Arc<Fleet>) {
    let mut cancel = session.cancel.subscribe();
    let mut stop = fleet.stop.subscribe();
    let result = if *cancel.borrow() || *stop.borrow() {
        Ok("cancelled")
    } else {
        tokio::select! {
            biased;
            _=cancel.changed()=>Ok("cancelled"),
            _=stop.changed()=>Ok("shutdown"),
            r=consume(&session,&fleet)=>r,
        }
    };
    let why = match result {
        Ok(reason) => reason,
        Err(e) => {
            session.event(json!({"type":"error","message":e.to_string()}));
            "error"
        }
    };
    if session.options.speaker != Mode::Off {
        let owned = session.clone();
        let _ =
            tokio::task::spawn_blocking(move || drop(owned.filter.lock().unwrap().take())).await;
    }
    encoder::release().await;
    session.event(json!({"type":"done","reason":why}));
    drop(fleet);
    let weak = Arc::downgrade(&session);
    drop(session);
    tokio::time::sleep(RETAIN).await;
    if let Some(session) = weak.upgrade() {
        session.state.lock().unwrap().events.clear();
    }
}

impl Hub {
    pub(crate) fn active(&self) -> bool {
        self.0.lock().unwrap().iter().any(|s| s.active())
    }
    async fn open(&self, req: Request, fleet: &Arc<Fleet>) -> Response {
        let bytes = match tokio::time::timeout(
            Duration::from_secs(5),
            to_bytes(req.into_body(), 140 * 1024),
        )
        .await
        {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(_)) => return error(413, "Audio options too large", false),
            Err(_) => return error(408, "Timed out reading direct audio options", false),
        };
        let mut cfg: Options = if bytes.is_empty() {
            Options::default()
        } else {
            match serde_json::from_slice(&bytes) {
                Ok(v) => v,
                Err(_) => return error(400, "Invalid direct audio options", false),
            }
        };
        if let Err(e) = cfg.validate() {
            return error(400, &e.to_string(), false);
        }
        // There is only one live audio session. Reserve the initializer before
        // loading either adapter, including when the client disconnects during setup.
        static STARTING: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
        let Ok(permit) = STARTING.try_acquire() else {
            return error(409, "A direct audio session is opening", false);
        };
        if self.active() {
            return error(409, "A direct audio session is active", false);
        }
        let index = fleet.state.lock().unwrap().index;
        if !cfg.model.is_empty() && !fleet.models[index].matches(&cfg.model) {
            return error(404, "model_not_found", false);
        }
        let before = Instant::now();
        let reference = if let Some(data) = cfg.reference_pcm16.take() {
            match STANDARD
                .decode(data)
                .ok()
                .filter(|v| v.len() == 6 * RATE)
                .and_then(|v| pcm16(&v, 3 * RATE).ok())
            {
                Some(pcm) => Some(pcm),
                None => return error(400, "Use exactly three seconds of 16 kHz mono PCM16", false),
            }
        } else {
            None
        };
        if let Err(e) = encoder::encode(None, cfg.denoise).await {
            return error(503, &e.to_string(), false);
        }
        let (_permit, filter) = if cfg.speaker == Mode::Off {
            (permit, None)
        } else {
            match tokio::task::spawn_blocking(move || (permit, Filter::open(reference))).await {
                Ok((permit, Ok(f))) => (permit, Some(f)),
                Ok((_, Err(e))) => return error(422, &e.to_string(), false),
                Err(_) => return error(503, "Speaker isolation is unavailable", false),
            }
        };
        let session = Session::new(index, cfg, filter);
        {
            let mut sessions = self.0.lock().unwrap();
            if sessions.iter().any(|s| s.active()) {
                return error(409, "A direct audio session is active", false);
            }
            let state = fleet.state.lock().unwrap();
            if state.index != index
                || state.stopping
                || state.phase == "switching"
                || state
                    .queue
                    .iter()
                    .any(|q| matches!(q.mode, "load" | "release"))
            {
                return error(409, "Model changed or is unavailable", false);
            }
            while sessions.len() >= 4 {
                sessions.pop_front();
            }
            sessions.push_back(session.clone());
        }
        let url = format!("/v1/audio/live/{}", session.id);
        let response = json!({"id":session.id,"model":fleet.models[index].id,"url":url,
            "events":format!("{url}/events"),"next_seq":0,"sample_rate":RATE,"format":"s16le","channels":1,
            "window_ms":session.options.window_ms,"interval_ms":session.options.interval_ms,
            "speaker":session.options.speaker,"anticipate":session.options.anticipate,"denoise":session.options.denoise,"idle_seconds":IDLE.as_secs(),"setup_ms":ms(before),"direct":true});
        tokio::spawn(run(session, Arc::clone(fleet)));
        Json(response).into_response()
    }
    pub(crate) async fn route(&self, path: &str, req: Request, fleet: &Arc<Fleet>) -> Response {
        let method = req.method().clone();
        if path == "/v1/audio/live" {
            return match method {
                Method::GET => {
                    let mut info = super::capabilities();
                    info["active"] = json!(self.active());
                    Json(info).into_response()
                }
                Method::POST => self.open(req, fleet).await,
                _ => error(405, "method_not_allowed", false),
            };
        }
        let rest = path.strip_prefix("/v1/audio/live/").unwrap_or("");
        let (id, suffix) = rest.split_once('/').unwrap_or((rest, ""));
        let session = self.0.lock().unwrap().iter().find(|s| s.id == id).cloned();
        let Some(s) = session else {
            return error(404, "audio_session_not_found", false);
        };
        if method == Method::GET {
            let after = req
                .headers()
                .get("last-event-id")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok())
                .or_else(|| req.uri().query()?.strip_prefix("after=")?.parse().ok())
                .unwrap_or(0);
            if suffix == "events" {
                return s.events(after);
            }
            if suffix.is_empty() {
                return Json(s.snapshot(after)).into_response();
            }
        } else if method == Method::POST {
            if suffix == "finish" {
                // Consume a split HTTP body before acknowledging the final packet.
                // Closing over unread data can reset the client's Windows socket.
                match tokio::time::timeout(Duration::from_secs(5), to_bytes(req.into_body(), 1024))
                    .await
                {
                    Ok(Ok(bytes))
                        if bytes.is_empty()
                            || serde_json::from_slice::<Value>(&bytes).ok() == Some(json!({})) => {}
                    Ok(Ok(_)) => {
                        return error(400, "Use an empty body or {} to finish audio", false);
                    }
                    Ok(Err(_)) => return error(413, "Audio finish body too large", false),
                    Err(_) => return error(408, "Timed out reading audio finish body", false),
                }
                return match s.accept(None, Vec::new()).await {
                    Ok(v) => Json(v).into_response(),
                    Err(e) => error(409, &e.to_string(), false),
                };
            }
            if let Some(value) = suffix.strip_prefix("chunks/") {
                let Ok(seq) = value.parse::<u64>() else {
                    return error(400, "Invalid audio sequence", false);
                };
                if !req
                    .headers()
                    .get(header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|v| {
                        matches!(
                            v.split(';').next(),
                            Some("audio/pcm" | "application/octet-stream")
                        )
                    })
                {
                    return error(415, "Use audio/pcm with s16le samples", false);
                }
                let data = match tokio::time::timeout(
                    Duration::from_secs(5),
                    to_bytes(req.into_body(), 2 * RATE),
                )
                .await
                {
                    Ok(Ok(v)) => v,
                    Ok(Err(_)) => return error(413, "Maximum chunk is one second", false),
                    Err(_) => return error(408, "Audio chunk timed out", false),
                };
                let pcm = match pcm16(&data, RATE) {
                    Ok(v) => v,
                    Err(e) => return error(400, &e.to_string(), false),
                };
                return match s.accept(Some(seq), pcm).await {
                    Ok(v) => Json(v).into_response(),
                    Err(e) => error(409, &e.to_string(), false),
                };
            }
        } else if method == Method::DELETE && suffix.is_empty() {
            s.abort();
            return Json(json!({"cancelled":true})).into_response();
        }
        error(404, "audio_route_not_found", false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn wave(n: usize) -> Vec<i16> {
        (0..n)
            .map(|i| if i % 2 == 0 { 130 } else { -130 })
            .collect()
    }
    #[test]
    fn rejects_reorder_and_flushes_once() {
        let cfg = Options::default();
        let mut s = Buffer::default();
        assert!(s.append(1, &[1, 2], &cfg).is_err());
        s.append(0, &wave(1000), &cfg).unwrap();
        assert!(s.append(0, &[1, 2], &cfg).is_err());
        assert!(s.take(&cfg).is_none());
        s.finishing = true;
        let w = s.take(&cfg).unwrap();
        assert!(w.last);
        assert_eq!(w.pcm.len(), 1000);
        assert!(s.take(&cfg).is_none());
        assert!(s.append(1, &[2, 3], &cfg).is_err());
    }
    #[test]
    fn coalesces_instead_of_building_a_queue() {
        let cfg = Options {
            interval_ms: 500,
            window_ms: 2000,
            ..Options::default()
        };
        let mut s = Buffer::default();
        for i in 0..25 {
            s.append(i, &wave(RATE), &cfg).unwrap();
        }
        let w = s.take(&cfg).unwrap();
        assert_eq!(w.pcm.len(), 2 * RATE);
        assert_eq!((w.begin_ms, w.end_ms, w.missed), (23000, 25000, 49));
        assert!(s.take(&cfg).is_none());
    }
    #[test]
    fn quiet_windows_do_not_replay_the_previous_question() {
        let cfg = Options::default();
        let mut s = Buffer::default();
        s.append(0, &wave(RATE), &cfg).unwrap();
        assert!(!s.take(&cfg).unwrap().pcm.is_empty());
        s.append(1, &[0; RATE], &cfg).unwrap();
        assert!(s.take(&cfg).unwrap().pcm.is_empty());
        s.append(2, &[0; RATE], &cfg).unwrap();
        assert!(s.take(&cfg).is_none());
    }
    #[test]
    fn bounded_events_and_no_transcription_option() {
        assert!(serde_json::from_value::<Options>(json!({"transcribe":true})).is_err());
        let s = Session::new(0, Options::default(), None);
        for _ in 0..200 {
            s.event(json!({"type":"quiet"}));
        }
        assert_eq!(
            s.snapshot(0)["events"].as_array().unwrap().len(),
            EVENT_LIMIT
        );
        assert_eq!(s.snapshot(199)["events"].as_array().unwrap().len(), 1);
        s.event(json!({"type":"done"}));
        assert!(!s.active());
    }

    #[test]
    fn early_answer_needs_identical_observed_sound() {
        let on = Options {
            anticipate: true,
            ..Options::default()
        };
        let mut b = Buffer::default();
        b.append(0, &wave(7000), &on).unwrap();
        assert!(!b.can_prepare(&on, 0));
        b.append(1, &[0; 1600], &on).unwrap();
        assert!(!b.can_prepare(&Options::default(), 0));
        assert!(b.can_prepare(&on, 0));
        let pcm = b.current(&on).pcm;
        assert!(!b.can_prepare(&on, b.sound_until));
        b.append(2, &[0; 2400], &on).unwrap();
        let w = b.take(&on).unwrap();
        let preview = |data| Preview {
            sound_until: 7000,
            pcm: data,
            event: json!({"type":"result","text":"ok","completion_ms":54.}),
        };
        let confirmed = preview(pcm.clone()).confirm(&w).unwrap();
        assert_eq!(confirmed["prepared"], true);
        assert_eq!(confirmed["prepare_ms"], 54.);
        assert_eq!(confirmed["end_ms"], 687);
        let mut changed = pcm.clone();
        changed[0] += 1;
        assert!(preview(changed).confirm(&w).is_none());
        b.append(3, &wave(1800), &on).unwrap();
        b.finishing = true;
        assert!(preview(pcm).confirm(&b.take(&on).unwrap()).is_none());
    }
    #[test]
    fn long_pauses_keep_exact_window_and_bound_memory() {
        let opts = Options {
            anticipate: true,
            window_ms: 1000,
            ..Options::default()
        };
        let mut b = Buffer::default();
        for seq in 0..10 {
            b.append(seq, &wave(RATE), &opts).unwrap();
            b.take(&opts).unwrap();
        }
        b.append(10, &wave(5200), &opts).unwrap();
        b.append(11, &[0; 1600], &opts).unwrap();
        let v = b.current(&opts);
        assert_eq!(v.pcm.len(), RATE);
        b.append(12, &[0; 3200], &opts).unwrap();
        assert_eq!(b.take(&opts).unwrap().pcm, v.pcm);
        assert!(b.pcm.len() <= opts.window() + RATE + RATE / 4);
    }
    #[test]
    fn reference_is_ephemeral_and_modes_are_exclusive() {
        let cfg: Options =
            serde_json::from_value(json!({"speaker":"reference","reference_pcm16":"PRIVATE"}))
                .unwrap();
        assert!(cfg.validate().is_ok());
        assert!(!serde_json::to_string(&cfg).unwrap().contains("PRIVATE"));
        for value in [
            json!({"speaker":"reference"}),
            json!({"speaker":"first","denoise":"light"}),
            json!({"reference_pcm16":"PRIVATE"}),
        ] {
            assert!(
                serde_json::from_value::<Options>(value)
                    .unwrap()
                    .validate()
                    .is_err()
            );
        }
    }
}
