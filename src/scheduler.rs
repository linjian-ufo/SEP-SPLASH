//! Single-GPU implementation of Splash's admission, priority aging and idle release.
//! One CUDA owner is intentional: these 512K profiles cannot share a 48 GiB card.
use crate::{
    config::{Model, Serve},
    cuda::{Engine, Flag, LibraryApi},
};
use anyhow::{Context, Result, ensure};
use axum::body::Bytes;
use serde_json::{Value, json};
use std::{
    sync::{Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, watch};

pub type Frame = (u16, Bytes);
pub const MAX_QUEUE: usize = 6;
pub struct Job {
    pub mode: &'static str,
    pub bytes: Vec<u8>,
    pub video: crate::video::Prepared,
    pub tx: mpsc::Sender<Frame>,
    pub flag: Arc<Flag>,
    pub index: usize,
    pub priority: u8,
    pub since: Instant,
    pub starved: Duration,
}
impl Job {
    fn send(&self, code: u16, v: Value) {
        let _ = self.tx.blocking_send((code, Bytes::from(v.to_string())));
    }
}
pub struct State {
    pub index: usize,
    pub phase: &'static str,
    pub stats: Value,
    pub problem: Option<String>,
    pub busy: bool,
    pub queue: Vec<Job>,
    pub stopping: bool,
    pub last_used: Instant,
    pub completed: u64,
    pub tokens: u64,
    pub reused: u64,
    pub failed: u64,
    pub loads: u64,
    pub promotions: u64,
    pub active: Option<Arc<Flag>>,
}
pub struct Fleet {
    pub settings: Serve,
    pub models: Vec<Model>,
    pub lib: Arc<LibraryApi>,
    pub state: Mutex<State>,
    signal: Condvar,
    pub stop: watch::Sender<bool>,
}
// Like runtime/engine/Scheduler.cpp::promoteStarved, charge only time behind
// higher-priority work. A CUDA command here spans one request.
const STARVATION: Duration = Duration::from_secs(10);
fn promote(priority: &mut u8, starved: &mut Duration, serving: u8, duration: Duration) -> u64 {
    if *priority <= serving {
        return 0;
    }
    *starved = starved.saturating_add(duration);
    let before = *priority;
    while *starved >= STARVATION && *priority > serving {
        *starved -= STARVATION;
        *priority -= 1;
    }
    if *priority == serving {
        *starved = Duration::ZERO;
    }
    u64::from(before - *priority)
}
impl Fleet {
    pub fn start(
        settings: Serve,
        models: Vec<Model>,
        index: usize,
    ) -> Result<(Arc<Self>, thread::JoinHandle<()>)> {
        let lib = LibraryApi::load()?;
        let (stop, _) = watch::channel(false);
        let fleet = Arc::new(Self {
            settings,
            models,
            lib,
            signal: Condvar::new(),
            stop,
            state: Mutex::new(State {
                index,
                phase: "loading",
                stats: Value::Null,
                problem: None,
                busy: true,
                queue: vec![],
                stopping: false,
                last_used: Instant::now(),
                completed: 0,
                tokens: 0,
                reused: 0,
                failed: 0,
                loads: 0,
                promotions: 0,
                active: None,
            }),
        });
        let owner = fleet.clone();
        let worker = thread::Builder::new()
            .name("splash-cuda".into())
            .stack_size(8 << 20)
            .spawn(move || owner.work(index))?;
        Ok((fleet, worker))
    }
    pub fn status(&self) -> Value {
        let s = self.state.lock().unwrap();
        let mut v = if s.stats.is_object() {
            s.stats.clone()
        } else {
            json!({})
        };
        let m = &self.models[s.index];
        v["model"] = json!(m.id);
        v["state"] = json!(s.phase);
        v["key"] = json!(m.key);
        v["context_limit"] = json!(self.settings.max_context);
        v["error"] = json!(s.problem);
        v["queue"] = json!({"running":s.busy,"waiting":s.queue.len(),"max_queue":MAX_QUEUE,
            "promotions":s.promotions,"promotion_seconds":STARVATION.as_secs()});
        v["totals"] = json!({"requests":s.completed,"generated":s.tokens,"cached":s.reused,"failed":s.failed,"loads":s.loads});
        v["idle_release_s"] = json!(self.settings.idle_release.as_secs());
        drop(s);
        if let Some(mem) = crate::gpu::memory() {
            v["gpu"]["vram_used_bytes"] = json!(mem.used);
            v["gpu"]["vram_total_bytes"] = json!(mem.total);
            v["gpu"]["vram_reserved_bytes"] = json!(mem.reserved);
            v["gpu"]["vram_free_bytes"] = json!(mem.free);
            v["gpu"]["memory_source"] = json!("NVML");
        }
        v
    }
    pub fn admit(&self, mut job: Job) -> Result<(), (u16, &'static str)> {
        let mut s = self.state.lock().unwrap();
        if s.stopping {
            return Err((503, "The server is shutting down"));
        }
        s.queue.retain(|j| !j.tx.is_closed());
        if s.phase == "switching" {
            return Err((409, "Switching models"));
        }
        if s.queue.len() >= MAX_QUEUE {
            return Err((429, "The request queue is full"));
        }
        if matches!(job.mode, "release" | "load") && (s.busy || !s.queue.is_empty()) {
            return Err((409, "Requests are running or queued"));
        }
        if s.queue.iter().any(|j| matches!(j.mode, "load" | "release")) {
            return Err((409, "Switching models"));
        }
        if job.mode != "load" {
            if job.index != usize::MAX && job.index != s.index {
                return Err((404, "model_not_found"));
            }
            job.index = s.index;
        }
        s.queue.push(job);
        self.signal.notify_one();
        Ok(())
    }
    pub fn shutdown(&self, force: bool) -> bool {
        let mut s = self.state.lock().unwrap();
        if !force && (s.busy || !s.queue.is_empty()) {
            return false;
        }
        s.stopping = true;
        if let Some(flag) = &s.active {
            flag.abort();
        }
        s.queue.clear();
        self.stop.send_replace(true);
        self.signal.notify_all();
        true
    }
    fn open(&self, i: usize) -> Result<(Engine, Value)> {
        let m = &self.models[i];
        m.verify()?;
        let free_mib = crate::gpu::memory().map(|m| m.free >> 20);
        if let (Some(free), Some(required)) = (free_mib, m.min_free_mib(&self.settings)) {
            ensure!(
                free >= required,
                "Only {} MiB of GPU memory is available. This configuration needs about {} MiB. Free some GPU memory and retry.",
                free,
                required
            );
        }
        let start = Instant::now();
        eprintln!(
            "Loading [{}] {} · {} tokens",
            m.key, m.label, self.settings.max_context
        );
        let cfg = m.native_config(&self.settings, free_mib);
        let (engine, mut stats) = self.lib.open(cfg)?;
        ensure!(
            stats["kv"]["max_tokens"] == self.settings.max_context,
            "The runtime context size differs from the requested size"
        );
        stats["load_seconds"] = json!(start.elapsed().as_secs_f64());
        eprintln!(
            "Ready · {} · {:.1}s · CUDA {} · PLE mapped={}",
            m.id,
            start.elapsed().as_secs_f64(),
            stats["splash"]["cuda"],
            stats["splash"]["ple_mapped"]
        );
        Ok((engine, stats))
    }
    fn switch(&self, i: usize, slot: &mut Option<Engine>) -> Result<()> {
        if let Err(e) = self.models[i].verify() {
            let mut s = self.state.lock().unwrap();
            if slot.is_some() {
                s.phase = "ready";
            } else {
                s.phase = "failed";
                s.problem = Some(format!("{e:#}"));
            }
            return Err(e);
        }
        {
            let mut s = self.state.lock().unwrap();
            s.index = i;
            s.phase = "loading";
            s.stats = Value::Null;
            s.problem = None;
        }
        drop(slot.take());
        match self.open(i) {
            Ok((engine, stats)) => {
                *slot = Some(engine);
                let mut s = self.state.lock().unwrap();
                s.stats = stats;
                s.phase = "ready";
                s.loads += 1;
                Ok(())
            }
            Err(e) => {
                let mut s = self.state.lock().unwrap();
                s.phase = "failed";
                s.problem = Some(format!("{e:#}"));
                Err(e)
            }
        }
    }
    fn release(&self, slot: &mut Option<Engine>) {
        {
            self.state.lock().unwrap().phase = "releasing";
        }
        drop(slot.take());
        let mut s = self.state.lock().unwrap();
        s.phase = "released";
        s.stats = Value::Null;
        s.problem = None;
        eprintln!("Model unloaded. The next request will reload it.");
    }
    fn next(&self, slot: &mut Option<Engine>) -> Option<Job> {
        let mut s = self.state.lock().unwrap();
        loop {
            if s.stopping {
                return None;
            }
            s.queue.retain(|j| !j.tx.is_closed());
            if let Some((idx, _)) = s
                .queue
                .iter()
                .enumerate()
                .min_by_key(|(_, j)| (j.priority, j.since))
            {
                let job = s.queue.remove(idx);
                s.busy = true;
                s.active = Some(job.flag.clone());
                if job.mode == "load" {
                    s.phase = "switching";
                }
                return Some(job);
            }
            let idle = self.settings.idle_release;
            if !idle.is_zero() && slot.is_some() {
                let left = idle.saturating_sub(s.last_used.elapsed());
                if left.is_zero() {
                    s.busy = true;
                    drop(s);
                    self.release(slot);
                    s = self.state.lock().unwrap();
                    s.busy = false;
                } else {
                    s = self.signal.wait_timeout(s, left).unwrap().0;
                }
            } else {
                s = self.signal.wait(s).unwrap();
            }
        }
    }
    fn work(&self, i: usize) {
        let mut slot = None;
        if let Err(e) = self.switch(i, &mut slot) {
            eprintln!("Initial load failed. {e:#}");
            let mut s = self.state.lock().unwrap();
            s.phase = "failed";
            s.problem = Some(format!("{e:#}"));
        }
        {
            let mut s = self.state.lock().unwrap();
            s.busy = false;
            s.last_used = Instant::now();
        }
        while let Some(job) = self.next(&mut slot) {
            let started = Instant::now();
            let res = self.execute(&job, &mut slot);
            if let Err(e) = &res {
                job.send(
                    503,
                    json!({"error":{"message":format!("{e:#}"),"code":"engine_unavailable"}}),
                );
            }
            let mut s = self.state.lock().unwrap();
            s.active = None;
            s.busy = false;
            s.last_used = Instant::now();
            if matches!(job.mode, "chat" | "text" | "messages" | "responses") {
                let now = s.last_used;
                let mut count = 0;
                for other in &mut s.queue {
                    count += promote(
                        &mut other.priority,
                        &mut other.starved,
                        job.priority,
                        now.saturating_duration_since(started.max(other.since)),
                    );
                }
                s.promotions += count;
            }
            if res.is_err() {
                s.failed += 1;
            }
            if s.phase == "loading" && res.is_err() {
                s.phase = "failed";
                s.problem = res.err().map(|e| e.to_string());
            }
        }
        drop(slot);
    }
    fn execute(&self, job: &Job, slot: &mut Option<Engine>) -> Result<()> {
        if job.mode == "release" {
            self.release(slot);
            job.send(200, json!({"released":true,"weights":"unloaded"}));
            return Ok(());
        }
        if job.mode == "load" || slot.is_none() {
            self.switch(job.index, slot)?;
        }
        if job.mode == "load" {
            job.send(200, self.models[job.index].card(self.settings.max_context));
            return Ok(());
        }
        if job.tx.is_closed() {
            return Ok(());
        }
        let engine = slot.as_mut().context("No model loaded")?;
        let mut failed = false;
        engine.call(job.mode, &job.bytes, &job.flag, &job.video, |code, buf| {
            failed |= code >= 400;
            job.tx
                .blocking_send((code as u16, Bytes::copy_from_slice(buf)))
                .is_ok()
        });
        if failed {
            self.state.lock().unwrap().failed += 1;
        } else if matches!(job.mode, "chat" | "text" | "responses" | "messages") {
            let mut v = engine.stats()?;
            let mut s = self.state.lock().unwrap();
            v["load_seconds"] = s.stats["load_seconds"].clone();
            if let Some(audio) = &job.video.audio {
                v["last_request"]["audio"] = audio.report();
            }
            if let Some(report) = &job.video.report {
                v["last_request"]["video"] = report.clone();
            }
            s.completed += 1;
            s.tokens += v["last_request"]["generated_tokens"].as_u64().unwrap_or(0);
            s.reused += v["last_request"]["reused_tokens"].as_u64().unwrap_or(0);
            s.stats = v;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn starvation_protection() {
        let (mut tier, mut debt) = (2, Duration::ZERO);
        assert_eq!(promote(&mut tier, &mut debt, 2, Duration::from_secs(60)), 0);
        assert_eq!(promote(&mut tier, &mut debt, 0, Duration::from_secs(9)), 0);
        assert_eq!(promote(&mut tier, &mut debt, 1, Duration::from_secs(4)), 1);
        assert_eq!(tier, 1);
        assert_eq!(promote(&mut tier, &mut debt, 1, Duration::from_secs(20)), 0);
        assert_eq!(promote(&mut tier, &mut debt, 0, STARVATION), 1);
        assert_eq!(tier, 0);
        assert_eq!(promote(&mut tier, &mut debt, 0, Duration::MAX), 0);
        tier = 2;
        assert_eq!(promote(&mut tier, &mut debt, 0, Duration::from_secs(21)), 2);
    }
}
