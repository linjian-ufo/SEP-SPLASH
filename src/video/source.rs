//! Short-lived, unguessable handles to server-owned files. No client paths
//! are ever opened. Decoded data is bounded separately from compressed uploads.
use super::{Clip, Info, MAX_BYTES, tools};
use anyhow::{Context, Result, anyhow, ensure};
use axum::body::Body;
use base64::engine::general_purpose::STANDARD;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    io::{Read, Write},
    net::IpAddr,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tempfile::{NamedTempFile, TempPath};
use tokio::{io::AsyncWriteExt, sync::Semaphore};
use ureq::unversioned::{
    resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver},
    transport::{DefaultConnector, NextTimeout},
};
use uuid::Uuid;

const TTL: Duration = Duration::from_secs(1800);
const TOTAL: u64 = 4 * MAX_BYTES;
const HANDLES: usize = 8;
pub const PREFIX: &str = "splash-video:";

#[derive(Clone)]
pub struct Cancel(Arc<std::sync::atomic::AtomicBool>);
pub struct Guard(pub Cancel);
impl Guard {
    pub fn new() -> Self {
        Self(Cancel(Arc::default()))
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        self.0.0.store(true, std::sync::atomic::Ordering::Release)
    }
}
impl Cancel {
    pub fn check(&self) -> Result<()> {
        ensure!(
            !self.0.load(std::sync::atomic::Ordering::Acquire),
            "Video analysis cancelled"
        );
        Ok(())
    }
}

// The connector receives the actual checked socket addresses, never a second
// resolution of a previously checked host. Do not use redirects or OS proxies.
pub(super) fn public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => {
            let [a, b, c, _] = ip.octets();
            !(ip.is_private()
                || ip.is_loopback()
                || ip.is_link_local()
                || ip.is_documentation()
                || a == 0
                || a >= 224
                || a == 100 && (64..=127).contains(&b)
                || a == 198 && (b == 18 || b == 19)
                || a == 192 && ((b == 0 && c == 0) || (b == 88 && c == 99)))
        }
        IpAddr::V6(ip) => {
            let s = ip.segments();
            // Strictly global unicast. Exclude transition and documentation space.
            (0x2000..0x4000).contains(&s[0])
                && s[0] != 0x2002
                && !(s[0] == 0x2001 && (s[1] <= 0x1ff || s[1] == 0xdb8))
                && !(s[0] == 0x3fff && s[1] < 0x1000)
        }
    }
}
fn valid_uri(uri: &ureq::http::Uri) -> bool {
    uri.scheme_str() == Some("https")
        && uri.host().is_some_and(|s| !s.is_empty())
        && uri.authority().is_some_and(|a| {
            !a.as_str().contains('@') && (a.as_str() == a.host() || a.port_u16() == Some(443))
        })
}
#[derive(Debug)]
struct PublicResolver;
impl Resolver for PublicResolver {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: NextTimeout,
    ) -> std::result::Result<ResolvedSocketAddrs, ureq::Error> {
        if !valid_uri(uri) {
            return Err(ureq::Error::HostNotFound);
        }
        let addrs = DefaultResolver::default().resolve(uri, config, timeout)?;
        if addrs.is_empty() || addrs.iter().any(|a| a.port() != 443 || !public(a.ip())) {
            return Err(ureq::Error::HostNotFound);
        }
        Ok(addrs)
    }
}
fn remote(uri: &str, file: &mut NamedTempFile, stop: &Cancel) -> Result<()> {
    ensure!(
        uri.len() <= 8192 && uri.parse::<ureq::http::Uri>().is_ok_and(|u| valid_uri(&u)),
        "Use a direct public HTTPS URL, a base64 video data URI or an uploaded video ID"
    );
    let config = ureq::Agent::config_builder()
        .https_only(true)
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(300)))
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_resolve(Some(Duration::from_secs(8)))
        .timeout_recv_response(Some(Duration::from_secs(25)))
        .timeout_recv_body(Some(Duration::from_secs(90)))
        .build();
    let agent = ureq::Agent::with_parts(config, DefaultConnector::default(), PublicResolver);
    let mut resp = agent.get(uri).call().map_err(|_| {
        anyhow!("Video download failed. Check the direct HTTPS link or upload a local file.")
    })?;
    ensure!(
        resp.status() == 200,
        "Provide a direct public HTTPS video URL without redirects"
    );
    ensure!(
        resp.headers()
            .get("content-length")
            .and_then(|s| s.to_str().ok()?.parse::<u64>().ok())
            .is_none_or(|n| n <= MAX_BYTES),
        "Video exceeds 1 GiB"
    );
    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; 128 * 1024];
    let mut used = 0u64;
    loop {
        stop.check()?;
        let n = reader
            .read(&mut buf)
            .map_err(|_| anyhow!("Video download interrupted"))?;
        if n == 0 {
            break;
        }
        used += n as u64;
        ensure!(used <= MAX_BYTES, "Video exceeds 1 GiB");
        file.write_all(&buf[..n])?;
    }
    Ok(())
}

// Small, weighted LRU. Ten slots cover the active eight-window context,
// the next window, and one in flight without weakening the byte limit.
pub(super) struct Recent<K, V> {
    entries: VecDeque<(K, V, usize)>,
    limit: usize,
    used: usize,
}
impl<K: PartialEq, V: Clone> Recent<K, V> {
    fn new(limit: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            limit,
            used: 0,
        }
    }
    fn take(&mut self, key: &K) -> Option<(K, V, usize)> {
        let pos = self.entries.iter().position(|(k, _, _)| k == key)?;
        let entry = self.entries.remove(pos)?;
        self.used -= entry.2;
        Some(entry)
    }
    pub fn get(&mut self, key: &K) -> Option<V> {
        let e = self.take(key)?;
        let value = e.1.clone();
        self.used += e.2;
        self.entries.push_back(e);
        Some(value)
    }
    pub fn put(&mut self, key: K, value: V, size: usize) {
        if size > self.limit {
            return;
        }
        self.take(&key);
        while self.used > self.limit - size || self.entries.len() >= super::MAX_WINDOWS + 2 {
            self.used -= self.entries.pop_front().unwrap().2;
        }
        self.used += size;
        self.entries.push_back((key, value, size));
    }
}

#[test]
fn bounded_recent() {
    let mut cache = Recent::new(6);
    cache.put(1, 11, 2);
    cache.put(2, 22, 3);
    assert_eq!(cache.get(&1), Some(11));
    cache.put(3, 33, 4);
    assert_eq!(cache.get(&2), None);
    cache.put(3, 30, 3);
    cache.put(4, 44, 7);
    assert_eq!(cache.used, 5);
    assert_eq!(cache.get(&3), Some(30));
    for i in 5..50 {
        cache.put(i, i, 0);
    }
    assert_eq!(cache.entries.len(), super::MAX_WINDOWS + 2);
    assert_eq!(cache.used, 0);
}

#[derive(Clone, PartialEq)]
struct SpeechKey {
    language: String,
    fast: bool,
    start: f64,
    seconds: f64,
}

pub struct Source {
    pub path: TempPath,
    pub info: Info,
    pub bytes: u64,
    // These bounded caches belong to this handle only. Preparing a future
    // window never publishes it through GET /transcript.
    pub(super) decoded: Mutex<Recent<String, Arc<Clip>>>,
    speech: Mutex<Recent<SpeechKey, String>>,
    announced: Mutex<Option<(SpeechKey, String)>>,
}
impl Source {
    fn inspect(path: TempPath, stop: &Cancel) -> Result<Arc<Self>> {
        let bytes = std::fs::metadata(&path)?.len();
        ensure!(
            bytes > 0 && bytes <= MAX_BYTES,
            "Video must be nonempty and no larger than 1 GiB"
        );
        let info = tools::probe(&path, stop)?;
        Ok(Arc::new(Self {
            path,
            info,
            bytes,
            decoded: Mutex::new(Recent::new(96 << 20)),
            speech: Mutex::new(Recent::new(1 << 20)),
            announced: Mutex::default(),
        }))
    }
    pub(super) fn announce(&self, info: &Info, opts: &super::Options, text: &str) {
        let key = SpeechKey {
            language: opts.language.clone(),
            fast: opts.fast,
            start: info.offset,
            seconds: info.seconds,
        };
        *self.announced.lock().unwrap() = Some((key, text.to_owned()));
    }
    pub fn transcript(
        &self,
        info: &Info,
        lang: &str,
        fast: bool,
        stop: &Cancel,
    ) -> Result<(String, bool)> {
        let key = SpeechKey {
            language: lang.to_owned(),
            fast,
            start: info.offset,
            seconds: info.seconds,
        };
        if let Some(text) = self.speech.lock().unwrap().get(&key) {
            return Ok((text, true));
        }
        let text = tools::transcribe(&self.path, info, lang, fast, stop)?;
        stop.check()?;
        self.speech
            .lock()
            .unwrap()
            .put(key, text.clone(), text.len());
        Ok((text, false))
    }
}

#[derive(Default)]
struct Files(Mutex<HashMap<String, (Instant, Arc<Source>)>>);
pub struct Store {
    files: Files,
    pub analysis: Arc<Semaphore>,
    transfers: Arc<Semaphore>,
}
impl Store {
    pub fn start() -> Arc<Self> {
        let store = Arc::new(Self {
            files: Files::default(),
            analysis: Arc::new(Semaphore::new(2)),
            transfers: Arc::new(Semaphore::new(2)),
        });
        let weak = Arc::downgrade(&store);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(45)).await;
                let Some(store) = weak.upgrade() else { return };
                store
                    .files
                    .0
                    .lock()
                    .unwrap()
                    .retain(|_, (t, _)| t.elapsed() < TTL);
            }
        });
        store
    }
    pub fn active(&self) -> usize {
        2 - self.analysis.available_permits()
    }
    pub fn uploading(&self) -> usize {
        2 - self.transfers.available_permits()
    }
    fn get(&self, id: &str) -> Result<Arc<Source>> {
        let mut files = self.files.0.lock().unwrap();
        let (t, s) = files
            .get_mut(id)
            .filter(|(t, _)| t.elapsed() < TTL)
            .context("Video expired or was removed. Upload it again.")?;
        *t = Instant::now();
        Ok(s.clone())
    }
    // Only a caller already holding an uploaded, authenticated video handle
    // can inspect the latest ASR result. Never start ASR just to read it, and
    // do not copy speech into global metrics, response headers or logs.
    pub fn last_transcript(&self, id: &str) -> Option<Value> {
        let source = self.get(id).ok()?;
        let guard = source.announced.lock().ok()?;
        let (key, text) = guard.as_ref()?;
        Some(json!({
            "language":key.language,
            "realtime":key.fast,
            "start_seconds":key.start,
            "duration":key.seconds,
            "text":text,
        }))
    }
    pub fn remove(&self, id: &str) -> bool {
        self.files.0.lock().unwrap().remove(id).is_some()
    }
    pub fn resolve(&self, uri: &str, stop: &Cancel) -> Result<Arc<Source>> {
        stop.check()?;
        if let Some(id) = uri.strip_prefix(PREFIX) {
            return self.get(id);
        }
        let mut file = NamedTempFile::new()?;
        if let Some(data) = uri.strip_prefix("data:") {
            let (mime, data) = data
                .split_once(',')
                .context("Missing data in video data URI")?;
            ensure!(
                mime.starts_with("video/") && mime.ends_with(";base64"),
                "Expected a base64-encoded video/* data URI"
            );
            let mut stream = base64::read::DecoderReader::new(data.as_bytes(), &STANDARD);
            std::io::copy(&mut stream, &mut file).context("Invalid base64 video")?;
        } else {
            remote(uri, &mut file, stop)?
        }
        file.flush()?;
        Source::inspect(file.into_temp_path(), stop)
    }
    pub async fn upload(&self, body: Body) -> Result<Value> {
        let permit = self
            .transfers
            .clone()
            .try_acquire_owned()
            .context("Upload and preview slots are busy. Try again shortly.")?;
        let guard = Guard::new();
        let stop = guard.0.clone();
        let (file, path) = NamedTempFile::new()?.into_parts();
        let mut file = tokio::fs::File::from_std(file);
        let mut stream = body.into_data_stream();
        let mut total = 0u64;
        while let Some(block) = tokio::time::timeout(Duration::from_secs(60), stream.next())
            .await
            .context("Video upload timed out")?
        {
            let block = block.context("Upload interrupted")?;
            total += block.len() as u64;
            ensure!(total <= MAX_BYTES, "Video exceeds 1 GiB");
            file.write_all(&block).await?;
        }
        file.flush().await?;
        drop(file);
        let source = tokio::task::spawn_blocking(move || {
            let _hold = permit;
            Source::inspect(path, &stop)
        })
        .await??;
        let mut files = self.files.0.lock().unwrap();
        files.retain(|_, (t, _)| t.elapsed() < TTL);
        ensure!(
            files.len() < HANDLES
                && total + files.values().map(|(_, s)| s.bytes).sum::<u64>() <= TOTAL,
            "Temporary video storage is full. Remove older videos or clear old chats."
        );
        let id = Uuid::new_v4().simple().to_string();
        let v = json!({"id":id,"url":format!("{PREFIX}{id}"),"bytes":total,"info":source.info,"expires_in":TTL.as_secs()});
        files.insert(id, (Instant::now(), source));
        Ok(v)
    }
    pub async fn preview(&self, id: &str) -> Result<Vec<u8>> {
        let permit = self
            .transfers
            .clone()
            .try_acquire_owned()
            .context("Upload and preview slots are busy. Try again shortly.")?;
        let source = self.get(id)?;
        let guard = Guard::new();
        let stop = guard.0.clone();
        tokio::task::spawn_blocking(move || {
            let _hold = permit;
            tools::preview(&source.path, &stop)
        })
        .await?
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_private_video_download() {
        for addr in [
            "0.0.0.0",
            "127.1.2.3",
            "10.0.0.2",
            "100.65.0.7",
            "192.168.2.3",
            "172.31.0.5",
            "169.254.169.254",
            "224.0.0.1",
            "198.18.0.1",
            "::1",
            "::ffff:127.0.0.1",
            "fd00::1",
            "fe80::1",
            "64:ff9b::1234",
            "2001:db8::1",
            "2002:7f00:1::",
        ] {
            assert!(!public(addr.parse().unwrap()), "{addr}");
        }
        assert!(public("8.8.8.8".parse().unwrap()));
        assert!(public("2606:4700:4700::1111".parse().unwrap()));
        for u in [
            "http://site.test/a",
            "https://user@site.test/a",
            "https://site.test:8443/a",
            "file:///tmp/example",
        ] {
            assert!(!u.parse().is_ok_and(|u| valid_uri(&u)));
        }
    }
}
