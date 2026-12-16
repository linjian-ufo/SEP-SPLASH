//! HTTP input is fetched by the engine, never by a media subprocess.
//! All child playlists and redirects pass the same origin + DNS checks.
use super::super::source::public;
use axum::body::Bytes;
use reqwest::{
    Client, Response,
    dns::{Addrs, Name, Resolve, Resolving},
    header, redirect,
};
use std::{net::IpAddr, sync::Arc, time::Duration};
use tokio::sync::mpsc::Sender;
use url::Url;

type Result<T> = std::result::Result<T, FeedError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FeedError {
    InvalidUrl,
    Network,
    Playlist,
    Closed,
    Discontinuity,
    WebPage,
    Disconnected,
}
use FeedError::{Closed, Disconnected, Discontinuity, InvalidUrl, Network, Playlist, WebPage};

impl FeedError {
    pub(super) fn permanent(self) -> bool {
        matches!(self, InvalidUrl | Playlist | WebPage)
    }
    pub(super) fn message(self) -> &'static str {
        match self {
            InvalidUrl => "Enter a public HTTP(S) media URL or share a tab",
            Network => {
                "Cannot read the stream. Check your connection and whether the URL has expired."
            }
            Playlist => "Unsupported playlist. Share a tab or use HTTP push.",
            Closed => "Stream connection closed",
            Discontinuity => "Stream discontinuity. Resynchronizing…",
            WebPage => "This is a web page. Open the player and share its tab.",
            Disconnected => "The media stream disconnected",
        }
    }
}
const LIMIT: usize = 1 << 20;

#[derive(Debug)]
struct PublicDns;
impl Resolve for PublicDns {
    fn resolve(&self, name: Name) -> Resolving {
        Box::pin(async move {
            let addrs = tokio::net::lookup_host((name.as_str(), 0))
                .await?
                .collect::<Vec<_>>();
            if addrs.is_empty() || !addrs.iter().all(|a| public(a.ip())) {
                return Err(std::io::Error::other("non-public endpoint").into());
            }
            Ok(Box::new(addrs.into_iter()) as Addrs)
        })
    }
}
// Optional exact numeric origin, set only by the operator. An Internet
// playlist can never redirect to this origin or to any other private address.
fn local_origin(u: &Url) -> bool {
    u.host_str().is_some_and(|h| {
        h.parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback() || matches!(ip,IpAddr::V4(i) if i.is_private()))
    }) && std::env::var("SPLASH_LIVE_ORIGIN")
        .ok()
        .is_some_and(|v| u.origin().ascii_serialization() == v)
}
fn verify(u: &Url, local: bool) -> Result<()> {
    if !matches!(u.scheme(), "http" | "https")
        || u.host_str().is_none()
        || u.as_str().len() > 8192
        || !u.username().is_empty()
        || u.password().is_some()
        || u.fragment().is_some()
    {
        return Err(InvalidUrl);
    }
    if local && local_origin(u) {
        return Ok(());
    }
    if u.port().is_some() {
        return Err(InvalidUrl);
    }
    match u.host() {
        Some(url::Host::Ipv4(a)) if public(a.into()) => Ok(()),
        Some(url::Host::Ipv6(a)) if public(a.into()) => Ok(()),
        Some(url::Host::Domain(name))
            if name.contains('.')
                && !name.trim_end_matches('.').ends_with(".local")
                && !name.trim_end_matches('.').ends_with(".localhost") =>
        {
            Ok(())
        }
        _ => Err(InvalidUrl),
    }
}
pub(super) fn parse(text: &str) -> Result<Url> {
    if text.len() > 8192 || text.chars().any(|c| c.is_control() || c == '\\') {
        return Err(InvalidUrl);
    }
    let u = Url::parse(text.trim()).map_err(|_| InvalidUrl)?;
    verify(&u, true)?;
    Ok(u)
}
fn link(base: &Url, text: &str) -> Result<Url> {
    let u = base.join(text.trim()).map_err(|_| InvalidUrl)?;
    if base.scheme() == "https" && u.scheme() != "https" {
        return Err(InvalidUrl);
    }
    verify(&u, local_origin(base) && base.origin() == u.origin())?;
    Ok(u)
}
async fn get(client: &Client, mut url: Url) -> Result<(Url, Response)> {
    for _ in 0..=3 {
        let r = client.get(url.clone()).send().await.map_err(|_| Network)?;
        if r.status().as_u16() == 200 {
            return Ok((url, r));
        }
        if !r.status().is_redirection() {
            return Err(Network);
        }
        url = link(
            &url,
            r.headers()
                .get(header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or(Network)?,
        )?;
    }
    Err(Network)
}
async fn send(tx: &Sender<Bytes>, mut bytes: Bytes) -> Result<()> {
    while !bytes.is_empty() {
        let size = bytes.len().min(64 << 10);
        tx.send(bytes.split_to(size)).await.map_err(|_| Closed)?;
    }
    Ok(())
}
async fn forward(tx: &Sender<Bytes>, mut resp: Response, bounded: bool) -> Result<()> {
    let mut n = 0u64;
    while let Some(data) = resp.chunk().await.map_err(|_| Network)? {
        n = n.saturating_add(data.len() as u64);
        if bounded && n > 32 << 20 {
            return Err(Playlist);
        }
        send(tx, data).await?;
    }
    if n == 0 {
        return Err(Network);
    }
    Ok(())
}
async fn playlist(mut r: Response, mut buf: Vec<u8>) -> Result<String> {
    while let Some(d) = r.chunk().await.map_err(|_| Network)? {
        if buf.len() + d.len() > LIMIT {
            return Err(Playlist);
        }
        buf.extend_from_slice(&d)
    }
    let s = String::from_utf8(buf).map_err(|_| Playlist)?;
    if !s
        .trim_start_matches('\u{feff}')
        .trim_start()
        .starts_with("#EXTM3U")
    {
        return Err(Playlist);
    }
    Ok(s)
}
struct List {
    next: Option<Url>,
    init: Option<Url>,
    parts: Vec<(u64, Url, bool)>,
    finished: bool,
    period: f64,
}
// RFC 8216 sections 4 and 6.2. Only bounded, unencrypted, multiplexed media
// playlists are accepted. No URL, token or playlist is placed in events.
fn scan(url: &Url, text: &str) -> Result<List> {
    let mut list = List {
        next: None,
        init: None,
        parts: Vec::new(),
        finished: false,
        period: 2.,
    };
    let mut id = 0u64;
    let mut cut = false;
    let mut variant = None;
    let mut variants = Vec::new();
    let mut has_duration = false;
    for raw in text.lines() {
        let l = raw.trim().trim_start_matches('\u{feff}');
        if let Some(v) = l.strip_prefix("#EXT-X-STREAM-INF:") {
            let rate = v
                .split(',')
                .find_map(|x| x.trim().strip_prefix("BANDWIDTH=")?.parse::<u64>().ok())
                .unwrap_or(0);
            variant = Some(rate);
        } else if let Some(v) = l.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            id = v.parse().map_err(|_| Playlist)?;
        } else if let Some(v) = l.strip_prefix("#EXT-X-TARGETDURATION:") {
            list.period = v
                .parse::<f64>()
                .ok()
                .filter(|v| (0.2..=30.).contains(v))
                .ok_or(Playlist)?;
        } else if l.starts_with("#EXTINF:") {
            has_duration = true
        } else if l.starts_with("#EXT-X-KEY:") && l != "#EXT-X-KEY:METHOD=NONE"
            || l.starts_with("#EXT-X-BYTERANGE:")
            || l.starts_with("#EXT-X-SESSION-KEY:")
            || l.starts_with("#EXT-X-I-FRAMES-ONLY")
        {
            return Err(Playlist);
        } else if let Some(m) = l.strip_prefix("#EXT-X-MAP:") {
            if m.contains("BYTERANGE") || list.init.is_some() {
                return Err(Playlist);
            }
            let uri = m
                .split_once("URI=\"")
                .and_then(|(_, t)| t.split_once('"'))
                .ok_or(Playlist)?
                .0;
            list.init = Some(link(url, uri)?)
        } else if l == "#EXT-X-DISCONTINUITY" || l == "#EXT-X-GAP" {
            cut = true
        } else if l == "#EXT-X-ENDLIST" {
            list.finished = true
        } else if !l.is_empty() && !l.starts_with('#') {
            if let Some(rate) = variant.take() {
                if variants.len() >= 64 {
                    return Err(Playlist);
                }
                variants.push((rate, link(url, l)?));
            } else {
                if !has_duration || list.parts.len() >= 4096 {
                    return Err(Playlist);
                }
                list.parts.push((id, link(url, l)?, cut));
                cut = false;
                has_duration = false;
                id = id.checked_add(1).ok_or(Playlist)?;
            }
        }
    }
    if variants.is_empty() && list.parts.is_empty() {
        return Err(Playlist);
    }
    variants.sort_by_key(|v| v.0);
    list.next = variants
        .iter()
        .rev()
        .find(|v| v.0 <= 4_000_000)
        .or_else(|| variants.first())
        .map(|v| v.1.clone());
    Ok(list)
}
async fn hls(client: &Client, mut url: Url, mut text: String, tx: &Sender<Bytes>) -> Result<()> {
    let mut expected = None;
    let mut init = None;
    let mut depth = 0;
    loop {
        let start = tokio::time::Instant::now();
        let list = scan(&url, &text)?;
        if let Some(next) = list.next {
            if depth >= 2 || expected.is_some() {
                return Err(Playlist);
            }
            depth += 1;
            let (x, r) = get(client, next).await?;
            text = playlist(r, Vec::new()).await?;
            url = x;
            continue;
        }
        let first = expected.is_none();
        if first {
            init = list.init.clone();
            if let Some(u) = init.as_ref() {
                forward(tx, get(client, u.clone()).await?.1, true).await?
            }
        } else if init != list.init {
            return Err(Discontinuity);
        }
        // Start close to the live edge. FFmpeg paces bursts at input speed.
        let skip = if first && !list.finished {
            list.parts.len().saturating_sub(1)
        } else {
            0
        };
        let mut changed = false;
        for (id, part, cut) in list.parts.into_iter().skip(skip) {
            if let Some(n) = expected {
                if id < n {
                    continue;
                }
                if id != n || cut {
                    return Err(Discontinuity);
                }
            }
            forward(tx, get(client, part).await?.1, true).await?;
            expected = Some(id + 1);
            changed = true;
        }
        if list.finished {
            return Ok(());
        }
        let delay = (list.period * if changed { 1. } else { 0.5 }).clamp(0.35, 6.);
        tokio::time::sleep_until(start + Duration::from_secs_f64(delay)).await;
        let (x, r) = get(client, url).await?;
        text = playlist(r, Vec::new()).await?;
        url = x;
    }
}
pub(super) async fn pull(url: Url, tx: Sender<Bytes>) -> Result<()> {
    let client = Client::builder()
        .dns_resolver(Arc::new(PublicDns))
        .no_proxy()
        .redirect(redirect::Policy::none())
        .connect_timeout(Duration::from_secs(7))
        .read_timeout(Duration::from_secs(12))
        .user_agent("Splash-Live/1.0")
        .build()
        .map_err(|_| Network)?;
    let (url, mut resp) = get(&client, url).await?;
    let mime = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if mime.starts_with("text/html") || mime.contains("application/json") {
        return Err(WebPage);
    }
    let mut head = Vec::new();
    while head.len() < 12 {
        let part = resp.chunk().await.map_err(|_| Network)?.ok_or(Network)?;
        if head.len() + part.len() > LIMIT {
            return Err(Playlist);
        }
        head.extend_from_slice(&part);
    }
    if url.path().to_ascii_lowercase().ends_with(".m3u8")
        || mime.contains("mpegurl")
        || head.starts_with(b"#EXTM3U")
        || head.starts_with(b"\xef\xbb\xbf#EXTM3U")
    {
        let text = playlist(resp, head).await?;
        return hls(&client, url, text, &tx).await;
    }
    if head.starts_with(b"<") {
        return Err(WebPage);
    }
    send(&tx, head.into()).await?;
    forward(&tx, resp, false).await?;
    Err(Disconnected)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retry_policy_is_independent_of_the_message() {
        for error in [InvalidUrl, Playlist, WebPage] {
            assert!(error.permanent());
        }
        for error in [Network, Discontinuity, Disconnected, Closed] {
            assert!(!error.permanent());
        }
    }

    #[test]
    fn scoped_urls() {
        for bad in [
            "file:///x",
            "http://127.1:80",
            "http://[::1]",
            "http://0x7f000001",
            "http://localhost/",
            "http://192.168.1.2",
            "https://x:p@t.test",
            "http://169.254.169.254",
            "http://10.1.2.3:1337",
            "http://a.com:42",
            "data:foo",
            "http://[::ffff:127.0.0.1]",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let root = parse("https://live.example.com/m/index.m3u8?token=opaque").unwrap();
        for bad in [
            "file:///x",
            "http://a.example.com",
            "//127.0.0.1/",
            "//169.254.169.254/",
        ] {
            assert!(link(&root, bad).is_err())
        }
        let list=scan(&root,"#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:28\n#EXTINF:2,\na.ts\n#EXT-X-DISCONTINUITY\n#EXTINF:2,\nb.ts\n").unwrap();
        assert_eq!(list.parts[0].1.as_str(), "https://live.example.com/m/a.ts");
        assert_eq!(list.parts[1].0, 29);
        assert!(list.parts[1].2);
        for bad in [
            "#EXT-X-KEY:METHOD=AES-128,URI=\"key\"\n#EXTINF:2,\na.ts",
            "#EXTINF:2,\nfile:///private.ts",
            "#EXTINF:2,\nhttp://localhost/test",
        ] {
            assert!(scan(&root, bad).is_err())
        }
    }
}
