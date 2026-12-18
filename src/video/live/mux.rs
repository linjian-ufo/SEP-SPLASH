//! A single low-delay encoder supplies both the player and the model. The
//! server parses only its own encoder's fMP4 output, never a client's MP4 boxes.
use super::super::tools;
use super::{Session, Window};
use anyhow::{Context, Result, bail, ensure};
use axum::body::Bytes;
use std::{
    collections::HashMap,
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::Command,
    sync::{mpsc, watch},
    time::timeout,
};

const MAX_BOX: usize = 2 << 20;
const MAX_GROUP: usize = 12 << 20;
const FPS: u32 = 24;
pub const PARTS_PER_SECOND: u64 = 2;
pub const OBS_URL: &str = "rtmp://127.0.0.1:1935/live/splash";

fn spawn(obs: bool, software: bool) -> Result<tokio::process::Child> {
    let mut c = Command::new(tools::tool("ffmpeg").context("FFmpeg is unavailable")?);
    #[cfg(windows)]
    c.creation_flags(0x08000000);
    c.kill_on_drop(true)
        .stdin(if obs { Stdio::null() } else { Stdio::piped() })
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .env_remove("FFREPORT")
        .env_remove("http_proxy")
        .env_remove("HTTP_PROXY")
        .args([
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "3",
            "-filter_threads",
            "2",
            "-max_alloc",
            "134217728",
            "-probesize",
            "524288",
            "-analyzeduration",
            "550000",
        ]);
    if obs {
        // Only this fixed loopback address is ever passed to FFmpeg. The
        // service never interprets a request parameter as a command option.
        c.args([
            "-protocol_whitelist",
            "rtmp,tcp",
            "-format_whitelist",
            "flv,live_flv",
            "-listen",
            "1",
            "-i",
            OBS_URL,
        ]);
    } else {
        c.args([
            "-readrate",
            "1.05",
            "-readrate_initial_burst",
            "0.5",
            "-protocol_whitelist",
            "pipe",
            "-format_whitelist",
            "mpegts,flv,live_flv,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2",
            "-i",
            "pipe:0",
        ]);
    }
    c.args(["-map","0:V:0","-map","0:a:0?","-sn","-dn","-vf",
        "setpts=PTS-STARTPTS,fps=24,scale=w='min(iw,1280)':h='min(ih,720)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,format=yuv420p"]);
    if software {
        c.args([
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-tune",
            "zerolatency",
            "-sc_threshold",
            "0",
        ]);
    } else {
        c.args([
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p2",
            "-tune",
            "ull",
            "-rc-lookahead",
            "0",
            "-zerolatency",
            "1",
            "-forced-idr",
            "1",
        ]);
    }
    c.args([
        "-profile:v",
        "main",
        "-level:v",
        "3.1",
        "-g",
        "12",
        "-force_key_frames",
        "expr:gte(n,n_forced*12)",
        "-bf",
        "0",
        "-b:v",
        "2300k",
        "-maxrate",
        "3200k",
        "-bufsize",
        "1600k",
        "-af",
        "aresample=48000:async=1000:first_pts=0",
        "-ac",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-map_metadata",
        "-1",
        "-movflags",
        "+frag_keyframe+empty_moov+default_base_moof+skip_trailer",
        "-flush_packets",
        "1",
        "-f",
        "mp4",
        "pipe:1",
    ]);
    c.spawn().context("Could not start the live transcoder")
}
async fn read_box(r: &mut (impl AsyncRead + Unpin)) -> Result<Option<Vec<u8>>> {
    let mut header = [0; 8];
    if r.read(&mut header[..1]).await? == 0 {
        return Ok(None);
    }
    r.read_exact(&mut header[1..]).await?;
    let len = uint(&header, 0)? as usize;
    ensure!((8..=MAX_BOX).contains(&len), "Invalid fragment size");
    let mut data = vec![0; len];
    data[..8].copy_from_slice(&header);
    r.read_exact(&mut data[8..]).await?;
    Ok(Some(data))
}
fn uint(data: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_be_bytes(
        data.get(at..at + 4)
            .context("Incomplete header")?
            .try_into()?,
    ))
}
fn end(data: &[u8], i: usize, limit: usize) -> Result<usize> {
    let n = uint(data, i)? as usize;
    ensure!(n >= 8 && n <= limit - i, "Invalid fragment header length");
    Ok(i + n)
}
// Preserve the live timebase in the MSE preview. Rebase each independent
// analysis window at zero per track so FFprobe/Whisper never see a long
// interval of silence or a request to seek through future media.
fn rebase(data: &mut [u8], bases: &mut HashMap<u32, u64>) -> Result<u32> {
    ensure!(data.get(4..8) == Some(b"moof"), "Missing fragment header");
    let mut frames = 0;
    let mut i = 8;
    while i < data.len() {
        let next = end(data, i, data.len())?;
        if &data[i + 4..i + 8] == b"traf" {
            let mut j = i + 8;
            let mut id = 0;
            while j < next {
                let k = end(data, j, next)?;
                let boxdata = &mut data[j..k];
                match &boxdata[4..8] {
                    b"tfhd" => id = uint(boxdata, 12)?,
                    b"tfdt" => {
                        ensure!(
                            id > 0 && boxdata.len() >= 16 && boxdata[8] <= 1,
                            "Invalid timestamp"
                        );
                        let long = boxdata[8] == 1;
                        let value = if long {
                            u64::from_be_bytes(
                                boxdata
                                    .get(12..20)
                                    .context("Missing timestamp")?
                                    .try_into()?,
                            )
                        } else {
                            uint(boxdata, 12)? as u64
                        };
                        let value = value
                            .checked_sub(*bases.entry(id).or_insert(value))
                            .context("The stream timestamp moved backwards")?;
                        if long {
                            boxdata[12..20].copy_from_slice(&value.to_be_bytes());
                        } else {
                            boxdata[12..16].copy_from_slice(&(value as u32).to_be_bytes());
                        }
                    }
                    b"trun" if id == 1 => frames += uint(boxdata, 12)?.min(FPS),
                    _ => {}
                }
                j = k;
            }
        }
        i = next;
    }
    ensure!(frames <= FPS, "Video fragment too large");
    Ok(frames)
}
fn codecs(init: &[u8]) -> Result<String> {
    let pos = init
        .windows(4)
        .position(|s| s == b"avcC")
        .context("Missing AVC configuration")?;
    let bytes = init
        .get(pos + 5..pos + 8)
        .context("Incomplete AVC configuration")?;
    let mut s = format!("avc1.{:02x}{:02x}{:02x}", bytes[0], bytes[1], bytes[2]);
    if init.windows(4).any(|s| s == b"mp4a") {
        s.push_str(",mp4a.40.2");
    }
    Ok(s)
}
#[derive(Default)]
struct Group {
    bases: HashMap<u32, u64>,
    bytes: Vec<u8>,
    frames: u32,
}
impl Group {
    fn part(&mut self, init: &[u8], mut head: Vec<u8>, media: &[u8]) -> Result<u32> {
        let n = rebase(&mut head, &mut self.bases)?;
        if n == 0 {
            return Ok(0);
        }
        if self.bytes.is_empty() {
            self.bytes.extend_from_slice(init)
        }
        ensure!(
            self.bytes.len() + head.len() + media.len() <= MAX_GROUP,
            "Live segment too large"
        );
        self.bytes.extend(head);
        self.bytes.extend_from_slice(media);
        self.frames += n;
        Ok(n)
    }
    fn commit(
        &mut self,
        session: &Session,
        tx: &watch::Sender<Option<Arc<Window>>>,
        generation: u64,
        frame: &mut u64,
    ) {
        let chunk = std::mem::take(self);
        if chunk.frames < 6 {
            return;
        }
        let start = (*frame * 1000 + 12) / FPS as u64;
        *frame += chunk.frames as u64;
        let finish = (*frame * 1000 + 12) / FPS as u64;
        let seq = session.window();
        tx.send_replace(Some(Arc::new(Window {
            seq,
            generation,
            start,
            finish,
            arrived: Instant::now(),
            data: chunk.bytes.into(),
        })));
    }
}
async fn parse(
    session: &Session,
    mut r: impl AsyncRead + Unpin,
    tx: &watch::Sender<Option<Arc<Window>>>,
    software: bool,
) -> Result<()> {
    let mut init = Vec::new();
    let mut head = None;
    let mut generation = 0;
    let mut group = Group::default();
    let mut frame = 0;
    loop {
        let secs = if generation == 0 && session.config.source == super::Mode::Obs {
            120
        } else {
            20
        };
        let next = timeout(Duration::from_secs(secs), read_box(&mut r))
            .await
            .context("Timed out waiting for video frames")??;
        let Some(data) = next else { break };
        match &data[4..8] {
            b"ftyp" | b"moov" if generation == 0 => {
                ensure!(
                    init.len() + data.len() <= 256 << 10,
                    "Initialization segment too large"
                );
                init.extend(data);
            }
            b"moof" => {
                ensure!(head.is_none(), "Incomplete live fragment");
                head = Some(data)
            }
            b"mdat" => {
                let mut moof = head.take().context("Missing live fragment")?;
                if generation == 0 {
                    generation = session.begin(init.clone().into(), codecs(&init)?, software);
                }
                let n = group.part(&init, moof.clone(), &data)?;
                if n == 0 {
                    continue;
                }
                moof.extend(data);
                session.part(moof.into());
                if group.frames >= FPS * session.config.seconds as u32 {
                    group.commit(session, tx, generation, &mut frame);
                }
            }
            _ => bail!("Unsupported live fragment"),
        }
    }
    ensure!(generation > 0, "No playable video frames");
    group.commit(session, tx, generation, &mut frame);
    Ok(())
}
pub(super) async fn ingest(
    session: &Session,
    rx: Option<mpsc::Receiver<Bytes>>,
    tx: &watch::Sender<Option<Arc<Window>>>,
    software: bool,
) -> Result<()> {
    let mut process = spawn(rx.is_none(), software)?;
    let mut stdin = process.stdin.take();
    let output = process.stdout.take().unwrap();
    let copy = async move {
        if let (Some(mut input), Some(mut pipe)) = (rx, stdin.take()) {
            while let Some(data) = input.recv().await {
                if pipe.write_all(&data).await.is_err() {
                    break;
                }
            }
            let _ = pipe.shutdown().await;
        }
        std::future::pending::<()>().await
    };
    let result = tokio::select! {
        r=parse(session,output,tx,software)=>r,
        _=copy=>unreachable!(),
    };
    let _ = process.start_kill();
    let _ = process.wait().await;
    result
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_broken_clock() {
        let mut times = HashMap::new();
        for head in [
            b"1234moof1234traf".as_slice(),
            b"0000moof\0\0\0\x07traf",
            b"",
        ] {
            assert!(rebase(&mut head.to_vec(), &mut times).is_err())
        }
    }
    #[tokio::test]
    async fn bounded() {
        assert!(read_box(&mut b"\x01\0\0\0mdat".as_slice()).await.is_err());
        assert!(read_box(&mut b"\0\0\0\x09mdat".as_slice()).await.is_err());
    }
}
