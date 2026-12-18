//! Local media tools only. FFmpeg gets one server-owned regular file, never a
//! URL, playlist, concat manifest, shell expression or client-provided filter.
use super::{
    Cancel, Clip, Info, Options,
    plan::{self, Plan},
};
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
#[cfg(windows)]
use std::os::windows::{io::AsRawHandle, process::CommandExt};
use std::{
    env, fs,
    io::{self, Read},
    path::{Path, PathBuf},
    process::{ChildStdout, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const DEMUXERS: &str = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,flv,asf,ogg";
const TOOL_TIME: u64 = 25;

pub fn tool(name: &str) -> Option<PathBuf> {
    // No implicit working-directory search on Windows.
    let file = format!("{name}{}", env::consts::EXE_SUFFIX);
    let base = crate::config::home().ok()?.join("media-tools");
    [base.join(&file)]
        .into_iter()
        .chain(
            env::split_paths(&env::var_os("PATH").unwrap_or_default())
                .filter(|p| p.is_absolute())
                .map(|p| p.join(&file)),
        )
        .find(|p| p.is_file())
}
pub fn ready() -> bool {
    tool("ffprobe").is_some() && tool("ffmpeg").is_some()
}

fn command(exe: &str) -> Result<Command> {
    let mut c = Command::new(
        tool(exe).with_context(|| format!("Cannot find {exe}. Check media-tools or PATH."))?,
    );
    c.stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped());
    #[cfg(windows)]
    c.creation_flags(0x08000000);
    // A user-configured FFREPORT can capture sensitive metadata.
    c.env_remove("FFREPORT");
    Ok(c)
}
fn media_options(cmd: &mut Command) {
    cmd.args([
        "-v",
        "error",
        "-max_alloc",
        "268435456",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        DEMUXERS,
        "-probesize",
        "16777216",
        "-analyzeduration",
        "10000000",
    ]);
}
fn ffmpeg() -> Result<Command> {
    let mut c = command("ffmpeg")?;
    c.args([
        "-nostdin",
        "-hide_banner",
        "-y",
        "-filter_threads",
        "4",
        "-threads",
        "4",
    ]);
    media_options(&mut c);
    Ok(c)
}

// Read stdout concurrently so a stalled codec or disconnected client can
// always be interrupted. No child or blocked reader survives a failed job.
fn pipe<T: Send>(
    mut cmd: Command,
    stop: &Cancel,
    timeout: u64,
    read: impl FnOnce(ChildStdout) -> Result<T> + Send,
) -> Result<T> {
    stop.check()?;
    let mut child = cmd.spawn().context("Could not start a local media tool")?;
    let out = child.stdout.take().expect("piped");
    let started = Instant::now();
    thread::scope(|scope| {
        let reader = scope.spawn(move || read(out));
        let result = loop {
            if stop.check().is_err() {
                break Err(anyhow!("Video analysis cancelled"));
            }
            if started.elapsed() > Duration::from_secs(timeout) {
                break Err(anyhow!("Media processing timed out"));
            }
            match child.try_wait() {
                Ok(Some(s)) if s.success() => break Ok(()),
                Ok(Some(_)) => {
                    break Err(anyhow!("A local media tool could not process this stream"));
                }
                Ok(None) => {
                    #[cfg(not(windows))]
                    thread::sleep(Duration::from_millis(5));
                    #[cfg(windows)]
                    {
                        // Wake immediately when the child finishes, including short
                        // FFmpeg calls. Keep the same bounded cancellation poll.
                        // SAFETY: child owns a valid process handle for this entire wait.
                        let status = unsafe {
                            windows_sys::Win32::System::Threading::WaitForSingleObject(
                                child.as_raw_handle(),
                                25,
                            )
                        };
                        if status == windows_sys::Win32::Foundation::WAIT_FAILED {
                            break Err(io::Error::last_os_error().into());
                        }
                    }
                }
                Err(e) => break Err(e.into()),
            }
        };
        if result.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let data = reader
            .join()
            .map_err(|_| anyhow!("Failed to read the media stream"))??;
        result?;
        Ok(data)
    })
}
fn discard(mut stream: ChildStdout) -> Result<()> {
    io::copy(&mut stream, &mut io::sink())?;
    Ok(())
}
fn number(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str()?.parse().ok())
        .filter(|f| f.is_finite())
}
fn rate(v: &Value) -> Option<f64> {
    let (a, b) = v.as_str()?.split_once('/')?;
    let ratio = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
    (ratio.is_finite() && ratio > 0.).then_some(ratio)
}
pub fn probe(file: &Path, stop: &Cancel) -> Result<Info> {
    let mut c = command("ffprobe")?;
    media_options(&mut c);
    c.args(["-show_entries","format=duration:stream=width,height,codec_type,codec_name,duration,avg_frame_rate,r_frame_rate,pix_fmt:stream_disposition=attached_pic:stream_side_data=rotation","-of","json","-i"]).arg(file);
    let v: Value = pipe(c, stop, TOOL_TIME, |out| {
        let mut data = Vec::new();
        out.take(1 << 20).read_to_end(&mut data)?;
        serde_json::from_slice(&data).context("Unrecognized video container")
    })
    .context("Use a video with a known duration, such as an MP4, MOV, MKV or WebM file")?;
    let streams = v["streams"].as_array().context("No media streams found")?;
    let video = streams
        .iter()
        .find(|x| x["codec_type"] == "video" && x["disposition"]["attached_pic"] != 1)
        .context("No decodable video track found")?;
    let mut width = video["width"].as_u64().unwrap_or(0) as usize;
    let mut height = video["height"].as_u64().unwrap_or(0) as usize;
    ensure!(
        (1..=8192).contains(&width) && (1..=8192).contains(&height) && width * height <= 36_000_000,
        "Video dimensions exceed the supported limit"
    );
    let rotate = video["side_data_list"]
        .as_array()
        .and_then(|a| a.iter().find_map(|i| i["rotation"].as_i64()))
        .unwrap_or(0)
        .rem_euclid(360);
    if matches!(rotate, 90 | 270) {
        std::mem::swap(&mut width, &mut height)
    }
    let seconds = number(&video["duration"])
        .or_else(|| number(&v["format"]["duration"]))
        .context("The video has no valid duration")?;
    ensure!(
        seconds > 0. && seconds <= 7200.,
        "Each video can be up to two hours long"
    );
    let fps = rate(&video["avg_frame_rate"])
        .or_else(|| rate(&video["r_frame_rate"]))
        .unwrap_or(24.)
        .min(480.);
    let codec = video["codec_name"].as_str().unwrap_or("").to_owned();
    let audio = streams.iter().any(|x| x["codec_type"] == "audio");
    Ok(Info {
        width,
        height,
        seconds,
        fps,
        codec,
        audio,
        rotation: rotate,
        offset: 0.,
    })
}

fn hw_codec(name: &str) -> Option<&'static str> {
    Some(match name {
        "h264" => "h264_cuvid",
        "hevc" => "hevc_cuvid",
        "av1" => "av1_cuvid",
        "vp9" => "vp9_cuvid",
        "vp8" => "vp8_cuvid",
        "mpeg2video" => "mpeg2_cuvid",
        "mpeg4" => "mpeg4_cuvid",
        "mjpeg" => "mjpeg_cuvid",
        "vc1" => "vc1_cuvid",
        _ => return None,
    })
}

#[derive(Clone, Copy)]
enum Decode {
    CudaScale,
    CudaHost,
    Cpu,
}
fn frames(
    file: &Path,
    info: &Info,
    opts: &Options,
    p: &Plan,
    path: Decode,
    stop: &Cancel,
) -> Result<Clip> {
    let mut c = ffmpeg()?;
    if !matches!(path, Decode::Cpu) {
        let codec = if info.codec == "vp9" && matches!(path, Decode::CudaScale) {
            "vp9"
        } else {
            hw_codec(&info.codec).context("NVDEC is unavailable for this video codec")?
        };
        c.args([
            "-hwaccel",
            "cuda",
            "-hwaccel_output_format",
            if matches!(path, Decode::CudaScale) {
                "cuda"
            } else {
                "nv12"
            },
            "-c:v",
            codec,
        ]);
    }
    // Some VP9 CUVID builds mark NV12 as RGB with reserved transfer
    // characteristics. The FFmpeg VP9 decoder's CUDA hwaccel path retains
    // correct frame color metadata. GPU scaling still requires CUDA frames.
    let scale = match path {
        Decode::CudaScale => format!(
            "scale_cuda=w={}:h={}:format=nv12:interp_algo=bicubic,hwdownload,format=nv12",
            p.width, p.height
        ),
        _ => format!("scale={}:{}:flags=bicubic", p.width, p.height),
    };
    let rate = p.fps * p.oversample as f64;
    let filter = format!(
        "setpts=PTS-STARTPTS,fps=fps={rate:.9}:start_time=0:round=up:eof_action=pass,{scale},format=rgb24"
    );
    if info.offset > 0. {
        c.arg("-ss").arg(format!("{:.6}", info.offset));
    }
    c.arg("-i").arg(file).args([
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        &filter,
        "-frames:v",
        &((info.seconds * rate).ceil() as usize)
            .clamp(1, p.samples * p.oversample)
            .to_string(),
        "-fps_mode",
        "passthrough",
        "-threads",
        "2",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]);
    let start = Instant::now();
    let mut clip = pipe(
        c,
        stop,
        (60. + info.seconds * 1.2).min(1800.) as u64,
        |mut reader| {
            let bytes = p.frame_bytes();
            let mut pixels = Vec::with_capacity(p.groups() * bytes * 2);
            let mut times = Vec::with_capacity(p.samples + 1);
            let mut cuts = 0;
            let align = opts.continuous && opts.adaptive && opts.scene;
            let mut ids = Vec::with_capacity(p.samples);
            let mut shot = 0usize;
            // Keep at most one extra real candidate per shot. When a cut
            // isolates a sample we can often avoid duplicating its RGB plane.
            let mut tails = Vec::new();
            // Check *all* candidates, including intermediate frames the regular
            // sampler might skip. Only compact a completely still short window.
            let mut still = opts.adaptive
                && opts.scene
                && p.groups() > 1
                && info.seconds <= super::WINDOW_LIMIT + 1e-6;
            let mut anchor: Option<Vec<u8>> = None;
            let mut prev = None;
            // A pair's candidate window is at most eight frames, regardless of
            // the video duration. No frame queue grows with the source fps.
            let mut window = vec![0u8; bytes * p.oversample * 2];
            for group in 0..p.groups() {
                let count = (p.samples - group * 2).min(2) * p.oversample;
                let mut scores = [0.0; 8];
                let mut filled = 0;
                for (buf, score) in window
                    .chunks_exact_mut(bytes)
                    .zip(scores.iter_mut())
                    .take(count)
                {
                    stop.check()?;
                    if reader.read(&mut buf[..1])? == 0 {
                        break;
                    }
                    reader
                        .read_exact(&mut buf[1..])
                        .context("Incomplete media stream")?;
                    if still {
                        if let Some(first) = &anchor {
                            still = plan::near_identical(first, buf);
                        } else {
                            anchor = Some(buf.to_vec());
                        }
                    }
                    if opts.scene {
                        let sig = plan::signature(buf, p.width, p.height);
                        *score = prev.as_ref().map_or(0., |a| plan::change(a, &sig));
                        prev = Some(sig);
                    }
                    filled += 1;
                }
                for idx in p
                    .select(opts, group, &scores[..filled])
                    .into_iter()
                    .flatten()
                {
                    if align {
                        ids.push(
                            shot + scores[..=idx]
                                .iter()
                                .filter(|&&v| v > opts.threshold)
                                .count(),
                        );
                    }
                    if scores[idx] > opts.threshold {
                        cuts += 1
                    }
                    pixels.extend_from_slice(&window[idx * bytes..(idx + 1) * bytes]);
                    times.push(info.offset + (group * p.oversample * 2 + idx) as f64 / rate);
                }
                if align {
                    let mut remember = |id, end: usize| {
                        if end > 0 && tails.len() < p.pair_limit {
                            let t =
                                info.offset + (group * p.oversample * 2 + end - 1) as f64 / rate;
                            tails.push((id, t, window[(end - 1) * bytes..end * bytes].to_vec()));
                        }
                    };
                    for (j, &score) in scores[..filled].iter().enumerate() {
                        if score > opts.threshold {
                            remember(shot, j);
                            shot += 1;
                        }
                    }
                    if shot > 0 && (group + 1 == p.groups() || filled < count) {
                        remember(shot, filled);
                    }
                }
                if filled < count {
                    break;
                }
            }
            ensure!(!times.is_empty(), "No video frames were decoded");
            // A damaged stream must not masquerade as a complete long recording.
            ensure!(
                times.len() + 1 >= p.samples || times.len() * 100 >= p.samples * 95,
                "Decoded frames do not match the reported duration. The video may be damaged."
            );
            let original_samples = times.len();
            if still && original_samples > 2 {
                let tail = pixels.len() - bytes;
                pixels.copy_within(tail.., bytes);
                pixels.truncate(2 * bytes);
                let end = times[original_samples - 1];
                times.truncate(2);
                times[1] = end;
                pixels.shrink_to_fit();
            }
            let mut sampled = times.len();
            let mut realigned = 0usize;
            if !still && let Some(pairs) = plan::align_shots(&ids, p.pair_limit) {
                let mut aligned = Vec::with_capacity(pairs.len() * bytes * 2);
                let mut stamps = Vec::with_capacity(pairs.len() * 2);
                sampled = 0;
                realigned = ids.chunks_exact(2).filter(|g| g[0] != g[1]).count();
                for pair in pairs {
                    sampled += 1 + usize::from(pair[0] != pair[1]);
                    let [a, b] = pair;
                    aligned.extend_from_slice(&pixels[a * bytes..(a + 1) * bytes]);
                    stamps.push(times[a]);
                    if a == b
                        && let Some((_, time, plane)) = tails
                            .iter()
                            .find(|(id, t, _)| *id == ids[a] && *t > times[a] + 1e-6)
                    {
                        aligned.extend_from_slice(plane);
                        stamps.push(*time);
                        sampled += 1;
                    } else {
                        aligned.extend_from_slice(&pixels[b * bytes..(b + 1) * bytes]);
                        stamps.push(times[b]);
                    }
                }
                times = stamps;
                pixels = aligned;
            } else if sampled % 2 == 1 {
                pixels.extend_from_within(pixels.len() - bytes..);
                times.push(*times.last().unwrap());
            }
            let groups = times.len() / 2;
            let stamps = times
                .chunks_exact(2)
                .map(|t| ((t[0] + t[1]) * 500.).round() as u32)
                .collect::<Vec<_>>();
            Ok(Clip {
                width: p.width,
                height: p.height,
                pixels,
                stamps,
                report: json!({
                    "duration":info.seconds,"start_seconds":info.offset,"codec":info.codec,"decoder":match path {Decode::CudaScale=>"nvdec+scale_cuda",Decode::CudaHost=>"nvdec",Decode::Cpu=>"cpu"},
                    "width":p.width,"height":p.height,"fps":p.fps,"adaptive_dropped":original_samples.saturating_sub(sampled),"adaptive_added":sampled.saturating_sub(original_samples),"scan_fps":rate,"sampled_frames":sampled,"paired_sampling":p.use_bursts(opts),
                    "temporal_pairs":groups,"scene_changes":if align {shot} else {cuts},"video_tokens":groups*bytes/3072,
                    "cut_pairs":realigned,
                    "target_tokens":p.tokens(),"has_audio":info.audio,
                }),
            })
        },
    )?;
    clip.report["decode_ms"] = json!(start.elapsed().as_millis());
    Ok(clip)
}

pub fn decode(
    file: &Path,
    info: &Info,
    opts: &Options,
    plan: &Plan,
    stop: &Cancel,
) -> Result<Clip> {
    if opts.decoder != "cpu" && hw_codec(&info.codec).is_some() {
        // FFmpeg's automatic rotation filter may require a host surface.
        if info.rotation == 0 {
            if let Ok(clip) = frames(file, info, opts, plan, Decode::CudaScale, stop) {
                return Ok(clip);
            }
            stop.check()?;
        }
        if let Ok(clip) = frames(file, info, opts, plan, Decode::CudaHost, stop) {
            return Ok(clip);
        }
        stop.check()?;
    }
    ensure!(
        opts.decoder != "nvdec",
        "NVDEC failed for this video. Try automatic decoding."
    );
    let mut clip = frames(file, info, opts, plan, Decode::Cpu, stop)
        .context("Video decoding failed. Check the file format and FFmpeg installation.")?;
    clip.report["fallback"] = json!(opts.decoder == "auto");
    Ok(clip)
}

// A compatibility preview for containers/codecs the browser cannot play.
// It is never used for inference, which always reads the original upload.
pub fn preview(file: &Path, stop: &Cancel) -> Result<Vec<u8>> {
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("preview.mp4");
    let mut c = ffmpeg()?;
    c.arg("-i").arg(file).args(["-map","0:V:0","-map","0:a:0?","-t","30","-sn","-dn",
        "-vf","fps=20,scale=960:540:force_original_aspect_ratio=decrease:force_divisible_by=2,format=yuv420p",
        "-c:v","libx264","-preset","veryfast","-threads","4","-crf","25","-maxrate","3M","-bufsize","5M",
        "-c:a","aac","-b:a","96k","-map_metadata","-1","-movflags","+faststart","-fs","16777216"]).arg(&out);
    pipe(c, stop, 90, discard)
        .context("Preview conversion failed. You can still submit the original video.")?;
    ensure!(
        fs::metadata(&out)?.len() <= 18 << 20,
        "Preview exceeds the size limit"
    );
    Ok(fs::read(out)?)
}

// Demux only the selected track. No text recognizer is launched and no WAV
// is written. The caller breaks long files into bounded, consecutive windows.
pub fn pcm(file: &Path, info: &Info, stop: &Cancel) -> Result<Vec<i16>> {
    ensure!(
        info.seconds > 0. && info.seconds <= 30.,
        "Direct audio window must be at most 30 seconds"
    );
    let mut cmd = ffmpeg()?;
    if info.offset > 0. {
        cmd.arg("-ss").arg(format!("{:.6}", info.offset));
    }
    cmd.arg("-i").arg(file).args([
        "-map",
        "0:a:0",
        "-t",
        &format!("{:.6}", info.seconds),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]);
    pipe(cmd, stop, 30, |stream| {
        let mut bytes = Vec::new();
        stream.take(960002).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() <= 960000 && bytes.len() % 2 == 0,
            "Malformed or oversized audio window"
        );
        Ok(bytes
            .chunks_exact(2)
            .map(|s| i16::from_le_bytes([s[0], s[1]]))
            .collect())
    })
}
