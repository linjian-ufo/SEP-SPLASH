//! Local, direct acoustic input. The only text supplied to Qwen is the user's
//! question, chat template and a fixed instruction. Model answers are never
//! recycled as acoustic context.
mod encoder;
mod speaker;
mod stream;
pub(crate) use encoder::release;
pub(crate) use stream::Hub;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub(crate) const RATE: usize = 16_000;
const MAX_SAMPLES: usize = 30 * RATE;
const WIDTH: usize = 2048;
const MAX_COMPRESSED: usize = 12 << 20;
fn ms(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 10_000.).round() / 10.
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
#[repr(i32)]
pub(crate) enum Noise {
    #[default]
    Off = 0,
    Light = 1,
    Strong = 2,
}

#[derive(Clone)]
pub(crate) struct Features {
    /// Acoustic row count for each trailing user message, including silent ones.
    /// Empty means one span at the most recent user message.
    pub(crate) turns: Vec<u32>,
    pub(crate) data: Vec<u16>,
    kind: &'static str,
    samples: usize,
    noise: Noise,
    load_ms: f64,
    encode_ms: f64,
}
impl Features {
    pub(crate) fn history<'a>(
        items: impl Iterator<Item = Option<&'a Features>>,
    ) -> Result<Option<Self>> {
        let mut merged = None::<Self>;
        let mut turns = Vec::new();
        for item in items {
            ensure!(turns.len() < 64, "Too many audio turns");
            turns.push(item.map_or(0, |a| a.rows() as u32));
            if let Some(f) = item {
                if let Some(m) = &mut merged {
                    m.append(f.clone())?
                } else {
                    merged = Some(f.clone())
                }
            }
        }
        if let Some(m) = &mut merged {
            m.turns = turns;
        }
        Ok(merged)
    }
    pub(crate) fn input_len(&self) -> usize {
        self.rows() + self.turns.iter().filter(|v| **v > 0).count().max(1)
    }
    pub(crate) fn append(&mut self, other: Self) -> Result<()> {
        ensure!(
            self.rows() + other.rows() <= 65536,
            "Audio would exceed 65,536 feature rows. Select a shorter interval"
        );
        self.samples += other.samples;
        self.load_ms += other.load_ms;
        self.encode_ms += other.encode_ms;
        if other.kind != self.kind {
            self.kind = "mixed";
        }
        self.data.extend(other.data);
        Ok(())
    }
    pub(crate) fn rows(&self) -> usize {
        self.data.len() / WIDTH
    }
    pub(crate) fn report(&self) -> Value {
        json!({"path":"direct","kind":self.kind,"audio_tokens":self.rows(),"sample_rate":RATE,
            "duration_ms":self.samples*1000/RATE,"denoise":self.noise,
            "encoder_ms":self.encode_ms,"load_ms":self.load_ms,"intermediate_text":false})
    }
}
pub(crate) fn installed() -> bool {
    encoder::installed()
}
pub(crate) fn capabilities() -> Value {
    json!({"enabled":installed(),"speaker_focus":speaker::installed(),"resident":encoder::resident(),"direct":true,"anticipate":true,
        "intermediate_text":false,"sample_rate":RATE,"channels":1,"pcm":"s16le",
        "max_window_ms":30000,"max_chunk_ms":1000,"denoise":["off","light","strong"],
        "live":"/v1/audio/live","input_audio":["pcm16","wav","mp3","flac","ogg","webm","m4a","mp4","aac"]})
}
pub(crate) async fn encode(pcm: Vec<i16>, noise: Noise) -> Result<Option<Features>> {
    encoder::encode(Some(pcm), noise).await
}
fn pcm16(bytes: &[u8], max: usize) -> Result<Vec<i16>> {
    ensure!(
        !bytes.is_empty() && bytes.len().is_multiple_of(2),
        "Expected nonempty little-endian signed 16-bit PCM"
    );
    ensure!(
        bytes.len() / 2 <= max,
        "Audio is too long. Use /v1/audio/live for continuous input"
    );
    Ok(bytes
        .chunks_exact(2)
        .map(|v| i16::from_le_bytes([v[0], v[1]]))
        .collect())
}

// Allow FFmpeg to read only its inherited standard input. MP4 and M4A may
// store the index after the audio and require a backward seek. Use an
// anonymous, automatically removed file for those containers. Never pass a
// filename, URL or playlist, or enable the file/network protocols.
async fn decode(format: &str, bytes: Vec<u8>) -> Result<Vec<i16>> {
    if matches!(format, "pcm16" | "s16le") {
        return pcm16(&bytes, MAX_SAMPLES);
    }
    let demuxer = match format {
        "mp3" | "flac" | "wav" | "ogg" | "aac" => format,
        "m4a" | "mp4" => "mov",
        "webm" => "matroska",
        _ => bail!("Unsupported audio format"),
    };
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_COMPRESSED,
        "Invalid audio payload size"
    );
    let ffmpeg = crate::video::tool("ffmpeg").context("FFmpeg missing. Use raw 16 kHz PCM")?;
    let (stdin, protocol, source, payload) = if demuxer == "mov" {
        let file = tokio::task::spawn_blocking(move || {
            use std::io::{Seek, Write};
            let mut file = tempfile::tempfile()?;
            file.write_all(&bytes)?;
            file.rewind()?;
            Ok::<_, std::io::Error>(file)
        })
        .await??;
        (Stdio::from(file), "fd", "fd:", None)
    } else {
        (Stdio::piped(), "pipe", "pipe:0", Some(bytes))
    };
    let mut cmd = tokio::process::Command::new(ffmpeg);
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    let mut child = cmd
        .kill_on_drop(true)
        .env_remove("FFREPORT")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-max_alloc",
            "134217728",
            "-threads",
            "2",
            "-protocol_whitelist",
            protocol,
            "-f",
            demuxer,
            "-i",
            source,
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-t",
            "30.1",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let input = child.stdin.take();
    let output = child.stdout.take().unwrap();
    let decoded = tokio::time::timeout(Duration::from_secs(12), async {
        let writing = async move {
            if let (Some(mut input), Some(data)) = (input, payload) {
                input.write_all(&data).await?;
                input.shutdown().await?;
            }
            Ok::<_, std::io::Error>(())
        };
        let reading = async move {
            let mut buf = Vec::new();
            output
                .take((MAX_SAMPLES * 2 + 2) as u64)
                .read_to_end(&mut buf)
                .await?;
            Ok::<_, std::io::Error>(buf)
        };
        let (written, data) = tokio::join!(writing, reading);
        let data = data?;
        ensure!(
            data.len() <= MAX_SAMPLES * 2,
            "Audio exceeds 30 seconds. Use /v1/audio/live"
        );
        written.context("Audio container was rejected")?;
        ensure!(
            child.wait().await?.success(),
            "Unable to decode this audio input"
        );
        ensure!(
            !data.is_empty(),
            "The file did not yield a decodable audio track"
        );
        pcm16(&data, MAX_SAMPLES)
    })
    .await
    .context("Audio decode timed out")??;
    Ok(decoded)
}

struct Input {
    format: String,
    data: String,
    noise: Noise,
}
fn take_input(mode: &str, body: &mut Value) -> Result<Option<Input>> {
    let field = if mode == "responses" {
        "input"
    } else {
        "messages"
    };
    let Some(msgs) = body.get_mut(field).and_then(Value::as_array_mut) else {
        return Ok(None);
    };
    let last = msgs.len().saturating_sub(1);
    let mut audio = None;
    for (i, msg) in msgs.iter_mut().enumerate() {
        let user = msg["role"] == "user";
        let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for item in parts.iter_mut() {
            match item.get("type").and_then(Value::as_str) {
                Some("input_audio") => {}
                Some("audio" | "audio_url") => bail!(
                    "Use an input_audio block or /v1/audio/live. Remote audio URLs are disabled"
                ),
                _ => continue,
            }
            ensure!(
                matches!(mode, "chat" | "template" | "count"),
                "Direct audio requires Chat Completions"
            );
            ensure!(
                i == last && user && audio.is_none(),
                "Use one input_audio block in the last user message"
            );
            let obj = item
                .get_mut("input_audio")
                .and_then(Value::as_object_mut)
                .context("Expected input_audio object")?;
            let Some(Value::String(data)) = obj.remove("data") else {
                bail!("Expected base64 input_audio.data")
            };
            let format = obj
                .remove("format")
                .and_then(|v| v.as_str().map(str::to_lowercase))
                .context("Missing input_audio.format")?;
            let noise = obj
                .remove("denoise")
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            if matches!(format.as_str(), "pcm16" | "s16le") {
                ensure!(
                    obj.get("sample_rate").is_none_or(|v| v == RATE)
                        && obj.get("channels").is_none_or(|v| v == 1),
                    "Only 16 kHz mono PCM16 is supported"
                );
            }
            ensure!(
                !obj.contains_key("transcribe"),
                "Transcription is not part of direct audio"
            );
            *item = Value::Null;
            audio = Some(Input {
                format,
                data,
                noise,
            });
        }
        if audio.is_some() {
            parts.retain(|p| !p.is_null());
            if parts.is_empty() {
                parts.push(json!({"type":"text","text":DEFAULT_QUESTION}));
            }
        }
    }
    Ok(audio)
}
pub(crate) async fn extract(mode: &str, body: &mut Value) -> Result<Option<Features>> {
    let Some(input) = take_input(mode, body)? else {
        return Ok(None);
    };
    ensure!(installed(), "Direct audio adapter is not installed");
    ensure!(
        input.data.len() <= MAX_COMPRESSED * 4 / 3,
        "Base64 audio too large"
    );
    static DECODES: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);
    let _permit = DECODES.try_acquire().context("Audio inputs are busy")?;
    let bytes = STANDARD
        .decode(input.data)
        .context("Invalid input_audio.data")?;
    let samples = decode(&input.format, bytes).await?;
    let f = encode(samples, input.noise)
        .await?
        .context("No clear sound detected")?;
    Ok(Some(f))
}
const DEFAULT_QUESTION: &str = "Briefly summarize the meaning in one sentence.";
const DEFAULT_SOUND: &str = "Name the sound in a short phrase.";
const INSTRUCTION: &str = "Interpret the live acoustic features in their original order. They may be incomplete. Answer the final question using only the sound. Do not comment on the input format.";
pub(crate) fn condition(body: &mut Value) {
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut)
        && !messages
            .iter()
            .any(|m| m["role"] == "system" || m["role"] == "developer")
    {
        messages.insert(0, json!({"role":"system","content":INSTRUCTION}));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    #[ignore = "requires FFmpeg with AAC and the fd protocol"]
    async fn audio_only_mp4_with_trailing_index() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tone.mp4");
        let status = tokio::process::Command::new(crate::video::tool("ffmpeg").context("FFmpeg")?)
            .env_remove("FFREPORT")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=16000:duration=4",
                "-vn",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
            ])
            .arg(&path)
            .status()
            .await?;
        ensure!(status.success(), "Cannot create MP4 fixture");
        let bytes = std::fs::read(path)?;
        let at = |tag: &[u8]| bytes.windows(4).position(|w| w == tag).unwrap();
        assert!(at(b"moov") > at(b"mdat"));
        for fmt in ["mp4", "m4a"] {
            let samples = decode(fmt, bytes.clone()).await?;
            assert!((RATE * 4 - 1024..=RATE * 4 + 1024).contains(&samples.len()));
            assert!(samples.iter().any(|v| v.unsigned_abs() > 100));
        }
        Ok(())
    }

    #[test]
    fn exact_s16le_lengths() {
        assert_eq!(pcm16(&[0, 128, 255, 127], 2).unwrap(), [-32768, 32767]);
        for v in [&[][..], &[2][..], &[1, 2, 3, 4][..]] {
            assert!(pcm16(v, 1).is_err())
        }
    }
    #[test]
    fn remove_audio_data_keep_question() {
        let mut body = json!({"messages":[{"role":"user","content":[
            {"type":"input_audio","input_audio":{"data":"PRIVATE","format":"wav","denoise":"light"}},
            {"type":"text","text":"why"}]}]});
        let input = take_input("chat", &mut body).unwrap().unwrap();
        assert_eq!(input.noise, Noise::Light);
        assert!(!body.to_string().contains("PRIVATE"));
        assert_eq!(body["messages"][0]["content"][0]["text"], "why");
    }
    #[test]
    fn no_fallback_no_urls_no_multiple_inputs() {
        let block = json!({"type":"input_audio","input_audio":{"format":"pcm16","data":"AA==" }});
        for parts in [
            json!([block, block]),
            json!([{"type":"audio_url","url":"http://example.invalid"}]),
            json!([{"type":"input_audio","input_audio":{"format":"wav","data":"AA==","transcribe":true}}]),
        ] {
            let mut body = json!({"messages":[{"role":"user","content":parts}]});
            assert!(take_input("chat", &mut body).is_err());
        }
        assert!(
            take_input(
                "chat",
                &mut json!({"messages":[{"role":"assistant","content":[block]}]})
            )
            .is_err()
        );
        assert!(take_input("chat",&mut json!({"messages":[{"role":"user","content":[block]},{"role":"user","content":"late"}]})).is_err());
    }
}
