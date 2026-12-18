//! Optional, per-session target-voice isolation at 16 kHz. The only inputs to
//! the acoustic adapter remain actual audio samples. References are ephemeral.
use super::RATE;
use anyhow::{Context, Result, ensure};
use libloading::Library;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{ffi::c_void, io::Read, path::PathBuf, ptr::NonNull};

type Handle = *mut c_void;
type Api = unsafe extern "system" fn() -> *const c_void;
type Open = unsafe extern "C" fn(*const c_void, *const u8, usize, *const u8, usize) -> Handle;
type Ref = unsafe extern "C" fn(Handle, *mut f32, usize) -> i32;
type Run = unsafe extern "C" fn(Handle, *mut f32, usize, *mut f32, usize) -> i32;
type Close = unsafe extern "C" fn(Handle);
const HOP: usize = 128;
const N: usize = 512;
const REF: usize = 3 * RATE;
const FILES: [(&str, u64, &str); 3] = [
    // Microsoft ONNX Runtime 1.23.2, CPU x64 release archives (see docs/AUDIO.md).
    #[cfg(windows)]
    (
        "onnxruntime.dll",
        14186016,
        "dec964ab1ee36cc9b0ae247d13b376627992fc57dec0454354017ab8fd84f1ea",
    ),
    #[cfg(not(windows))]
    (
        "libonnxruntime.so.1.23.2",
        22326072,
        "13ab8084954fa4a47c777880180b90810d6020f021441395712b48a75b74c68b",
    ),
    (
        "enroll.onnx",
        21023799,
        "81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29",
    ),
    (
        "chunk_int8.onnx",
        56560589,
        "c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172",
    ),
];
fn dir() -> Result<PathBuf> {
    Ok(crate::config::home()?.join("media-tools").join("speaker"))
}
pub(super) fn installed() -> bool {
    let Ok(d) = dir() else { return false };
    FILES.iter().all(|(name, length, _)| {
        d.join(name)
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() == *length)
    })
}
fn read(i: usize) -> Result<Vec<u8>> {
    let (name, length, digest) = FILES[i];
    let mut buf = Vec::with_capacity(length as usize + 1);
    std::fs::File::open(dir()?.join(name))
        .context("Install the optional local speaker adapter")?
        .take(length + 1)
        .read_to_end(&mut buf)?;
    ensure!(
        buf.len() as u64 == length && format!("{:x}", Sha256::digest(&buf)) == digest,
        "Invalid speaker adapter component ({name})"
    );
    Ok(buf)
}
#[derive(Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Mode {
    #[default]
    Off,
    First,
    Reference,
}
struct Model {
    _cuda: Library,
    _ort: Library,
    ctx: NonNull<c_void>,
    enroll: Ref,
    run: Run,
    close: Close,
}
// SAFETY: the context is owned by one session. The mutex serializes access,
// including destruction. Only CPU ONNX Runtime sessions are created.
unsafe impl Send for Model {}
impl Model {
    fn open() -> Result<Self> {
        let _ = read(0)?;
        let a = read(1)?;
        let b = read(2)?;
        // SAFETY: resolve the verified runtime and the same absolute-path library
        // as the scheduler. ORT copies both graphs before the FFI call returns.
        unsafe {
            let cuda = Library::new(
                crate::config::home()?.join(libloading::library_filename("splash_cuda")),
            )?;
            let ort = Library::new(dir()?.join(FILES[0].0))?;
            let get = ort.get::<Api>(b"OrtGetApiBase\0")?;
            let open = *cuda.get::<Open>(b"splash_focus_open\0")?;
            let enroll = *cuda.get::<Ref>(b"splash_focus_reference\0")?;
            let run = *cuda.get::<Run>(b"splash_focus_chunk\0")?;
            let close = *cuda.get::<Close>(b"splash_focus_close\0")?;
            let ctx = NonNull::new(open(get(), a.as_ptr(), a.len(), b.as_ptr(), b.len()))
                .context("Local speaker adapter initialization failed")?;
            Ok(Self {
                _cuda: cuda,
                _ort: ort,
                ctx,
                enroll,
                run,
                close,
            })
        }
    }
    fn reference(&mut self, samples: &mut [f32]) -> Result<()> {
        ensure!(
            samples.len() == REF,
            "Reference must be exactly three seconds"
        );
        let energy = samples.iter().map(|x| x * x).sum::<f32>() / REF as f32;
        ensure!(
            energy > 1e-6,
            "No clear voice in the reference. Retry with three seconds of speech"
        );
        // SAFETY: the synchronous call consumes exactly REF floats.
        ensure!(
            unsafe { (self.enroll)(self.ctx.as_ptr(), samples.as_mut_ptr(), REF) } == 1,
            "Speaker reference was rejected"
        );
        Ok(())
    }
    fn frames(&mut self, samples: &mut [f32], k: usize) -> Result<Vec<f32>> {
        ensure!(
            (1..=128).contains(&k) && samples.len() == N + (k - 1) * HOP,
            "Invalid speaker block"
        );
        let mut out = vec![0f32; k * N];
        // SAFETY: no overlapping buffers. At most k full windows are written.
        ensure!(
            unsafe {
                (self.run)(
                    self.ctx.as_ptr(),
                    samples.as_mut_ptr(),
                    samples.len(),
                    out.as_mut_ptr(),
                    k,
                )
            } == 1,
            "Speaker isolation failed"
        );
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "Non-finite speaker output"
        );
        Ok(out)
    }
}
impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: unique native state, dropped before either library.
        unsafe { (self.close)(self.ctx.as_ptr()) }
    }
}

// Causal overlap-add. Each frame contributes to four 8 ms hops. A 16 ms
// reflected boundary is removed at both ends, including on a partial last hop.
struct Synthesis {
    power: [f32; N],
    sum: [f32; N],
    weight: [f32; N],
    trim: usize,
}
impl Synthesis {
    fn new() -> Self {
        Self {
            power: std::array::from_fn(|i| {
                ((std::f64::consts::PI * i as f64 / N as f64).sin().powi(4)) as f32
            }),
            sum: [0.; N],
            weight: [0.; N],
            trim: N / 2,
        }
    }
    fn mix(&mut self, frame: &[f32], out: &mut Vec<i16>) {
        for (i, &y) in frame.iter().enumerate() {
            self.sum[i] += y;
            self.weight[i] += self.power[i];
        }
        self.emit(HOP, out);
        self.sum.copy_within(HOP.., 0);
        self.weight.copy_within(HOP.., 0);
        self.sum[N - HOP..].fill(0.);
        self.weight[N - HOP..].fill(0.);
    }
    fn emit(&mut self, count: usize, out: &mut Vec<i16>) {
        for i in 0..count {
            if self.trim != 0 {
                self.trim -= 1;
                continue;
            }
            // Model v2 scale convention. Float-to-i16 casts saturate.
            out.push((-16384. * self.sum[i] / self.weight[i].max(1e-10)).round() as i16);
        }
    }
}
// The separator can attenuate a competing voice while leaving a very
// intelligible residual. A level-normalizing encoder would amplify it again.
// Compare the aligned input and estimate in 40 ms blocks. This is a presence
// heuristic, never voice authentication. Do not substitute the raw mixture.
const BLOCK: usize = RATE / 25;
const HISTORY: usize = 15;
#[derive(Default)]
struct Presence {
    source: std::collections::VecDeque<i16>,
    unscored: Vec<i16>,
    delayed: std::collections::VecDeque<i16>,
    votes: u16,
    open: bool,
}
impl Presence {
    fn evidence(&mut self, estimated: &[i16]) -> bool {
        let (mut xx, mut yy, mut xy) = (0.0f64, 0.0f64, 0.0f64);
        for (x, &y) in self.source.drain(..estimated.len()).zip(estimated) {
            let (x, y) = (f64::from(x), f64::from(y));
            xx += x * x;
            yy += y * y;
            xy += x * y;
        }
        // Primarily relative thresholds, so soft, coherent speech can pass.
        // The small RMS floor rejects near-silent quantization residue.
        xx > 0.
            && yy >= 225. * estimated.len() as f64
            && yy >= 0.45 * 0.45 * xx
            && xy >= 0.45 * (xx * yy).sqrt()
    }
    fn accept(&mut self, out: &mut Vec<i16>, base: usize, last: bool) -> Result<()> {
        let mut block = std::mem::take(&mut self.unscored);
        block.extend(out.drain(base..));
        ensure!(
            self.source.len() >= block.len(),
            "Speaker gate alignment error"
        );
        let mut blocks = block.chunks_exact(BLOCK);
        for samples in &mut blocks {
            let positive = self.evidence(samples);
            self.votes = ((self.votes << 1) | u16::from(positive)) & ((1 << HISTORY) - 1);
            let count = self.votes.count_ones();
            // Require 400 ms of support in the last 600 ms. Preserve the
            // pre-roll on entry. A lower closing threshold bridges short
            // syllable gaps and avoids a continuous delay once listening.
            self.open = count >= if self.open { 4 } else { 10 };
            if self.open {
                out.extend(self.delayed.drain(..));
                out.extend_from_slice(samples);
            } else {
                self.delayed.extend(samples);
                if self.delayed.len() >= HISTORY * BLOCK {
                    self.delayed.drain(..BLOCK);
                    out.resize(out.len() + BLOCK, 0);
                }
            }
        }
        let tail = blocks.remainder();
        if last {
            ensure!(
                self.source.len() == tail.len(),
                "Incomplete speaker alignment"
            );
            self.source.clear();
            if self.open {
                out.extend_from_slice(tail)
            } else {
                out.resize(out.len() + self.delayed.len() + tail.len(), 0);
            }
            self.delayed.clear();
        } else {
            self.unscored.extend_from_slice(tail);
        }
        Ok(())
    }
}

pub(super) struct Filter {
    presence: Presence,
    model: Model,
    pending: Option<Vec<f32>>,
    input: Vec<f32>,
    started: bool,
    ola: Synthesis,
    due: usize,
}
impl Filter {
    pub(super) fn open(reference: Option<Vec<i16>>) -> Result<Self> {
        let mut model = Model::open()?;
        let pending = if let Some(ref_pcm) = reference {
            let mut samples: Vec<f32> = ref_pcm.into_iter().map(|v| v as f32 / 32768.).collect();
            model.reference(&mut samples)?;
            None
        } else {
            Some(Vec::with_capacity(REF))
        };
        Ok(Self {
            model,
            pending,
            presence: Presence::default(),
            input: Vec::new(),
            started: false,
            ola: Synthesis::new(),
            due: 0,
        })
    }
    pub(super) fn calibrating(&self) -> bool {
        self.pending.is_some()
    }
    pub(super) fn apply(&mut self, mut pcm: &[i16], last: bool) -> Result<Vec<i16>> {
        let mut out = Vec::with_capacity(pcm.len() + N);
        if let Some(s) = &mut self.pending {
            // Explicit First mode: let the designated speaker talk alone
            // for the first three seconds. No other voice is assumed later.
            let take = (REF - s.len()).min(pcm.len());
            s.extend(pcm[..take].iter().map(|&x| x as f32 / 32768.));
            out.extend_from_slice(&pcm[..take]);
            pcm = &pcm[take..];
            if s.len() < REF {
                return Ok(out);
            }
            self.model.reference(s)?;
            self.pending = None;
        }
        let base = out.len();
        self.due += pcm.len();
        self.presence.source.extend(pcm);
        self.input.extend(pcm.iter().map(|&x| x as f32 / 32768.));
        if !self.started {
            if self.input.is_empty() || (!last && self.input.len() <= N / 2) {
                return Ok(out);
            }
            if self.input.len() <= N / 2 {
                self.input.resize(N / 2 + 1, 0.)
            }
            let edge: Vec<_> = self.input[1..=N / 2].iter().copied().rev().collect();
            self.input.splice(0..0, edge);
            self.started = true;
        }
        if last {
            let len = self.input.len();
            self.input.extend_from_within(len - 1 - N / 2..len - 1);
            self.input[len..].reverse();
        }
        while self.input.len() >= N {
            let k = (1 + (self.input.len() - N) / HOP).min(25);
            let result = self.model.frames(&mut self.input[..N + (k - 1) * HOP], k)?;
            for frame in result.chunks_exact(N) {
                self.ola.mix(frame, &mut out)
            }
            self.input.drain(..k * HOP);
        }
        if last {
            let remain = (base + self.due).saturating_sub(out.len());
            ensure!(remain <= N, "Invalid speaker tail");
            self.ola.emit(remain, &mut out);
            out.truncate(base + self.due);
        }
        self.due = self
            .due
            .checked_sub(out.len() - base)
            .context("Incorrect speaker alignment")?;
        ensure!(!last || self.due == 0, "Speaker tail incomplete");
        self.presence.accept(&mut out, base, last)?;
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn gated(sample: &[i16], estimate: &[i16], step: usize) -> Vec<i16> {
        let mut g = Presence::default();
        let mut emitted = Vec::new();
        for (x, y) in sample.chunks(step).zip(estimate.chunks(step)) {
            g.source.extend(x);
            let mut packet = y.to_vec();
            g.accept(&mut packet, 0, false).unwrap();
            emitted.extend(packet);
            assert!(g.delayed.len() < HISTORY * BLOCK && g.unscored.len() < BLOCK);
        }
        let base = emitted.len();
        g.accept(&mut emitted, base, true).unwrap();
        assert_eq!(emitted.len(), sample.len());
        assert!(g.source.is_empty() && g.delayed.is_empty());
        emitted
    }
    #[test]
    fn presence_rejects_residuals_and_bursts() {
        let input = vec![800; BLOCK * 23 + 73];
        let mut weak = vec![100; input.len()];
        weak[BLOCK * 3..BLOCK * 12].fill(780);
        assert!(gated(&input, &weak, 97).iter().all(|&v| v == 0));
        let unrelated: Vec<_> = (0..input.len())
            .map(|i| if i % 2 == 0 { -800 } else { 800 })
            .collect();
        assert!(gated(&input, &unrelated, 381).iter().all(|&v| v == 0));
    }
    #[test]
    fn presence_preserves_soft_onsets_duration_and_final_partial_block() {
        let soft: Vec<_> = (0..BLOCK * 20 + 123)
            .map(|i| if i % 2 == 0 { -60 } else { 60 })
            .collect();
        for step in [1, 639, 1600, RATE] {
            assert_eq!(gated(&soft, &soft, step), soft);
        }
        let mut g = Presence::default();
        let mut packet = vec![6; 9];
        g.source.extend([1; 5]);
        packet.extend([1; 5]);
        g.accept(&mut packet, 9, true).unwrap();
        assert_eq!(&packet[..9], &[6; 9]);
        assert_eq!(&packet[9..], &[0; 5]);
    }
    #[test]
    fn presence_closes_and_reopens_without_losing_time() {
        let input = vec![800; BLOCK * 75];
        let mut estimate = input.clone();
        estimate[BLOCK * 15..BLOCK * 58].fill(40);
        let out = gated(&input, &estimate, 383);
        assert_eq!(&out[..BLOCK * 15], &input[..BLOCK * 15]);
        assert!(out[BLOCK * 33..BLOCK * 48].iter().all(|&v| v == 0));
        assert_eq!(&out[BLOCK * 58..], &input[BLOCK * 58..]);
        assert_eq!(out, gated(&input, &estimate, 8000));
    }

    #[test]
    fn overlap_add_normalizes_and_preserves_amplitude() {
        let mut ola = Synthesis::new();
        let frame = ola.power.map(|w| -w * 0.5);
        let mut audio = Vec::new();
        for _ in 0..9 {
            ola.mix(&frame, &mut audio)
        }
        assert_eq!(audio.len(), HOP * 7);
        assert!(audio.iter().all(|&x| x == 8192));
    }
}
