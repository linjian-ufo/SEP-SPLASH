//! CUDA resources stay on one lazily started, bounded worker. Queued audio is
//! never logged, serialized into a model prompt, or passed to a text decoder.
use super::{Features, MAX_SAMPLES, Noise, WIDTH};
use anyhow::{Context, Result, bail, ensure};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::{
    ffi::c_void,
    io::Read,
    path::PathBuf,
    ptr::NonNull,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    time::{Duration, Instant},
};
use tokio::sync::oneshot;

type Ptr = *mut c_void;
type Open = unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> Ptr;
type Encode = unsafe extern "C" fn(
    Ptr,
    *const i16,
    usize,
    *mut u16,
    usize,
    *mut i32,
    i32,
    *mut u8,
    usize,
) -> i32;
type Close = unsafe extern "C" fn(Ptr);

const PACK_BYTES: usize = 945_207_968;
const MAX_ROWS: usize = 512;
const FILE: &str = "qwen4-direct-audio.bin";
const HEADER: &[u8; 8] = b"SPLAUD03";

fn path() -> Result<PathBuf> {
    if let Some(name) = std::env::var_os("SPLASH_AUDIO_MODEL") {
        let p = PathBuf::from(name);
        ensure!(p.is_absolute(), "SPLASH_AUDIO_MODEL must be absolute");
        return Ok(p);
    }
    Ok(crate::config::home()?.join("media-tools").join(FILE))
}
pub(super) fn installed() -> bool {
    path()
        .ok()
        .and_then(|p| p.metadata().ok())
        .is_some_and(|st| st.is_file() && st.len() == PACK_BYTES as u64)
}
fn validate(data: &[u8]) -> Result<()> {
    ensure!(
        data.len() == PACK_BYTES && &data[..8] == HEADER,
        "Incompatible audio adapter"
    );
    for (field, expected) in data[8..24]
        .chunks_exact(4)
        .zip([16000_u32, 25056, 528, 2048])
    {
        ensure!(
            field == expected.to_le_bytes(),
            "Incorrect audio adapter dimensions"
        );
    }
    ensure!(
        data[24..32] == (PACK_BYTES as u64).to_le_bytes(),
        "Incorrect audio adapter length"
    );
    ensure!(
        Sha256::digest(&data[64..])[..] == data[32..64],
        "Audio adapter checksum mismatch"
    );
    Ok(())
}
fn fail(msg: &[u8]) -> anyhow::Error {
    let end = msg.iter().position(|v| *v == 0).unwrap_or(msg.len());
    anyhow::anyhow!("Direct audio: {}", String::from_utf8_lossy(&msg[..end]))
}

struct Adapter {
    _library: Library,
    ctx: NonNull<c_void>,
    encode: Encode,
    close: Close,
}
impl Adapter {
    fn open() -> Result<Self> {
        let src = std::fs::File::open(path()?).context("Missing local qwen4-direct-audio.bin")?;
        ensure!(
            src.metadata()?.len() == PACK_BYTES as u64,
            "Incompatible direct audio adapter"
        );
        let mut data = Vec::with_capacity(PACK_BYTES + 1);
        src.take((PACK_BYTES + 1) as u64).read_to_end(&mut data)?;
        validate(&data)?;
        let mut msg = [0_u8; 512];
        // SAFETY: Load only the same library as the model runtime. The current ABI copies
        // the verified pack to the GPU before returning. No borrowed data escapes.
        unsafe {
            let library = Library::new(
                crate::config::home()?.join(libloading::library_filename("splash_cuda")),
            )?;
            let abi = library.get::<unsafe extern "C" fn() -> i32>(b"splash_abi\0")?;
            ensure!(abi() == crate::cuda::ABI, "Mismatched CUDA audio library");
            let new = *library.get::<Open>(b"splash_audio_open\0")?;
            let encode = *library.get::<Encode>(b"splash_audio_encode\0")?;
            let close = *library.get::<Close>(b"splash_audio_close\0")?;
            let ctx = NonNull::new(new(data.as_ptr(), data.len(), msg.as_mut_ptr(), msg.len()))
                .ok_or_else(|| fail(&msg))?;
            Ok(Self {
                _library: library,
                ctx,
                encode,
                close,
            })
        }
    }
    fn run(&mut self, pcm: &[i16], noise: Noise, load_ms: f64) -> Result<Option<Features>> {
        ensure!(
            (1..=MAX_SAMPLES).contains(&pcm.len()),
            "Expected up to 30 seconds of audio"
        );
        let now = Instant::now();
        let mut msg = [0_u8; 512];
        let mut modality = 0;
        let mut data = vec![0u16; WIDTH * (pcm.len() / 960 + 6).min(MAX_ROWS)];
        // SAFETY: All buffers outlive the synchronous call. The native code
        // checks the sample and destination lengths in elements, not bytes.
        let rows = unsafe {
            (self.encode)(
                self.ctx.as_ptr(),
                pcm.as_ptr(),
                pcm.len(),
                data.as_mut_ptr(),
                data.len(),
                &mut modality,
                noise as i32,
                msg.as_mut_ptr(),
                msg.len(),
            )
        };
        if rows < 0 {
            return Err(fail(&msg));
        }
        if rows == 0 {
            return Ok(None);
        }
        ensure!(
            rows as usize <= data.len() / WIDTH,
            "Invalid direct audio size"
        );
        let kind = match modality {
            1 => "speech",
            2 => "sound",
            3 => "mixed",
            _ => bail!("Invalid acoustic modality"),
        };
        data.truncate(rows as usize * WIDTH);
        ensure!(
            data.iter().all(|v| v & 0x7f80 != 0x7f80),
            "Non-finite audio features"
        );
        Ok(Some(Features {
            turns: Vec::new(),
            data,
            kind,
            samples: pcm.len(),
            noise,
            load_ms,
            encode_ms: super::ms(now),
        }))
    }
}
impl Drop for Adapter {
    fn drop(&mut self) {
        // SAFETY: owned exclusively by this thread. Library outlives this call.
        unsafe { (self.close)(self.ctx.as_ptr()) }
    }
}

enum Work {
    Run(
        Option<Vec<i16>>,
        Noise,
        oneshot::Sender<Result<Option<Features>>>,
    ),
    Release(oneshot::Sender<()>),
}
static WORKER: OnceLock<std::io::Result<SyncSender<Work>>> = OnceLock::new();
static RESIDENT: AtomicBool = AtomicBool::new(false);
pub(super) fn resident() -> bool {
    RESIDENT.load(Ordering::Acquire)
}

fn worker(rx: mpsc::Receiver<Work>) {
    let mut model = None;
    loop {
        let work = match rx.recv_timeout(Duration::from_secs(20)) {
            Ok(v) => v,
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {
                model = None;
                RESIDENT.store(false, Ordering::Release);
                continue;
            }
        };
        match work {
            Work::Release(done) => {
                model = None;
                RESIDENT.store(false, Ordering::Release);
                let _ = done.send(());
            }
            Work::Run(samples, noise, reply) => {
                if reply.is_closed() {
                    continue;
                }
                let result = (|| {
                    let start = Instant::now();
                    let mut load_ms = 0.0;
                    if model.is_none() {
                        model = Some(Adapter::open()?);
                        load_ms = super::ms(start);
                        RESIDENT.store(true, Ordering::Release);
                    }
                    if let Some(pcm) = samples {
                        model.as_mut().unwrap().run(&pcm, noise, load_ms)
                    } else {
                        Ok(None)
                    }
                })();
                if result.is_err() {
                    model = None;
                    RESIDENT.store(false, Ordering::Release);
                }
                let _ = reply.send(result);
            }
        }
    }
}
pub(super) async fn encode(pcm: Option<Vec<i16>>, noise: Noise) -> Result<Option<Features>> {
    let tx = WORKER
        .get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel(3);
            std::thread::Builder::new()
                .name("direct-audio".into())
                .spawn(move || worker(rx))?;
            Ok(tx)
        })
        .as_ref()
        .map_err(|_| anyhow::anyhow!("Audio worker unavailable"))?;
    let (reply, result) = oneshot::channel();
    tx.try_send(Work::Run(pcm, noise, reply))
        .map_err(|_| anyhow::anyhow!("Audio queue is busy"))?;
    result.await.context("Audio worker stopped")?
}
pub(crate) async fn release() {
    if let Some(Ok(tx)) = WORKER.get() {
        let (reply, done) = oneshot::channel();
        if tx.try_send(Work::Release(reply)).is_ok() {
            let _ = done.await;
        }
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn rejects_invalid_pack_before_cuda() {
        for bytes in [&[][..], &[0_u8; 64], &b"SPLAUD03"[..]] {
            assert!(super::validate(bytes).is_err());
        }
    }
}
