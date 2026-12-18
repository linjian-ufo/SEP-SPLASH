//! The library and its engine live on the dedicated inference thread. Only the opaque
//! cancellation flag is sendable. Rust copies callback bytes before returning to CUDA.
use crate::budget::{self, Budget, Fit, Round};
use crate::config::home;
use anyhow::{Context, Result, bail, ensure};
use libloading::Library;
use serde_json::Value;
use std::cell::UnsafeCell;
use std::{
    ffi::{CString, c_char, c_void},
    ptr::NonNull,
    sync::Arc,
};
type Observer = unsafe extern "C" fn(Ptr, *const Round, *mut Fit);
type Bind = unsafe extern "C" fn(Ptr, Observer, *const Fit);

pub(crate) const ABI: i32 = 7;
type Ptr = *mut c_void;
type Callback = unsafe extern "C" fn(Ptr, i32, *const u8, usize) -> i32;
type Open = unsafe extern "C" fn(*const u8, usize, Callback, Ptr) -> Ptr;
// Mirrors seppia::serve::VideoPair. Pointers borrow the scheduler's
// immutable RGB buffers only for the duration of one synchronous FFI call.
#[repr(C)]
struct VideoPair {
    rgb: *const u8,
    bytes: usize,
    width: u32,
    height: u32,
    clip: u32,
    midpoint_ms: u32,
}
const _: () = assert!(std::mem::size_of::<VideoPair>() == 32);
type Run = unsafe extern "C" fn(
    Ptr,
    *const c_char,
    *const u8,
    usize,
    Ptr,
    Callback,
    Ptr,
    *const VideoPair,
    usize,
    *const u16,
    usize,
    *const u32,
    usize,
);
type Release = unsafe extern "C" fn(Ptr);
pub struct LibraryApi {
    _lib: Library,
    open: Open,
    run: Run,
    close: Release,
    bind: Bind,
    new_flag: unsafe extern "C" fn() -> Ptr,
    cancel: Release,
    free: Release,
}
impl LibraryApi {
    pub fn load() -> Result<Arc<Self>> {
        let path = home()?.join(libloading::library_filename("splash_cuda"));
        // SAFETY: private versioned ABI built by native/bridge.cpp, resolved from the executable directory.
        unsafe {
            let lib = Library::new(&path).with_context(|| {
                format!(
                    "Cannot load {}. Check the dynamic loader path, cuBLASLt and the C++ runtime.",
                    path.display()
                )
            })?;
            let abi = lib.get::<unsafe extern "C" fn() -> i32>(b"splash_abi\0")?;
            ensure!(
                abi() == ABI,
                "The CUDA engine and application use different ABI versions"
            );
            Ok(Arc::new(Self {
                bind: *lib.get(b"splash_bind\0")?,
                open: *lib.get(b"splash_open\0")?,
                run: *lib.get(b"splash_run\0")?,
                close: *lib.get(b"splash_close\0")?,
                new_flag: *lib.get(b"splash_flag\0")?,
                cancel: *lib.get(b"splash_abort\0")?,
                free: *lib.get(b"splash_free_flag\0")?,
                _lib: lib,
            }))
        }
    }
    pub fn flag(self: &Arc<Self>) -> Result<Arc<Flag>> {
        let ptr = NonNull::new(unsafe { (self.new_flag)() })
            .context("Could not allocate the cancellation flag")?;
        Ok(Arc::new(Flag {
            ptr,
            lib: self.clone(),
        }))
    }
    pub fn open(self: &Arc<Self>, config: Value) -> Result<(Engine, Value)> {
        let buf = serde_json::to_vec(&config)?;
        let mut output = Vec::new();
        let mut collect = |_: i32, data: &[u8]| {
            output.extend_from_slice(data);
            true
        };
        let mut ctx = ContextFn(&mut collect);
        let ptr = unsafe { (self.open)(buf.as_ptr(), buf.len(), emit, ctx.as_ptr()) };
        let Some(ptr) = NonNull::new(ptr) else {
            bail!("{}", String::from_utf8_lossy(&output))
        };
        let budget = Budget::new(
            config["calibration"] == true,
            config["min_rows"].as_i64().unwrap_or(4) as i32,
            config["current_budget"] == true,
            config["budget_scale"].as_f64().unwrap_or(1.) as f32,
            config["step_table"] == true,
        );
        let fit = budget.initial();
        let engine = Engine {
            ptr,
            lib: self.clone(),
            budget: Box::new(UnsafeCell::new(budget)),
        };
        unsafe {
            (self.bind)(engine.budget.get().cast(), budget::observe, &fit);
        }
        Ok((engine, serde_json::from_slice(&output)?))
    }
}
pub struct Flag {
    ptr: NonNull<c_void>,
    lib: Arc<LibraryApi>,
}
// SAFETY: the only concurrent operation is store(true) on C++ std::atomic<bool>.
// The worker holds an Arc during generate, so the last drop cannot race native reads.
unsafe impl Send for Flag {}
unsafe impl Sync for Flag {}
impl Flag {
    pub fn abort(&self) {
        unsafe { (self.lib.cancel)(self.ptr.as_ptr()) }
    }
}
impl Drop for Flag {
    fn drop(&mut self) {
        unsafe { (self.lib.free)(self.ptr.as_ptr()) }
    }
}
pub struct Engine {
    ptr: NonNull<c_void>,
    lib: Arc<LibraryApi>,
    budget: Box<UnsafeCell<Budget>>,
}
type Sink<'a> = dyn FnMut(i32, &[u8]) -> bool + 'a;
struct ContextFn<'a>(&'a mut Sink<'a>);
impl ContextFn<'_> {
    fn as_ptr(&mut self) -> Ptr {
        self as *mut _ as Ptr
    }
}
unsafe extern "C" fn emit(p: Ptr, kind: i32, bytes: *const u8, n: usize) -> i32 {
    // The native API is synchronous. No context or slice is retained by either side.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let cb = unsafe { &mut *(p as *mut ContextFn<'_>) };
        let data = if n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(bytes, n) }
        };
        (cb.0)(kind, data) as i32
    }))
    .unwrap_or(0)
}
impl Engine {
    pub fn call(
        &mut self,
        mode: &str,
        body: &[u8],
        cancel: &Flag,
        media: &crate::video::Prepared,
        mut sink: impl FnMut(i32, &[u8]) -> bool,
    ) {
        let mode = CString::new(mode).expect("static verb");
        let mut pairs = Vec::new();
        for (clip, v) in media.clips.iter().enumerate() {
            let bytes = v.width * v.height * 6;
            debug_assert_eq!(v.pixels.len(), bytes * v.stamps.len());
            for (rgb, &midpoint_ms) in v.pixels.chunks_exact(bytes).zip(&v.stamps) {
                pairs.push(VideoPair {
                    rgb: rgb.as_ptr(),
                    bytes,
                    width: v.width as u32,
                    height: v.height as u32,
                    clip: clip as u32,
                    midpoint_ms,
                });
            }
        }
        let mut ctx = ContextFn(&mut sink);
        unsafe {
            (self.lib.run)(
                self.ptr.as_ptr(),
                mode.as_ptr(),
                body.as_ptr(),
                body.len(),
                cancel.ptr.as_ptr(),
                emit,
                ctx.as_ptr(),
                pairs.as_ptr(),
                pairs.len(),
                media
                    .audio
                    .as_ref()
                    .map_or(std::ptr::null(), |v| v.data.as_ptr()),
                media.audio.as_ref().map_or(0, |v| v.rows()),
                media
                    .audio
                    .as_ref()
                    .map_or(std::ptr::null(), |v| v.turns.as_ptr()),
                media.audio.as_ref().map_or(0, |v| v.turns.len()),
            )
        }
    }
    pub fn stats(&mut self) -> Result<Value> {
        let flag = self.lib.flag()?;
        let mut out = Vec::new();
        self.call(
            "stats",
            b"{}",
            &flag,
            &crate::video::Prepared::default(),
            |_, b| {
                out.extend_from_slice(b);
                true
            },
        );
        let mut v: Value = serde_json::from_slice(&out)?;
        v["splash"]["verify_budget"] = self.budget.get_mut().stats();
        Ok(v)
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { (self.lib.close)(self.ptr.as_ptr()) }
    }
}
