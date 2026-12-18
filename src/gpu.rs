//! Use NVML rather than cudaMemGetInfo's WDDM allocation budget for display.
//! Allocated, free and driver-reserved bytes are reported separately.
use libloading::Library;
#[cfg(windows)]
use std::path::PathBuf;
use std::sync::OnceLock;

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub struct Memory {
    version: u32,
    pub total: u64,
    pub reserved: u64,
    pub free: u64,
    pub used: u64,
}
type Init = unsafe extern "C" fn() -> i32;
type ByIndex = unsafe extern "C" fn(u32, *mut usize) -> i32;
type MemInfo = unsafe extern "C" fn(usize, *mut Memory) -> i32;
struct Nvml {
    handle: usize,
    memory: MemInfo,
    _dll: Library,
}
impl Nvml {
    fn load() -> Option<Self> {
        // This build targets the single display GPU. Fall back to the CUDA
        // engine's report when a custom visibility mapping is in effect.
        if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|v| v != "0") {
            return None;
        }
        #[cfg(windows)]
        let path = PathBuf::from(std::env::var_os("SystemRoot")?).join("System32/nvml.dll");
        #[cfg(not(windows))]
        let path = "libnvidia-ml.so.1";
        // SAFETY: nvml.h (CUDA 13.5). The handle is opaque and the library is
        // held for the lifetime of the process, including across idle unloads.
        unsafe {
            let dll = Library::new(path).ok()?;
            let init = *dll.get::<Init>(b"nvmlInit_v2\0").ok()?;
            let by_index = *dll
                .get::<ByIndex>(b"nvmlDeviceGetHandleByIndex_v2\0")
                .ok()?;
            let memory = *dll.get::<MemInfo>(b"nvmlDeviceGetMemoryInfo_v2\0").ok()?;
            let mut handle = 0;
            if init() != 0 || by_index(0, &mut handle) != 0 || handle == 0 {
                return None;
            }
            Some(Self {
                handle,
                memory,
                _dll: dll,
            })
        }
    }
}
pub fn memory() -> Option<Memory> {
    static INSTANCE: OnceLock<Option<Nvml>> = OnceLock::new();
    let nvml = INSTANCE.get_or_init(Nvml::load).as_ref()?;
    let mut info = Memory {
        version: (2 << 24) | std::mem::size_of::<Memory>() as u32,
        ..Memory::default()
    };
    if unsafe { (nvml.memory)(nvml.handle, &mut info) } == 0
        && info.total > 0
        && info.total >= info.free
        && info.total >= info.used
    {
        Some(info)
    } else {
        None
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn memory_abi() {
        assert_eq!(std::mem::size_of::<super::Memory>(), 40);
    }
}
