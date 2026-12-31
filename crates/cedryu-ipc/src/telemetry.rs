// SPDX-License-Identifier: Apache-2.0
use core::cell::UnsafeCell;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{compiler_fence, AtomicU32, Ordering};
use std::path::{Path, PathBuf};

pub const TELEMETRY_FLAG_ACTIVE: u16 = 1 << 0;
pub const TELEMETRY_FLAG_VRR: u16 = 1 << 1;
pub const TELEMETRY_FLAG_ANTILAG: u16 = 1 << 2;
pub const TELEMETRY_FLAG_ECO: u16 = 1 << 3;
pub const TELEMETRY_FLAG_OSD: u16 = 1 << 4;

pub const EXT_FLAG_BLIT: u8 = 1 << 0;
pub const EXT_FLAG_HAS_EXT: u8 = 1 << 1;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExtTelemetry {
    pub frames: u32,
    pub fallbacks: u32,
    pub pace_delay_us: u32,
    pub width: u16,
    pub height: u16,
    pub present_mode: u8,
    pub blit: bool,
    pub flow_scale_x100: u16,
    pub heartbeat_sec: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TelemetrySnapshot {
    pub profile_id: u8,
    pub multiplier: u8,
    pub flags: u16,
    pub src_fps_x10: u32,
    pub out_fps_x10: u32,
    pub pass12_us: u32,
    pub pass3_vblank_us: u32,
    pub vram_kb: u32,
    pub gpu_load_pct: u32,
    pub locale_bcp47: [u8; 8],
    pub reserved: [u8; 24],
}

impl Default for TelemetrySnapshot {
    fn default() -> Self {
        Self {
            profile_id: 0,
            multiplier: 2,
            flags: TELEMETRY_FLAG_OSD,
            src_fps_x10: 0,
            out_fps_x10: 0,
            pass12_us: 0,
            pass3_vblank_us: 0,
            vram_kb: 0,
            gpu_load_pct: 0,
            locale_bcp47: *b"en\0\0\0\0\0\0",
            reserved: [0u8; 24],
        }
    }
}

impl TelemetrySnapshot {
    pub fn set_ext(&mut self, ext: ExtTelemetry) {
        self.reserved[0..4].copy_from_slice(&ext.frames.to_le_bytes());
        self.reserved[4..8].copy_from_slice(&ext.fallbacks.to_le_bytes());
        self.reserved[8..12].copy_from_slice(&ext.pace_delay_us.to_le_bytes());
        self.reserved[12..14].copy_from_slice(&ext.width.to_le_bytes());
        self.reserved[14..16].copy_from_slice(&ext.height.to_le_bytes());
        self.reserved[16] = ext.present_mode;
        self.reserved[17] = EXT_FLAG_HAS_EXT | if ext.blit { EXT_FLAG_BLIT } else { 0 };
        self.reserved[18..20].copy_from_slice(&ext.flow_scale_x100.to_le_bytes());
        self.reserved[20..24].copy_from_slice(&ext.heartbeat_sec.to_le_bytes());
    }

    pub fn ext(&self) -> ExtTelemetry {
        let r = &self.reserved;
        ExtTelemetry {
            frames: u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
            fallbacks: u32::from_le_bytes([r[4], r[5], r[6], r[7]]),
            pace_delay_us: u32::from_le_bytes([r[8], r[9], r[10], r[11]]),
            width: u16::from_le_bytes([r[12], r[13]]),
            height: u16::from_le_bytes([r[14], r[15]]),
            present_mode: r[16],
            blit: (r[17] & EXT_FLAG_BLIT) != 0,
            flow_scale_x100: u16::from_le_bytes([r[18], r[19]]),
            heartbeat_sec: u32::from_le_bytes([r[20], r[21], r[22], r[23]]),
        }
    }

    pub fn has_ext(&self) -> bool {
        (self.reserved[17] & EXT_FLAG_HAS_EXT) != 0
    }

    pub fn locale_str(&self) -> &str {
        let end = self
            .locale_bcp47
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.locale_bcp47.len());
        core::str::from_utf8(&self.locale_bcp47[..end]).unwrap_or("en")
    }
}

#[repr(C, align(64))]
pub struct SharedTelemetryBuffer {
    pub seq: AtomicU32,
    payload: UnsafeCell<TelemetrySnapshot>,
}

unsafe impl Sync for SharedTelemetryBuffer {}
unsafe impl Send for SharedTelemetryBuffer {}

impl Default for SharedTelemetryBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedTelemetryBuffer {
    pub const fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            payload: UnsafeCell::new(TelemetrySnapshot {
                profile_id: 0,
                multiplier: 2,
                flags: TELEMETRY_FLAG_OSD,
                src_fps_x10: 0,
                out_fps_x10: 0,
                pass12_us: 0,
                pass3_vblank_us: 0,
                vram_kb: 0,
                gpu_load_pct: 0,
                locale_bcp47: *b"en\0\0\0\0\0\0",
                reserved: [0u8; 24],
            }),
        }
    }

    pub fn publish(&self, snap: &TelemetrySnapshot) {
        let s0 = self.seq.load(Ordering::Relaxed);
        let odd = (s0 | 1).wrapping_add(if (s0 & 1) != 0 { 2 } else { 0 });
        self.seq.store(odd, Ordering::Release);
        compiler_fence(Ordering::AcqRel);

        unsafe {
            write_volatile(self.payload.get(), *snap);
        }

        compiler_fence(Ordering::AcqRel);
        self.seq.store(odd.wrapping_add(1), Ordering::Release);
    }

    pub fn read_consistent(&self, max_spins: usize) -> Option<TelemetrySnapshot> {
        for _ in 0..max_spins.max(1) {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            compiler_fence(Ordering::AcqRel);
            let snap = unsafe { read_volatile(self.payload.get()) };
            compiler_fence(Ordering::AcqRel);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return Some(snap);
            }
            core::hint::spin_loop();
        }
        None
    }
}

/// Windows Named Shared Memory object path for 64-byte Seqlock cross-process telemetry.
pub const WINDOWS_TELEMETRY_SHM_NAME: &str = "Local\\CedryuFlowTelemetryShm";

/// Encode a Rust string slice as a null-terminated UTF-16 buffer for Win32 `*W` APIs.
pub fn encode_win32_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(core::iter::once(0)).collect()
}

pub fn runtime_telemetry_path() -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join("cedryuflow_telemetry.shm")
}

pub fn runtime_socket_path() -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join("cedryuflow.sock")
}

#[cfg(unix)]
pub struct TelemetryMmap {
    ptr: *mut SharedTelemetryBuffer,
}

#[cfg(unix)]
unsafe impl Send for TelemetryMmap {}
#[cfg(unix)]
unsafe impl Sync for TelemetryMmap {}

#[cfg(unix)]
impl TelemetryMmap {
    pub fn open_rw() -> std::io::Result<Self> {
        Self::open_rw_at(&runtime_telemetry_path())
    }

    pub fn open_ro() -> std::io::Result<Self> {
        Self::open_ro_at(&runtime_telemetry_path())
    }

    pub fn open_rw_at(path: &Path) -> std::io::Result<Self> {
        use std::fs::OpenOptions;
        use std::os::unix::fs::OpenOptionsExt;
        use std::os::unix::io::AsRawFd;

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(path)?;
        let need = core::mem::size_of::<SharedTelemetryBuffer>();
        if file.metadata()?.len() < need as u64 {
            file.set_len(need as u64)?;
        }
        let mapped = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                need,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            ptr: mapped.cast::<SharedTelemetryBuffer>(),
        })
    }

    pub fn open_ro_at(path: &Path) -> std::io::Result<Self> {
        use std::fs::OpenOptions;
        use std::os::unix::io::AsRawFd;

        let file = OpenOptions::new().read(true).open(path)?;
        let need = core::mem::size_of::<SharedTelemetryBuffer>();
        if file.metadata()?.len() < need as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "telemetry shm smaller than 64 bytes",
            ));
        }
        let mapped = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                need,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            ptr: mapped.cast::<SharedTelemetryBuffer>(),
        })
    }

    pub fn publish(&self, snap: &TelemetrySnapshot) {
        unsafe {
            (*self.ptr).publish(snap);
        }
    }

    pub fn read_consistent(&self, max_spins: usize) -> Option<TelemetrySnapshot> {
        unsafe { (*self.ptr).read_consistent(max_spins) }
    }
}

#[cfg(unix)]
impl Drop for TelemetryMmap {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(
                self.ptr.cast::<libc::c_void>(),
                core::mem::size_of::<SharedTelemetryBuffer>(),
            );
        }
    }
}

#[cfg(windows)]
pub struct TelemetryMmap {
    handle: *mut core::ffi::c_void,
    ptr: *mut SharedTelemetryBuffer,
}

#[cfg(windows)]
unsafe impl Send for TelemetryMmap {}
#[cfg(windows)]
unsafe impl Sync for TelemetryMmap {}

#[cfg(windows)]
impl TelemetryMmap {
    pub fn open_rw() -> std::io::Result<Self> {
        Self::open_named(WINDOWS_TELEMETRY_SHM_NAME, true)
    }

    pub fn open_ro() -> std::io::Result<Self> {
        Self::open_named(WINDOWS_TELEMETRY_SHM_NAME, false)
    }

    pub fn open_rw_at(path: &Path) -> std::io::Result<Self> {
        let name = path
            .to_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(WINDOWS_TELEMETRY_SHM_NAME);
        Self::open_named(name, true)
    }

    pub fn open_ro_at(path: &Path) -> std::io::Result<Self> {
        let name = path
            .to_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(WINDOWS_TELEMETRY_SHM_NAME);
        Self::open_named(name, false)
    }

    fn open_named(name: &str, writable: bool) -> std::io::Result<Self> {
        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileMappingW(
                h_file: *mut core::ffi::c_void,
                lp_file_mapping_attributes: *const core::ffi::c_void,
                fl_protect: u32,
                dw_maximum_size_high: u32,
                dw_maximum_size_low: u32,
                lp_name: *const u16,
            ) -> *mut core::ffi::c_void;
            fn OpenFileMappingW(
                dw_desired_access: u32,
                b_inherit_handle: i32,
                lp_name: *const u16,
            ) -> *mut core::ffi::c_void;
            fn MapViewOfFile(
                h_file_mapping_object: *mut core::ffi::c_void,
                dw_desired_access: u32,
                dw_file_offset_high: u32,
                dw_file_offset_low: u32,
                dw_number_of_bytes_to_map: usize,
            ) -> *mut core::ffi::c_void;
            fn CloseHandle(h_object: *mut core::ffi::c_void) -> i32;
        }

        const INVALID_HANDLE_VALUE: *mut core::ffi::c_void = (-1isize) as *mut core::ffi::c_void;
        const PAGE_READWRITE: u32 = 0x04;
        const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
        const FILE_MAP_READ: u32 = 0x0004;

        let wide = encode_win32_wide(name);
        let need = core::mem::size_of::<SharedTelemetryBuffer>();
        let handle = unsafe {
            if writable {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    core::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    need as u32,
                    wide.as_ptr(),
                )
            } else {
                OpenFileMappingW(FILE_MAP_READ, 0, wide.as_ptr())
            }
        };
        if handle.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let access = if writable { FILE_MAP_ALL_ACCESS } else { FILE_MAP_READ };
        let view = unsafe { MapViewOfFile(handle, access, 0, 0, need) };
        if view.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe {
                let _ = CloseHandle(handle);
            }
            return Err(err);
        }
        Ok(Self {
            handle,
            ptr: view.cast::<SharedTelemetryBuffer>(),
        })
    }

    pub fn publish(&self, snap: &TelemetrySnapshot) {
        unsafe {
            (*self.ptr).publish(snap);
        }
    }

    pub fn read_consistent(&self, max_spins: usize) -> Option<TelemetrySnapshot> {
        unsafe { (*self.ptr).read_consistent(max_spins) }
    }
}

#[cfg(windows)]
impl Drop for TelemetryMmap {
    fn drop(&mut self) {
        #[link(name = "kernel32")]
        extern "system" {
            fn UnmapViewOfFile(lp_base_address: *const core::ffi::c_void) -> i32;
            fn CloseHandle(h_object: *mut core::ffi::c_void) -> i32;
        }
        unsafe {
            let _ = UnmapViewOfFile(self.ptr.cast::<core::ffi::c_void>());
            let _ = CloseHandle(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ext_telemetry_roundtrip_inside_reserved() {
        let mut snap = TelemetrySnapshot::default();
        let ext = ExtTelemetry {
            frames: 480,
            fallbacks: 0,
            pace_delay_us: 3420,
            width: 1280,
            height: 720,
            present_mode: 2,
            blit: false,
            flow_scale_x100: 50,
            heartbeat_sec: 1_766_680_000,
        };
        snap.set_ext(ext);
        assert!(snap.has_ext());
        assert_eq!(snap.ext(), ext);
    }

    #[cfg(unix)]
    #[test]
    fn mmap_cross_handle_seqlock_roundtrip() {
        let path = std::env::temp_dir().join(format!("cedryu_shm_test_{}.shm", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let writer = TelemetryMmap::open_rw_at(&path).expect("open rw shm");
        let reader = TelemetryMmap::open_ro_at(&path).expect("open ro shm");
        let snap = TelemetrySnapshot {
            profile_id: 2,
            multiplier: 2,
            src_fps_x10: 300,
            out_fps_x10: 600,
            vram_kb: 18616,
            ..TelemetrySnapshot::default()
        };
        writer.publish(&snap);
        assert_eq!(reader.read_consistent(8), Some(snap));
        drop(reader);
        drop(writer);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn win32_named_shm_wide_encoding_is_null_terminated() {
        let wide = encode_win32_wide(WINDOWS_TELEMETRY_SHM_NAME);
        assert_eq!(wide.last().copied(), Some(0));
        assert_eq!(wide.len(), WINDOWS_TELEMETRY_SHM_NAME.len() + 1);
    }
}
