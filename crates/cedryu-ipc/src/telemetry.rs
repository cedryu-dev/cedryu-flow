// SPDX-License-Identifier: Apache-2.0
use core::cell::UnsafeCell;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{compiler_fence, AtomicU32, Ordering};
use std::path::PathBuf;

pub const TELEMETRY_FLAG_ACTIVE: u16   = 1 << 0;
pub const TELEMETRY_FLAG_VRR: u16      = 1 << 1;
pub const TELEMETRY_FLAG_ANTILAG: u16  = 1 << 2;
pub const TELEMETRY_FLAG_ECO: u16      = 1 << 3;
pub const TELEMETRY_FLAG_OSD: u16      = 1 << 4;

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
