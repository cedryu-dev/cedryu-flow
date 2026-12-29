// SPDX-License-Identifier: Apache-2.0
//! X11 DRI3 capture, Optimus cross-GPU tiling/memory fallback, and DMA-BUF explicit sync export.

use crate::display::{
    BackendKind, CaptureError, CapturedFrame, DisplayBackend, SyncPrimitive, TransferPath,
};

pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// Linux `_IOWR('b', 2, struct dma_buf_export_sync_file)` (8-byte payload).
pub const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: u64 = 0xC008_6202;
pub const DMA_BUF_SYNC_READ: u32 = 1 << 0;
pub const LINUX_ENOTTY: i32 = 25;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DmaBufExportSyncFile {
    flags: u32,
    fd: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimusNegotiation {
    pub transfer_path: TransferPath,
    pub memory_type_bits: u32,
}

/// Negotiate cross-GPU (e.g., Intel iGPU -> NVIDIA dGPU) DMA-BUF import path.
///
/// 1. Intersect `fd_memory_type_bits & image_memory_type_bits`; if 0, fall back to Host Staging ring.
/// 2. If dGPU supports source tiling modifier, keep native zero-copy DMA-BUF.
/// 3. Else if dGPU supports `DRM_FORMAT_MOD_LINEAR`, fall back to linear DMA-BUF.
/// 4. Otherwise fall back to Host Staging ring.
pub fn negotiate_optimus_transfer(
    src_modifier: u64,
    dgpu_supported_modifiers: &[u64],
    fd_memory_type_bits: u32,
    image_memory_type_bits: u32,
) -> OptimusNegotiation {
    let common_bits = fd_memory_type_bits & image_memory_type_bits;
    if common_bits == 0 {
        return OptimusNegotiation {
            transfer_path: TransferPath::HostStagingRingFallback,
            memory_type_bits: 0,
        };
    }
    if src_modifier != DRM_FORMAT_MOD_INVALID && dgpu_supported_modifiers.contains(&src_modifier) {
        return OptimusNegotiation {
            transfer_path: TransferPath::ZeroCopyNative {
                modifier: src_modifier,
            },
            memory_type_bits: common_bits,
        };
    }
    if dgpu_supported_modifiers.contains(&DRM_FORMAT_MOD_LINEAR) {
        return OptimusNegotiation {
            transfer_path: TransferPath::LinearDmaBufFallback,
            memory_type_bits: common_bits,
        };
    }
    OptimusNegotiation {
        transfer_path: TransferPath::HostStagingRingFallback,
        memory_type_bits: common_bits,
    }
}

/// Classify `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` return value into explicit sync_file or fence fallback.
pub fn classify_sync_export_result(
    ioctl_ret: i32,
    exported_fd: i32,
    errno: Option<i32>,
) -> SyncPrimitive {
    if ioctl_ret == 0 && exported_fd >= 0 {
        return SyncPrimitive::SyncFileFd(exported_fd);
    }
    if errno == Some(LINUX_ENOTTY) {
        return SyncPrimitive::VulkanFenceFallback;
    }
    SyncPrimitive::VulkanFenceFallback
}

/// Export a Linux 6.0+ `sync_file` FD from a DMA-BUF FD for `vkImportSemaphoreFdKHR`,
/// gracefully falling back to `VulkanFenceFallback` on older kernels (`ENOTTY`).
#[cfg(target_os = "linux")]
pub fn export_dmabuf_sync_file(dmabuf_fd: i32) -> SyncPrimitive {
    if dmabuf_fd < 0 {
        return SyncPrimitive::VulkanFenceFallback;
    }
    extern "C" {
        fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
    }
    let mut payload = DmaBufExportSyncFile {
        flags: DMA_BUF_SYNC_READ,
        fd: -1,
    };
    let ret = unsafe {
        ioctl(
            dmabuf_fd as std::ffi::c_int,
            DMA_BUF_IOCTL_EXPORT_SYNC_FILE as std::ffi::c_ulong,
            &mut payload as *mut DmaBufExportSyncFile,
        )
    };
    let errno = if ret == 0 {
        None
    } else {
        std::io::Error::last_os_error().raw_os_error()
    };
    classify_sync_export_result(ret, payload.fd, errno)
}

#[cfg(not(target_os = "linux"))]
pub fn export_dmabuf_sync_file(_dmabuf_fd: i32) -> SyncPrimitive {
    SyncPrimitive::VulkanFenceFallback
}

#[derive(Debug)]
pub struct X11Dri3Backend {
    window_id: Option<u32>,
    pub last_negotiation: Option<OptimusNegotiation>,
}

impl X11Dri3Backend {
    pub fn new(window_id: Option<u32>) -> Self {
        Self {
            window_id,
            last_negotiation: None,
        }
    }

    pub fn bind_window(&mut self, window_id: u32) {
        self.window_id = Some(window_id);
    }
}

impl DisplayBackend for X11Dri3Backend {
    fn kind(&self) -> BackendKind {
        BackendKind::X11Dri3
    }

    fn name(&self) -> &'static str {
        "X11 Composite + DRI3 (Optimus-Safe)"
    }

    fn is_connected(&self) -> bool {
        self.window_id.is_some()
    }

    fn supports_hdr(&self) -> bool {
        false
    }

    fn acquire_frame(&mut self) -> Result<CapturedFrame, CaptureError> {
        if self.window_id.is_none() {
            return Err(CaptureError::NotConnected);
        }
        Err(CaptureError::NoNewFrame)
    }

    fn release_frame(&mut self, _frame: CapturedFrame) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimus_zero_intersection_falls_back_to_host_staging() {
        let neg = negotiate_optimus_transfer(0x0100_0001, &[0x0100_0001, DRM_FORMAT_MOD_LINEAR], 0b0010, 0b0100);
        assert_eq!(neg.transfer_path, TransferPath::HostStagingRingFallback);
        assert_eq!(neg.memory_type_bits, 0);
    }

    #[test]
    fn optimus_incompatible_tiling_falls_back_to_linear_dmabuf() {
        let intel_x_tiled = 0x0100_0000_0000_0001;
        let neg = negotiate_optimus_transfer(intel_x_tiled, &[DRM_FORMAT_MOD_LINEAR], 0b0111, 0b0101);
        assert_eq!(neg.transfer_path, TransferPath::LinearDmaBufFallback);
        assert_eq!(neg.memory_type_bits, 0b0101);
    }

    #[test]
    fn optimus_matching_modifier_keeps_zero_copy() {
        let mod_a = 0x0300_0000_0000_0010;
        let neg = negotiate_optimus_transfer(mod_a, &[mod_a, DRM_FORMAT_MOD_LINEAR], 0b1111, 0b0010);
        assert_eq!(neg.transfer_path, TransferPath::ZeroCopyNative { modifier: mod_a });
        assert_eq!(neg.memory_type_bits, 0b0010);
    }

    #[test]
    fn sync_file_export_handles_success_and_enotty_fallback() {
        assert_eq!(classify_sync_export_result(0, 42, None), SyncPrimitive::SyncFileFd(42));
        assert_eq!(
            classify_sync_export_result(-1, -1, Some(LINUX_ENOTTY)),
            SyncPrimitive::VulkanFenceFallback
        );
    }
}
