// SPDX-License-Identifier: Apache-2.0
//! Unified display capture abstraction for Wayland (PipeWire/Gamescope), X11 DRI3, and Win32 WGC.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    PipeWire,
    Gamescope,
    X11Dri3,
    Win32Wgc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureColorSpace {
    Sdr,
    Hdr10Pq,
    ScRgbLinear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferPath {
    /// Native tiled DMA-BUF / NT Handle zero-copy import.
    ZeroCopyNative { modifier: u64 },
    /// Cross-GPU (e.g. Intel iGPU -> NVIDIA dGPU) linear DMA-BUF fallback.
    LinearDmaBufFallback,
    /// Safe fallback when memoryTypeBits intersection is 0 or tiling is incompatible.
    HostStagingRingFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncPrimitive {
    /// Linux 6.0+ explicit sync_file FD exported from DMA-BUF for vkImportSemaphoreFdKHR.
    SyncFileFd(i32),
    /// Graceful fallback when kernel returns ENOTTY or backend uses explicit fence sync.
    VulkanFenceFallback,
    /// Timeline semaphore value provided by compositor/host.
    TimelineSemaphore(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapturedFrame {
    pub handle_fd: i32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub drm_format: u32,
    pub drm_modifier: u64,
    pub color_space: CaptureColorSpace,
    pub transfer_path: TransferPath,
    pub sync: SyncPrimitive,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureError {
    NotConnected,
    NoNewFrame,
    UnsupportedPlatform(&'static str),
    BackendFailure(String),
}

pub trait DisplayBackend {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &'static str;
    fn is_connected(&self) -> bool;
    fn supports_hdr(&self) -> bool;
    fn acquire_frame(&mut self) -> Result<CapturedFrame, CaptureError>;
    fn release_frame(&mut self, frame: CapturedFrame);
}

/// Detect the preferred capture backend from environment variables.
pub fn detect_preferred_backend() -> BackendKind {
    detect_backend_from_env(
        std::env::var("GAMESCOPE_WAYLAND_DISPLAY").ok().as_deref(),
        std::env::var("WAYLAND_DISPLAY").ok().as_deref(),
        std::env::var("DISPLAY").ok().as_deref(),
        cfg!(target_os = "windows"),
    )
}

pub fn detect_backend_from_env(
    gamescope_display: Option<&str>,
    wayland_display: Option<&str>,
    x11_display: Option<&str>,
    is_windows: bool,
) -> BackendKind {
    if is_windows {
        return BackendKind::Win32Wgc;
    }
    if gamescope_display.is_some_and(|v| !v.trim().is_empty()) {
        return BackendKind::Gamescope;
    }
    if wayland_display.is_some_and(|v| !v.trim().is_empty()) {
        return BackendKind::PipeWire;
    }
    if x11_display.is_some_and(|v| !v.trim().is_empty()) {
        return BackendKind::X11Dri3;
    }
    BackendKind::PipeWire
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_detection_respects_priority() {
        assert_eq!(
            detect_backend_from_env(Some("gamescope-0"), Some("wayland-0"), Some(":0"), false),
            BackendKind::Gamescope
        );
        assert_eq!(
            detect_backend_from_env(None, Some("wayland-0"), Some(":0"), false),
            BackendKind::PipeWire
        );
        assert_eq!(
            detect_backend_from_env(None, None, Some(":0"), false),
            BackendKind::X11Dri3
        );
        assert_eq!(
            detect_backend_from_env(None, None, None, true),
            BackendKind::Win32Wgc
        );
    }
}
