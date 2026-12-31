// SPDX-License-Identifier: Apache-2.0
pub mod offload;
pub mod vk_layer;

pub const NESTED_WAYLAND_SOCKET_NAME: &str = "cedryu-0";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureTopology {
    GamescopeNestedWayland,
    PipeWireWindowCast,
    X11Dri3Composite,
    Win32WgcFlipOverlay,
}

impl CaptureTopology {
    pub const fn supports_anti_lag_frame_dam(&self) -> bool {
        matches!(self, Self::GamescopeNestedWayland)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplicitSyncTier {
    DrmTimelineSyncobjV1,
    DmaBufExportSyncFile,
    LegacyFenceFallback,
}

pub fn negotiate_dmabuf_import(fd_memory_type_bits: u32, image_memory_type_bits: u32) -> Option<u32> {
    let intersection = fd_memory_type_bits & image_memory_type_bits;
    if intersection == 0 {
        None
    } else {
        Some(intersection.trailing_zeros())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cedryu_nested_wayland_and_optimus_checks() {
        assert_eq!(NESTED_WAYLAND_SOCKET_NAME, "cedryu-0");
        assert!(CaptureTopology::GamescopeNestedWayland.supports_anti_lag_frame_dam());
        assert!(!CaptureTopology::PipeWireWindowCast.supports_anti_lag_frame_dam());
        assert_eq!(negotiate_dmabuf_import(0b0100, 0b0010), None);
        assert_eq!(negotiate_dmabuf_import(0b0110, 0b0010), Some(1));
    }
}
pub mod display;
pub mod pipewire;
pub mod gamescope;
pub mod x11;
pub mod win32;
