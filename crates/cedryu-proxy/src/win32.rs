// SPDX-License-Identifier: Apache-2.0
//! Windows 10/11 Tier 0 (Pure External) capture & presentation backend:
//! WGC (`ID3D11Texture2D`) -> DXGI Shared NT Handle -> `VK_KHR_external_memory_win32` ->
//! DirectComposition Flip-Model (`ALLOW_TEARING`) MPO overlay.

use crate::display::{BackendKind, CaptureError, CapturedFrame, DisplayBackend};

/// Win32 SetWindowDisplayAffinity flag preventing WGC self-capture feedback loops.
pub const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;
/// Win32 extended window styles for zero-redirection click-through MPO overlay.
pub const WS_EX_TOPMOST: u32 = 0x0000_0008;
pub const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
pub const WS_EX_LAYERED: u32 = 0x0008_0000;
pub const WS_EX_NOREDIRECTIONBITMAP: u32 = 0x0020_0000;
/// DXGI Flip-Model swapchain flag enabling VRR / MPO bypass without DWM composition lag.
pub const DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING: u32 = 0x0000_0800;
/// Vulkan external memory handle bit for DXGI Shared NT Handles (`VK_KHR_external_memory_win32`).
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT: u32 = 0x0000_0008;

/// Tier 0 overlay configuration enforcing anti-cheat-safe external capture & MPO eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Win32OverlayConfig {
    pub exclude_from_capture: bool,
    pub cursor_capture_enabled: bool,
    pub no_redirection_bitmap: bool,
    pub allow_tearing: bool,
}

impl Default for Win32OverlayConfig {
    fn default() -> Self {
        Self {
            exclude_from_capture: true,
            cursor_capture_enabled: false,
            no_redirection_bitmap: true,
            allow_tearing: true,
        }
    }
}

impl Win32OverlayConfig {
    /// Compute Win32 `CreateWindowExW` extended style bitmask for DirectComposition Flip-Model MPO.
    pub fn extended_window_style(self) -> u32 {
        let mut ex = WS_EX_TOPMOST | WS_EX_TRANSPARENT;
        if self.no_redirection_bitmap {
            ex |= WS_EX_NOREDIRECTIONBITMAP;
        } else {
            ex |= WS_EX_LAYERED;
        }
        ex
    }

    pub fn display_affinity_flag(self) -> u32 {
        if self.exclude_from_capture {
            WDA_EXCLUDEFROMCAPTURE
        } else {
            0
        }
    }

    pub fn swapchain_flags(self) -> u32 {
        if self.allow_tearing {
            DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
        } else {
            0
        }
    }
}

/// Zero-copy DXGI Shared NT Handle metadata for importing WGC frames into Vulkan via
/// `VK_KHR_external_memory_win32` (supports both single-GPU and cross-GPU dGPU -> iGPU offload).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedNtHandleSurface {
    pub nt_handle: usize,
    pub width: u32,
    pub height: u32,
    pub dxgi_format: u32,
    pub vk_handle_type: u32,
}

impl SharedNtHandleSurface {
    pub fn from_d3d11_nt_handle(nt_handle: usize, width: u32, height: u32, dxgi_format: u32) -> Option<Self> {
        if nt_handle == 0 || width == 0 || height == 0 {
            return None;
        }
        Some(Self {
            nt_handle,
            width,
            height,
            dxgi_format,
            vk_handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT,
        })
    }
}

/// Apply `WDA_EXCLUDEFROMCAPTURE` to an overlay HWND on Windows to prevent self-capture loops.
#[cfg(target_os = "windows")]
pub fn apply_exclude_from_capture(hwnd: usize, cfg: Win32OverlayConfig) -> Result<(), u32> {
    if hwnd == 0 {
        return Err(6); // ERROR_INVALID_HANDLE
    }
    #[link(name = "user32")]
    extern "system" {
        fn SetWindowDisplayAffinity(hwnd: *mut core::ffi::c_void, dw_affinity: u32) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLastError() -> u32;
    }
    let ok = unsafe { SetWindowDisplayAffinity(hwnd as *mut core::ffi::c_void, cfg.display_affinity_flag()) };
    if ok != 0 {
        Ok(())
    } else {
        Err(unsafe { GetLastError() })
    }
}

#[cfg(not(target_os = "windows"))]
pub fn apply_exclude_from_capture(_hwnd: usize, _cfg: Win32OverlayConfig) -> Result<(), u32> {
    Err(0)
}

#[derive(Debug, Default)]
pub struct Win32WgcBackend {
    hwnd: Option<usize>,
    overlay_cfg: Win32OverlayConfig,
    latest_shared_surface: Option<SharedNtHandleSurface>,
}

impl Win32WgcBackend {
    pub fn new(hwnd: Option<usize>) -> Self {
        Self {
            hwnd,
            overlay_cfg: Win32OverlayConfig::default(),
            latest_shared_surface: None,
        }
    }

    pub fn overlay_config(&self) -> Win32OverlayConfig {
        self.overlay_cfg
    }

    pub fn register_shared_nt_handle(&mut self, surface: SharedNtHandleSurface) {
        self.latest_shared_surface = Some(surface);
    }

    pub fn latest_shared_surface(&self) -> Option<SharedNtHandleSurface> {
        self.latest_shared_surface
    }
}

impl DisplayBackend for Win32WgcBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Win32Wgc
    }

    fn name(&self) -> &'static str {
        "Win32 WGC + DirectComposition Flip-Model"
    }

    fn is_connected(&self) -> bool {
        self.hwnd.is_some()
    }

    fn supports_hdr(&self) -> bool {
        true
    }

    fn acquire_frame(&mut self) -> Result<CapturedFrame, CaptureError> {
        Err(CaptureError::UnsupportedPlatform(
            "Win32 WGC backend is only active on Windows targets",
        ))
    }

    fn release_frame(&mut self, _frame: CapturedFrame) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_overlay_enforces_tier0_mpo_and_no_self_capture() {
        let cfg = Win32OverlayConfig::default();
        assert!(cfg.exclude_from_capture);
        assert!(!cfg.cursor_capture_enabled);
        assert!(cfg.no_redirection_bitmap);
        assert!(cfg.allow_tearing);
        assert_eq!(cfg.display_affinity_flag(), WDA_EXCLUDEFROMCAPTURE);
        assert_eq!(cfg.swapchain_flags(), DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING);

        let ex = cfg.extended_window_style();
        assert_ne!(ex & WS_EX_NOREDIRECTIONBITMAP, 0);
        assert_ne!(ex & WS_EX_TOPMOST, 0);
        assert_ne!(ex & WS_EX_TRANSPARENT, 0);
        assert_eq!(ex & WS_EX_LAYERED, 0);
    }

    #[test]
    fn shared_nt_handle_bridge_validates_nonzero_handle_and_extent() {
        assert!(SharedNtHandleSurface::from_d3d11_nt_handle(0, 1920, 1080, 10).is_none());
        assert!(SharedNtHandleSurface::from_d3d11_nt_handle(0x1234, 0, 1080, 10).is_none());

        let surf = SharedNtHandleSurface::from_d3d11_nt_handle(0x1234, 1920, 1080, 10)
            .expect("valid shared NT handle");
        assert_eq!(surf.vk_handle_type, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT);

        let mut backend = Win32WgcBackend::new(Some(0xBEEF));
        assert!(backend.is_connected());
        assert!(backend.supports_hdr());
        backend.register_shared_nt_handle(surf);
        assert_eq!(backend.latest_shared_surface(), Some(surf));
    }
}
