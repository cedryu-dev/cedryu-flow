// SPDX-License-Identifier: Apache-2.0
//! Future Windows cross-platform capture stub: WGC + VK_KHR_external_memory_win32 + Flip-Model overlay.

use crate::display::{BackendKind, CaptureError, CapturedFrame, DisplayBackend};

/// Win32 SetWindowDisplayAffinity flag preventing self-capture feedback loops.
pub const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;

#[derive(Debug, Default)]
pub struct Win32WgcBackend {
    hwnd: Option<usize>,
}

impl Win32WgcBackend {
    pub fn new(hwnd: Option<usize>) -> Self {
        Self { hwnd }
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
