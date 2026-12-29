// SPDX-License-Identifier: Apache-2.0
//! Low-latency Gamescope Wayland endpoint (linux-dmabuf-v1 + relative pointer passthrough).

use crate::display::{
    BackendKind, CaptureColorSpace, CaptureError, CapturedFrame, DisplayBackend,
};

#[derive(Debug, Clone)]
pub struct GamescopeHostConfig {
    pub wayland_display: String,
    pub color_space: CaptureColorSpace,
    pub relative_pointer_passthrough: bool,
    pub pointer_constraints_passthrough: bool,
}

impl Default for GamescopeHostConfig {
    fn default() -> Self {
        Self {
            wayland_display: "cedryu-0".to_string(),
            color_space: CaptureColorSpace::ScRgbLinear,
            relative_pointer_passthrough: true,
            pointer_constraints_passthrough: true,
        }
    }
}

#[derive(Debug)]
pub struct GamescopeHost {
    pub config: GamescopeHostConfig,
    bound_dmabuf: bool,
}

impl GamescopeHost {
    pub fn new(config: GamescopeHostConfig) -> Self {
        Self {
            config,
            bound_dmabuf: false,
        }
    }

    pub fn mark_dmabuf_bound(&mut self, bound: bool) {
        self.bound_dmabuf = bound;
    }

    pub fn fps_pointer_lock_ready(&self) -> bool {
        self.config.relative_pointer_passthrough && self.config.pointer_constraints_passthrough
    }
}

impl DisplayBackend for GamescopeHost {
    fn kind(&self) -> BackendKind {
        BackendKind::Gamescope
    }

    fn name(&self) -> &'static str {
        "Gamescope Host Endpoint (linux-dmabuf-v1)"
    }

    fn is_connected(&self) -> bool {
        self.bound_dmabuf
    }

    fn supports_hdr(&self) -> bool {
        matches!(
            self.config.color_space,
            CaptureColorSpace::Hdr10Pq | CaptureColorSpace::ScRgbLinear
        )
    }

    fn acquire_frame(&mut self) -> Result<CapturedFrame, CaptureError> {
        if !self.bound_dmabuf {
            return Err(CaptureError::NotConnected);
        }
        Err(CaptureError::NoNewFrame)
    }

    fn release_frame(&mut self, _frame: CapturedFrame) {}
}
