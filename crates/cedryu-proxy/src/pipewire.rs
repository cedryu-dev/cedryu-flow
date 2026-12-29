// SPDX-License-Identifier: Apache-2.0
//! Wayland zero-copy capture via xdg-desktop-portal ScreenCast + PipeWire DMA-BUF.

use crate::display::{
    BackendKind, CaptureColorSpace, CaptureError, CapturedFrame, DisplayBackend,
};

#[derive(Debug, Clone)]
pub struct PipeWireConfig {
    pub restore_token: Option<String>,
    pub allow_dmabuf: bool,
}

impl Default for PipeWireConfig {
    fn default() -> Self {
        Self {
            restore_token: None,
            allow_dmabuf: true,
        }
    }
}

#[derive(Debug)]
pub struct PipeWireBackend {
    pub config: PipeWireConfig,
    stream_node_id: Option<u32>,
    color_space: CaptureColorSpace,
}

impl PipeWireBackend {
    pub fn new(config: PipeWireConfig) -> Self {
        Self {
            config,
            stream_node_id: None,
            color_space: CaptureColorSpace::Sdr,
        }
    }

    pub fn attach_portal_stream(&mut self, node_id: u32, color_space: CaptureColorSpace) {
        self.stream_node_id = Some(node_id);
        self.color_space = color_space;
    }

    pub fn stream_node_id(&self) -> Option<u32> {
        self.stream_node_id
    }
}

impl DisplayBackend for PipeWireBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::PipeWire
    }

    fn name(&self) -> &'static str {
        "Wayland PipeWire ScreenCast (DMA-BUF)"
    }

    fn is_connected(&self) -> bool {
        self.stream_node_id.is_some()
    }

    fn supports_hdr(&self) -> bool {
        matches!(
            self.color_space,
            CaptureColorSpace::Hdr10Pq | CaptureColorSpace::ScRgbLinear
        )
    }

    fn acquire_frame(&mut self) -> Result<CapturedFrame, CaptureError> {
        if !self.is_connected() {
            return Err(CaptureError::NotConnected);
        }
        Err(CaptureError::NoNewFrame)
    }

    fn release_frame(&mut self, _frame: CapturedFrame) {}
}
