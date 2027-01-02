// SPDX-License-Identifier: Apache-2.0
//! ScopeFlow KMS: Pre-Composite Gamescope endpoint (`linux-dmabuf-v1` + `linux-drm-syncobj-v1`).
//! Separates the primary game DMA-BUF plane from Steam Overlay / QAM / MangoHud UI planes
//! before DRM/KMS scanout compositing, eliminating UI interpolation ghosting with zero game injection.

use std::collections::VecDeque;

use crate::display::{
    BackendKind, CaptureColorSpace, CaptureError, CapturedFrame, DisplayBackend, SyncPrimitive,
    TransferPath,
};

pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// Wayland surface role inside Gamescope (`steamcompmgr`) pre-composite scene graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GamescopePlaneRole {
    /// Primary Xwayland / Wayland game surface eligible for 2x CNFG optical-flow synthesis.
    PrimaryGameDmaBuf,
    /// Steam Overlay, Quick Access Menu (QAM), notifications, or MangoHud — composited unwarped on top.
    OverlayUiPassthrough,
    /// Hardware cursor plane — always bypasses optical flow.
    CursorPlane,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreCompositeDecision {
    pub interpolate_game_plane: bool,
    pub composite_overlay_on_top: bool,
    pub transfer_path: TransferPath,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VBlankPhasePlan {
    pub should_synthesize: bool,
    pub alpha: f32,
    pub compute_budget_us: u64,
}

/// Computes continuous interpolation phase `alpha` and remaining compute deadline
/// from DRM VBlank timestamps (optimized for Steam Deck OLED 45->90Hz and LCD 40->80Hz).
#[derive(Debug, Clone, Copy)]
pub struct VBlankDeadlineScheduler {
    pub vblank_period_us: u64,
    pub safety_margin_us: u64,
}

impl VBlankDeadlineScheduler {
    pub fn steam_deck_oled_90hz() -> Self {
        Self {
            vblank_period_us: 11_111,
            safety_margin_us: 1_200,
        }
    }

    pub fn from_refresh_hz(hz: u32) -> Self {
        let clamped_hz = hz.clamp(30, 500);
        Self {
            vblank_period_us: (1_000_000 / u64::from(clamped_hz)).max(2_000),
            safety_margin_us: 1_000,
        }
    }

    /// Evaluates whether an intermediate CNFG frame fits before `next_vblank_us`
    /// and computes a continuous phase `alpha` in `[0.15, 0.85]`.
    pub fn plan_midpoint(
        &self,
        now_us: u64,
        next_vblank_us: u64,
        game_frame_delta_us: u64,
        time_since_last_game_present_us: u64,
    ) -> VBlankPhasePlan {
        let remaining_us = next_vblank_us.saturating_sub(now_us);
        let usable_budget_us = remaining_us.saturating_sub(self.safety_margin_us);
        if usable_budget_us < 1_500 || game_frame_delta_us < self.vblank_period_us {
            return VBlankPhasePlan {
                should_synthesize: false,
                alpha: 1.0,
                compute_budget_us: usable_budget_us,
            };
        }

        let target_present_offset = time_since_last_game_present_us.saturating_add(remaining_us);
        let raw_alpha = (target_present_offset as f64 / game_frame_delta_us.max(1) as f64) as f32;
        VBlankPhasePlan {
            should_synthesize: true,
            alpha: raw_alpha.clamp(0.15, 0.85),
            compute_budget_us: usable_budget_us,
        }
    }
}

/// Negotiates zero-copy DMA-BUF import modifiers so AMD RADV tiled + DCC buffers stay compressed
/// across same-GPU pre-composite passes instead of triggering implicit driver decompress blits.
pub fn negotiate_dmabuf_transfer_path(
    src_modifier: u64,
    supported_modifiers: &[u64],
    cross_gpu_offload: bool,
) -> TransferPath {
    if src_modifier != DRM_FORMAT_MOD_INVALID
        && src_modifier != DRM_FORMAT_MOD_LINEAR
        && !cross_gpu_offload
        && supported_modifiers.contains(&src_modifier)
    {
        return TransferPath::ZeroCopyNative {
            modifier: src_modifier,
        };
    }
    if src_modifier == DRM_FORMAT_MOD_LINEAR
        && (cross_gpu_offload || supported_modifiers.contains(&DRM_FORMAT_MOD_LINEAR))
    {
        return TransferPath::LinearDmaBufFallback;
    }
    if cross_gpu_offload {
        return TransferPath::LinearDmaBufFallback;
    }
    TransferPath::HostStagingRingFallback
}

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
    cross_gpu_offload: bool,
    supported_modifiers: Vec<u64>,
    ready_game_frames: VecDeque<CapturedFrame>,
    overlay_bypass_count: u64,
}

impl GamescopeHost {
    pub fn new(config: GamescopeHostConfig) -> Self {
        Self {
            config,
            bound_dmabuf: false,
            cross_gpu_offload: false,
            supported_modifiers: vec![DRM_FORMAT_MOD_LINEAR],
            ready_game_frames: VecDeque::with_capacity(4),
            overlay_bypass_count: 0,
        }
    }

    pub fn with_modifier_capabilities(
        mut self,
        supported_modifiers: Vec<u64>,
        cross_gpu_offload: bool,
    ) -> Self {
        self.supported_modifiers = supported_modifiers;
        self.cross_gpu_offload = cross_gpu_offload;
        self
    }

    pub fn set_supported_modifiers(&mut self, modifiers: Vec<u64>, cross_gpu_offload: bool) {
        self.supported_modifiers = modifiers;
        self.cross_gpu_offload = cross_gpu_offload;
    }

    pub fn mark_dmabuf_bound(&mut self, bound: bool) {
        self.bound_dmabuf = bound;
        if !bound {
            self.ready_game_frames.clear();
        }
    }

    pub fn fps_pointer_lock_ready(&self) -> bool {
        self.config.relative_pointer_passthrough && self.config.pointer_constraints_passthrough
    }

    pub fn overlay_bypass_count(&self) -> u64 {
        self.overlay_bypass_count
    }

    /// Routes an incoming Gamescope pre-composite Wayland surface commit:
    /// - `PrimaryGameDmaBuf` is queued for CNFG optical-flow synthesis with explicit timeline sync.
    /// - `OverlayUiPassthrough` / `CursorPlane` bypass CNFG so Gamescope composites crisp UI on top.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_precomposite_surface(
        &mut self,
        role: GamescopePlaneRole,
        handle_fd: i32,
        width: u32,
        height: u32,
        stride: u32,
        drm_format: u32,
        drm_modifier: u64,
        timeline_point: Option<u64>,
    ) -> PreCompositeDecision {
        let transfer_path = negotiate_dmabuf_transfer_path(
            drm_modifier,
            &self.supported_modifiers,
            self.cross_gpu_offload,
        );

        if role != GamescopePlaneRole::PrimaryGameDmaBuf {
            self.overlay_bypass_count = self.overlay_bypass_count.saturating_add(1);
            return PreCompositeDecision {
                interpolate_game_plane: false,
                composite_overlay_on_top: true,
                transfer_path,
            };
        }

        let sync = match timeline_point {
            Some(pt) => SyncPrimitive::TimelineSemaphore(pt),
            None => SyncPrimitive::VulkanFenceFallback,
        };

        if self.ready_game_frames.len() >= 3 {
            self.ready_game_frames.pop_front();
        }
        self.ready_game_frames.push_back(CapturedFrame {
            handle_fd,
            width,
            height,
            stride,
            drm_format,
            drm_modifier,
            color_space: self.config.color_space,
            transfer_path,
            sync,
        });
        self.bound_dmabuf = true;

        PreCompositeDecision {
            interpolate_game_plane: true,
            composite_overlay_on_top: false,
            transfer_path,
        }
    }
}

impl DisplayBackend for GamescopeHost {
    fn kind(&self) -> BackendKind {
        BackendKind::Gamescope
    }

    fn name(&self) -> &'static str {
        "Gamescope Pre-Composite Endpoint (ScopeFlow KMS)"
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
        self.ready_game_frames
            .pop_front()
            .ok_or(CaptureError::NoNewFrame)
    }

    fn release_frame(&mut self, _frame: CapturedFrame) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    // Example AMD RDNA2/Steam Deck Van Gogh tiled + DCC modifier token
    const AMD_FMT_MOD_GFX10_RBPLUS_DCC: u64 = 0x0200_0000_0020_6603;

    #[test]
    fn separates_game_plane_from_steam_overlay_and_preserves_radv_dcc() {
        let mut host = GamescopeHost::new(GamescopeHostConfig::default());
        host.set_supported_modifiers(vec![DRM_FORMAT_MOD_LINEAR, AMD_FMT_MOD_GFX10_RBPLUS_DCC], false);

        // Steam Overlay / MangoHud commit bypasses optical flow completely
        let ui_dec = host.submit_precomposite_surface(
            GamescopePlaneRole::OverlayUiPassthrough,
            11,
            1280,
            800,
            5120,
            0x3432_5241,
            DRM_FORMAT_MOD_LINEAR,
            Some(41),
        );
        assert!(!ui_dec.interpolate_game_plane);
        assert!(ui_dec.composite_overlay_on_top);
        assert_eq!(host.overlay_bypass_count(), 1);

        // Game plane keeps zero-copy RADV DCC modifier and timeline syncobj point
        let game_dec = host.submit_precomposite_surface(
            GamescopePlaneRole::PrimaryGameDmaBuf,
            12,
            1280,
            800,
            5120,
            0x3432_5241,
            AMD_FMT_MOD_GFX10_RBPLUS_DCC,
            Some(42),
        );
        assert!(game_dec.interpolate_game_plane);
        assert_eq!(
            game_dec.transfer_path,
            TransferPath::ZeroCopyNative {
                modifier: AMD_FMT_MOD_GFX10_RBPLUS_DCC
            }
        );

        let acquired = host.acquire_frame().expect("queued game DMA-BUF");
        assert_eq!(acquired.handle_fd, 12);
        assert_eq!(acquired.sync, SyncPrimitive::TimelineSemaphore(42));
        assert_eq!(host.acquire_frame(), Err(CaptureError::NoNewFrame));
    }

    #[test]
    fn oled_90hz_vblank_scheduler_computes_45_to_90_phase_and_guards_deadline() {
        let sched = VBlankDeadlineScheduler::steam_deck_oled_90hz();
        // 45 FPS game (22,222 us delta), 5,555 us since last present, 5,556 us until next 90Hz VBlank
        let plan = sched.plan_midpoint(100_000, 105_556, 22_222, 5_555);
        assert!(plan.should_synthesize);
        assert!((plan.alpha - 0.50).abs() < 0.02, "expected ~0.50 phase, got {}", plan.alpha);
        assert_eq!(plan.compute_budget_us, 4_356);

        // Too close to VBlank scanout deadline (only 900 us left) -> safe zero-judder bypass
        let late = sched.plan_midpoint(104_656, 105_556, 22_222, 10_200);
        assert!(!late.should_synthesize);
    }
}
