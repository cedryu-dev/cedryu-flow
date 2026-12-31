// SPDX-License-Identifier: Apache-2.0
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacerMode {
    FixedHz,
    VrrDualSpeed,
    EcoBattery,
}

#[derive(Debug, Clone)]
pub struct TriModePacer {
    pub mode: PacerMode,
    base_mode: PacerMode,
    game_interval_ema_us: f64,
    watchdog_limit: Duration,
    held_callback_since: Option<Instant>,
    last_power_check: Option<Instant>,
}

impl TriModePacer {
    pub fn new(mode: PacerMode, initial_fps: f64, watchdog_ms: u64) -> Self {
        let clamped_ms = watchdog_ms.clamp(25, 33);
        Self {
            mode,
            base_mode: mode,
            game_interval_ema_us: 1_000_000.0 / initial_fps.max(10.0),
            watchdog_limit: Duration::from_millis(clamped_ms),
            held_callback_since: None,
            last_power_check: None,
        }
    }

    pub fn spin_window_us(&self) -> u64 {
        match self.mode {
            PacerMode::EcoBattery => 250,
            PacerMode::FixedHz | PacerMode::VrrDualSpeed => 1_200,
        }
    }

    pub fn game_interval_ema_us(&self) -> f64 {
        self.game_interval_ema_us
    }

    pub fn observe_game_frame_interval_us(&mut self, sample_us: f64) -> f64 {
        let clean = sample_us.clamp(2_000.0, 200_000.0);
        if clean > self.game_interval_ema_us * 1.25 {
            self.game_interval_ema_us = clean;
        } else {
            self.game_interval_ema_us = self.game_interval_ema_us * 0.85 + clean * 0.15;
        }
        self.game_interval_ema_us
    }

    /// 節流檢查系統電池狀態（每 5 秒最多讀一次 sysfs）：
    /// 電池放電時切換為 EcoBattery（0.25ms 自旋），接上電源時恢復 base_mode。
    pub fn refresh_power_mode(&mut self, now: Instant) -> PacerMode {
        if let Some(prev) = self.last_power_check {
            if now.saturating_duration_since(prev) < Duration::from_secs(5) {
                return self.mode;
            }
        }
        self.last_power_check = Some(now);
        self.mode = if is_battery_discharging() {
            PacerMode::EcoBattery
        } else {
            self.base_mode
        };
        self.mode
    }

    pub fn hold_frame_callback(&mut self, now: Instant) {
        if self.held_callback_since.is_none() {
            self.held_callback_since = Some(now);
        }
    }

    pub fn should_release_frame_callback(&mut self, now: Instant, est_us_until_present: u64) -> bool {
        let Some(since) = self.held_callback_since else {
            return false;
        };
        if now.saturating_duration_since(since) >= self.watchdog_limit || est_us_until_present <= 500 {
            self.held_callback_since = None;
            return true;
        }
        false
    }

    /// 依據目前遊戲實幀 EMA 間隔與已流逝時間，計算對齊任意刷新率（120/144/240Hz/VRR）之連續相位 alpha。
    pub fn compute_continuous_alpha(&self, elapsed_since_real_us: f64, lookahead_us: f64) -> f32 {
        let interval = self.game_interval_ema_us.max(2_000.0);
        let raw = (elapsed_since_real_us.max(0.0) + lookahead_us.max(0.0)) / interval;
        raw.clamp(0.0, 1.0) as f32
    }

    /// 精準等待至目標呈遞時間點：距離超過 spin_window 時先休眠，最後進入 spin_loop 對齊。
    pub fn pace_until(&self, target: Instant) -> u64 {
        let start = Instant::now();
        if start >= target {
            return 0;
        }
        let spin_us = self.spin_window_us();
        let sleep_guard = Duration::from_micros(spin_us.saturating_add(200));
        let remaining = target.saturating_duration_since(start);
        if remaining > sleep_guard {
            sleep_coarse_high_res(remaining - Duration::from_micros(spin_us));
        }
        while Instant::now() < target {
            std::hint::spin_loop();
        }
        Instant::now().saturating_duration_since(start).as_micros() as u64
    }
}

/// 純 GPU 粗層光流中位數驅動之甩槍動態相位參數（零 OS 鍵鼠 API 呼叫）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlickPhaseConfig {
    pub tau_low_px: f32,
    pub tau_high_px: f32,
    pub max_shift_to_latest: f32,
}

impl Default for FlickPhaseConfig {
    fn default() -> Self {
        Self {
            tau_low_px: 10.0,
            tau_high_px: 48.0,
            max_shift_to_latest: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlickPhaseResult {
    pub effective_alpha: f32,
    pub flick_beta: f32,
    pub is_scene_cut: bool,
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 計算純 GPU 甩槍感知有效相位 alpha_eff：
/// - 場景切換直接回退至最新實幀 (1.0)。
/// - 當粗層光流中位數幅度 |v_global| 介於 [tau_low_px, tau_high_px] 時平滑偏移向 1.0，壓低甩槍黏滯感與拖影。
pub fn compute_flick_aware_alpha(
    nominal_alpha: f32,
    global_flow_mag_px: f32,
    is_scene_cut: bool,
    cfg: FlickPhaseConfig,
) -> FlickPhaseResult {
    let base = if nominal_alpha.is_finite() {
        nominal_alpha.clamp(0.0, 1.0)
    } else {
        0.5
    };
    if is_scene_cut {
        return FlickPhaseResult {
            effective_alpha: 1.0,
            flick_beta: 1.0,
            is_scene_cut: true,
        };
    }
    let mag = if global_flow_mag_px.is_finite() {
        global_flow_mag_px.max(0.0)
    } else {
        0.0
    };
    let beta = smoothstep(cfg.tau_low_px, cfg.tau_high_px, mag) * cfg.max_shift_to_latest.clamp(0.0, 1.0);
    let effective_alpha = (base + (1.0 - base) * beta).clamp(0.0, 1.0);
    FlickPhaseResult {
        effective_alpha,
        flick_beta: beta,
        is_scene_cut: false,
    }
}

/// Win32 CreateWaitableTimerExW flag for ~0.5ms high-resolution pacing without global timeBeginPeriod(1).
pub const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;

/// Convert a positive duration into negative 100-nanosecond relative due time for Win32 SetWaitableTimer.
pub fn win32_relative_due_time_100ns(dur: Duration) -> i64 {
    let ticks = (dur.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64;
    -ticks
}

#[cfg(target_os = "windows")]
fn sleep_coarse_high_res(dur: Duration) {
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateWaitableTimerExW(
            lp_timer_attributes: *const core::ffi::c_void,
            lp_timer_name: *const u16,
            dw_flags: u32,
            dw_desired_access: u32,
        ) -> *mut core::ffi::c_void;
        fn SetWaitableTimer(
            h_timer: *mut core::ffi::c_void,
            p_due_time: *const i64,
            l_period: i32,
            pfn_completion_routine: *const core::ffi::c_void,
            lp_arg_to_completion_routine: *const core::ffi::c_void,
            f_resume: i32,
        ) -> i32;
        fn WaitForSingleObject(h_handle: *mut core::ffi::c_void, dw_milliseconds: u32) -> u32;
        fn CloseHandle(h_object: *mut core::ffi::c_void) -> i32;
    }

    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    const INFINITE: u32 = 0xFFFF_FFFF;

    unsafe {
        let handle = CreateWaitableTimerExW(
            core::ptr::null(),
            core::ptr::null(),
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            TIMER_ALL_ACCESS,
        );
        if handle.is_null() {
            std::thread::sleep(dur);
            return;
        }
        let due_time = win32_relative_due_time_100ns(dur);
        let ok = SetWaitableTimer(
            handle,
            &due_time,
            0,
            core::ptr::null(),
            core::ptr::null(),
            0,
        );
        if ok != 0 {
            let _ = WaitForSingleObject(handle, INFINITE);
        } else {
            std::thread::sleep(dur);
        }
        let _ = CloseHandle(handle);
    }
}

#[cfg(not(target_os = "windows"))]
fn sleep_coarse_high_res(dur: Duration) {
    std::thread::sleep(dur);
}

fn parse_battery_discharging(status: &str) -> bool {
    status.trim().eq_ignore_ascii_case("Discharging")
}

fn is_battery_discharging() -> bool {
    for path in [
        "/sys/class/power_supply/BAT1/status",
        "/sys/class/power_supply/BAT0/status",
    ] {
        if let Ok(content) = std::fs::read_to_string(path) {
            return parse_battery_discharging(&content);
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_vrr_and_watchdog_release() {
        let mut pacer = TriModePacer::new(PacerMode::VrrDualSpeed, 60.0, 28);
        assert!((pacer.observe_game_frame_interval_us(33_333.0) - 33_333.0).abs() < 1.0);
        let t0 = Instant::now();
        pacer.hold_frame_callback(t0);
        assert!(!pacer.should_release_frame_callback(t0 + Duration::from_millis(10), 4_000));
        assert!(pacer.should_release_frame_callback(t0 + Duration::from_millis(29), 20_000));
    }

    #[test]
    fn spin_windows_and_past_target_noop() {
        let desktop = TriModePacer::new(PacerMode::FixedHz, 60.0, 30);
        let eco = TriModePacer::new(PacerMode::EcoBattery, 60.0, 30);
        assert_eq!(desktop.spin_window_us(), 1_200);
        assert_eq!(eco.spin_window_us(), 250);
        assert_eq!(desktop.pace_until(Instant::now() - Duration::from_millis(1)), 0);
        assert!(parse_battery_discharging("Discharging\n"));
        assert!(!parse_battery_discharging("Charging\n"));
    }

    #[test]
    fn flick_aware_phase_shifts_toward_latest_frame_and_handles_cuts() {
        let cfg = FlickPhaseConfig::default();

        // 低速平移維持原始相位
        let calm = compute_flick_aware_alpha(0.5, 4.0, false, cfg);
        assert!((calm.effective_alpha - 0.5).abs() < 1e-5);
        assert_eq!(calm.flick_beta, 0.0);
        assert!(!calm.is_scene_cut);

        // 中速甩槍平滑偏移往最新實幀 (1.0)
        let mid = compute_flick_aware_alpha(0.5, 29.0, false, cfg);
        assert!(mid.effective_alpha > 0.7 && mid.effective_alpha < 0.8);
        assert!(mid.flick_beta > 0.4 && mid.flick_beta < 0.6);

        // 高速急轉完全對齊最新實幀
        let fast = compute_flick_aware_alpha(0.5, 64.0, false, cfg);
        assert!((fast.effective_alpha - 1.0).abs() < 1e-5);

        // 場景切換直接回退 1.0
        let cut = compute_flick_aware_alpha(0.25, 0.0, true, cfg);
        assert!((cut.effective_alpha - 1.0).abs() < 1e-5);
        assert!(cut.is_scene_cut);
    }

    #[test]
    fn continuous_alpha_aligns_arbitrary_refresh_intervals() {
        let pacer = TriModePacer::new(PacerMode::FixedHz, 60.0, 30);
        // 60fps interval = 16,666.67us -> elapsed 8,333.33us => alpha ≈ 0.5
        let half = pacer.compute_continuous_alpha(8_333.33, 0.0);
        assert!((half - 0.5).abs() < 0.01);
        assert_eq!(pacer.compute_continuous_alpha(50_000.0, 0.0), 1.0);
        assert_eq!(pacer.compute_continuous_alpha(-100.0, 0.0), 0.0);
    }

    #[test]
    fn win32_waitable_timer_due_time_uses_negative_100ns_ticks() {
        assert_eq!(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, 0x0000_0002);
        assert_eq!(win32_relative_due_time_100ns(Duration::from_micros(500)), -5_000);
        assert_eq!(win32_relative_due_time_100ns(Duration::from_millis(4)), -40_000);
        assert_eq!(win32_relative_due_time_100ns(Duration::ZERO), -1);
    }
}
