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
            std::thread::sleep(remaining - Duration::from_micros(spin_us));
        }
        while Instant::now() < target {
            std::hint::spin_loop();
        }
        Instant::now().saturating_duration_since(start).as_micros() as u64
    }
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
}
