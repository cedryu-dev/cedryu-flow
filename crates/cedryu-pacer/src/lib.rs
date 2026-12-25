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
    game_interval_ema_us: f64,
    watchdog_limit: Duration,
    held_callback_since: Option<Instant>,
}

impl TriModePacer {
    pub fn new(mode: PacerMode, initial_fps: f64, watchdog_ms: u64) -> Self {
        let clamped_ms = watchdog_ms.clamp(25, 33);
        Self {
            mode,
            game_interval_ema_us: 1_000_000.0 / initial_fps.max(10.0),
            watchdog_limit: Duration::from_millis(clamped_ms),
            held_callback_since: None,
        }
    }

    pub fn spin_window_us(&self) -> u64 {
        match self.mode {
            PacerMode::EcoBattery => 250,
            PacerMode::FixedHz | PacerMode::VrrDualSpeed => 1_200,
        }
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
}
