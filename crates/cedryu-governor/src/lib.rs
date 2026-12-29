// SPDX-License-Identifier: Apache-2.0

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExecutionTier {
    PassthroughCopy = 0,
    LiteFused       = 1,
    DeepQuality     = 2,
}

#[derive(Debug, Clone)]
pub struct LoadGovernor {
    pub current_tier: ExecutionTier,
    pub max_tier: ExecutionTier,
    ema_gpu_us: f64,
    cooldown_frames: u32,
    headroom_streak: u32,
}

impl LoadGovernor {
    pub fn new(initial_tier: ExecutionTier) -> Self {
        Self {
            current_tier: initial_tier,
            max_tier: initial_tier,
            ema_gpu_us: 0.0,
            cooldown_frames: 0,
            headroom_streak: 0,
        }
    }

    pub fn ema_gpu_us(&self) -> f64 {
        self.ema_gpu_us
    }

    pub fn cooldown_remaining(&self) -> u32 {
        self.cooldown_frames
    }

    pub fn reset(&mut self) {
        self.current_tier = self.max_tier;
        self.ema_gpu_us = 0.0;
        self.cooldown_frames = 0;
        self.headroom_streak = 0;
    }

    pub fn update(&mut self, measured_gpu_us: f64, budget_us: f64) -> ExecutionTier {
        if self.ema_gpu_us <= 0.0 {
            self.ema_gpu_us = measured_gpu_us;
        } else {
            self.ema_gpu_us = self.ema_gpu_us * 0.85 + measured_gpu_us * 0.15;
        }

        if self.cooldown_frames > 0 {
            self.cooldown_frames -= 1;
            return self.current_tier;
        }

        if self.ema_gpu_us > budget_us * 0.90 {
            self.headroom_streak = 0;
            self.current_tier = match self.current_tier {
                ExecutionTier::DeepQuality => ExecutionTier::LiteFused,
                ExecutionTier::LiteFused | ExecutionTier::PassthroughCopy => {
                    ExecutionTier::PassthroughCopy
                }
            };
            self.cooldown_frames = 30;
        } else if self.ema_gpu_us < budget_us * 0.50 && self.current_tier < self.max_tier {
            self.headroom_streak += 1;
            if self.headroom_streak >= 60 {
                self.headroom_streak = 0;
                self.current_tier = match self.current_tier {
                    ExecutionTier::PassthroughCopy => ExecutionTier::LiteFused,
                    ExecutionTier::LiteFused | ExecutionTier::DeepQuality => self.max_tier,
                };
            }
        } else {
            self.headroom_streak = 0;
        }

        self.current_tier
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downgrades_with_cooldown_and_upgrades_after_60_headroom_frames() {
        let mut gov = LoadGovernor::new(ExecutionTier::DeepQuality);
        // 超過 90% 預算（10_000 us）觸發降檔並鎖定 30 幀冷卻
        assert_eq!(gov.update(9_500.0, 10_000.0), ExecutionTier::LiteFused);
        assert_eq!(gov.cooldown_remaining(), 30);

        // 冷卻期間即使持續高負載也不會連續跳檔
        for _ in 0..30 {
            assert_eq!(gov.update(9_500.0, 10_000.0), ExecutionTier::LiteFused);
        }
        assert_eq!(gov.cooldown_remaining(), 0);

        // 降至 50% 以下需連續穩定 60 幀才升回 DeepQuality
        for _ in 0..10 {
            let _ = gov.update(1_000.0, 10_000.0); // 讓 EMA 降到 < 5000
        }
        let mut upgraded = false;
        for _ in 0..65 {
            if gov.update(2_000.0, 10_000.0) == ExecutionTier::DeepQuality {
                upgraded = true;
                break;
            }
        }
        assert!(upgraded, "governor should upgrade back after sustained headroom");
    }
}
