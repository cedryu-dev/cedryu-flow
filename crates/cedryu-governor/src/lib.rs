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
