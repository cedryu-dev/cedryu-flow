// SPDX-License-Identifier: Apache-2.0
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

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

    /// Computes a deterministic per-frame Pass 7B tile cap from real GPU timestamp headroom.
    /// Returns 0 when downgraded below `DeepQuality`, or scales smoothly in `[min_tiles, base_max_tiles]`
    /// as `ema_gpu_us` approaches the VBlank half-frame deadline `budget_us`.
    pub fn recommend_tile_cap(&self, budget_us: f64, base_max_tiles: u16) -> u16 {
        if self.current_tier < ExecutionTier::DeepQuality || base_max_tiles == 0 {
            return 0;
        }
        let max_t = base_max_tiles.max(12);
        if self.ema_gpu_us <= 0.0 || budget_us <= 1.0 {
            return max_t;
        }
        let load_ratio = (self.ema_gpu_us / budget_us).clamp(0.0, 1.2);
        if load_ratio <= 0.55 {
            return max_t;
        }
        if load_ratio >= 0.92 {
            return 12.min(max_t);
        }
        // Linear ramp down between 55% and 92% of VBlank compute budget
        let t = (0.92 - load_ratio) / (0.92 - 0.55);
        let min_t = 16.min(max_t);
        let scaled = f64::from(min_t) + t * f64::from(max_t - min_t);
        (scaled.round() as u16).clamp(12, max_t)
    }
}

/// Zero-dependency Linux APU/GPU power sensor (`hwmon` microwatts or RAPL microjoules)
/// for quantifying FPS-per-Watt efficiency on Steam Deck / handhelds / hybrid laptops.
#[derive(Debug, Clone)]
pub struct PowerSampler {
    hwmon_microwatt_path: Option<PathBuf>,
    rapl_microjoule_path: Option<PathBuf>,
    source_label: Option<String>,
    last_energy_uj: Option<(u64, Instant)>,
}

impl Default for PowerSampler {
    fn default() -> Self {
        Self::discover()
    }
}

fn is_readable_u64(path: &Path) -> bool {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .is_some()
}

impl PowerSampler {
    pub fn discover() -> Self {
        let mut gpu_hwmon: Option<(PathBuf, String)> = None;
        let mut bat_hwmon: Option<(PathBuf, String)> = None;

        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let dir = entry.path();
                let raw_name = fs::read_to_string(dir.join("name"))
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                let name_lc = raw_name.to_ascii_lowercase();
                let is_gpu = matches!(name_lc.as_str(), "amdgpu" | "i915" | "xe" | "nvidia");
                let is_bat = name_lc.starts_with("bat") || matches!(name_lc.as_str(), "battery" | "cros_ec");
                if !is_gpu && !is_bat {
                    continue;
                }
                for cand in ["power1_average", "power1_input"] {
                    let p = dir.join(cand);
                    if is_readable_u64(&p) {
                        if is_gpu && gpu_hwmon.is_none() {
                            gpu_hwmon = Some((p, format!("hwmon:{raw_name}")));
                        } else if is_bat && bat_hwmon.is_none() {
                            bat_hwmon = Some((p, format!("hwmon:{raw_name}")));
                        }
                        break;
                    }
                }
            }
        }

        if let Some((path, label)) = gpu_hwmon {
            return Self {
                hwmon_microwatt_path: Some(path),
                rapl_microjoule_path: None,
                source_label: Some(label),
                last_energy_uj: None,
            };
        }

        let rapl_candidate = Path::new("/sys/class/powercap/intel-rapl:0/energy_uj");
        if is_readable_u64(rapl_candidate) {
            return Self {
                hwmon_microwatt_path: None,
                rapl_microjoule_path: Some(rapl_candidate.to_path_buf()),
                source_label: Some("rapl:package-0".to_string()),
                last_energy_uj: None,
            };
        }

        if let Some((path, label)) = bat_hwmon {
            return Self {
                hwmon_microwatt_path: Some(path),
                rapl_microjoule_path: None,
                source_label: Some(label),
                last_energy_uj: None,
            };
        }

        Self {
            hwmon_microwatt_path: None,
            rapl_microjoule_path: None,
            source_label: None,
            last_energy_uj: None,
        }
    }

    pub fn is_available(&self) -> bool {
        self.hwmon_microwatt_path.is_some() || self.rapl_microjoule_path.is_some()
    }

    pub fn is_rapl(&self) -> bool {
        self.rapl_microjoule_path.is_some()
    }

    pub fn source_name(&self) -> Option<&str> {
        self.source_label.as_deref()
    }

    pub fn sample_watts(&mut self) -> Option<f32> {
        if let Some(ref p) = self.hwmon_microwatt_path {
            if let Ok(raw) = fs::read_to_string(p) {
                if let Ok(uw) = raw.trim().parse::<u64>() {
                    if uw > 0 {
                        return Some((uw as f64 * 1e-6) as f32);
                    }
                }
            }
        }
        if let Some(ref p) = self.rapl_microjoule_path {
            if let Ok(raw) = fs::read_to_string(p) {
                if let Ok(uj) = raw.trim().parse::<u64>() {
                    let now = Instant::now();
                    if let Some((prev_uj, prev_tp)) = self.last_energy_uj.replace((uj, now)) {
                        let dt = (now - prev_tp).as_secs_f64();
                        if dt >= 0.02 && uj >= prev_uj {
                            let watts = ((uj - prev_uj) as f64 * 1e-6) / dt;
                            if (0.1..=250.0).contains(&watts) {
                                return Some(watts as f32);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

pub fn compute_fps_per_watt(output_fps: f32, watts: f32) -> f32 {
    if !output_fps.is_finite() || !watts.is_finite() || output_fps <= 0.0 || watts <= 0.05 {
        return 0.0;
    }
    output_fps / watts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downgrades_with_cooldown_and_upgrades_after_60_headroom_frames() {
        let mut gov = LoadGovernor::new(ExecutionTier::DeepQuality);
        assert_eq!(gov.update(9_500.0, 10_000.0), ExecutionTier::LiteFused);
        assert_eq!(gov.cooldown_remaining(), 30);

        for _ in 0..30 {
            assert_eq!(gov.update(9_500.0, 10_000.0), ExecutionTier::LiteFused);
        }
        assert_eq!(gov.cooldown_remaining(), 0);

        for _ in 0..10 {
            let _ = gov.update(1_000.0, 10_000.0);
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

    #[test]
    fn dynamic_tile_cap_scales_smoothly_and_zeros_on_downgrade() {
        let mut gov = LoadGovernor::new(ExecutionTier::DeepQuality);
        // Plenty of headroom on 90Hz OLED half-frame budget (5,555 us) -> full 48-tile handheld cap
        let _ = gov.update(2_200.0, 5_555.0);
        assert_eq!(gov.recommend_tile_cap(5_555.0, 48), 48);

        // Moderate pressure (~75% of budget) -> intermediate micro-budget
        let mut mid_gov = LoadGovernor::new(ExecutionTier::DeepQuality);
        let _ = mid_gov.update(4_200.0, 5_555.0);
        let mid_cap = mid_gov.recommend_tile_cap(5_555.0, 48);
        assert!(mid_cap > 16 && mid_cap < 48, "expected scaled cap, got {mid_cap}");

        // Over budget (>90%) -> downgrades to LiteFused and drops Pass 7B cap to 0
        let mut hot_gov = LoadGovernor::new(ExecutionTier::DeepQuality);
        assert_eq!(hot_gov.update(5_300.0, 5_555.0), ExecutionTier::LiteFused);
        assert_eq!(hot_gov.recommend_tile_cap(5_555.0, 48), 0);

        assert!((compute_fps_per_watt(90.0, 9.0) - 10.0).abs() < 1e-4);
    }
}
